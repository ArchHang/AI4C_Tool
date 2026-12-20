/*
 * Copyright (c) 2026, VeriSilicon Holdings Co., Ltd. All rights reserved
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its contributors
 * may be used to endorse or promote products derived from this software without
 * specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/**
 * @file rnn.c
 * @brief 简单循环网络（Elman RNN）推理实现（fp32 与 int8 动态量化）
 *
 * 每步计算 h[t] = tanh(W_ih x[t] + b_ih + W_hh h[t-1] + b_hh)，初始状态为零。
 * 两条路径共用 nn_tanh_f32。INT8 路径用 int32 累加点积，反量化后再做激活，
 * 并将本帧隐藏状态量化为 uint8 供下一帧使用。常数向量等特殊情况由
 * nn_recurrent_quant_params 统一处理。
 *
 * 从 rnn_classify_int8_run 进入分类路径。rnn_run_int8 管理时间循环，
 * rnn_step_int8 只更新一帧。行号和步长的对应关系见 recurrent_internal.h。
 */

#include "../include/ai_baseon_c/rnn.h"

#include <math.h>
#include <stddef.h>

#include "nn_activations.h"
#include "recurrent_internal.h"

static bool rnn_step_fp32(const rnn_fp32_param_t *p, const float *restrict xt,
                          const float *restrict hp, float *restrict ht)
{
    const uint32_t in = p->input_size;
    const uint32_t hid = p->hidden_size;
    uint32_t i, j;

    /* 一次算四个神经元，每个输入值只需读一次。每行先合并偏置，再逐项累加
     * 输入和上一帧状态。若先分别算完两个点积再相加，浮点舍入结果可能改变。 */
    for (j = 0; hid - j >= 4u; j += 4) {
        const float *w_ih_0 = p->w_ih + (size_t)(j + 0) * in;
        const float *w_ih_1 = p->w_ih + (size_t)(j + 1) * in;
        const float *w_ih_2 = p->w_ih + (size_t)(j + 2) * in;
        const float *w_ih_3 = p->w_ih + (size_t)(j + 3) * in;

        const float *w_hh_0 = p->w_hh + (size_t)(j + 0) * hid;
        const float *w_hh_1 = p->w_hh + (size_t)(j + 1) * hid;
        const float *w_hh_2 = p->w_hh + (size_t)(j + 2) * hid;
        const float *w_hh_3 = p->w_hh + (size_t)(j + 3) * hid;

        float a0 = p->b_ih[j + 0] + p->b_hh[j + 0];
        float a1 = p->b_ih[j + 1] + p->b_hh[j + 1];
        float a2 = p->b_ih[j + 2] + p->b_hh[j + 2];
        float a3 = p->b_ih[j + 3] + p->b_hh[j + 3];

        for (i = 0; i < in; i++) {
            const float xv = xt[i];

            a0 += w_ih_0[i] * xv;
            a1 += w_ih_1[i] * xv;
            a2 += w_ih_2[i] * xv;
            a3 += w_ih_3[i] * xv;
        }

        /* 首帧用 NULL 表示全零初始状态，跳过循环点积，仍保留 b_hh。 */
        if (hp) {
            for (i = 0; i < hid; i++) {
                const float hv = hp[i];

                a0 += w_hh_0[i] * hv;
                a1 += w_hh_1[i] * hv;
                a2 += w_hh_2[i] * hv;
                a3 += w_hh_3[i] * hv;
            }
        }

        ht[j + 0] = nn_tanh_f32(a0);
        ht[j + 1] = nn_tanh_f32(a1);
        ht[j + 2] = nn_tanh_f32(a2);
        ht[j + 3] = nn_tanh_f32(a3);

        /* 不把 NaN 隐藏状态作为成功结果传播到后续时间步。 */
        if (!isfinite(ht[j + 0]) || !isfinite(ht[j + 1]) || !isfinite(ht[j + 2])
            || !isfinite(ht[j + 3])) {
            return false;
        }
    }

    /* 剩余不足四行时逐行计算，保持相同的累加顺序，也无需给权重补齐。 */
    for (; j < hid; j++) {
        const float *w_ih_j = p->w_ih + (size_t)j * in;
        const float *w_hh_j = p->w_hh + (size_t)j * hid;
        float acc = p->b_ih[j] + p->b_hh[j];

        for (i = 0; i < in; i++) {
            acc += w_ih_j[i] * xt[i];
        }

        if (hp) {
            for (i = 0; i < hid; i++) {
                acc += w_hh_j[i] * hp[i];
            }
        }

        ht[j] = nn_tanh_f32(acc);
        if (!isfinite(ht[j])) {
            return false;
        }
    }

    return true;
}

static int rnn_run_fp32(const rnn_fp32_param_t *p, const rnn_out_fp32_t *out,
                        const nn_sequence_fp32_t *seq)
{
    if (!p || !p->w_ih || !p->b_ih || !p->w_hh || !p->b_hh || !seq->input || !seq->hidden) {
        return CNN_POINTER_NULL;
    }

    const uint32_t size = p->hidden_size;

    if (!nn_recurrent_shape_is_valid(p->input_size, size, seq->frames, out ? out->num_classes : 0u,
                                     false)
        || (out
            && (!out->w || !out->b || !seq->logits || out->hidden_size != size
                || out->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }

    /* 每个神经元都依赖上一帧的整行状态，写入新行时必须保留旧行。
     * 全序列模式按帧保存，分类模式只取帧号最低位，在两行之间交替写入。 */
    const float *previous = NULL;

    for (uint32_t step = 0; step < seq->frames; step++) {
        float *hidden = seq->hidden + (size_t)(step & seq->row_mask) * size;
        const float *input = seq->input + (size_t)step * p->input_size;

        if (!rnn_step_fp32(p, input, previous, hidden)) {
            return CNN_DATA_EXCEPTION;
        }

        previous = hidden;
    }

    /* 分类只使用最后一帧。previous 已指向实际写入的行，与存储方式无关。 */
    if (out != NULL) {
        const nn_recurrent_head_t head = {out->w, out->b, out->num_classes};

        return nn_recurrent_classify_fp32(previous, size, &head, seq->logits);
    }

    return CNN_NORMAL;
}

static inline float rnn_affine_value(const rnn_int8_param_t *p, const nn_frame_int8_t *frame,
                                     uint32_t row, int32_t input_dot, int32_t hidden_dot)
{
    /* sum((q - zp) * w) = sum(q * w) - zp * sum(w)。
     * 转换器已算好每行的 sum(w)，每行只需校正一次零点。 */
    input_dot -= frame->input_zero_point * p->w_ih_rowsum[row];
    hidden_dot -= frame->previous_zero_point * p->w_hh_rowsum[row];

    /* 输入和隐藏状态的量化步长不同，各自乘以激活步长和本行权重步长，
     * 恢复到浮点域后才能相加。保留两个偏置的加法顺序以避免改变舍入。 */
    const float value = (float)input_dot * (p->w_ih_scale[row] * frame->input_scale) + p->b_ih[row]
                        + (float)hidden_dot * (p->w_hh_scale[row] * frame->previous_scale)
                        + p->b_hh[row];

    return value;
}

static inline void rnn_dot4(const uint8_t *input, const int8_t *first, uint32_t width,
                            int32_t sums[4])
{
    const int8_t *rows[4] = {first, first + width, first + 2u * width, first + 3u * width};

    nn_dot4_u8_s8(input, rows, width, sums);
}

static bool rnn_step_int8(const rnn_int8_param_t *p, const nn_frame_int8_t *frame,
                          float *restrict hidden, nn_hidden_range_t *restrict range)
{
    const uint32_t width = p->input_size;
    const uint32_t size = p->hidden_size;
    uint32_t row = 0;

    for (; size - row >= 4u; row += 4u) {
        int32_t sums[4];
        const int32_t *input_dots = sums;
        int32_t hidden_dots[4] = {0};

        /* 相邻两帧可以共用一次权重读取，提前算好各自的输入点积。
         * 没有投影缓冲区，或最后一帧落单时，直接算当前帧的四行。 */
        if (frame->projection != NULL) {
            input_dots = frame->projection + row;
        } else {
            rnn_dot4(frame->input, p->w_ih + (size_t)row * width, width, sums);
        }

        /* 循环项必须等上一帧完成。首帧的循环点积和对应零点均为零。 */
        if (frame->previous != NULL) {
            rnn_dot4(frame->previous, p->w_hh + (size_t)row * size, size, hidden_dots);
        }

        const float y0 = rnn_affine_value(p, frame, row + 0u, input_dots[0], hidden_dots[0]);
        const float y1 = rnn_affine_value(p, frame, row + 1u, input_dots[1], hidden_dots[1]);
        const float y2 = rnn_affine_value(p, frame, row + 2u, input_dots[2], hidden_dots[2]);
        const float y3 = rnn_affine_value(p, frame, row + 3u, input_dots[3], hidden_dots[3]);

        hidden[row + 0u] = nn_tanh_f32(y0);
        hidden[row + 1u] = nn_tanh_f32(y1);
        hidden[row + 2u] = nn_tanh_f32(y2);
        hidden[row + 3u] = nn_tanh_f32(y3);

        /* 写入隐藏状态时同步检查 NaN 并统计本帧极值，避免单独扫描整行。 */
        if (!nn_recurrent_track_hidden(hidden[row + 0u], range)
            || !nn_recurrent_track_hidden(hidden[row + 1u], range)
            || !nn_recurrent_track_hidden(hidden[row + 2u], range)
            || !nn_recurrent_track_hidden(hidden[row + 3u], range)) {
            return false;
        }
    }

    /* 小于四行的尾部仍可使用预先算好的输入点积。 */
    for (; row < size; row++) {
        const int32_t input_dot =
            frame->projection ? frame->projection[row]
                              : nn_dot_u8_s8(frame->input, p->w_ih + (size_t)row * width, width);
        const int32_t hidden_dot =
            frame->previous ? nn_dot_u8_s8(frame->previous, p->w_hh + (size_t)row * size, size) : 0;

        hidden[row] = nn_tanh_f32(rnn_affine_value(p, frame, row, input_dot, hidden_dot));
        if (!nn_recurrent_track_hidden(hidden[row], range)) {
            return false;
        }
    }

    return true;
}

static int rnn_run_int8(const rnn_int8_param_t *p, const rnn_out_int8_t *out,
                        const nn_sequence_int8_t *seq)
{
    if (!p || !p->w_ih || !p->w_ih_scale || !p->w_ih_rowsum || !p->b_ih || !p->w_hh
        || !p->w_hh_scale || !p->w_hh_rowsum || !p->b_hh || !seq->input || !seq->hidden
        || !seq->scales || !seq->zero_points || !seq->work) {
        return CNN_POINTER_NULL;
    }

    const uint32_t width = p->input_size;
    const uint32_t size = p->hidden_size;

    /* 在帧循环外检查索引范围和逐行参数。NN_MAX_MACS 限制单次 int32 点积长度。 */
    if (!nn_recurrent_shape_is_valid(width, size, seq->frames, out ? out->num_classes : 0u, false)
        || width > NN_MAX_MACS || size > NN_MAX_MACS
        || !nn_quant_metadata_is_valid(seq->input_scale, seq->input_zero_point)
        || (out
            && (!out->w || !out->w_scale || !out->b || !seq->logits || out->hidden_size != size
                || out->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }

    if (!nn_recurrent_rows_are_valid(p->w_ih_scale, p->b_ih, p->w_ih_rowsum, size, width)
        || !nn_recurrent_rows_are_valid(p->w_hh_scale, p->b_hh, p->w_hh_rowsum, size, size)
        || (out
            && !nn_recurrent_rows_are_valid(out->w_scale, out->b, NULL, out->num_classes, size))) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_input_projection_t projection = {p->w_ih, seq->projection, width, size};

    for (uint32_t step = 0; step < seq->frames; step++) {
        const nn_frame_int8_t frame = nn_recurrent_frame(seq, &projection, step, size);

        /* tanh 的值在 [-1, 1] 内，反向初始化上下界，让首个值同时确定两端。 */
        nn_hidden_range_t range = {1.0f, -1.0f};

        if (!rnn_step_int8(p, &frame, seq->work, &range)) {
            return CNN_DATA_EXCEPTION;
        }

        /* 整行算完才知道量化范围，此时也已读完上一帧。分类模式可以原地
         * 覆盖旧的 uint8 行，同时更新它的步长和零点。 */
        nn_recurrent_store_hidden(seq->work, size, range, step & seq->row_mask, seq);
    }

    /* 分类头使用最后一行的量化参数，不能沿用输入的步长和零点。 */
    if (out != NULL) {
        const nn_affine_s8_t head = {size, out->num_classes, out->w, out->w_scale, out->b};

        return nn_recurrent_classify_int8(seq, &head);
    }

    return CNN_NORMAL;
}

int rnn_forward_fp32(const rnn_fp32_param_t *p, const rnn_out_fp32_t *out, const float *restrict x,
                     uint32_t seq_len, float *restrict h_seq, float *restrict logits)
{
    const nn_sequence_fp32_t sequence = {x, seq_len, NN_HISTORY_ALL, h_seq, logits};

    return rnn_run_fp32(p, out, &sequence);
}

int rnn_classify_fp32(const rnn_fp32_param_t *p, const rnn_out_fp32_t *out, const float *x,
                      uint32_t seq_len, float *hidden, size_t hidden_capacity, float *logits)
{
    if (!p || !out || !logits) {
        return CNN_POINTER_NULL;
    }

    /* 单帧只写一行。用容量除以行数，避免在 32 位平台上计算两行长度时溢出。 */
    if (p->hidden_size > hidden_capacity / (seq_len > 1u ? 2u : 1u)) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_sequence_fp32_t sequence = {x, seq_len, NN_HISTORY_TWO, hidden, logits};

    return rnn_run_fp32(p, out, &sequence);
}

int rnn_forward_int8(const rnn_int8_param_t *p, const rnn_out_int8_t *out,
                     const uint8_t *restrict x_q, uint32_t seq_len, float x_scale, int x_zp,
                     uint8_t *restrict h_q_seq, float *restrict h_scale_seq, int *restrict h_zp_seq,
                     float *restrict h_work, float *restrict logits)
{
    const nn_sequence_int8_t sequence = {
        .input = x_q,
        .frames = seq_len,
        .input_scale = x_scale,
        .input_zero_point = x_zp,
        .row_mask = NN_HISTORY_ALL,
        .hidden = h_q_seq,
        .scales = h_scale_seq,
        .zero_points = h_zp_seq,
        .work = h_work,
        .projection = NULL,
        .logits = logits,
    };

    return rnn_run_int8(p, out, &sequence);
}

int rnn_classify_int8(const rnn_int8_param_t *p, const rnn_out_int8_t *out, const uint8_t *x_q,
                      uint32_t seq_len, float x_scale, int x_zp, uint8_t *hidden,
                      size_t hidden_capacity, float *work, size_t work_capacity,
                      int32_t *projection, size_t projection_capacity, float *logits)
{
    float scale = 0.0f;
    int zero_point = 0;

    if (!p || !out || !logits) {
        return CNN_POINTER_NULL;
    }

    /* hidden 和 work 分别保存一行量化状态和一行浮点结果。
     * 可选的 projection 需要容纳两帧，每帧每个神经元一个 int32 点积。 */
    if (p->hidden_size > hidden_capacity || p->hidden_size > work_capacity
        || (!projection && projection_capacity != 0u)
        || (projection && p->hidden_size > projection_capacity / 2u)) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_sequence_int8_t sequence = {
        .input = x_q,
        .frames = seq_len,
        .input_scale = x_scale,
        .input_zero_point = x_zp,
        .row_mask = NN_HISTORY_ONE,
        .hidden = hidden,
        .scales = &scale,
        .zero_points = &zero_point,
        .work = work,
        .projection = projection,
        .logits = logits,
    };

    return rnn_run_int8(p, out, &sequence);
}

int rnn_classify_fp32_run(const rnn_fp32_param_t *p, const rnn_out_fp32_t *out,
                          const nn_recurrent_fp32_io_t *io)
{
    if (!p || !out || !io || !io->input || !io->hidden || !io->logits) {
        return CNN_POINTER_NULL;
    }

    if (!nn_recurrent_matrix_fits(io->seq_len, p->input_size, io->input_count)
        || out->num_classes > io->logits_capacity) {
        return CNN_DATA_EXCEPTION;
    }

    return rnn_classify_fp32(p, out, io->input, io->seq_len, io->hidden, io->hidden_capacity,
                             io->logits);
}

int rnn_classify_int8_run(const rnn_int8_param_t *p, const rnn_out_int8_t *out,
                          const nn_recurrent_int8_io_t *io)
{
    if (!p || !out || !io || !io->input || !io->hidden || !io->logits || !io->work) {
        return CNN_POINTER_NULL;
    }

    if (!nn_recurrent_matrix_fits(io->seq_len, p->input_size, io->input_count)
        || out->num_classes > io->logits_capacity || io->input_zero_point < 0
        || io->input_zero_point > UINT8_MAX) {
        return CNN_DATA_EXCEPTION;
    }

    return rnn_classify_int8(p, out, io->input, io->seq_len, io->input_scale, io->input_zero_point,
                             io->hidden, io->hidden_capacity, io->work, io->work_capacity,
                             io->projection, io->projection_capacity, io->logits);
}
