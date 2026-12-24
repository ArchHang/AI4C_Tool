/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file rnn.c
 * @brief 简单循环网络（Elman RNN）推理实现（FP32 与 INT8 动态量化）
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

/* 私有函数声明 */

/* 分类工作区与序列绑定 */
static int32_t rnn_classify_fp32_compact(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head,
                                         const nn_recurrent_fp32_io_t *io);
static int32_t rnn_classify_int8_compact(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
                                         const nn_recurrent_int8_io_t *io);

/* 浮点序列与单帧计算 */
static int32_t rnn_run_fp32(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head,
                            const nn_sequence_fp32_t *sequence);
static bool rnn_step_fp32(const rnn_fp32_param_t *params, const float *restrict frame_input,
                          const float *restrict previous_hidden, float *restrict next_hidden);

/* 量化序列、反馈投影与单帧计算 */
static int32_t rnn_run_int8(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
                            const nn_sequence_int8_t *sequence);
static bool rnn_step_int8(const rnn_int8_param_t *params, const nn_frame_int8_t *frame,
                          float *restrict hidden, nn_hidden_range_t *restrict range);
static inline float rnn_affine_value(const rnn_int8_param_t *params, const nn_frame_int8_t *frame,
                                     uint32_t row, int32_t input_dot, int32_t hidden_dot);
static inline void rnn_dot4(const uint8_t *input, const int8_t *first, uint32_t width,
                            int32_t sums[4]);

/* 公开接口 · 末帧分类，检查输入、工作区及输出容量 */

/**
 * @brief 使用带容量的缓冲区计算 RNN 末帧 FP32 分类分数。
 * @param[in] params 循环层的维度和权重，必填。
 * @param[in] head 分类头，必填；隐藏维度必须与 params 一致。
 * @param[in] io 输入序列及可写缓冲区，必填；各指针、容量与布局见 nn_recurrent_fp32_io_t。
 * @return CNN_NORMAL 表示成功，CNN_POINTER_NULL 表示缺少必填缓冲或参数，
 *         CNN_DATA_EXCEPTION 表示容量、维度、量化参数或数值无效。
 */
int rnn_classify_fp32_run(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head,
                          const nn_recurrent_fp32_io_t *io)
{
    if (!params || !head || !io || !io->input || !io->hidden || !io->logits) {
        return CNN_POINTER_NULL;
    }

    if (!nn_recurrent_matrix_fits(io->seq_len, params->input_size, io->input_count)
        || head->num_classes > io->logits_capacity) {
        return CNN_DATA_EXCEPTION;
    }

    return rnn_classify_fp32_compact(params, head, io);
}

/**
 * @brief 使用带容量的缓冲区计算 RNN 末帧 INT8 分类分数。
 * @param[in] params 循环层的维度和权重，必填。
 * @param[in] head 分类头，必填；隐藏维度必须与 params 一致。
 * @param[in] io 输入序列及可写缓冲区，必填；各指针、容量与布局见 nn_recurrent_int8_io_t。
 * @return CNN_NORMAL 表示成功，CNN_POINTER_NULL 表示缺少必填缓冲或参数，
 *         CNN_DATA_EXCEPTION 表示容量、维度、量化参数或数值无效。
 */
int rnn_classify_int8_run(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
                          const nn_recurrent_int8_io_t *io)
{
    if (!params || !head || !io || !io->input || !io->hidden || !io->logits || !io->work) {
        return CNN_POINTER_NULL;
    }

    if (!nn_recurrent_matrix_fits(io->seq_len, params->input_size, io->input_count)
        || head->num_classes > io->logits_capacity || io->input_zero_point < 0
        || io->input_zero_point > UINT8_MAX) {
        return CNN_DATA_EXCEPTION;
    }

    return rnn_classify_int8_compact(params, head, io);
}

/* 公开接口 · 逐帧推理，保留完整的隐藏状态序列 */

/**
 * @brief RNN FP32 前向推理。
 *
 * 初始隐藏状态为 0。提供 head 时须同时提供 logits，用于接收末帧的分类分数。
 * 输入、输出缓冲不得重叠；调用方必须提供各布局的完整容量。
 * 无法在目标平台上表示的数组尺寸返回 CNN_DATA_EXCEPTION。
 * 非有限隐藏状态或 logits 返回 CNN_DATA_EXCEPTION；失败时缓冲可能已部分更新。
 *
 * @param[in] params RNN FP32 权重
 * @param[in] head 分类层参数。传 NULL 时跳过分类。
 * @param[in] x 输入序列，布局 [seq_len][input_size]
 * @param[in] seq_len 序列长度，>0
 * @param[out] h_seq 每步隐藏状态，布局 [seq_len][hidden_size]
 * @param[out] logits head 非 NULL 时必填，容量至少为 num_classes 个 float；head 为 NULL 时不访问。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示尺寸、数值或分类头配置无效。
 */
int rnn_forward_fp32(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head,
                     const float *restrict x, uint32_t seq_len, float *restrict h_seq,
                     float *restrict logits)
{
    const nn_sequence_fp32_t sequence = {x, seq_len, NN_HISTORY_ALL, h_seq, logits};

    return rnn_run_fp32(params, head, &sequence);
}

/**
 * @brief RNN INT8 动态量化前向推理。
 *
 * 输入按给定步长和零点量化为 UINT8。每个时间步根据隐藏状态的最小值和最大值
 * 重新确定量化参数，常规零点向零截断。若量化步长小于 1e-9，则改用绝对峰值
 * 除以 128 作为步长。若峰值也不超过 1e-9，则步长取 1e-9，零点取 0。
 * input_size 和 hidden_size 均不得超过 32896，以免零点校正时 INT32 累加值溢出。
 * 权重的量化步长必须为有限正数，偏置必须有限，每行的预计算权重和须与实际权重一致。
 * 输入、输出与临时缓冲区不得重叠。调用方须提供完整容量。
 *
 * @param[in] params RNN INT8 权重
 * @param[in] head 分类层 INT8 参数。传 NULL 时跳过分类。
 * @param[in] x_q 量化输入序列，布局 [seq_len][input_size]
 * @param[in] seq_len 序列长度，>0
 * @param[in] x_scale 输入量化步长，必须有限且 >0
 * @param[in] x_zp 输入量化零点，范围 [0,255]
 * @param[out] h_q_seq 每步量化隐藏状态，布局 [seq_len][hidden_size]
 * @param[out] h_scale_seq 每步隐藏状态的量化步长，长度 seq_len
 * @param[out] h_zp_seq 每步隐藏状态的零点，长度 seq_len
 * @param[out] h_work 临时浮点缓冲，长度 hidden_size
 * @param[out] logits head 非 NULL 时必填，容量至少为 num_classes 个 float；head 为 NULL 时不访问。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示尺寸、数值或分类头配置无效。
 */
int rnn_forward_int8(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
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

    return rnn_run_int8(params, head, &sequence);
}

/* 公开接口 · 末帧分类，调用方保证输入和分类输出容量 */

/**
 * @brief 使用滚动隐藏状态计算末帧的 FP32 分类分数。
 *
 * H 为 hidden_size。各缓冲区独立，初始状态为零；失败时部分缓冲区可能已更新。
 * @param[in] params 循环层权重及维度。
 * @param[in] head 必填分类层，hidden_size 必须与 params 一致。
 * @param[in] x 按时间顺序排列的输入 [seq_len][input_size]。
 * @param[in] seq_len 输入步数，必须大于零。
 * @param[out] hidden 滚动隐藏状态，成功时末帧位于 ((seq_len - 1) % 2) × H 处。
 * @param[in] hidden_capacity hidden 中的 float 个数，至少 min(seq_len, 2) × H。
 * @param[out] logits 分类分数，容量至少为 head->num_classes 个 float。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示容量不足、尺寸、数值或分类头配置无效。
 */
int rnn_classify_fp32(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head, const float *x,
                      uint32_t seq_len, float *hidden, size_t hidden_capacity, float *logits)
{
    const nn_recurrent_fp32_io_t io = {
        .input = x,
        .seq_len = seq_len,
        .hidden = hidden,
        .hidden_capacity = hidden_capacity,
        .logits = logits,
    };

    return rnn_classify_fp32_compact(params, head, &io);
}

/**
 * @brief 使用滚动状态执行 INT8 推理并计算末帧的分类分数。
 *
 * H 为 hidden_size。各缓冲区独立，初始状态为零；失败时部分缓冲区可能已更新。
 * @param[in] params 量化权重、逐行量化步长、偏置及预先计算的行和。
 * @param[in] head 必填分类层，hidden_size 必须与 params 一致。
 * @param[in] x_q 按时间顺序排列的量化输入 [seq_len][input_size]。
 * @param[in] seq_len 输入步数，必须大于零。
 * @param[in] x_scale 输入尺度，必须为有限正数。
 * @param[in] x_zp 输入零点，范围 [0,255]。
 * @param[out] hidden 成功时为末帧量化隐藏状态，含 H 个 uint8_t。
 * @param[in] hidden_capacity hidden 的字节数，至少 H。
 * @param[out] work 浮点工作区。
 * @param[in] work_capacity work 中的 float 个数，至少 H。
 * @param[out] projection 相邻两步的输入投影工作区；传 NULL 时使用单步点积。
 * @param[in] projection_capacity projection 中的 int32_t 个数，至少 2H；传 NULL 时须为 0。
 * @param[out] logits 分类分数，容量至少为 head->num_classes 个 float。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示容量不足、尺寸、数值或分类头配置无效。
 */
int rnn_classify_int8(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
                      const uint8_t *x_q, uint32_t seq_len, float x_scale, int x_zp,
                      uint8_t *hidden, size_t hidden_capacity, float *work, size_t work_capacity,
                      int32_t *projection, size_t projection_capacity, float *logits)
{
    const nn_recurrent_int8_io_t io = {
        .input = x_q,
        .seq_len = seq_len,
        .input_scale = x_scale,
        .input_zero_point = x_zp,
        .hidden = hidden,
        .hidden_capacity = hidden_capacity,
        .work = work,
        .work_capacity = work_capacity,
        .projection = projection,
        .projection_capacity = projection_capacity,
        .logits = logits,
    };

    return rnn_classify_int8_compact(params, head, &io);
}

/* 内部实现 · 分类工作区与序列绑定 */

/**
 * @brief 检查滚动工作区并将分类请求绑定到序列执行器。
 * @param[in] params 循环层参数。
 * @param[in] head 必需的分类头。
 * @param[in] io 调用方拥有的输入和工作区。
 * @return 工作区不足时为 CNN_DATA_EXCEPTION，否则返回序列执行状态。
 */
static int32_t rnn_classify_fp32_compact(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head,
                                         const nn_recurrent_fp32_io_t *io)
{
    if (!params || !head || !io->logits) {
        return CNN_POINTER_NULL;
    }

    /* 单帧只写一行。用容量除以行数，避免在 32 位平台上计算两行长度时溢出。 */
    if (params->hidden_size > io->hidden_capacity / (io->seq_len > 1u ? 2u : 1u)) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_sequence_fp32_t sequence = {io->input, io->seq_len, NN_HISTORY_TWO, io->hidden,
                                         io->logits};

    return rnn_run_fp32(params, head, &sequence);
}

/**
 * @brief 检查滚动工作区并将分类请求绑定到序列执行器。
 * @param[in] params 循环层参数。
 * @param[in] head 必需的分类头。
 * @param[in] io 调用方拥有的输入和工作区。
 * @return 工作区不足时为 CNN_DATA_EXCEPTION，否则返回序列执行状态。
 */
static int32_t rnn_classify_int8_compact(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
                                         const nn_recurrent_int8_io_t *io)
{
    float scale = 0.0f;
    int zero_point = 0;

    if (!params || !head || !io->logits) {
        return CNN_POINTER_NULL;
    }

    if (!nn_recurrent_workspace_fits(io, params->hidden_size, false)) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_sequence_int8_t sequence = nn_recurrent_compact_sequence(io, &scale, &zero_point);

    return rnn_run_int8(params, head, &sequence);
}

/* 内部实现 · 浮点序列与单帧计算 */

/**
 * @brief 验证维度和数值范围，逐帧更新状态并按需计算末帧分类。
 * @param[in] params 循环层参数。
 * @param[in] head 可选分类头，为 NULL 时仅更新状态。
 * @param[in] sequence 输入、可写历史缓冲和可选分类输出。
 * @return 成功为 CNN_NORMAL，否则返回指针、形状或数值错误码。
 */
static int32_t rnn_run_fp32(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head,
                            const nn_sequence_fp32_t *sequence)
{
    if (!params || !params->w_ih || !params->b_ih || !params->w_hh || !params->b_hh
        || !sequence->input || !sequence->hidden) {
        return CNN_POINTER_NULL;
    }

    const uint32_t hidden_count = params->hidden_size;

    if (!nn_recurrent_shape_is_valid(params->input_size, hidden_count, sequence->frames,
                                     head ? head->num_classes : 0u, false)
        || (head
            && (!head->w || !head->b || !sequence->logits || head->hidden_size != hidden_count
                || head->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }

    /* 每个神经元都依赖上一帧的整行状态，写入新行时必须保留旧行。
     * 全序列模式按帧保存，分类模式只取帧号最低位，在两行之间交替写入。 */
    const float *previous = NULL;

    for (uint32_t step = 0u; step < sequence->frames; step++) {
        float *hidden = sequence->hidden + (size_t)(step & sequence->row_mask) * hidden_count;
        const float *input = sequence->input + (size_t)step * params->input_size;

        if (!rnn_step_fp32(params, input, previous, hidden)) {
            return CNN_DATA_EXCEPTION;
        }

        previous = hidden;
    }

    /* 分类只使用最后一帧。previous 已指向实际写入的行，与存储方式无关。 */
    if (head != NULL) {
        const nn_recurrent_head_t classifier = {head->w, head->b, head->num_classes};

        return nn_recurrent_classify_fp32(previous, hidden_count, &classifier, sequence->logits);
    }

    return CNN_NORMAL;
}

/**
 * @brief 将当前输入投影和前一帧反馈相加，再逐单元激活。
 * @param[in] params 循环层权重与维度。
 * @param[in] frame_input 一帧输入。
 * @param[in] previous_hidden 上一帧隐藏向量，首帧为 NULL。
 * @param[out] next_hidden 当前帧的隐藏向量。
 * @return 所有单元的结果有限时为真。
 */
static bool rnn_step_fp32(const rnn_fp32_param_t *params, const float *restrict frame_input,
                          const float *restrict previous_hidden, float *restrict next_hidden)
{
    const uint32_t in = params->input_size;
    const uint32_t hid = params->hidden_size;
    uint32_t i, j;

    /* 一次算四个神经元，每个输入值只需读一次。每行先合并偏置，再逐项累加
     * 输入和上一帧状态。若先分别算完两个点积再相加，浮点舍入结果可能改变。 */
    for (j = 0u; hid - j >= 4u; j += 4u) {
        const float *w_ih_0 = params->w_ih + (size_t)(j + 0u) * in;
        const float *w_ih_1 = params->w_ih + (size_t)(j + 1u) * in;
        const float *w_ih_2 = params->w_ih + (size_t)(j + 2u) * in;
        const float *w_ih_3 = params->w_ih + (size_t)(j + 3u) * in;

        const float *w_hh_0 = params->w_hh + (size_t)(j + 0u) * hid;
        const float *w_hh_1 = params->w_hh + (size_t)(j + 1u) * hid;
        const float *w_hh_2 = params->w_hh + (size_t)(j + 2u) * hid;
        const float *w_hh_3 = params->w_hh + (size_t)(j + 3u) * hid;

        float a0 = params->b_ih[j + 0u] + params->b_hh[j + 0u];
        float a1 = params->b_ih[j + 1u] + params->b_hh[j + 1u];
        float a2 = params->b_ih[j + 2u] + params->b_hh[j + 2u];
        float a3 = params->b_ih[j + 3u] + params->b_hh[j + 3u];

        for (i = 0u; i < in; i++) {
            const float xv = frame_input[i];

            a0 += w_ih_0[i] * xv;
            a1 += w_ih_1[i] * xv;
            a2 += w_ih_2[i] * xv;
            a3 += w_ih_3[i] * xv;
        }

        /* 首帧用 NULL 表示全零初始状态，跳过循环点积，仍保留 b_hh。 */
        if (previous_hidden) {
            for (i = 0u; i < hid; i++) {
                const float hv = previous_hidden[i];

                a0 += w_hh_0[i] * hv;
                a1 += w_hh_1[i] * hv;
                a2 += w_hh_2[i] * hv;
                a3 += w_hh_3[i] * hv;
            }
        }

        next_hidden[j + 0u] = nn_tanh_f32(a0);
        next_hidden[j + 1u] = nn_tanh_f32(a1);
        next_hidden[j + 2u] = nn_tanh_f32(a2);
        next_hidden[j + 3u] = nn_tanh_f32(a3);

        /* 不把 NaN 隐藏状态作为成功结果传播到后续时间步。 */
        if (!isfinite(next_hidden[j + 0u]) || !isfinite(next_hidden[j + 1u])
            || !isfinite(next_hidden[j + 2u]) || !isfinite(next_hidden[j + 3u])) {
            return false;
        }
    }

    /* 剩余不足四行时逐行计算，保持相同的累加顺序，也无需给权重补齐。 */
    for (; j < hid; j++) {
        const float *w_ih_j = params->w_ih + (size_t)j * in;
        const float *w_hh_j = params->w_hh + (size_t)j * hid;
        float acc = params->b_ih[j] + params->b_hh[j];

        for (i = 0u; i < in; i++) {
            acc += w_ih_j[i] * frame_input[i];
        }

        if (previous_hidden) {
            for (i = 0u; i < hid; i++) {
                acc += w_hh_j[i] * previous_hidden[i];
            }
        }

        next_hidden[j] = nn_tanh_f32(acc);
        if (!isfinite(next_hidden[j])) {
            return false;
        }
    }

    return true;
}

/* 内部实现 · 量化序列、反馈投影与单帧计算 */

/**
 * @brief 逐帧计算并量化反馈状态，仅在末帧调用可选分类头。
 * @param[in] params 循环层参数。
 * @param[in] head 可选分类头，为 NULL 时仅更新状态。
 * @param[in] sequence 输入、可写历史缓冲和可选分类输出。
 * @return 成功为 CNN_NORMAL，否则返回指针、形状或数值错误码。
 */
static int32_t rnn_run_int8(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
                            const nn_sequence_int8_t *sequence)
{
    if (!params || !params->w_ih || !params->w_ih_scale || !params->w_ih_rowsum || !params->b_ih
        || !params->w_hh || !params->w_hh_scale || !params->w_hh_rowsum || !params->b_hh
        || !sequence->input || !sequence->hidden || !sequence->scales || !sequence->zero_points
        || !sequence->work) {
        return CNN_POINTER_NULL;
    }

    const uint32_t width = params->input_size;
    const uint32_t hidden_count = params->hidden_size;

    /* 在帧循环外检查索引范围和逐行参数。NN_MAX_MACS 限制单次 int32 点积长度。 */
    if (!nn_recurrent_shape_is_valid(width, hidden_count, sequence->frames,
                                     head ? head->num_classes : 0u, false)
        || width > NN_MAX_MACS || hidden_count > NN_MAX_MACS
        || !nn_quant_metadata_is_valid(sequence->input_scale, sequence->input_zero_point)
        || (head
            && (!head->w || !head->w_scale || !head->b || !sequence->logits
                || head->hidden_size != hidden_count || head->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }

    if (!nn_recurrent_rows_are_valid(params->w_ih_scale, params->b_ih, params->w_ih_rowsum,
                                     hidden_count, width)
        || !nn_recurrent_rows_are_valid(params->w_hh_scale, params->b_hh, params->w_hh_rowsum,
                                        hidden_count, hidden_count)
        || (head
            && !nn_recurrent_rows_are_valid(head->w_scale, head->b, NULL, head->num_classes,
                                            hidden_count))) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_input_projection_t projection = {params->w_ih, sequence->projection, width,
                                              hidden_count};

    for (uint32_t step = 0u; step < sequence->frames; step++) {
        const nn_frame_int8_t frame = nn_recurrent_frame(sequence, &projection, step, hidden_count);

        /* tanh 的值在 [-1, 1] 内，反向初始化上下界，让首个值同时确定两端。 */
        nn_hidden_range_t range = {1.0f, -1.0f};

        if (!rnn_step_int8(params, &frame, sequence->work, &range)) {
            return CNN_DATA_EXCEPTION;
        }

        /* 整行算完才知道量化范围，此时也已读完上一帧。分类模式可以原地
         * 覆盖旧的 uint8 行，同时更新它的步长和零点。 */
        nn_recurrent_store_hidden(sequence->work, hidden_count, range, step & sequence->row_mask,
                                  sequence);
    }

    /* 分类头使用最后一行的量化参数，不能沿用输入的步长和零点。 */
    if (head != NULL) {
        const nn_affine_s8_t classifier = {hidden_count, head->num_classes, head->w, head->w_scale,
                                           head->b};

        return nn_recurrent_classify_int8(sequence, &classifier);
    }

    return CNN_NORMAL;
}

/**
 * @brief 计算一帧的浮点状态，收集重新量化所需的取值范围。
 * @param[in] params 循环层参数。
 * @param[in] frame 量化输入、反馈和可选的输入投影。
 * @param[out] hidden 每个单元的浮点隐藏值。
 * @param[in,out] range 本帧隐藏值的上下界。
 * @return 所有单元均成功更新时为真。
 */
static bool rnn_step_int8(const rnn_int8_param_t *params, const nn_frame_int8_t *frame,
                          float *restrict hidden, nn_hidden_range_t *restrict range)
{
    const uint32_t width = params->input_size;
    const uint32_t hidden_count = params->hidden_size;
    uint32_t row = 0u;

    for (; hidden_count - row >= 4u; row += 4u) {
        int32_t sums[4];
        const int32_t *input_dots = sums;
        int32_t hidden_dots[4] = {0};

        /* 相邻两帧可以共用一次权重读取，提前算好各自的输入点积。
         * 没有投影缓冲区，或最后一帧落单时，直接算当前帧的四行。 */
        if (frame->projection != NULL) {
            input_dots = frame->projection + row;
        } else {
            rnn_dot4(frame->input, params->w_ih + (size_t)row * width, width, sums);
        }

        /* 循环项必须等上一帧完成。首帧的循环点积和对应零点均为零。 */
        if (frame->previous != NULL) {
            rnn_dot4(frame->previous, params->w_hh + (size_t)row * hidden_count, hidden_count,
                     hidden_dots);
        }

        const float y0 = rnn_affine_value(params, frame, row + 0u, input_dots[0], hidden_dots[0]);
        const float y1 = rnn_affine_value(params, frame, row + 1u, input_dots[1], hidden_dots[1]);
        const float y2 = rnn_affine_value(params, frame, row + 2u, input_dots[2], hidden_dots[2]);
        const float y3 = rnn_affine_value(params, frame, row + 3u, input_dots[3], hidden_dots[3]);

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
    for (; row < hidden_count; row++) {
        const int32_t input_dot =
            frame->projection
                ? frame->projection[row]
                : nn_dot_u8_s8(frame->input, params->w_ih + (size_t)row * width, width);
        const int32_t hidden_dot =
            frame->previous ? nn_dot_u8_s8(frame->previous,
                                           params->w_hh + (size_t)row * hidden_count, hidden_count)
                            : 0;

        hidden[row] = nn_tanh_f32(rnn_affine_value(params, frame, row, input_dot, hidden_dot));
        if (!nn_recurrent_track_hidden(hidden[row], range)) {
            return false;
        }
    }

    return true;
}

/**
 * @brief 合并输入与反馈投影，分别校正两项的零点与步长。
 * @param[in] params 循环层参数。
 * @param[in] frame 当前帧及反馈量化信息。
 * @param[in] row 隐藏单元行号。
 * @param[in] input_dot 输入原始点积。
 * @param[in] hidden_dot 反馈原始点积。
 * @return 包含两项偏置的浮点预激活值。
 */
static inline float rnn_affine_value(const rnn_int8_param_t *params, const nn_frame_int8_t *frame,
                                     uint32_t row, int32_t input_dot, int32_t hidden_dot)
{
    /* sum((q - zp) * w) = sum(q * w) - zp * sum(w)。
     * 转换器已算好每行的 sum(w)，每行只需校正一次零点。 */
    input_dot -= frame->input_zero_point * params->w_ih_rowsum[row];
    hidden_dot -= frame->previous_zero_point * params->w_hh_rowsum[row];

    /* 输入和隐藏状态的量化步长不同，各自乘以激活步长和本行权重步长，
     * 恢复到浮点域后才能相加。保留两个偏置的加法顺序以避免改变舍入。 */
    const float value =
        (float)input_dot * (params->w_ih_scale[row] * frame->input_scale) + params->b_ih[row]
        + (float)hidden_dot * (params->w_hh_scale[row] * frame->previous_scale) + params->b_hh[row];

    return value;
}

/**
 * @brief 让四个相邻神经元的权重行共用一次输入读取。
 * @param[in] input 一帧激活编码。
 * @param[in] first 连续四行权重的首地址。
 * @param[in] width 每行元素数。
 * @param[out] sums 四个原始点积。
 * @return 无。
 */
static inline void rnn_dot4(const uint8_t *input, const int8_t *first, uint32_t width,
                            int32_t sums[4])
{
    const int8_t *rows[4] = {first, first + width, first + 2u * width, first + 3u * width};

    nn_dot4_u8_s8(input, rows, width, sums);
}
