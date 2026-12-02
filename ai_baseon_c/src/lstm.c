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
 * @file lstm.c
 * @brief LSTM 推理实现（fp32 与 int8 动态量化）
 *
 * 门顺序 i/f/g/o；权重行索引：
 *   i -> row j, f -> row H+j, g -> row 2H+j, o -> row 3H+j
 *
 * 数值约定：
 *   - 整数域累加在 int32 完成，反量化到 float32；
 *   - 隐藏状态逐时间步采用 uint8 非对称量化，零点向零截断；
 *     常规范围不强制包含零。当 (max-min)/255 < 1e-9 时采用幅值兜底：
 *     若 max|h| > 1e-9，则 scale=max|h|/128、zp=0/255；
 *     否则 scale=1e-9、zp=0；近常数向量仍可能存在量化误差；
 *   - int8 路径的零点通过预计算的权重行和折进累加器，
 *     不逐 MAC 减零点；
 *   - 细胞状态 c 保持 float32。
 */

#include "../include/ai_baseon_c/lstm.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "nn_activations.h"
#include "recurrent_internal.h"

enum lstm_gate {
    LSTM_INPUT_GATE = 0,
    LSTM_FORGET_GATE,
    LSTM_CANDIDATE_GATE,
    LSTM_OUTPUT_GATE,
    LSTM_GATE_COUNT
};

enum { LSTM_SIMD_MIN_SIZE = NN_HAS_AVX2 ? 64 : (NN_HAS_NEON ? 32 : 16) };

/* Four adjacent entries are the preactivations of one cell, in PyTorch IFGO order.
 * The cell remains FP32 across steps for both FP32 and INT8 weights. */
static inline float lstm_update_cell(const float gates[LSTM_GATE_COUNT], float *cell)
{
    const float retain = nn_sigmoid_f32(gates[LSTM_FORGET_GATE]);
    const float write = nn_sigmoid_f32(gates[LSTM_INPUT_GATE]);
    const float candidate = nn_tanh_f32(gates[LSTM_CANDIDATE_GATE]);
    const float output = nn_sigmoid_f32(gates[LSTM_OUTPUT_GATE]);
    *cell = retain * *cell + write * candidate;
    return output * nn_tanh_f32(*cell);
}

/* Four adjacent neurons are accumulated together so all four IFGO gates reuse
 * each activation load. Arrays have fixed length for scalar replacement on MCUs. */
typedef struct lstm_rows_fp32 {
    const float *rows[4];
} lstm_rows_fp32_t;

typedef struct lstm_tile_fp32 {
    float gates[LSTM_GATE_COUNT][4];
} lstm_tile_fp32_t;

static inline lstm_rows_fp32_t lstm_rows_fp32(const float *weights, uint32_t width)
{
    return (lstm_rows_fp32_t){
        {weights, weights + width, weights + (size_t)2u * width, weights + (size_t)3u * width}};
}

static inline void lstm_mac4_fp32(float sums[4], lstm_rows_fp32_t weights, uint32_t i, float x)
{
    sums[0] += weights.rows[0][i] * x;
    sums[1] += weights.rows[1][i] * x;
    sums[2] += weights.rows[2][i] * x;
    sums[3] += weights.rows[3][i] * x;
}

/* Each row must add bias, then input terms, then hidden terms in that order.
 * Compiler inlining keeps the tile in registers across both passes. */
static inline void lstm_project_tile_fp32(const float *input, uint32_t width, const float *weights,
                                          uint32_t size, lstm_tile_fp32_t *tile)
{
    const size_t stride = (size_t)size * width;
    const lstm_rows_fp32_t wi = lstm_rows_fp32(weights, width);
    const lstm_rows_fp32_t wf = lstm_rows_fp32(weights + stride, width);
    const lstm_rows_fp32_t wg = lstm_rows_fp32(weights + 2u * stride, width);
    const lstm_rows_fp32_t wo = lstm_rows_fp32(weights + 3u * stride, width);
    for (uint32_t i = 0; i < width; i++) {
        const float x = input[i];
        lstm_mac4_fp32(tile->gates[LSTM_INPUT_GATE], wi, i, x);
        lstm_mac4_fp32(tile->gates[LSTM_FORGET_GATE], wf, i, x);
        lstm_mac4_fp32(tile->gates[LSTM_CANDIDATE_GATE], wg, i, x);
        lstm_mac4_fp32(tile->gates[LSTM_OUTPUT_GATE], wo, i, x);
    }
}

static inline bool lstm_update_tile_fp32(const lstm_tile_fp32_t *tile, float *c_state, float *ht)
{
    const float gi0 = nn_sigmoid_f32(tile->gates[LSTM_INPUT_GATE][0]);
    const float gi1 = nn_sigmoid_f32(tile->gates[LSTM_INPUT_GATE][1]);
    const float gi2 = nn_sigmoid_f32(tile->gates[LSTM_INPUT_GATE][2]);
    const float gi3 = nn_sigmoid_f32(tile->gates[LSTM_INPUT_GATE][3]);
    const float gf0 = nn_sigmoid_f32(tile->gates[LSTM_FORGET_GATE][0]);
    const float gf1 = nn_sigmoid_f32(tile->gates[LSTM_FORGET_GATE][1]);
    const float gf2 = nn_sigmoid_f32(tile->gates[LSTM_FORGET_GATE][2]);
    const float gf3 = nn_sigmoid_f32(tile->gates[LSTM_FORGET_GATE][3]);
    const float gg0 = nn_tanh_f32(tile->gates[LSTM_CANDIDATE_GATE][0]);
    const float gg1 = nn_tanh_f32(tile->gates[LSTM_CANDIDATE_GATE][1]);
    const float gg2 = nn_tanh_f32(tile->gates[LSTM_CANDIDATE_GATE][2]);
    const float gg3 = nn_tanh_f32(tile->gates[LSTM_CANDIDATE_GATE][3]);
    const float go0 = nn_sigmoid_f32(tile->gates[LSTM_OUTPUT_GATE][0]);
    const float go1 = nn_sigmoid_f32(tile->gates[LSTM_OUTPUT_GATE][1]);
    const float go2 = nn_sigmoid_f32(tile->gates[LSTM_OUTPUT_GATE][2]);
    const float go3 = nn_sigmoid_f32(tile->gates[LSTM_OUTPUT_GATE][3]);
    const float cn0 = gf0 * c_state[0] + gi0 * gg0;
    const float cn1 = gf1 * c_state[1] + gi1 * gg1;
    const float cn2 = gf2 * c_state[2] + gi2 * gg2;
    const float cn3 = gf3 * c_state[3] + gi3 * gg3;
    c_state[0] = cn0;
    c_state[1] = cn1;
    c_state[2] = cn2;
    c_state[3] = cn3;
    ht[0] = go0 * nn_tanh_f32(cn0);
    ht[1] = go1 * nn_tanh_f32(cn1);
    ht[2] = go2 * nn_tanh_f32(cn2);
    ht[3] = go3 * nn_tanh_f32(cn3);
    /* 不把无效隐藏状态传播到后续时间步。 */
    if (!isfinite(ht[0]) || !isfinite(ht[1]) || !isfinite(ht[2]) || !isfinite(ht[3])) {
        return false;
    }
    return true;
}

/* Retain the model, cell buffer and last successful hidden row for one sequence.
 * The first step starts without a previous hidden row. */
typedef struct lstm_fp32_step_context {
    const lstm_fp32_param_t *parameters;
    float *cell;
    const float *previous;
} lstm_fp32_step_context_t;

static bool lstm_step_fp32(lstm_fp32_step_context_t *context, const float *restrict xt,
                           float *restrict ht)
{
    const lstm_fp32_param_t *p = context->parameters;
    const float *restrict hp = context->previous;
    float *restrict c_state = context->cell;
    const uint32_t in = p->input_size;
    const uint32_t hid = p->hidden_size;
    uint32_t j;
    for (j = 0; hid - j >= 4u; j += 4u) {
        lstm_tile_fp32_t tile;
        for (uint32_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
            memcpy(tile.gates[gate], p->bias + gate * hid + j, sizeof(tile.gates[gate]));
        }
        lstm_project_tile_fp32(xt, in, p->w_ih + (size_t)j * in, hid, &tile);
        if (hp != NULL) {
            lstm_project_tile_fp32(hp, hid, p->w_hh + (size_t)j * hid, hid, &tile);
        }
        if (!lstm_update_tile_fp32(&tile, c_state + j, ht + j)) {
            return false;
        }
    }
    /* A partial tile uses one cell with four gate rows, without reading a fifth row. */
    for (; j < hid; j++) {
        float gates[LSTM_GATE_COUNT];
        for (uint32_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
            gates[gate] = p->bias[gate * hid + j];
        }
        nn_recurrent_accumulate4_fp32(xt, in, p->w_ih + (size_t)j * in, (size_t)hid * in, gates);
        if (hp != NULL) {
            nn_recurrent_accumulate4_fp32(hp, hid, p->w_hh + (size_t)j * hid, (size_t)hid * hid,
                                          gates);
        }
        ht[j] = lstm_update_cell(gates, &c_state[j]);
        if (!isfinite(ht[j])) {
            return false;
        }
    }
    context->previous = ht;
    return true;
}

static int lstm_run_fp32(const lstm_fp32_param_t *p, const lstm_out_fp32_t *out,
                         const nn_sequence_fp32_t *seq, float *cell)
{
    if (!p || !p->w_ih || !p->w_hh || !p->bias || !seq->input || !seq->hidden || !cell) {
        return CNN_POINTER_NULL;
    }
    const uint32_t size = p->hidden_size;
    if (size > UINT32_MAX / 6u
        || !nn_recurrent_shape_is_valid(p->input_size, size, seq->frames,
                                        out ? out->num_classes : 0u, true)
        || (out
            && (!out->w || !out->b || !seq->logits || out->hidden_size != size
                || out->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }
    memset(cell, 0, size * sizeof(*cell));
    lstm_fp32_step_context_t context = {p, cell, NULL};
    for (uint32_t step = 0; step < seq->frames; step++) {
        float *hidden = seq->hidden + (size_t)(step & seq->row_mask) * size;
        const float *input = seq->input + (size_t)step * p->input_size;
        if (!lstm_step_fp32(&context, input, hidden)) {
            return CNN_DATA_EXCEPTION;
        }
    }
    if (out != NULL) {
        const nn_recurrent_head_t head = {out->w, out->b, out->num_classes};
        return nn_recurrent_classify_fp32(context.previous, size, &head, seq->logits);
    }
    return CNN_NORMAL;
}

/* All four gates reuse each input value. Very short rows do not amortize
 * setting up vector loads, so they use the four scalar accumulators. */
static inline void lstm_gate_dots(const uint8_t *input, const int8_t *weights, uint32_t width,
                                  size_t stride, int32_t sums[LSTM_GATE_COUNT])
{
    const int8_t *rows[LSTM_GATE_COUNT] = {weights, weights + stride, weights + 2u * stride,
                                           weights + 3u * stride};
#if NN_HAS_VECTOR_DOT
    if (width >= LSTM_SIMD_MIN_SIZE) {
        nn_dot4_u8_s8(input, rows, width, sums);
        return;
    }
#endif
    int32_t input_sum = 0;
    int32_t forget_sum = 0;
    int32_t candidate_sum = 0;
    int32_t output_sum = 0;
    for (uint32_t i = 0; i < width; i++) {
        const int32_t x = (int32_t)input[i];
        input_sum += (int32_t)rows[LSTM_INPUT_GATE][i] * x;
        forget_sum += (int32_t)rows[LSTM_FORGET_GATE][i] * x;
        candidate_sum += (int32_t)rows[LSTM_CANDIDATE_GATE][i] * x;
        output_sum += (int32_t)rows[LSTM_OUTPUT_GATE][i] * x;
    }
    sums[LSTM_INPUT_GATE] = input_sum;
    sums[LSTM_FORGET_GATE] = forget_sum;
    sums[LSTM_CANDIDATE_GATE] = candidate_sum;
    sums[LSTM_OUTPUT_GATE] = output_sum;
}

/* Raw dot products can be reused by both frames. A row's zero-point correction
 * and scales belong to that frame and are applied only once, after the dot. */
static inline void lstm_gates_int8(const lstm_int8_param_t *p, const nn_frame_int8_t *frame,
                                   uint32_t row, float gates[LSTM_GATE_COUNT])
{
    const uint32_t width = p->input_size;
    const uint32_t size = p->hidden_size;
    int32_t input_dots[LSTM_GATE_COUNT];
    int32_t hidden_dots[LSTM_GATE_COUNT] = {0};

    if (frame->projection != NULL) {
        for (uint32_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
            input_dots[gate] = frame->projection[gate * size + row];
        }
    } else {
        lstm_gate_dots(frame->input, p->w_ih + (size_t)row * width, width, (size_t)size * width,
                       input_dots);
    }
    if (frame->previous != NULL) {
        lstm_gate_dots(frame->previous, p->w_hh + (size_t)row * size, size, (size_t)size * size,
                       hidden_dots);
    }
    for (uint32_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
        const uint32_t index = gate * size + row;
        const int32_t input = input_dots[gate] - frame->input_zero_point * p->w_ih_rowsum[index];
        const int32_t hidden =
            hidden_dots[gate] - frame->previous_zero_point * p->w_hh_rowsum[index];
        gates[gate] = (float)input * (p->w_ih_scale[index] * frame->input_scale)
                      + (float)hidden * (p->w_hh_scale[index] * frame->previous_scale)
                      + p->bias[index];
    }
}

typedef struct lstm_state {
    float *hidden;
    float *cell;
    float *gate_history;
} lstm_state_t;

/* Keep the final preactivations for full-sequence callers. The compact path
 * stores only the cell and hidden row. On DSP, separating four dot products
 * from their nonlinear updates reduces register pressure. */
static bool lstm_step_int8(const lstm_int8_param_t *p, const nn_frame_int8_t *frame,
                           lstm_state_t state, nn_hidden_range_t *range)
{
#if NN_HAS_ARM_DSP && defined(NN_RECURRENT_DSP_TILE) && NN_RECURRENT_DSP_TILE
    enum { TILE_SIZE = 4 };
#else
    enum { TILE_SIZE = 1 };
#endif
    const uint32_t size = p->hidden_size;
    for (uint32_t base = 0; base < size; base += TILE_SIZE) {
        const uint32_t count = size - base < TILE_SIZE ? size - base : TILE_SIZE;
        float gates[TILE_SIZE][LSTM_GATE_COUNT];
        for (uint32_t i = 0; i < count; i++) {
            const uint32_t row = base + i;
            lstm_gates_int8(p, frame, row, gates[i]);
            if (state.gate_history != NULL) {
                for (uint32_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
                    state.gate_history[gate * size + row] = gates[i][gate];
                }
            }
        }
        for (uint32_t i = 0; i < count; i++) {
            const uint32_t row = base + i;
            state.hidden[row] = lstm_update_cell(gates[i], &state.cell[row]);
            if (!nn_recurrent_track_hidden(state.hidden[row], range)) {
                return false;
            }
        }
    }
    return true;
}

static int lstm_run_int8(const lstm_int8_param_t *p, const lstm_out_int8_t *out,
                         const nn_sequence_int8_t *seq)
{
    if (!p || !p->w_ih || !p->w_ih_scale || !p->w_ih_rowsum || !p->w_hh || !p->w_hh_scale
        || !p->w_hh_rowsum || !p->bias || !seq->input || !seq->work || !seq->hidden || !seq->scales
        || !seq->zero_points) {
        return CNN_POINTER_NULL;
    }
    const uint32_t width = p->input_size;
    const uint32_t size = p->hidden_size;
    if (!nn_recurrent_shape_is_valid(width, size, seq->frames, out ? out->num_classes : 0u, true)
        || width > NN_MAX_MACS || size > NN_MAX_MACS
        || !nn_quant_metadata_is_valid(seq->input_scale, seq->input_zero_point)
        || (out
            && (!out->w || !out->w_scale || !out->b || !seq->logits || out->hidden_size != size
                || out->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }
    const uint32_t rows = LSTM_GATE_COUNT * size;
    if (!nn_recurrent_rows_are_valid(p->w_ih_scale, p->bias, p->w_ih_rowsum, rows, width)
        || !nn_recurrent_rows_are_valid(p->w_hh_scale, NULL, p->w_hh_rowsum, rows, size)
        || (out
            && !nn_recurrent_rows_are_valid(out->w_scale, out->b, NULL, out->num_classes, size))) {
        return CNN_DATA_EXCEPTION;
    }

    float *hidden = seq->row_mask == NN_HISTORY_ALL ? seq->work + rows : seq->work;
    const lstm_state_t state = {hidden, hidden + size, hidden == seq->work ? NULL : seq->work};
    memset(state.cell, 0, size * sizeof(*state.cell));
    const nn_input_projection_t projection = {p->w_ih, seq->projection, width, rows};
    for (uint32_t step = 0; step < seq->frames; step++) {
        const nn_frame_int8_t frame = nn_recurrent_frame(seq, &projection, step, size);
        nn_hidden_range_t range = {1.0f, -1.0f};
        if (!lstm_step_int8(p, &frame, state, &range)) {
            return CNN_DATA_EXCEPTION;
        }
        nn_recurrent_store_hidden(hidden, size, range, step & seq->row_mask, seq);
    }
    if (out != NULL) {
        const uint32_t last = (seq->frames - 1u) & seq->row_mask;
        return linear_int8(seq->hidden + (size_t)last * size, size, out->w, out->w_scale, out->b,
                           out->num_classes, seq->scales[last], seq->zero_points[last],
                           seq->logits);
    }
    return CNN_NORMAL;
}

int lstm_forward_fp32(const lstm_fp32_param_t *p, const lstm_out_fp32_t *out,
                      const float *restrict x, uint32_t seq_len, float *restrict c_state,
                      float *restrict h_seq, float *restrict logits)
{
    const nn_sequence_fp32_t sequence = {x, seq_len, NN_HISTORY_ALL, h_seq, logits};
    return lstm_run_fp32(p, out, &sequence, c_state);
}

int lstm_classify_fp32(const lstm_fp32_param_t *p, const lstm_out_fp32_t *out, const float *x,
                       uint32_t seq_len, float *c_state, size_t cell_capacity, float *hidden,
                       size_t hidden_capacity, float *logits)
{
    if (!p || !out || !logits) {
        return CNN_POINTER_NULL;
    }
    if (p->hidden_size > hidden_capacity / (seq_len > 1u ? 2u : 1u)
        || p->hidden_size > cell_capacity) {
        return CNN_DATA_EXCEPTION;
    }
    const nn_sequence_fp32_t sequence = {x, seq_len, NN_HISTORY_TWO, hidden, logits};
    return lstm_run_fp32(p, out, &sequence, c_state);
}

int lstm_forward_int8(const lstm_int8_param_t *p, const lstm_out_int8_t *out,
                      const uint8_t *restrict x_q, uint32_t seq_len, float x_scale, int x_zp,
                      float *restrict work, uint8_t *restrict h_q_seq, float *restrict h_scale_seq,
                      int *restrict h_zp_seq, float *restrict logits)
{
    const nn_sequence_int8_t sequence = {x_q,     seq_len,     x_scale,  x_zp, NN_HISTORY_ALL,
                                         h_q_seq, h_scale_seq, h_zp_seq, work, NULL,
                                         logits};
    return lstm_run_int8(p, out, &sequence);
}

int lstm_classify_int8(const lstm_int8_param_t *p, const lstm_out_int8_t *out, const uint8_t *x_q,
                       uint32_t seq_len, float x_scale, int x_zp, uint8_t *hidden,
                       size_t hidden_capacity, float *work, size_t work_capacity,
                       int32_t *projection, size_t projection_capacity, float *logits)
{
    float scale = 0.0f;
    int zero_point = 0;
    if (!p || !out || !logits) {
        return CNN_POINTER_NULL;
    }
    if (p->hidden_size > hidden_capacity || p->hidden_size > work_capacity / 2u
        || (!projection && projection_capacity != 0u)
        || (projection && p->hidden_size > projection_capacity / 8u)) {
        return CNN_DATA_EXCEPTION;
    }
    const nn_sequence_int8_t sequence = {x_q,    seq_len, x_scale,     x_zp, NN_HISTORY_ONE,
                                         hidden, &scale,  &zero_point, work, projection,
                                         logits};
    return lstm_run_int8(p, out, &sequence);
}

int lstm_classify_fp32_run(const lstm_fp32_param_t *p, const lstm_out_fp32_t *out,
                           const nn_recurrent_fp32_io_t *io)
{
    if (!p || !out || !io || !io->input || !io->hidden || !io->logits || !io->cell) {
        return CNN_POINTER_NULL;
    }
    if (!nn_recurrent_matrix_fits(io->seq_len, p->input_size, io->input_count)
        || out->num_classes > io->logits_capacity) {
        return CNN_DATA_EXCEPTION;
    }
    return lstm_classify_fp32(p, out, io->input, io->seq_len, io->cell, io->cell_capacity,
                              io->hidden, io->hidden_capacity, io->logits);
}

int lstm_classify_int8_run(const lstm_int8_param_t *p, const lstm_out_int8_t *out,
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
    return lstm_classify_int8(p, out, io->input, io->seq_len, io->input_scale, io->input_zero_point,
                              io->hidden, io->hidden_capacity, io->work, io->work_capacity,
                              io->projection, io->projection_capacity, io->logits);
}
