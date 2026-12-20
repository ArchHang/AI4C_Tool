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
 * 权重按 PyTorch 的 i、f、g、o 顺序分成四组。设 H 为隐藏宽度，
 * 第 j 个单元使用第 j、H+j、2H+j、3H+j 行。
 * 两条路径都用 FP32 更新细胞状态 c。INT8 路径只将隐藏状态 h 逐帧
 * 量化为 uint8 供下一步点积使用，量化范围由 nn_recurrent_quant_params 确定。
 *
 * 从 lstm_classify_int8_run 进入分类路径。lstm_run_int8 管理时间循环，
 * lstm_step_int8 只更新一帧。行号和步长的对应关系见 recurrent_internal.h。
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

static inline float lstm_update_cell(const float gates[LSTM_GATE_COUNT], float *cell)
{
    /* gates 保存一个单元的四个线性结果。三个 sigmoid 门控制保留、写入和输出
     * 的比例，tanh 生成可正可负的候选值 g。 */
    const float retain = nn_sigmoid_f32(gates[LSTM_FORGET_GATE]);
    const float write = nn_sigmoid_f32(gates[LSTM_INPUT_GATE]);
    const float candidate = nn_tanh_f32(gates[LSTM_CANDIDATE_GATE]);
    const float output = nn_sigmoid_f32(gates[LSTM_OUTPUT_GATE]);

    /* c[t] = f * c[t-1] + i * g。旧值只在这里用一次，可以原地更新。
     * 输出门只影响 h[t]，下一步仍需完整的 c[t]。 */
    *cell = retain * *cell + write * candidate;

    return output * nn_tanh_f32(*cell);
}

/* 每组指针指向同一个门的四个相邻单元。固定长度便于编译器展开计算。 */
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

static inline void lstm_project_tile_fp32(const float *input, uint32_t width, const float *weights,
                                          uint32_t size, lstm_tile_fp32_t *tile)
{
    /* 同一门内相邻单元相隔 width 个权重，切换到下一门要跨过整组矩阵。 */
    const size_t stride = (size_t)size * width;
    const lstm_rows_fp32_t wi = lstm_rows_fp32(weights, width);
    const lstm_rows_fp32_t wf = lstm_rows_fp32(weights + stride, width);
    const lstm_rows_fp32_t wg = lstm_rows_fp32(weights + 2u * stride, width);
    const lstm_rows_fp32_t wo = lstm_rows_fp32(weights + 3u * stride, width);

    /* 一个输入值供四个门、每门四个单元使用。累加到已有结果，保留偏置
     * 和前一次投影的贡献。 */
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
    /* 按门展开 lstm_update_cell 的计算。第二个下标始终对应同一个单元，
     * 四个单元相互独立，可以并行求激活值。 */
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

    /* 先用旧的 c 算出四个新值，再用新值生成本帧输出。 */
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

/* 同一序列共用模型和细胞缓冲区。previous 指向最近一次算完的隐藏状态。 */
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

    /* 每个门取四个连续的偏置作为初值。随后依次累加输入和上一帧隐藏状态，
     * 与下面逐单元路径的浮点加法顺序一致。初始状态为零，首帧可省去第二次投影。 */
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

    /* 尾部不足四个单元时，改为并行计算一个单元的四个门，避免跨行越界。 */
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

    /* 所有单元都读完旧的 h 后，下一步才能切换到新行。 */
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

    /* 每次调用从零状态开始。c 只需一行，h 在全序列模式下按帧保存，
     * 在分类模式下按帧号奇偶交替写入，避免覆盖仍要参与点积的上一行。 */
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

static inline void lstm_gate_dots(const uint8_t *input, const int8_t *weights, uint32_t width,
                                  size_t stride, int32_t sums[LSTM_GATE_COUNT])
{
    /* 四行分别属于同一单元的 i、f、g、o。短行难以抵消向量准备开销，
     * 用四个标量累加器也能让四个门共用每次读取的输入值。 */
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

static inline void lstm_gates_int8(const lstm_int8_param_t *p, const nn_frame_int8_t *frame,
                                   uint32_t row, float gates[LSTM_GATE_COUNT])
{
    const uint32_t width = p->input_size;
    const uint32_t size = p->hidden_size;
    int32_t input_dots[LSTM_GATE_COUNT];
    int32_t hidden_dots[LSTM_GATE_COUNT] = {0};

    /* 输入项与上一帧无关，可以一次读取权重算出两帧各自的点积。
     * 这里只取当前帧的四个结果。没有缓存或末帧落单时直接计算。 */
    if (frame->projection != NULL) {
        for (uint32_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
            input_dots[gate] = frame->projection[gate * size + row];
        }
    } else {
        lstm_gate_dots(frame->input, p->w_ih + (size_t)row * width, width, (size_t)size * width,
                       input_dots);
    }

    /* 循环项必须按时间顺序计算。首帧保持全零点积，对应零点也是零。 */
    if (frame->previous != NULL) {
        lstm_gate_dots(frame->previous, p->w_hh + (size_t)row * size, size, (size_t)size * size,
                       hidden_dots);
    }

    /* 对每行用 sum(q*w) - zp*sum(w) 一次校正零点。输入和上一帧状态
     * 各自乘以对应的激活步长和权重步长，再相加并计入一次合并偏置。 */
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

static bool lstm_step_int8(const lstm_int8_param_t *p, const nn_frame_int8_t *frame,
                           lstm_state_t state, nn_hidden_range_t *range)
{
    /* 启用 DSP 分块时，先集中算点积，再做非线性更新，减少同时占用的寄存器。
     * 其余配置一次只算一个单元，节省栈空间。 */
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

            /* 全序列接口按门保存激活前的值。每帧覆盖同一块工作区，
             * 返回时只留下最后一帧的门值。 */
            if (state.gate_history != NULL) {
                for (uint32_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
                    state.gate_history[gate * size + row] = gates[i][gate];
                }
            }
        }

        /* 写入浮点 h 时顺便检查 NaN 并统计整帧极值，最后一个分块只处理有效单元。 */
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

    /* 地址范围和点积范围分别检查。输入投影和反馈投影均需在 int32 内完成累加。 */
    if (!nn_recurrent_shape_is_valid(width, size, seq->frames, out ? out->num_classes : 0u, true)
        || width > NN_MAX_MACS || size > NN_MAX_MACS
        || !nn_quant_metadata_is_valid(seq->input_scale, seq->input_zero_point)
        || (out
            && (!out->w || !out->w_scale || !out->b || !seq->logits || out->hidden_size != size
                || out->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }

    /* 两个矩阵各有 4H 行。转换器已合并输入和循环偏置，只需检查一次。 */
    const uint32_t rows = LSTM_GATE_COUNT * size;

    if (!nn_recurrent_rows_are_valid(p->w_ih_scale, p->bias, p->w_ih_rowsum, rows, width)
        || !nn_recurrent_rows_are_valid(p->w_hh_scale, NULL, p->w_hh_rowsum, rows, size)
        || (out
            && !nn_recurrent_rows_are_valid(out->w_scale, out->b, NULL, out->num_classes, size))) {
        return CNN_DATA_EXCEPTION;
    }

    /* 浮点工作区按元素排列。全序列模式为 [四门 4H][h H][c H]，
     * 分类模式只需 [h H][c H]。量化后的 h 另存到 seq->hidden。 */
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

        /* 至此已读完上一帧，且已知整行 h 的范围。分类时可复用上一行空间，
         * 同步替换量化步长和零点。c 始终以 FP32 传到下一帧。 */
        nn_recurrent_store_hidden(hidden, size, range, step & seq->row_mask, seq);
    }

    /* 分类头读取最后一帧量化后的 h 和对应参数。 */
    if (out != NULL) {
        const nn_affine_s8_t head = {size, out->num_classes, out->w, out->w_scale, out->b};

        return nn_recurrent_classify_int8(seq, &head);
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

    /* 多帧需要两行 h，单帧只写一行。先除容量，避免在 32 位平台上乘法溢出。 */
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
    const nn_sequence_int8_t sequence = {
        .input = x_q,
        .frames = seq_len,
        .input_scale = x_scale,
        .input_zero_point = x_zp,
        .row_mask = NN_HISTORY_ALL,
        .hidden = h_q_seq,
        .scales = h_scale_seq,
        .zero_points = h_zp_seq,
        .work = work,
        .projection = NULL,
        .logits = logits,
    };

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

    /* 容量均以各自的元素为单位。work 需要 2H 个 float，可选的 projection
     * 要同时存两帧的四个门，共需 2 * 4 * H 个 int32。 */
    if (p->hidden_size > hidden_capacity || p->hidden_size > work_capacity / 2u
        || (!projection && projection_capacity != 0u)
        || (projection && p->hidden_size > projection_capacity / 8u)) {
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
