/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file lstm.c
 * @brief LSTM 推理实现（FP32 与 INT8 动态量化）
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

/** @brief PyTorch 权重和偏置中四组门的排列顺序。 */
enum lstm_gate {
    LSTM_INPUT_GATE = 0, /*!< 输入门。 */
    LSTM_FORGET_GATE,    /*!< 遗忘门。 */
    LSTM_CANDIDATE_GATE, /*!< 候选细胞值。 */
    LSTM_OUTPUT_GATE,    /*!< 输出门。 */
    LSTM_GATE_COUNT      /*!< 每个单元的投影行数。 */
};

/** @brief 同一个门中四个相邻单元的权重视图。 */
typedef struct lstm_rows_fp32 {
    const float *rows[4]; /*!< 四个等长权重行的起点。 */
} lstm_rows_fp32_t;

/** @brief 并行更新四个隐藏单元时保留全部门的部分和。 */
typedef struct lstm_tile_fp32 {
    float gates[LSTM_GATE_COUNT][4]; /*!< 第一维为门，第二维为单元在块内的偏移。 */
} lstm_tile_fp32_t;

/** @brief 单帧计算所需的只读参数和可写细胞状态。 */
typedef struct lstm_fp32_step_context {
    const lstm_fp32_param_t *parameters; /*!< 循环层参数。 */
    float *cell;                         /*!< 跨帧原地更新的 H 个细胞值。 */
    const float *previous;               /*!< 上一帧隐藏向量，初始帧为 NULL。 */
} lstm_fp32_step_context_t;

/** @brief 量化路径使用浮点数更新状态，帧末再编码隐藏值。 */
typedef struct lstm_state {
    float *hidden;       /*!< 当前帧 H 个隐藏值。 */
    float *cell;         /*!< 跨帧保持的 H 个细胞值。 */
    float *gate_history; /*!< 可选的四门预激活缓冲，紧凑分类时为 NULL。 */
} lstm_state_t;

/* 不同向量宽度需要不同的行长才能抵消四门投影的准备成本。 */
enum { LSTM_SIMD_MIN_SIZE = NN_HAS_AVX2 ? 64 : (NN_HAS_NEON ? 32 : 16) };

/* 私有函数声明 */

/* 分类工作区与序列绑定 */
static int32_t lstm_classify_fp32_compact(const lstm_fp32_param_t *params,
                                          const lstm_out_fp32_t *head,
                                          const nn_recurrent_fp32_io_t *io);
static int32_t lstm_classify_int8_compact(const lstm_int8_param_t *params,
                                          const lstm_out_int8_t *head,
                                          const nn_recurrent_int8_io_t *io);

/* 浮点序列、分块投影与细胞更新 */
static int32_t lstm_run_fp32(const lstm_fp32_param_t *params, const lstm_out_fp32_t *head,
                             const nn_sequence_fp32_t *sequence, float *cell);
static bool lstm_step_fp32(lstm_fp32_step_context_t *context, const float *restrict frame_input,
                           float *restrict next_hidden);
static inline void lstm_project_tile_fp32(const float *input, uint32_t width, const float *weights,
                                          uint32_t hidden_count, lstm_tile_fp32_t *tile);
static inline lstm_rows_fp32_t lstm_rows_fp32(const float *weights, uint32_t width);
static inline void lstm_mac4_fp32(float sums[4], lstm_rows_fp32_t weights, uint32_t i, float x);
static inline bool lstm_update_tile_fp32(const lstm_tile_fp32_t *tile, float *c_state,
                                         float *next_hidden);
static inline float lstm_update_cell(const float gates[LSTM_GATE_COUNT], float *cell);

/* 量化序列与四门投影 */
static int32_t lstm_run_int8(const lstm_int8_param_t *params, const lstm_out_int8_t *head,
                             const nn_sequence_int8_t *sequence);
static bool lstm_step_int8(const lstm_int8_param_t *params, const nn_frame_int8_t *frame,
                           lstm_state_t state, nn_hidden_range_t *range);
static inline void lstm_gates_int8(const lstm_int8_param_t *params, const nn_frame_int8_t *frame,
                                   uint32_t row, float gates[LSTM_GATE_COUNT]);
static inline void lstm_gate_dots(const uint8_t *input, const int8_t *weights, uint32_t width,
                                  size_t stride, int32_t sums[LSTM_GATE_COUNT]);

/* 公开接口 · 末帧分类，检查输入、工作区及输出容量 */

/**
 * @brief 使用带容量的缓冲区计算 LSTM 末帧 FP32 分类分数。
 * @param[in] params 循环层的维度和权重，必填。
 * @param[in] head 分类头，必填；隐藏维度必须与 params 一致。
 * @param[in] io 输入序列及可写缓冲区，必填；各指针、容量与布局见 nn_recurrent_fp32_io_t。
 * @return CNN_NORMAL 表示成功，CNN_POINTER_NULL 表示缺少必填缓冲或参数，
 *         CNN_DATA_EXCEPTION 表示容量、维度、量化参数或数值无效。
 */
int lstm_classify_fp32_run(const lstm_fp32_param_t *params, const lstm_out_fp32_t *head,
                           const nn_recurrent_fp32_io_t *io)
{
    if (!params || !head || !io || !io->input || !io->hidden || !io->logits || !io->cell) {
        return CNN_POINTER_NULL;
    }

    if (!nn_recurrent_matrix_fits(io->seq_len, params->input_size, io->input_count)
        || head->num_classes > io->logits_capacity) {
        return CNN_DATA_EXCEPTION;
    }

    return lstm_classify_fp32_compact(params, head, io);
}

/**
 * @brief 使用带容量的缓冲区计算 LSTM 末帧 INT8 分类分数。
 * @param[in] params 循环层的维度和权重，必填。
 * @param[in] head 分类头，必填；隐藏维度必须与 params 一致。
 * @param[in] io 输入序列及可写缓冲区，必填；各指针、容量与布局见 nn_recurrent_int8_io_t。
 * @return CNN_NORMAL 表示成功，CNN_POINTER_NULL 表示缺少必填缓冲或参数，
 *         CNN_DATA_EXCEPTION 表示容量、维度、量化参数或数值无效。
 */
int lstm_classify_int8_run(const lstm_int8_param_t *params, const lstm_out_int8_t *head,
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

    return lstm_classify_int8_compact(params, head, io);
}

/* 公开接口 · 逐帧推理，保留完整的隐藏状态序列 */

/**
 * @brief LSTM FP32 前向推理。
 *
 * 初始细胞状态和隐藏状态均为 0。提供 head 时须同时提供 logits，用于接收末帧的分类分数。
 * 输入、输出与状态缓冲不得重叠；调用方必须提供各布局的完整容量。
 * 无法在目标平台上表示的数组尺寸返回 CNN_DATA_EXCEPTION。
 * 非有限细胞状态、隐藏状态或 logits 返回 CNN_DATA_EXCEPTION；失败时缓冲可能已部分更新。
 *
 * @param[in] params LSTM FP32 权重
 * @param[in] head 分类层参数。传 NULL 时跳过分类。
 * @param[in] x 输入序列，布局 [seq_len][input_size]
 * @param[in] seq_len 序列长度，>0
 * @param[out] c_state 细胞状态临时缓冲，长度 hidden_size（函数内初始化为 0）
 * @param[out] h_seq 每步隐藏状态，布局 [seq_len][hidden_size]
 * @param[out] logits head 非 NULL 时必填，容量至少为 num_classes 个 float；head 为 NULL 时不访问。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示尺寸、数值或分类头配置无效。
 */
int lstm_forward_fp32(const lstm_fp32_param_t *params, const lstm_out_fp32_t *head,
                      const float *restrict x, uint32_t seq_len, float *restrict c_state,
                      float *restrict h_seq, float *restrict logits)
{
    const nn_sequence_fp32_t sequence = {x, seq_len, NN_HISTORY_ALL, h_seq, logits};

    return lstm_run_fp32(params, head, &sequence, c_state);
}

/**
 * @brief LSTM INT8 动态量化前向推理。
 *
 * 输入按给定步长和零点量化为 UINT8。每个时间步根据隐藏状态的最小值和最大值
 * 重新确定量化参数，常规零点向零截断。若量化步长小于 1e-9，则改用绝对峰值
 * 除以 128 作为步长。若峰值也不超过 1e-9，则步长取 1e-9，零点取 0。
 * input_size 和 hidden_size 均不得超过 32896，以免零点校正时 INT32 累加值溢出。
 * 权重的量化步长必须为有限正数，偏置必须有限，每行的预计算权重和须与实际权重一致。
 * 输入、输出与临时缓冲区不得重叠。调用方须提供完整容量。
 *
 * @param[in] params LSTM INT8 权重
 * @param[in] head 分类层 INT8 参数。传 NULL 时跳过分类。
 * @param[in] x_q 量化输入序列，布局 [seq_len][input_size]
 * @param[in] seq_len 序列长度，>0
 * @param[in] x_scale 输入量化步长，必须有限且 >0
 * @param[in] x_zp 输入量化零点，范围 [0,255]
 * @param[out] work 临时缓冲，长度 LSTM_INT8_WORK_SIZE(hidden_size)
 * @param[out] h_q_seq 每步量化隐藏状态，布局 [seq_len][hidden_size]
 * @param[out] h_scale_seq 每步隐藏状态的量化步长，长度 seq_len
 * @param[out] h_zp_seq 每步隐藏状态的零点，长度 seq_len
 * @param[out] logits head 非 NULL 时必填，容量至少为 num_classes 个 float；head 为 NULL 时不访问。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示尺寸、数值或分类头配置无效。
 */
int lstm_forward_int8(const lstm_int8_param_t *params, const lstm_out_int8_t *head,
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

    return lstm_run_int8(params, head, &sequence);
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
 * @param[out] c_state 细胞状态工作区，由函数初始化为零。
 * @param[in] cell_capacity c_state 中的 float 个数，至少 H。
 * @param[out] hidden 滚动隐藏状态，成功时末帧位于 ((seq_len - 1) % 2) × H 处。
 * @param[in] hidden_capacity hidden 中的 float 个数，至少 min(seq_len, 2) × H。
 * @param[out] logits 分类分数，容量至少为 head->num_classes 个 float。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示容量不足、尺寸、数值或分类头配置无效。
 */
int lstm_classify_fp32(const lstm_fp32_param_t *params, const lstm_out_fp32_t *head, const float *x,
                       uint32_t seq_len, float *c_state, size_t cell_capacity, float *hidden,
                       size_t hidden_capacity, float *logits)
{
    const nn_recurrent_fp32_io_t io = {
        .input = x,
        .seq_len = seq_len,
        .cell = c_state,
        .cell_capacity = cell_capacity,
        .hidden = hidden,
        .hidden_capacity = hidden_capacity,
        .logits = logits,
    };

    return lstm_classify_fp32_compact(params, head, &io);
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
 * @param[in] work_capacity work 中的 float 个数，至少 2H。
 * @param[out] projection 相邻两步的输入投影工作区；传 NULL 时使用单步点积。
 * @param[in] projection_capacity projection 中的 int32_t 个数，至少 8H；传 NULL 时须为 0。
 * @param[out] logits 分类分数，容量至少为 head->num_classes 个 float。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示容量不足、尺寸、数值或分类头配置无效。
 */
int lstm_classify_int8(const lstm_int8_param_t *params, const lstm_out_int8_t *head,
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

    return lstm_classify_int8_compact(params, head, &io);
}

/* 内部实现 · 分类工作区与序列绑定 */

/**
 * @brief 检查滚动工作区并将分类请求绑定到序列执行器。
 * @param[in] params 循环层参数。
 * @param[in] head 必需的分类头。
 * @param[in] io 调用方拥有的输入和工作区。
 * @return 工作区不足时为 CNN_DATA_EXCEPTION，否则返回序列执行状态。
 */
static int32_t lstm_classify_fp32_compact(const lstm_fp32_param_t *params,
                                          const lstm_out_fp32_t *head,
                                          const nn_recurrent_fp32_io_t *io)
{
    if (!params || !head || !io->logits) {
        return CNN_POINTER_NULL;
    }

    /* 多帧需要两行 h，单帧只写一行。先除容量，避免在 32 位平台上乘法溢出。 */
    if (params->hidden_size > io->hidden_capacity / (io->seq_len > 1u ? 2u : 1u)
        || params->hidden_size > io->cell_capacity) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_sequence_fp32_t sequence = {io->input, io->seq_len, NN_HISTORY_TWO, io->hidden,
                                         io->logits};

    return lstm_run_fp32(params, head, &sequence, io->cell);
}

/**
 * @brief 检查滚动工作区并将分类请求绑定到序列执行器。
 * @param[in] params 循环层参数。
 * @param[in] head 必需的分类头。
 * @param[in] io 调用方拥有的输入和工作区。
 * @return 工作区不足时为 CNN_DATA_EXCEPTION，否则返回序列执行状态。
 */
static int32_t lstm_classify_int8_compact(const lstm_int8_param_t *params,
                                          const lstm_out_int8_t *head,
                                          const nn_recurrent_int8_io_t *io)
{
    float scale = 0.0f;
    int zero_point = 0;

    if (!params || !head || !io->logits) {
        return CNN_POINTER_NULL;
    }

    if (!nn_recurrent_workspace_fits(io, params->hidden_size, true)) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_sequence_int8_t sequence = nn_recurrent_compact_sequence(io, &scale, &zero_point);

    return lstm_run_int8(params, head, &sequence);
}

/* 内部实现 · 浮点序列、分块投影与细胞更新 */

/**
 * @brief 验证维度和数值范围，逐帧更新状态并按需计算末帧分类。
 * @param[in] params 循环层参数。
 * @param[in] head 可选分类头，为 NULL 时仅更新状态。
 * @param[in] sequence 输入、可写历史缓冲和可选分类输出。
 * @param[out] cell 长度为隐藏宽度的细胞状态。
 * @return 成功为 CNN_NORMAL，否则返回指针、形状或数值错误码。
 */
static int32_t lstm_run_fp32(const lstm_fp32_param_t *params, const lstm_out_fp32_t *head,
                             const nn_sequence_fp32_t *sequence, float *cell)
{
    if (!params || !params->w_ih || !params->w_hh || !params->bias || !sequence->input
        || !sequence->hidden || !cell) {
        return CNN_POINTER_NULL;
    }

    const uint32_t hidden_count = params->hidden_size;

    if (hidden_count > UINT32_MAX / 6u
        || !nn_recurrent_shape_is_valid(params->input_size, hidden_count, sequence->frames,
                                        head ? head->num_classes : 0u, true)
        || (head
            && (!head->w || !head->b || !sequence->logits || head->hidden_size != hidden_count
                || head->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }

    /* 每次调用从零状态开始。c 只需一行，h 在全序列模式下按帧保存，
     * 在分类模式下按帧号奇偶交替写入，避免覆盖仍要参与点积的上一行。 */
    memset(cell, 0, hidden_count * sizeof(*cell));

    lstm_fp32_step_context_t context = {params, cell, NULL};

    for (uint32_t step = 0u; step < sequence->frames; step++) {
        float *hidden = sequence->hidden + (size_t)(step & sequence->row_mask) * hidden_count;
        const float *input = sequence->input + (size_t)step * params->input_size;

        if (!lstm_step_fp32(&context, input, hidden)) {
            return CNN_DATA_EXCEPTION;
        }
    }

    if (head != NULL) {
        const nn_recurrent_head_t classifier = {head->w, head->b, head->num_classes};

        return nn_recurrent_classify_fp32(context.previous, hidden_count, &classifier,
                                          sequence->logits);
    }

    return CNN_NORMAL;
}

/**
 * @brief 先处理完整的四单元分块，再用同一门顺序处理尾部。
 * @param[in] context 参数、上一帧隐藏向量及可写细胞状态。
 * @param[in] frame_input 当前帧输入。
 * @param[out] next_hidden 本帧隐藏向量。
 * @return 状态更新成功时为真。
 */
static bool lstm_step_fp32(lstm_fp32_step_context_t *context, const float *restrict frame_input,
                           float *restrict next_hidden)
{
    const lstm_fp32_param_t *params = context->parameters;
    const float *restrict previous_hidden = context->previous;
    float *restrict c_state = context->cell;
    const uint32_t in = params->input_size;
    const uint32_t hid = params->hidden_size;
    uint32_t j;

    /* 每个门取四个连续的偏置作为初值。随后依次累加输入和上一帧隐藏状态，
     * 与下面逐单元路径的浮点加法顺序一致。初始状态为零，首帧可省去第二次投影。 */
    for (j = 0u; hid - j >= 4u; j += 4u) {
        lstm_tile_fp32_t tile;

        for (uint32_t gate = 0u; gate < LSTM_GATE_COUNT; gate++) {
            memcpy(tile.gates[gate], params->bias + gate * hid + j, sizeof(tile.gates[gate]));
        }

        lstm_project_tile_fp32(frame_input, in, params->w_ih + (size_t)j * in, hid, &tile);
        if (previous_hidden != NULL) {
            lstm_project_tile_fp32(previous_hidden, hid, params->w_hh + (size_t)j * hid, hid,
                                   &tile);
        }

        if (!lstm_update_tile_fp32(&tile, c_state + j, next_hidden + j)) {
            return false;
        }
    }

    /* 尾部不足四个单元时，改为并行计算一个单元的四个门，避免跨行越界。 */
    for (; j < hid; j++) {
        float gates[LSTM_GATE_COUNT];

        for (uint32_t gate = 0u; gate < LSTM_GATE_COUNT; gate++) {
            gates[gate] = params->bias[gate * hid + j];
        }

        nn_recurrent_accumulate4_fp32(frame_input, in, params->w_ih + (size_t)j * in,
                                      (size_t)hid * in, gates);
        if (previous_hidden != NULL) {
            nn_recurrent_accumulate4_fp32(previous_hidden, hid, params->w_hh + (size_t)j * hid,
                                          (size_t)hid * hid, gates);
        }

        next_hidden[j] = lstm_update_cell(gates, &c_state[j]);
        if (!isfinite(next_hidden[j])) {
            return false;
        }
    }

    /* 所有单元都读完旧的 h 后，下一步才能切换到新行。 */
    context->previous = next_hidden;

    return true;
}

/**
 * @brief 让四个门共享输入读取，并保留已有偏置与投影。
 * @param[in] input 输入或上一帧隐藏向量。
 * @param[in] width 向量长度。
 * @param[in] weights 当前分块的权重起点。
 * @param[in] hidden_count 每个门的完整行数。
 * @param[in,out] tile 四门各四个部分和。
 * @return 无。
 */
static inline void lstm_project_tile_fp32(const float *input, uint32_t width, const float *weights,
                                          uint32_t hidden_count, lstm_tile_fp32_t *tile)
{
    /* 同一门内相邻单元相隔 width 个权重，切换到下一门要跨过整组矩阵。 */
    const size_t stride = (size_t)hidden_count * width;
    const lstm_rows_fp32_t wi = lstm_rows_fp32(weights, width);
    const lstm_rows_fp32_t wf = lstm_rows_fp32(weights + stride, width);
    const lstm_rows_fp32_t wg = lstm_rows_fp32(weights + 2u * stride, width);
    const lstm_rows_fp32_t wo = lstm_rows_fp32(weights + 3u * stride, width);

    /* 一个输入值供四个门、每门四个单元使用。累加到已有结果，保留偏置
     * 和前一次投影的贡献。 */
    for (uint32_t i = 0u; i < width; i++) {
        const float x = input[i];

        lstm_mac4_fp32(tile->gates[LSTM_INPUT_GATE], wi, i, x);
        lstm_mac4_fp32(tile->gates[LSTM_FORGET_GATE], wf, i, x);
        lstm_mac4_fp32(tile->gates[LSTM_CANDIDATE_GATE], wg, i, x);
        lstm_mac4_fp32(tile->gates[LSTM_OUTPUT_GATE], wo, i, x);
    }
}

/**
 * @brief 定位同一门内四个相邻单元的权重行。
 * @param[in] weights 首个单元的权重行。
 * @param[in] width 每行元素数。
 * @return 四个行首地址。
 */
static inline lstm_rows_fp32_t lstm_rows_fp32(const float *weights, uint32_t width)
{
    return (lstm_rows_fp32_t){
        {weights, weights + width, weights + (size_t)2u * width, weights + (size_t)3u * width}};
}

/**
 * @brief 把同一输入分量累加到四个相邻单元。
 * @param[in,out] sums 四个部分和。
 * @param[in] weights 同一门的四行权重。
 * @param[in] i 输入列号。
 * @param[in] x 当前输入分量。
 * @return 无。
 */
static inline void lstm_mac4_fp32(float sums[4], lstm_rows_fp32_t weights, uint32_t i, float x)
{
    sums[0] += weights.rows[0][i] * x;
    sums[1] += weights.rows[1][i] * x;
    sums[2] += weights.rows[2][i] * x;
    sums[3] += weights.rows[3][i] * x;
}

/**
 * @brief 在四门预激活齐备后更新连续四个单元。
 * @param[in] tile 已完成投影的四门数据。
 * @param[in,out] c_state 四个细胞状态。
 * @param[out] next_hidden 四个隐藏值。
 * @return 更新后的状态均有限时为真。
 */
static inline bool lstm_update_tile_fp32(const lstm_tile_fp32_t *tile, float *c_state,
                                         float *next_hidden)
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

    next_hidden[0] = go0 * nn_tanh_f32(cn0);
    next_hidden[1] = go1 * nn_tanh_f32(cn1);
    next_hidden[2] = go2 * nn_tanh_f32(cn2);
    next_hidden[3] = go3 * nn_tanh_f32(cn3);

    /* 不把无效隐藏状态传播到后续时间步。 */
    if (!isfinite(next_hidden[0]) || !isfinite(next_hidden[1]) || !isfinite(next_hidden[2])
        || !isfinite(next_hidden[3])) {
        return false;
    }

    return true;
}

/**
 * @brief 按遗忘、写入、输出门的依赖顺序更新一个单元。
 * @param[in] gates 依次为输入、遗忘、候选和输出的预激活值。
 * @param[in,out] cell 本单元的细胞状态。
 * @return 新一帧的隐藏值。
 */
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

/* 内部实现 · 量化序列与四门投影 */

/**
 * @brief 逐帧计算并量化反馈状态，仅在末帧调用可选分类头。
 * @param[in] params 循环层参数。
 * @param[in] head 可选分类头，为 NULL 时仅更新状态。
 * @param[in] sequence 输入、可写历史缓冲和可选分类输出。
 * @return 成功为 CNN_NORMAL，否则返回指针、形状或数值错误码。
 */
static int32_t lstm_run_int8(const lstm_int8_param_t *params, const lstm_out_int8_t *head,
                             const nn_sequence_int8_t *sequence)
{
    if (!params || !params->w_ih || !params->w_ih_scale || !params->w_ih_rowsum || !params->w_hh
        || !params->w_hh_scale || !params->w_hh_rowsum || !params->bias || !sequence->input
        || !sequence->work || !sequence->hidden || !sequence->scales || !sequence->zero_points) {
        return CNN_POINTER_NULL;
    }

    const uint32_t width = params->input_size;
    const uint32_t hidden_count = params->hidden_size;

    /* 地址范围和点积范围分别检查。输入投影和反馈投影均需在 int32 内完成累加。 */
    if (!nn_recurrent_shape_is_valid(width, hidden_count, sequence->frames,
                                     head ? head->num_classes : 0u, true)
        || width > NN_MAX_MACS || hidden_count > NN_MAX_MACS
        || !nn_quant_metadata_is_valid(sequence->input_scale, sequence->input_zero_point)
        || (head
            && (!head->w || !head->w_scale || !head->b || !sequence->logits
                || head->hidden_size != hidden_count || head->num_classes == 0u))) {
        return CNN_DATA_EXCEPTION;
    }

    /* 两个矩阵各有 4H 行。转换器已合并输入和循环偏置，只需检查一次。 */
    const uint32_t rows = LSTM_GATE_COUNT * hidden_count;

    if (!nn_recurrent_rows_are_valid(params->w_ih_scale, params->bias, params->w_ih_rowsum, rows,
                                     width)
        || !nn_recurrent_rows_are_valid(params->w_hh_scale, NULL, params->w_hh_rowsum, rows,
                                        hidden_count)
        || (head
            && !nn_recurrent_rows_are_valid(head->w_scale, head->b, NULL, head->num_classes,
                                            hidden_count))) {
        return CNN_DATA_EXCEPTION;
    }

    /* 浮点工作区按元素排列。全序列模式为 [四门 4H][h H][c H]，
     * 分类模式只需 [h H][c H]。量化后的 h 另存到 sequence->hidden。 */
    float *hidden = sequence->row_mask == NN_HISTORY_ALL ? sequence->work + rows : sequence->work;
    const lstm_state_t state = {hidden, hidden + hidden_count,
                                hidden == sequence->work ? NULL : sequence->work};

    memset(state.cell, 0, hidden_count * sizeof(*state.cell));

    const nn_input_projection_t projection = {params->w_ih, sequence->projection, width, rows};

    for (uint32_t step = 0u; step < sequence->frames; step++) {
        const nn_frame_int8_t frame = nn_recurrent_frame(sequence, &projection, step, hidden_count);
        nn_hidden_range_t range = {1.0f, -1.0f};

        if (!lstm_step_int8(params, &frame, state, &range)) {
            return CNN_DATA_EXCEPTION;
        }

        /* 至此已读完上一帧，且已知整行 h 的范围。分类时可复用上一行空间，
         * 同步替换量化步长和零点。c 始终以 FP32 传到下一帧。 */
        nn_recurrent_store_hidden(hidden, hidden_count, range, step & sequence->row_mask, sequence);
    }

    /* 分类头读取最后一帧量化后的 h 和对应参数。 */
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
 * @param[in,out] state 隐藏值、细胞状态及可选门历史。
 * @param[in,out] range 本帧隐藏值的上下界。
 * @return 所有单元均成功更新时为真。
 */
static bool lstm_step_int8(const lstm_int8_param_t *params, const nn_frame_int8_t *frame,
                           lstm_state_t state, nn_hidden_range_t *range)
{
    /* 启用 DSP 分块时，先集中算点积，再做非线性更新，减少同时占用的寄存器。
     * 其余配置一次只算一个单元，节省栈空间。 */
#if NN_HAS_ARM_DSP && defined(NN_RECURRENT_DSP_TILE) && NN_RECURRENT_DSP_TILE
    enum { TILE_SIZE = 4 };
#else
    enum { TILE_SIZE = 1 };
#endif /* NN_HAS_ARM_DSP */
    const uint32_t hidden_count = params->hidden_size;

    for (uint32_t base = 0u; base < hidden_count; base += TILE_SIZE) {
        const uint32_t count = hidden_count - base < TILE_SIZE ? hidden_count - base : TILE_SIZE;
        float gates[TILE_SIZE][LSTM_GATE_COUNT];

        for (uint32_t i = 0u; i < count; i++) {
            const uint32_t row = base + i;

            lstm_gates_int8(params, frame, row, gates[i]);

            /* 全序列接口按门保存激活前的值。每帧覆盖同一块工作区，
             * 返回时只留下最后一帧的门值。 */
            if (state.gate_history != NULL) {
                for (uint32_t gate = 0u; gate < LSTM_GATE_COUNT; gate++) {
                    state.gate_history[gate * hidden_count + row] = gates[i][gate];
                }
            }
        }

        /* 写入浮点 h 时顺便检查 NaN 并统计整帧极值，最后一个分块只处理有效单元。 */
        for (uint32_t i = 0u; i < count; i++) {
            const uint32_t row = base + i;

            state.hidden[row] = lstm_update_cell(gates[i], &state.cell[row]);
            if (!nn_recurrent_track_hidden(state.hidden[row], range)) {
                return false;
            }
        }
    }

    return true;
}

/**
 * @brief 合并输入和反馈的量化投影，按门恢复预激活值。
 * @param[in] params 四门参数及逐行步长。
 * @param[in] frame 帧输入、反馈与可选预计算投影。
 * @param[in] row 隐藏单元行号。
 * @param[out] gates 四门浮点预激活值。
 * @return 无。
 */
static inline void lstm_gates_int8(const lstm_int8_param_t *params, const nn_frame_int8_t *frame,
                                   uint32_t row, float gates[LSTM_GATE_COUNT])
{
    const uint32_t width = params->input_size;
    const uint32_t hidden_count = params->hidden_size;
    int32_t input_dots[LSTM_GATE_COUNT];
    int32_t hidden_dots[LSTM_GATE_COUNT] = {0};

    /* 输入项与上一帧无关，可以一次读取权重算出两帧各自的点积。
     * 这里只取当前帧的四个结果。没有缓存或末帧落单时直接计算。 */
    if (frame->projection != NULL) {
        for (uint32_t gate = 0u; gate < LSTM_GATE_COUNT; gate++) {
            input_dots[gate] = frame->projection[gate * hidden_count + row];
        }
    } else {
        lstm_gate_dots(frame->input, params->w_ih + (size_t)row * width, width,
                       (size_t)hidden_count * width, input_dots);
    }

    /* 循环项必须按时间顺序计算。首帧保持全零点积，对应零点也是零。 */
    if (frame->previous != NULL) {
        lstm_gate_dots(frame->previous, params->w_hh + (size_t)row * hidden_count, hidden_count,
                       (size_t)hidden_count * hidden_count, hidden_dots);
    }

    /* 对每行用 sum(q*w) - zp*sum(w) 一次校正零点。输入和上一帧状态
     * 各自乘以对应的激活步长和权重步长，再相加并计入一次合并偏置。 */
    for (uint32_t gate = 0u; gate < LSTM_GATE_COUNT; gate++) {
        const uint32_t index = gate * hidden_count + row;
        const int32_t input =
            input_dots[gate] - frame->input_zero_point * params->w_ih_rowsum[index];
        const int32_t hidden =
            hidden_dots[gate] - frame->previous_zero_point * params->w_hh_rowsum[index];

        gates[gate] = (float)input * (params->w_ih_scale[index] * frame->input_scale)
                      + (float)hidden * (params->w_hh_scale[index] * frame->previous_scale)
                      + params->bias[index];
    }
}

/**
 * @brief 用同一组输入同时计算一个单元的四门点积。
 * @param[in] input 量化输入或反馈。
 * @param[in] weights 首个门对应的权重起点。
 * @param[in] width 点积长度。
 * @param[in] stride 相邻门的权重偏移，按元素计。
 * @param[out] sums 按门顺序写出四个点积。
 * @return 无。
 */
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
#endif /* NN_HAS_VECTOR_DOT */

    int32_t input_sum = 0;
    int32_t forget_sum = 0;
    int32_t candidate_sum = 0;
    int32_t output_sum = 0;

    for (uint32_t i = 0u; i < width; i++) {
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
