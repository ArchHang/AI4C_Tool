/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file lstm.h
 * @brief LSTM 推理算子库（FP32 与 INT8 动态量化）
 *
 * 单元计算公式（与 PyTorch nn.LSTM 一致，门顺序 i/f/g/o）：
 *   i_t = sigmoid(W_ii*x_t + b_ii + W_hi*h_{t-1} + b_hi)
 *   f_t = sigmoid(W_if*x_t + b_if + W_hf*h_{t-1} + b_hf)
 *   g_t = tanh   (W_ig*x_t + b_ig + W_hg*h_{t-1} + b_hg)
 *   o_t = sigmoid(W_io*x_t + b_io + W_ho*h_{t-1} + b_ho)
 *   c_t = f_t*c_{t-1} + i_t*g_t
 *   h_t = o_t*tanh(c_t)
 *
 * 权重按行存放，四个门按 i、f、g、o 的顺序排列，每组占 hidden_size 行。
 * 输入矩阵 w_ih 的形状为 [4*hidden_size][input_size]，循环矩阵 w_hh 为
 * [4*hidden_size][hidden_size]。导出时将 bias_ih 和 bias_hh 合并为一组偏置。
 * 分类矩阵 w 的形状为 [num_classes][hidden_size]。
 *
 * 导出 INT8 模型时，转换器逐行对称量化权重，并为输入矩阵和循环矩阵预先计算权重行和。
 * 调用方提供 UINT8 输入及其量化步长和零点。每行点积用 INT32 累加，
 * 用权重行和统一校正零点。门激活和细胞状态 c 保持 FP32 精度，
 * 隐藏状态 h 在每个时间步量化为 UINT8，供下一步使用。
 * 所有缓冲区均由调用方提供，推理期间无需动态分配内存。
 */

#ifndef AI_BASEON_C_LSTM_H_
#define AI_BASEON_C_LSTM_H_

#include <stddef.h>
#include <stdint.h>

#include "nn_recurrent.h"
#include "nn_status.h"

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/**
 * @brief LSTM FP32 权重参数。
 */
typedef struct lstm_fp32_param {
    uint32_t input_size;  /*!< 输入维度 */
    uint32_t hidden_size; /*!< 隐藏单元数 */
    const float *w_ih;    /*!< 输入权重 [4*hidden_size][input_size]，门顺序 i/f/g/o */
    const float *w_hh;    /*!< 循环权重 [4*hidden_size][hidden_size]，门顺序 i/f/g/o */
    const float *bias;    /*!< [4*hidden_size]，bias_ih + bias_hh 合并 */
} lstm_fp32_param_t;

/**
 * @brief LSTM INT8 动态量化权重参数。
 */
typedef struct lstm_int8_param {
    uint32_t input_size;        /*!< 输入维度 */
    uint32_t hidden_size;       /*!< 隐藏单元数 */
    const int8_t *w_ih;         /*!< INT8 权重 [4*hidden_size][input_size] */
    const float *w_ih_scale;    /*!< 逐行权重量化步长 [4*hidden_size] */
    const int32_t *w_ih_rowsum; /*!< INT8 权重行和 [4*hidden_size]（用于校正零点） */
    const int8_t *w_hh;         /*!< INT8 权重 [4*hidden_size][hidden_size] */
    const float *w_hh_scale;    /*!< 逐行权重量化步长 [4*hidden_size] */
    const int32_t *w_hh_rowsum; /*!< INT8 权重行和 [4*hidden_size]（用于校正零点） */
    const float *bias;          /*!< FP32 偏置 [4*hidden_size] */
} lstm_int8_param_t;

/**
 * @brief 分类层 FP32 参数。
 */
typedef struct lstm_out_fp32 {
    uint32_t hidden_size; /*!< 必须与循环层的 hidden_size 一致 */
    uint32_t num_classes; /*!< 分类输出数 */
    const float *w;       /*!< 分类权重 [num_classes][hidden_size] */
    const float *b;       /*!< 分类偏置 [num_classes]，FP32 偏置 */
} lstm_out_fp32_t;

/**
 * @brief 分类层 INT8 参数。
 */
typedef struct lstm_out_int8 {
    uint32_t hidden_size; /*!< 必须与循环层的 hidden_size 一致 */
    uint32_t num_classes; /*!< 分类输出数 */
    const int8_t *w;      /*!< 分类权重 [num_classes][hidden_size] */
    const float *w_scale; /*!< [num_classes]，逐行权重量化步长 */
    const float *b;       /*!< 分类偏置 [num_classes]，FP32 偏置 */
} lstm_out_int8_t;

/**
 * @brief LSTM INT8 前向所需的临时浮点缓冲大小（float 个数）。
 *
 * @param[in] hidden 隐藏单元数，取值为 1 到 SIZE_MAX / 6。
 * @return 四组门值、隐藏值和细胞状态共需的 float 个数。
 */
#define LSTM_INT8_WORK_SIZE(hidden) ((size_t)6 * (size_t)(hidden))

/* 末帧分类，检查输入、工作区及输出容量 */
int lstm_classify_fp32_run(const lstm_fp32_param_t *params, const lstm_out_fp32_t *head,
                           const nn_recurrent_fp32_io_t *io);
int lstm_classify_int8_run(const lstm_int8_param_t *params, const lstm_out_int8_t *head,
                           const nn_recurrent_int8_io_t *io);

/* 逐帧推理，保留完整的隐藏状态序列 */
int lstm_forward_fp32(const lstm_fp32_param_t *params, const lstm_out_fp32_t *head, const float *x,
                      uint32_t seq_len, float *c_state, float *h_seq, float *logits);
int lstm_forward_int8(const lstm_int8_param_t *params, const lstm_out_int8_t *head,
                      const uint8_t *x_q, uint32_t seq_len, float x_scale, int x_zp, float *work,
                      uint8_t *h_q_seq, float *h_scale_seq, int *h_zp_seq, float *logits);

/* 末帧分类，调用方保证输入和分类输出容量 */
int lstm_classify_fp32(const lstm_fp32_param_t *params, const lstm_out_fp32_t *head, const float *x,
                       uint32_t seq_len, float *c_state, size_t cell_capacity, float *hidden,
                       size_t hidden_capacity, float *logits);
int lstm_classify_int8(const lstm_int8_param_t *params, const lstm_out_int8_t *head,
                       const uint8_t *x_q, uint32_t seq_len, float x_scale, int x_zp,
                       uint8_t *hidden, size_t hidden_capacity, float *work, size_t work_capacity,
                       int32_t *projection, size_t projection_capacity, float *logits);

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* AI_BASEON_C_LSTM_H_ */
