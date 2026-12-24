/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file rnn.h
 * @brief 简单循环网络（Elman RNN）推理算子库（FP32 与 INT8 动态量化）
 *
 * 单元计算公式：
 *   h_t = tanh(W_ih * x_t + b_ih + W_hh * h_{t-1} + b_hh)
 *
 * 权重按行存放。输入矩阵 w_ih 的形状为 [hidden_size][input_size]，
 * 循环矩阵 w_hh 为 [hidden_size][hidden_size]，分类矩阵 w 为 [num_classes][hidden_size]。
 *
 * 导出 INT8 模型时，转换器逐行对称量化权重，并为输入矩阵和循环矩阵预先计算权重行和。
 * 调用方提供 UINT8 输入及其量化步长和零点。每行点积用 INT32 累加，
 * 用权重行和统一校正零点。随后以 FP32 计算 tanh，再量化本时间步的隐藏状态。
 * 所有缓冲区均由调用方提供，推理期间无需动态分配内存。
 */

#ifndef AI_BASEON_C_RNN_H_
#define AI_BASEON_C_RNN_H_

#include <stddef.h>
#include <stdint.h>

#include "nn_recurrent.h"
#include "nn_status.h"

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/**
 * @brief RNN FP32 权重参数。
 */
typedef struct rnn_fp32_param {
    uint32_t input_size;  /*!< 输入维度 */
    uint32_t hidden_size; /*!< 隐藏单元数 */
    const float *w_ih;    /*!< 输入权重 [hidden_size][input_size] */
    const float *b_ih;    /*!< 输入偏置 [hidden_size] */
    const float *w_hh;    /*!< 循环权重 [hidden_size][hidden_size] */
    const float *b_hh;    /*!< 循环偏置 [hidden_size] */
} rnn_fp32_param_t;

/**
 * @brief RNN INT8 动态量化权重参数。
 */
typedef struct rnn_int8_param {
    uint32_t input_size;        /*!< 输入维度 */
    uint32_t hidden_size;       /*!< 隐藏单元数 */
    const int8_t *w_ih;         /*!< INT8 权重 [hidden_size][input_size] */
    const float *w_ih_scale;    /*!< 逐行权重量化步长 [hidden_size] */
    const int32_t *w_ih_rowsum; /*!< INT8 权重行和 [hidden_size]（用于校正零点） */
    const float *b_ih;          /*!< FP32 偏置 [hidden_size] */
    const int8_t *w_hh;         /*!< INT8 权重 [hidden_size][hidden_size] */
    const float *w_hh_scale;    /*!< 逐行权重量化步长 [hidden_size] */
    const int32_t *w_hh_rowsum; /*!< INT8 权重行和 [hidden_size]（用于校正零点） */
    const float *b_hh;          /*!< FP32 偏置 [hidden_size] */
} rnn_int8_param_t;

/**
 * @brief 分类层 FP32 参数。
 */
typedef struct rnn_out_fp32 {
    uint32_t hidden_size; /*!< 必须等于循环层的 hidden_size */
    uint32_t num_classes; /*!< 输出类别数 */
    const float *w;       /*!< 分类权重 [num_classes][hidden_size] */
    const float *b;       /*!< 分类偏置 [num_classes] */
} rnn_out_fp32_t;

/**
 * @brief 分类层 INT8 参数。
 */
typedef struct rnn_out_int8 {
    uint32_t hidden_size; /*!< 必须等于循环层的 hidden_size */
    uint32_t num_classes; /*!< 输出类别数 */
    const int8_t *w;      /*!< INT8 权重 [num_classes][hidden_size] */
    const float *w_scale; /*!< 逐行权重量化步长 [num_classes] */
    const float *b;       /*!< FP32 偏置 [num_classes] */
} rnn_out_int8_t;

/* 末帧分类，检查输入、工作区及输出容量 */
int rnn_classify_fp32_run(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head,
                          const nn_recurrent_fp32_io_t *io);
int rnn_classify_int8_run(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
                          const nn_recurrent_int8_io_t *io);

/* 逐帧推理，保留完整的隐藏状态序列 */
int rnn_forward_fp32(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head, const float *x,
                     uint32_t seq_len, float *h_seq, float *logits);
int rnn_forward_int8(const rnn_int8_param_t *params, const rnn_out_int8_t *head, const uint8_t *x_q,
                     uint32_t seq_len, float x_scale, int x_zp, uint8_t *h_q_seq,
                     float *h_scale_seq, int *h_zp_seq, float *h_work, float *logits);

/* 末帧分类，调用方保证输入和分类输出容量 */
int rnn_classify_fp32(const rnn_fp32_param_t *params, const rnn_out_fp32_t *head, const float *x,
                      uint32_t seq_len, float *hidden, size_t hidden_capacity, float *logits);
int rnn_classify_int8(const rnn_int8_param_t *params, const rnn_out_int8_t *head,
                      const uint8_t *x_q, uint32_t seq_len, float x_scale, int x_zp,
                      uint8_t *hidden, size_t hidden_capacity, float *work, size_t work_capacity,
                      int32_t *projection, size_t projection_capacity, float *logits);

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* AI_BASEON_C_RNN_H_ */
