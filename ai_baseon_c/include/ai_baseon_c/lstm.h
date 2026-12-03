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
#endif

/**
 * @brief LSTM FP32 权重参数。
 */
typedef struct lstm_fp32_param {
    uint32_t input_size;  ///< 输入维度
    uint32_t hidden_size; ///< 隐藏单元数
    const float *w_ih;    ///< 输入权重 [4*hidden_size][input_size]，门顺序 i/f/g/o
    const float *w_hh;    ///< 循环权重 [4*hidden_size][hidden_size]，门顺序 i/f/g/o
    const float *bias;    ///< [4*hidden_size]，bias_ih + bias_hh 合并
} lstm_fp32_param_t;

/**
 * @brief LSTM INT8 动态量化权重参数。
 */
typedef struct lstm_int8_param {
    uint32_t input_size;        ///< 输入维度
    uint32_t hidden_size;       ///< 隐藏单元数
    const int8_t *w_ih;         ///< INT8 权重 [4*hidden_size][input_size]
    const float *w_ih_scale;    ///< 逐行权重量化步长 [4*hidden_size]
    const int32_t *w_ih_rowsum; ///< INT8 权重行和 [4*hidden_size]（用于校正零点）
    const int8_t *w_hh;         ///< INT8 权重 [4*hidden_size][hidden_size]
    const float *w_hh_scale;    ///< 逐行权重量化步长 [4*hidden_size]
    const int32_t *w_hh_rowsum; ///< INT8 权重行和 [4*hidden_size]（用于校正零点）
    const float *bias;          ///< FP32 偏置 [4*hidden_size]
} lstm_int8_param_t;

/**
 * @brief 分类层 FP32 参数。
 */
typedef struct lstm_out_fp32 {
    uint32_t hidden_size; ///< 必须与循环层的 hidden_size 一致
    uint32_t num_classes; ///< 分类输出数
    const float *w;       ///< 分类权重 [num_classes][hidden_size]
    const float *b;       ///< 分类偏置 [num_classes]，FP32 偏置
} lstm_out_fp32_t;

/**
 * @brief 分类层 INT8 参数。
 */
typedef struct lstm_out_int8 {
    uint32_t hidden_size; ///< 必须与循环层的 hidden_size 一致
    uint32_t num_classes; ///< 分类输出数
    const int8_t *w;      ///< 分类权重 [num_classes][hidden_size]
    const float *w_scale; ///< [num_classes]，逐行权重量化步长
    const float *b;       ///< 分类偏置 [num_classes]，FP32 偏置
} lstm_out_int8_t;

/**
 * @brief LSTM INT8 前向所需的临时浮点缓冲大小（float 个数）。
 *
 * 布局：4 个门预激活（4*hidden）+ 原始 h（hidden）+ 细胞状态 c（hidden）。
 */
#define LSTM_INT8_WORK_SIZE(hidden) ((size_t)6 * (size_t)(hidden))

/**
 * @brief LSTM FP32 前向推理。
 *
 * 初始细胞状态和隐藏状态均为 0。提供 out 时须同时提供 logits，用于接收末帧的分类分数。
 * 输入、输出与状态缓冲不得重叠；调用方必须提供各布局的完整容量。
 * 无法在目标平台上表示的数组尺寸返回 CNN_DATA_EXCEPTION。
 * 非有限细胞状态、隐藏状态或 logits 返回 CNN_DATA_EXCEPTION；失败时缓冲可能已部分更新。
 *
 * @param[in] p LSTM FP32 权重
 * @param[in] out 分类层参数。传 NULL 时跳过分类。
 * @param[in] x 输入序列，布局 [seq_len][input_size]
 * @param[in] seq_len 序列长度，>0
 * @param[out] c_state 细胞状态临时缓冲，长度 hidden_size（函数内初始化为 0）
 * @param[out] h_seq 每步隐藏状态，布局 [seq_len][hidden_size]
 * @param[out] logits out 非 NULL 时必填，容量至少为 num_classes 个 float；out 为 NULL 时不访问。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示尺寸、数值或分类头配置无效。
 */
int lstm_forward_fp32(const lstm_fp32_param_t *p, const lstm_out_fp32_t *out, const float *x,
                      uint32_t seq_len, float *c_state, float *h_seq, float *logits);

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
 * @param[in] p LSTM INT8 权重
 * @param[in] out 分类层 INT8 参数。传 NULL 时跳过分类。
 * @param[in] x_q 量化输入序列，布局 [seq_len][input_size]
 * @param[in] seq_len 序列长度，>0
 * @param[in] x_scale 输入量化步长，必须有限且 >0
 * @param[in] x_zp 输入量化零点，范围 [0,255]
 * @param[out] work 临时缓冲，长度 LSTM_INT8_WORK_SIZE(hidden_size)
 * @param[out] h_q_seq 每步量化隐藏状态，布局 [seq_len][hidden_size]
 * @param[out] h_scale_seq 每步隐藏状态的量化步长，长度 seq_len
 * @param[out] h_zp_seq 每步隐藏状态的零点，长度 seq_len
 * @param[out] logits out 非 NULL 时必填，容量至少为 num_classes 个 float；out 为 NULL 时不访问。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示尺寸、数值或分类头配置无效。
 */
int lstm_forward_int8(const lstm_int8_param_t *p, const lstm_out_int8_t *out, const uint8_t *x_q,
                      uint32_t seq_len, float x_scale, int x_zp, float *work, uint8_t *h_q_seq,
                      float *h_scale_seq, int *h_zp_seq, float *logits);

/**
 * @brief 使用滚动隐藏状态计算末帧的 FP32 分类分数。
 *
 * H 为 hidden_size。各缓冲区独立，初始状态为零；失败时部分缓冲区可能已更新。
 * @param[in] p 循环层权重及维度。
 * @param[in] out 必填分类层，hidden_size 必须与 p 一致。
 * @param[in] x 按时间顺序排列的输入 [seq_len][input_size]。
 * @param[in] seq_len 输入步数，必须大于零。
 * @param[out] c_state 细胞状态工作区，由函数初始化为零。
 * @param[in] cell_capacity c_state 中的 float 个数，至少 H。
 * @param[out] hidden 滚动隐藏状态，成功时末帧位于 ((seq_len - 1) % 2) × H 处。
 * @param[in] hidden_capacity hidden 中的 float 个数，至少 min(seq_len, 2) × H。
 * @param[out] logits 分类分数，容量至少为 out->num_classes 个 float。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示容量不足、尺寸、数值或分类头配置无效。
 */
int lstm_classify_fp32(const lstm_fp32_param_t *p, const lstm_out_fp32_t *out, const float *x,
                       uint32_t seq_len, float *c_state, size_t cell_capacity, float *hidden,
                       size_t hidden_capacity, float *logits);

/**
 * @brief 使用滚动状态执行 INT8 推理并计算末帧的分类分数。
 *
 * H 为 hidden_size。各缓冲区独立，初始状态为零；失败时部分缓冲区可能已更新。
 * @param[in] p 量化权重、逐行量化步长、偏置及预先计算的行和。
 * @param[in] out 必填分类层，hidden_size 必须与 p 一致。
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
 * @param[out] logits 分类分数，容量至少为 out->num_classes 个 float。
 * @return CNN_NORMAL 表示成功；CNN_POINTER_NULL 表示缺少必填张量；
 *         CNN_DATA_EXCEPTION 表示容量不足、尺寸、数值或分类头配置无效。
 */
int lstm_classify_int8(const lstm_int8_param_t *p, const lstm_out_int8_t *out, const uint8_t *x_q,
                       uint32_t seq_len, float x_scale, int x_zp, uint8_t *hidden,
                       size_t hidden_capacity, float *work, size_t work_capacity,
                       int32_t *projection, size_t projection_capacity, float *logits);

/**
 * @brief 使用带容量的缓冲区计算 LSTM 末帧 FP32 分类分数。
 * @param[in] p 循环层的维度和权重，必填。
 * @param[in] out 分类头，必填；隐藏维度必须与 p 一致。
 * @param[in] io 输入序列及可写缓冲区，必填；各指针、容量与布局见 nn_recurrent_fp32_io_t。
 * @return CNN_NORMAL 表示成功，CNN_POINTER_NULL 表示缺少必填缓冲或参数，
 *         CNN_DATA_EXCEPTION 表示容量、维度、量化参数或数值无效。
 */
int lstm_classify_fp32_run(const lstm_fp32_param_t *p, const lstm_out_fp32_t *out,
                           const nn_recurrent_fp32_io_t *io);

/**
 * @brief 使用带容量的缓冲区计算 LSTM 末帧 INT8 分类分数。
 * @param[in] p 循环层的维度和权重，必填。
 * @param[in] out 分类头，必填；隐藏维度必须与 p 一致。
 * @param[in] io 输入序列及可写缓冲区，必填；各指针、容量与布局见 nn_recurrent_int8_io_t。
 * @return CNN_NORMAL 表示成功，CNN_POINTER_NULL 表示缺少必填缓冲或参数，
 *         CNN_DATA_EXCEPTION 表示容量、维度、量化参数或数值无效。
 */
int lstm_classify_int8_run(const lstm_int8_param_t *p, const lstm_out_int8_t *out,
                           const nn_recurrent_int8_io_t *io);

#ifdef __cplusplus
}
#endif

#endif // AI_BASEON_C_LSTM_H_
