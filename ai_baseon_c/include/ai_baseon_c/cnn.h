/*
 * Copyright (c) 2025, VeriSilicon Holdings Co., Ltd. All rights reserved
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
 * @file cnn.h
 * @brief 可移植 CNN 张量算子库（FP32 与 INT8 量化推理）
 *
 * 本库提供卷积、批归一化、激活、全连接、池化和量化等张量算子。
 * 调用方完成输入预处理，并提供全部缓冲区。推理期间无需动态分配内存。
 *
 * 每次调用处理一个样本。浮点和量化特征图都按通道、行、列（CHW）连续存储。
 *   - 特征图的形状为 [channel][row][col]，至少容纳 channel * row * col 个元素。
 *   - 卷积核的形状为 [filter_num][channel][k_row][k_col]。
 *   - 全连接权重的形状为 [fea_size][inp_size]。
 *
 * 除明确声明支持原地执行的算子外，输出数据不能覆盖输入或配置。
 * 同一份只读权重可供多个任务使用；并发推理时，每个调用分别提供输出、
 * 工作区和会被写回的量化参数。所有数组以其元素类型正确对齐。
 */

#ifndef AI_BASEON_C_CNN_H_
#define AI_BASEON_C_CNN_H_

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "nn_status.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 卷积层输入/输出特征图
 *
 * data 指向连续内存，布局为 [channel][row][col]，
 * 容量至少 channel * row * col 个 float。
 * 一维特征（如 2048 点 FFT 幅度谱）表示为 row=1、col=长度。
 */
typedef struct conv2d_data {
    uint32_t row;     ///< 高；一维特征恒为 1
    uint32_t col;     ///< 宽（一维特征的长度）
    uint32_t channel; ///< 通道数
    float *data;      ///< 单个样本的 CHW 连续数组
} conv2d_data_t;

/**
 * @brief 卷积层权重（卷积核）
 *
 * data 布局为 [filter_num][channel][row][col]，
 * 容量 filter_num * channel * row * col 个 float。
 * 一维卷积表示为 row=1、col=核宽。
 */
typedef struct conv2d_filter {
    uint32_t row;        ///< 核高（一维为 1）
    uint32_t col;        ///< 核宽
    uint32_t channel;    ///< 输入通道数（必须等于特征图通道数）
    uint32_t filter_num; ///< 输出通道数
    float *data;         ///< 权重数据
} conv2d_filter_t;

/**
 * @brief 批归一化（BatchNorm）参数
 *
 * 推理公式（eps=1e-5）：
 *   y = gamma * (x - mean) / sqrt(var + eps) + beta
 *
 * 本库内部会将其折叠为每通道的缩放系数和平移量以加速，且不改动调用方数据。
 * size 必须等于卷积输出通道数 filter_num。
 */
typedef struct batch_norm2d {
    uint32_t size; ///< 参数长度，必须等于 filter_num
    float *mean;   ///< 运行均值（running_mean），长度 size
    float *var;    ///< 运行方差（running_var），长度 size
    float *gamma;  ///< 缩放系数（weight），长度 size
    float *beta;   ///< 平移量（bias），长度 size
} batch_norm2d_t;

/**
 * @brief 卷积层配置，包括卷积核、批归一化参数、滑动步幅和补零宽度。
 *
 * 卷积时将越界位置视为零，无需复制输入或另设补零缓冲区。
 * 一维信号只在左右补零，二维输入在四边等宽补零。
 */
typedef struct conv2d_config {
    uint32_t stride;         ///< 步幅，至少为 1
    uint32_t pad;            ///< 每侧补零宽度（行列相同，>=0）
    conv2d_filter_t *filter; ///< 卷积核
    batch_norm2d_t *bn;      ///< BN 参数
} conv2d_config_t;

/**
 * @brief 全连接层（线性层）配置
 *
 * weight 布局为 [fea_size][inp_size]，bias 长度为 fea_size。
 */
typedef struct linear_param {
    uint32_t inp_size; ///< 输入维度
    uint32_t fea_size; ///< 输出维度
    float *weight;     ///< 权重，[fea_size][inp_size]
    float *bias;       ///< 偏置，长度 fea_size
} linear_param_t;

/**
 * @brief 最大池化配置
 *
 * 当前仅支持 pad=0（不补零）。
 * 一维池化表示为 row=1、col=核宽。
 */
typedef struct max_pool_config {
    uint32_t row;    ///< 池化核高
    uint32_t col;    ///< 池化核宽
    uint32_t stride; ///< 步幅，至少为 1
    uint32_t pad;    ///< 补零，当前仅支持 0
} max_pool_config_t;

/**
 * @brief 计算卷积/池化输出长度，不足一个窗口的尾部不计入
 *
 * 公式：output = (raw_len + 2*pad_len - filter_len) / stride + 1
 *
 * @param[in] raw_len 输入长度
 * @param[in] pad_len 每侧补零宽度
 * @param[in] filter_len 核大小
 * @param[in] stride 步幅
 * @return 输出长度；尺寸无效、零步幅或溢出时返回 0。
 */
uint32_t cal_conv_out_len(uint32_t raw_len, uint32_t pad_len, uint32_t filter_len, uint32_t stride);

/**
 * @brief 计算不带卷积偏置的 FP32 卷积，并对输出做批归一化。
 *
 * 支持一维和二维卷积，可补零，步幅至少为 1。每个输出通道只计算一次
 * 批归一化的缩放系数和平移量。卷积按输入通道、核行、核列的顺序累加。
 *
 * @param[in] input 输入特征图；一维时 row=1。
 * @param[in] config 卷积配置（stride/pad/filter/bn）。
 * @param[out] output 输出特征图；data 由调用方提供，
 *                    容量至少 filter_num * out_row * out_col 个 float。描述符和输出数组
 *                    各自独占存储。BN 折叠溢出时，先前的输出通道可能已写入。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int conv2d_bn_no_bias(conv2d_data_t *input, conv2d_config_t *config, conv2d_data_t *output);

/** @brief 已折叠的一维卷积，权重按 [输出通道][输入通道][核位置] 排列。 */
typedef struct conv1d_folded_filter {
    uint32_t kernel;
    uint32_t input_channels;
    uint32_t output_channels;
    const float *weights;
    const float *bias;
} conv1d_folded_filter_t;

/**
 * @brief 计算无填充、步幅为 1 的折叠卷积、ReLU 和 2 点最大池化。
 * @param[in] input 单行 CHW 特征。每通道有 input->col 个连续 float。
 * @param[in] filter 已折叠的 [输出通道][输入通道][核宽] 权重和每输出通道的偏置。
 * @param[out] output 成功后写回形状和数据；描述符及输出数组须与所有输入分离。
 * @param[in] output_capacity output->data 可写的 float 元素数。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。输出宽度为
 *         (输入宽度 - 核宽 + 1) / 2 向下取整，奇数尾点丢弃。
 */
int32_t conv1d_fp32_relu_maxpool2(const conv2d_data_t *input, const conv1d_folded_filter_t *filter,
                                  conv2d_data_t *output, size_t output_capacity);

/**
 * @brief LeakyReLU 激活函数
 *
 * y = x >= 0 ? x : x * neg_slope
 *
 * @param[in] neg_slope 负半轴斜率；传 0 即 ReLU
 * @param[in] inp 输入数据
 * @param[in] inp_size 输入和输出的 float 元素数，允许为零。
 * @param[out] output 能容纳 inp_size 个 float，可与 inp 完全相同或完全分离。
 * @return CNN_NORMAL / CNN_POINTER_NULL
 */
int leaky_relu(float neg_slope, float *inp, uint32_t inp_size, float *output);

/**
 * @brief Softmax 激活（数值稳定：先减最大值再求指数，避免溢出）
 *
 * @param[in] inp 输入数据，长度 size
 * @param[in] size 输入长度，必须 >0
 * @param[out] output 至少 size 个 float。可与 inp 完全相同或完全分离。
 * @return 成功返回 CNN_NORMAL；空指针或零长度返回 CNN_POINTER_NULL。
 *         输入含 NaN 或无穷时返回 CNN_DATA_EXCEPTION，保持输出不变。
 */
int softmax(const float *inp, uint32_t size, float *output);

/**
 * @brief 返回最大值所在下标（argmax）
 *
 * 并列时返回第一个最大值下标。
 *
 * @param[in] inp 输入数据
 * @param[in] size 输入长度，必须 >0
 * @param[out] max_val 可选；返回最大值，传 NULL 可忽略
 * @return 第一个最大值下标；空输入或长度为 0 时返回 0，并将可选 max_val 置零。
 */
uint32_t argmax(const float *inp, uint32_t size, float *max_val);

/* ============================ INT8 量化算子 ============================ */

/**
 * @brief UINT8 激活量化参数（非对称量化域）
 *
 * scale 为量化步长（>0），zp 为零点（量化域中对应浮点 0 的值，[0,255]）。
 * zp == 0 时无需在点积中减去输入零点。
 */
typedef struct quant_param {
    float scale; ///< 量化步长，>0
    int zp;      ///< 零点，范围 [0, 255]
} quant_param_t;

/**
 * @brief INT8 推理使用的量化特征图，激活值按 UINT8 编码。
 *
 * 布局与 conv2d_data_t 相同。数组按 [channel][row][col] 连续存放，
 * 至少容纳 channel * row * col 个字节。一维特征的 row 为 1。
 */
typedef struct conv2d_data_i8 {
    uint32_t row;     ///< 高；一维特征恒为 1
    uint32_t col;     ///< 宽（一维特征的长度）
    uint32_t channel; ///< 通道数
    uint8_t *data;    ///< 单个样本的 CHW 连续数组
} conv2d_data_i8_t;

/**
 * @brief INT8 卷积核及每个输出通道的权重量化步长和偏置。
 *
 * data 按 [filter_num][channel][row][col] 连续存放。
 * scale 和 bias 各含 filter_num 个浮点数。若模型含批归一化，导出时将其合入权重和偏置。
 */
typedef struct conv2d_filter_i8 {
    uint32_t row;        ///< 核高（一维为 1）
    uint32_t col;        ///< 核宽
    uint32_t channel;    ///< 输入通道数（必须等于特征图通道数）
    uint32_t filter_num; ///< 输出通道数
    const int8_t *data;  ///< INT8 权重
    const float *scale;  ///< 各输出通道的权重量化步长，长度 filter_num
    const float *bias;   ///< BN 折叠后的偏置，长度 filter_num
} conv2d_filter_i8_t;

/**
 * @brief INT8 卷积配置（量化参数内嵌，自动分派内核）
 *
 * 输入和卷积核均为单行时按一维信号处理，其余情况按二维输入处理。
 * 静态模式读取预先校准的输出量化参数。动态模式根据本次输入计算输出量化步长，
 * 并将输出零点设为 0。写回的参数可以直接作为下一层的输入量化参数。
 */
typedef struct conv2d_config_i8 {
    uint32_t stride;                  ///< 步幅，至少为 1
    uint32_t pad;                     ///< 每侧补零宽度（无需另设缓冲区）
    const conv2d_filter_i8_t *filter; ///< 卷积核
    quant_param_t in_act;             ///< 输入激活量化参数
    int dynamic;                      ///< 0=静态量化；1=动态量化（无需校准）
    quant_param_t *out_act;           ///< 静态：输出量化参数（只读语义）；
                                      ///< 动态：接收本次计算的量化步长和零点（出参）
} conv2d_config_i8_t;

/** @brief 动态池化卷积的预展开权重和工作区；两项容量均以字节计。 */
typedef struct conv2d_packed_context {
    const int16_t *weights; ///< 只读预展开权重；生命周期覆盖推理调用。
    size_t weights_size;    ///< weights 容量，字节。
    int32_t *scratch;       ///< 可在层间复用的池化后 INT32 累加值。
    size_t scratch_size;    ///< scratch 容量，字节。
} conv2d_packed_context_t;

/** @brief 每输出行一对 Q28 系数，偏置已包含输出零点。 */
typedef struct cnn_requant_q28 {
    int64_t multiplier;
    int64_t bias;
} cnn_requant_q28_t;

/** @brief 静态卷积的逐行校准系数，以及可选的只读预展开权重。 */
typedef struct cnn_static_conv_params {
    const cnn_requant_q28_t *coefficients;
    size_t rows;
    const int16_t *packed_weights; /**< NULL 或由 conv2d_int8_pack_weights 初始化。 */
    size_t packed_bytes;
} cnn_static_conv_params_t;

/**
 * @brief 以导出时校准的 Q28 系数执行一维卷积、ReLU 和 2 点最大池化。
 * @param[in] input 单行 CHW 布局的 UINT8 输入。
 * @param[in] config 配置须满足 stride=1、pad=0、dynamic=0、输出零点为 0。
 *                   此入口只读取整数权重，不使用 filter->scale 或 filter->bias。
 * @param[out] output 调用方提供输出描述符及与源数据、元数据分离的缓冲区。
 * @param[in] output_capacity output->data 可写的字节数。
 * @param[in] params 每输出通道一组 Q28 系数；可选预展开权重必须由打包接口生成，
 *                   未启用时传 NULL 和 0 字节。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。成功时写回池化后的形状。
 */
int32_t conv2d_int8_maxpool2_run_static(const conv2d_data_i8_t *input,
                                        const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                        size_t output_capacity,
                                        const cnn_static_conv_params_t *params);

/**
 * @brief 将 UINT8 输入与 INT8 权重逐行点积，用 Q28 系数直接输出 UINT8。
 * @param[in] input 长度为 columns 的向量，输入零点须为 0。
 * @param[in] columns 每行权重数，也是输入元素数。
 * @param[in] weights 连续的 [rows][columns] 有符号权重。
 * @param[in] coefficients 每行一组乘数与偏置，偏置已包含输出零点。
 * @param[in] rows 输出行数。
 * @param[out] output 至少 rows 字节，须与上面三个输入数组分离。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。
 */
int32_t linear_int8_q28(const uint8_t *input, uint32_t columns, const int8_t *weights,
                        const cnn_requant_q28_t *coefficients, uint32_t rows, uint8_t *output);

/**
 * @brief 查询受支持卷积核预展开后的字节数，不分配内存。
 *
 * 仅支持 row=1、每输出通道 1..64 个权重、1..32 个输出通道。
 * @param[in] filter 原始卷积核；data 必须非空，scale/bias 不参与此查询。
 * @return 每通道补齐后的 int16_t 权重总字节数；非法或不支持时为 0。
 */
size_t conv2d_int8_packed_weights_size(const conv2d_filter_i8_t *filter);

/**
 * @brief 将 INT8 权重符号扩展、重排并补零至调用方提供的缓冲。
 *
 * output 必须按 int32_t 对齐，不得覆盖 filter、原始权重、scale 或 bias。
 * 失败时不写 output；不修改 filter 的数据指针，不分配内存。
 * @param[in] filter 原始 INT8 卷积核，支持范围与大小查询一致。
 * @param[out] output 预展开权重缓冲。
 * @param[in] output_size output 容量，单位字节。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。
 */
int32_t conv2d_int8_pack_weights(const conv2d_filter_i8_t *filter, int16_t *output,
                                 size_t output_size);

/**
 * @brief 使用预展开权重执行动态一维卷积、ReLU、量化与两点最大池化。
 *
 * 输入和卷积核都必须为单行，步幅为 1，不补零，启用动态量化，卷积输出至少有两列。
 * 权重形状限制见 conv2d_int8_packed_weights_size。请先用 conv2d_int8_pack_weights
 * 展开当前权重。工作区不能为空，容量至少为 conv2d_int8_maxpool2_get_scratch_size 的返回值。
 * 输入、输出、预展开权重和工作区的有效范围须彼此分离。输出和工作区也不能覆盖
 * 卷积核描述符、原始权重、量化步长或偏置。调用方负责保证各缓冲区容量足够。
 * out_act 可指向 config->in_act。输出宽度为奇数时，池化丢弃的末列仍参与动态量化步长的计算。
 * Arm DSP 后端用 SMLAD 同时计算两个位置、两个通道，其余后端调用通用融合算子。
 * @param[in] input CHW 连续 UINT8 输入，零点范围 0..255。
 * @param[in] config 动态卷积配置；filter.data 保留原始 INT8 权重。
 * @param[out] output 池化后特征与成功时写回的形状。
 * @param[in] context 预展开权重和调用方所有的 INT32 累加缓冲。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。
 */
int32_t conv2d_int8_maxpool2_run_packed(const conv2d_data_i8_t *input,
                                        const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                        const conv2d_packed_context_t *context);

/**
 * @brief INT8 全连接配置
 *
 * weight 按 [fea_size][inp_size] 存放 INT8 权重。每个输出对应一个权重量化步长和偏置，
 * 因此 scale 和 bias 均包含 fea_size 个浮点数。
 */
typedef struct linear_param_i8 {
    uint32_t inp_size;    ///< 输入维度
    uint32_t fea_size;    ///< 输出维度
    const int8_t *weight; ///< INT8 权重，[fea_size][inp_size]
    const float *scale;   ///< 各输出的权重量化步长，长度 fea_size
    const float *bias;    ///< float 偏置，长度 fea_size
} linear_param_i8_t;

/**
 * @brief 计算带 ReLU 的一维或二维 INT8 卷积，支持静态量化和动态量化。
 *
 * 输入和卷积核均为单行时按一维信号处理。对于完整窗口，先累加原始编码与权重的乘积，
 * 再统一扣除输入零点与权重和的乘积。边缘窗口只在有效位置扣除零点。
 * 静态模式读取 out_act 中的量化参数。动态模式先统计峰值，再用得到的量化步长输出结果。
 * 如需保存第一遍的累加值以节省计算，可使用 conv2d_int8_run_with_scratch。
 *
 * @param[in] input 输入量化特征图；data 为 UINT8，维度字段必须填好
 * @param[in] config 卷积配置。动态模式将新的量化步长和零点写入 out_act，可复用 in_act。
 * @param[out] output 输出量化特征图；data 由调用方提供，容量至少
 *                  filter_num * out_row * out_col；维度字段由本函数写回
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int conv2d_int8_run(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                    conv2d_data_i8_t *output);

/**
 * @brief 查询动态卷积的可选累加缓冲字节数。
 *
 * 静态模式或非法配置返回 0；动态模式返回输出元素数乘 sizeof(int32_t)。
 * @param[in] input 单样本 CHW 输入特征。
 * @param[in] config 卷积配置，包含非空权重和量化参数。
 * @return 可复用的工作缓冲字节数，库内部不分配内存。
 */
size_t conv2d_int8_get_scratch_size(const conv2d_data_i8_t *input,
                                    const conv2d_config_i8_t *config);

/**
 * @brief 使用可选调用方缓冲执行整数卷积。
 *
 * 动态模式传入工作区时保存每个输出的 INT32 累加值，省去第二遍卷积。
 * 传入 NULL 和 0 字节时，动态模式执行两遍卷积，静态模式直接计算输出。
 * 无论哪种模式，非空工作区都须按 int32_t 对齐，至少能存放每个输出元素一个累加值。
 * 静态模式校验该工作区后将其闲置。输出和工作区的有效范围须彼此分离，
 * 并与输入、权重、尺度、偏置及描述符分离。所有张量容量由调用方保证。
 * 每个输出的 MAC 项数限制为 32896，防止含 -128 权重的 INT32 中间量溢出。
 * @param[in] input 单样本 CHW 布局的 UINT8 输入。
 * @param[in] config 卷积配置；动态 out_act 写回量化步长和零点。
 * @param[out] output 输出特征和几何形状。
 * @param[out] scratch 可选的调用方工作区；动态模式会改写，可在层间复用。
 * @param[in] scratch_size scratch 为 NULL 时传 0；否则至少为
 *                         filter_num × out_row × out_col × sizeof(int32_t) 字节。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。
 */
int32_t conv2d_int8_run_with_scratch(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                     int32_t *scratch, size_t scratch_size);

/**
 * @brief 查询动态一维卷积与横向两点最大池化融合的累加缓冲字节数。
 *
 * 仅支持 input/filter 的 row=1、stride=1、pad=0、dynamic=1，卷积输出宽至少 2。
 * 池化固定为 kernel=2、stride=2，输出宽为卷积输出宽除以 2 向下取整。
 * @param[in] input CHW 连续 UINT8 输入。
 * @param[in] config 动态卷积配置。
 * @return 池化输出元素数乘 sizeof(int32_t)；非法或不支持的配置返回 0。
 */
size_t conv2d_int8_maxpool2_get_scratch_size(const conv2d_data_i8_t *input,
                                             const conv2d_config_i8_t *config);

/**
 * @brief 融合动态一维卷积、ReLU、量化和不重叠的两点最大池化。
 *
 * 形状限制与 conv2d_int8_maxpool2_get_scratch_size 相同。动态量化步长来自全部未池化
 * 卷积位置，包括奇数宽时池化丢弃的最后位置，结果与卷积后 maxpool_u8_run 逐位一致。
 * scratch 只保存每对位置的 INT32 最大值；传 NULL 且 scratch_size=0 时使用两遍计算。
 * 输出和 scratch 不能覆盖输入、权重、尺度、偏置或描述符，scratch 按 int32_t 对齐。
 * config->out_act 可指向 config->in_act。库内部不分配内存。
 * @param[in] input UINT8 输入，布局 CHW。
 * @param[in] config 卷积配置；out_act 写回量化步长和零点。
 * @param[out] output 池化后 UINT8 特征，至少 filter_num * floor(conv_out_col/2) 字节。
 * @param[in,out] scratch 可选调用方 INT32 缓冲，可在层间复用。
 * @param[in] scratch_size scratch 容量，单位字节。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。
 */
int32_t conv2d_int8_maxpool2_run_with_scratch(const conv2d_data_i8_t *input,
                                              const conv2d_config_i8_t *config,
                                              conv2d_data_i8_t *output, int32_t *scratch,
                                              size_t scratch_size);

/**
 * @brief INT8 全连接统一入口：UINT8 输入 -> FP32 输出（不做输出量化）
 *
 * 计算流程：
 *   1) 整数域累加：acc += w_q * (in_q - zp)，INT32 累加
 *      （zp==0 时自动走免减法快路径；zp!=0 时零点折进权重行和）
 *   2) 反量化：output = acc * (scale * in_act->scale) + bias
 *
 * 无法表示的输出字节数或非有限结果返回 CNN_DATA_EXCEPTION；
 * 失败时输出缓冲可能已经部分更新。
 *
 * @param[in] input 输入 UINT8，长度 config->inp_size
 * @param[in] config 连续权重 [fea_size][inp_size]，每输出行一个尺度和偏置。
 * @param[in] in_act 输入激活量化参数
 * @param[out] output 与输入及权重分离的 FP32 数组，长度 config->fea_size。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int linear_int8_run(const uint8_t *input, const linear_param_i8_t *config,
                    const quant_param_t *in_act, float *output);

/**
 * @brief UINT8 最大池化统一入口（一维或二维自动分派，带校验与维度写回）
 *
 * 同一量化参数下，编码随实数值单调不减，可直接比较编码。支持原地计算
 * （input->data == output->data），按下标递增的顺序写入输出。
 *
 * @param[in] input 输入量化特征图
 * @param[in] param 池化配置（row/col/stride，pad 仅支持 0）
 * @param[out] output 输出数组至少为 channel * out_row * out_col 字节，成功后写回维度。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int maxpool_u8_run(const conv2d_data_i8_t *input, const max_pool_config_t *param,
                   conv2d_data_i8_t *output);

/**
 * @brief float -> UINT8 量化统一入口
 *
 * 编码为 clamp(round(x / quant->scale) + quant->zp, 0, 255)。舍入遵循当前浮点模式。
 * 部署时使用就近舍入，中点取偶数。M4/M7 硬件指令和 lrintf 遵循同一规则。参数无效时不写输出。
 *
 * @param[in] input 输入 float 数组，长度 size
 * @param[in] size 元素个数，必须 >0
 * @param[in] quant 量化参数（scale 必须大于 0）
 * @param[out] output 输出 UINT8 数组，长度 size
 * @return 无返回值。空指针或非法参数使调用直接返回。
 */
void quantize_u8_run(const float *input, uint32_t size, const quant_param_t *quant,
                     uint8_t *output);

/**
 * @brief float -> UINT8 非对称量化，分别传入量化步长和零点。
 *
 * 公式：
 *   quant = clamp(round(x / scale) + zp, 0, 255)
 *
 * 部署时使用就近舍入，中点取偶数。参数无效时直接返回，保留输出原值。
 *
 * @param[in] input 输入 float 数组，长度 size
 * @param[in] size 元素个数，必须 >0
 * @param[in] scale 量化步长，必须 >0
 * @param[in] zp 零点（量化域中对应浮点 0 的值）
 * @param[out] output 输出 UINT8 数组，长度 size
 * @return 无返回值。空指针或非法参数使调用直接返回。
 */
void quantize_u8(const float *input, uint32_t size, float scale, int zp, uint8_t *output);

/* -------------------- INT8 独立参数接口 --------------------
 * 直接传入权重、比例和零点；与使用结构体的 conv2d_int8_run / linear_int8_run 共用内核。
 */

/**
 * @brief INT8 一维卷积 + ReLU + 静态输出量化。
 *
 * 等价于 conv2d_int8_run：in_act_zp == 0 时自动走免减法快路径，
 * 非对称输入在界内窗口把零点折进权重行和（整数恒等）。
 *
 * 输入 UINT8，布局 [in_chan][in_col]；权重按输出通道量化为 INT8，
 * 布局 [out_chan][in_chan][kernel]；bias 为 BN 折叠后的 float 偏置。
 *
 * @param[in] input 输入 UINT8 特征，长度 in_chan * in_col
 * @param[in] in_col 输入宽度
 * @param[in] in_chan 输入通道数，>0
 * @param[in] weights INT8 权重
 * @param[in] kernel 核宽，>0
 * @param[in] stride 步幅，至少为 1（支持任意值，如 2/3）
 * @param[in] pad 每侧补零宽度（无需另设缓冲区）
 * @param[in] out_chan 输出通道数，>0
 * @param[in] weights_scale 各输出通道的权重量化步长，长度 out_chan
 * @param[in] bias 折叠后的偏置，长度 out_chan
 * @param[in] in_act_scale 输入激活量化步长
 * @param[in] in_act_zp 输入激活零点
 * @param[in] out_act_scale 输出激活量化步长
 * @param[in] out_act_zp 输出激活零点
 * @param[out] output 输出 UINT8，容量 out_chan *
 *                             ((in_col + 2*pad - kernel) / stride + 1)
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int conv1d_int8(const uint8_t *input, uint32_t in_col, uint32_t in_chan, const int8_t *weights,
                uint32_t kernel, uint32_t stride, uint32_t pad, uint32_t out_chan,
                const float *weights_scale, const float *bias, float in_act_scale, int in_act_zp,
                float out_act_scale, int out_act_zp, uint8_t *output);

/**
 * @brief INT8 卷积 + ReLU + 静态输出量化，按形状选择一维或二维计算。
 *
 * 当 in_row 和 k_row 均为 1 时按一维信号处理，否则按二维输入处理。
 * 零点校正规则与 conv1d_int8 相同。
 *
 * 输入 UINT8，布局 [in_chan][in_row][in_col]；
 * 权重 INT8，布局 [out_chan][in_chan][k_row][k_col]。
 *
 * @param[in] input 输入 UINT8 特征
 * @param[in] in_row 输入行数（一维时为 1）
 * @param[in] in_col 输入列数
 * @param[in] in_chan 输入通道数
 * @param[in] weights INT8 权重
 * @param[in] k_row 核高（一维时为 1）
 * @param[in] k_col 核宽
 * @param[in] stride 行列共用步幅，至少为 1
 * @param[in] pad 每侧补零宽度（二维输入的行列相同）
 * @param[in] out_chan 输出通道数
 * @param[in] weights_scale 各输出通道的权重量化步长，长度 out_chan
 * @param[in] bias 折叠后的偏置，长度 out_chan
 * @param[in] in_act_scale 输入激活量化步长
 * @param[in] in_act_zp 输入激活零点
 * @param[in] out_act_scale 输出激活量化步长
 * @param[in] out_act_zp 输出激活零点
 * @param[out] output 输出 UINT8，容量
 *   out_chan * ((in_row + 2*pad - k_row) / stride + 1) *
 *              ((in_col + 2*pad - k_col) / stride + 1)
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int conv2d_int8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint32_t in_chan,
                const int8_t *weights, uint32_t k_row, uint32_t k_col, uint32_t stride,
                uint32_t pad, uint32_t out_chan, const float *weights_scale, const float *bias,
                float in_act_scale, int in_act_zp, float out_act_scale, int out_act_zp,
                uint8_t *output);

/**
 * @brief INT8 一维卷积 + 动态量化，无需校准数据。
 *
 * 与 conv2d_int8_run 的动态模式相同。先统计各通道的峰值，确定整层输出量化步长，
 * 再重新计算卷积并量化，无需缓存整层累加值。out_act_scale 返回本层步长，供下一层使用。
 *
 * @param[in] input 输入 UINT8 特征
 * @param[in] in_col 输入宽度
 * @param[in] in_chan 输入通道数
 * @param[in] weights INT8 权重
 * @param[in] kernel 核宽
 * @param[in] stride 步幅
 * @param[in] pad 每侧补零宽度（无需另设缓冲区）
 * @param[in] out_chan 输出通道数
 * @param[in] weights_scale 各输出通道的权重量化步长
 * @param[in] bias 折叠后的偏置
 * @param[in] in_act_scale 输入激活量化步长（上一层返回的动态量化步长）
 * @param[in] in_act_zp 输入激活零点（动态量化链通常为 0）
 * @param[out] out_act_scale 本层量化步长，取峰值除以 255 与 1e-9 中的较大值
 * @param[out] output 输出 UINT8，容量 out_chan * out_col
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int conv1d_int8_dynamic(const uint8_t *input, uint32_t in_col, uint32_t in_chan,
                        const int8_t *weights, uint32_t kernel, uint32_t stride, uint32_t pad,
                        uint32_t out_chan, const float *weights_scale, const float *bias,
                        float in_act_scale, int in_act_zp, float *out_act_scale, uint8_t *output);

/**
 * @brief INT8 卷积 + 动态量化，按形状选择一维或二维计算。
 *
 * 等价于 conv2d_int8_run 的 dynamic=1 模式；一维或二维自动分派规则同
 * conv2d_int8，返回 out_act_scale 供下一层使用。
 *
 * @param[in] input 输入 UINT8 特征
 * @param[in] in_row 输入行数（一维时为 1）
 * @param[in] in_col 输入列数
 * @param[in] in_chan 输入通道数
 * @param[in] weights INT8 权重
 * @param[in] k_row 核高（一维时为 1）
 * @param[in] k_col 核宽
 * @param[in] stride 步幅
 * @param[in] pad 每侧补零宽度（无需另设缓冲区）
 * @param[in] out_chan 输出通道数
 * @param[in] weights_scale 各输出通道的权重量化步长
 * @param[in] bias 折叠后的偏置
 * @param[in] in_act_scale 输入激活量化步长
 * @param[in] in_act_zp 输入激活零点
 * @param[out] out_act_scale 本层动态量化步长
 * @param[out] output 输出 UINT8
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int conv2d_int8_dynamic(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint32_t in_chan,
                        const int8_t *weights, uint32_t k_row, uint32_t k_col, uint32_t stride,
                        uint32_t pad, uint32_t out_chan, const float *weights_scale,
                        const float *bias, float in_act_scale, int in_act_zp, float *out_act_scale,
                        uint8_t *output);

/**
 * @brief UINT8 一维最大池化（直接比较量化编码）
 *
 * 输出长度：out_n = (size - kernel) / stride + 1（不补零）。
 *
 * @param[in] input 输入 UINT8，长度 size
 * @param[in] size 输入长度
 * @param[out] output 输出 UINT8，长度 out_n
 * @param[in] kernel 核宽
 * @param[in] stride 步幅
 * @return 无返回值。空指针或非法参数使调用直接返回。
 */
void maxpool1d_u8(const uint8_t *input, uint32_t size, uint8_t *output, uint32_t kernel,
                  uint32_t stride);

/**
 * @brief UINT8 二维最大池化（直接比较量化编码）
 *
 * 输入布局 [in_row][in_col]（单通道），输出
 * [((in_row-k_row)/stride+1)] x [((in_col-k_col)/stride+1)]。
 * 多通道由调用方按通道平面循环调用。单平面的元素数不能超过 UINT32_MAX；
 * 非法尺寸、步幅或空指针会直接返回，保留输出缓冲原值。
 *
 * @param[in] input 输入 UINT8，长度 in_row * in_col
 * @param[in] in_row 输入行数
 * @param[in] in_col 输入列数
 * @param[out] output 输出 UINT8
 * @param[in] k_row 核高
 * @param[in] k_col 核宽
 * @param[in] stride 步幅
 * @return 无返回值。空指针或非法参数使调用直接返回。
 */
void maxpool2d_u8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint8_t *output,
                  uint32_t k_row, uint32_t k_col, uint32_t stride);

/**
 * @brief UINT8 最大池化统一入口（一维或二维自动分派）
 *
 * 当 in_row==1 且 k_row==1 时走一维优化算法，否则走二维通用算法。
 * 量化函数单调，max(quantize(a), quantize(b)) == quantize(max(a,b))，
 * 因此可直接比较编码，结果与先池化再量化一致。
 *
 * @param[in] input 输入 UINT8，单通道平面
 * @param[in] in_row 输入行数（一维时为 1）
 * @param[in] in_col 输入列数
 * @param[out] output 输出 UINT8，单通道平面
 * @param[in] k_row 核高（一维时为 1）
 * @param[in] k_col 核宽
 * @param[in] stride 步幅
 * @return 无返回值。空指针或非法参数使调用直接返回。
 */
void maxpool_u8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint8_t *output,
                uint32_t k_row, uint32_t k_col, uint32_t stride);

/**
 * @brief INT8 全连接层：UINT8 输入 -> FP32 输出（不做输出量化）
 *
 * 计算流程：
 *   1) 整数域累加：acc += w_q * (in_q - zp)，INT32 累加
 *   2) 反量化：output = acc * (weights_scale * in_act_scale) + bias
 *
 * @param[in] input 输入 UINT8，长度 in_size
 * @param[in] in_size 输入维度，>0
 * @param[in] weights INT8 权重，布局 [out_size][in_size]
 * @param[in] weights_scale 各输出的权重量化步长，长度 out_size
 * @param[in] bias float 偏置，长度 out_size
 * @param[in] out_size 输出维度，>0
 * @param[in] in_act_scale 输入激活量化步长
 * @param[in] in_act_zp 输入激活零点
 * @param[out] output 与输入及权重分离的 FP32 数组，长度 out_size。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int linear_int8(const uint8_t *input, uint32_t in_size, const int8_t *weights,
                const float *weights_scale, const float *bias, uint32_t out_size,
                float in_act_scale, int in_act_zp, float *output);

/**
 * @brief FP32 全连接层（线性层）
 *
 * output = weights * input + bias。内部对输出行做 4 行分块累加（多独立累加器），
 * 以打破乘加链依赖、便于编译器向量化；累加顺序与朴素实现一致。
 *
 * @param[in] inp 连续输入，至少 linear_config->inp_size 个 float。
 * @param[in] linear_config 全连接配置
 * @param[out] output 至少 linear_config->fea_size 个 float，与各输入、描述符分离。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION。尺寸无效或结果非有限时
 *         返回 CNN_DATA_EXCEPTION，输出可能已有部分行写入。
 */
int linear_layer(float *inp, linear_param_t *linear_config, float *output);

/**
 * @brief FP32 最大池化（通用一维或二维，任意核大小与步幅）
 *
 * 输入和池化核均为单行时沿列滑动，其他情况沿行列滑动。只支持不补零的池化。
 * 支持原地计算（input_feat->data == output_feat->data）。每次先读完整个窗口，再按下标
 * 递增的顺序写入结果，因此任意正步幅都不会覆盖后续窗口要读取的值。
 *
 * @param[in] input_feat 输入特征图
 * @param[in] param 池化配置（row/col/stride/pad=0）
 * @param[out] output_feat 调用方提供至少 channel * out_row * out_col 个 float，
 *                         成功后写回输出形状。可与 input_feat 使用相同的描述符和数据。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int maxpool(conv2d_data_t *input_feat, max_pool_config_t *param, conv2d_data_t *output_feat);

/**
 * @brief 线性层 DSP 加速入口
 *
 * 采用 linear_layer 的四行分块计算，各后端的数值和缓冲区约定相同。
 *
 * @param[in] inp 输入 float
 * @param[in] linear_config 全连接配置
 * @param[out] output 输出 float
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION，详见 linear_layer。
 */
int linear_layer_dsp(float *inp, linear_param_t *linear_config, float *output);

/**
 * @brief Sigmoid 激活（原地计算）
 *
 * y = 1 / (1 + exp(-x))
 *
 * @param[in,out] values 原地更新的浮点元素数组；NULL 时直接返回。
 * @param[in] size 长度
 * @return 无返回值。values 为 NULL 时直接返回。
 */
void sigmoid(float *values, uint32_t size);

/** @brief 原地计算 FP32 绝对值，负零变为正零。
 * @param[in,out] values 连续元素数组，NULL 时直接返回。
 * @param[in] size 元素数。
 */
void cnn_abs_f32(float *values, uint32_t size);

/** @brief 原地计算 FP32 SiLU，即 x × sigmoid(x)。
 * @param[in,out] values 连续元素数组，NULL 时直接返回。
 * @param[in] size 元素数。
 */
void cnn_silu_f32(float *values, uint32_t size);

/** @brief 原地计算分段线性门函数 Hardsigmoid，输出范围为 [0, 1]。
 * @param[in,out] values 连续浮点数组，NULL 时直接返回。
 * @param[in] size 元素数，可为零。
 */
void cnn_hardsigmoid_f32(float *values, uint32_t size);

/** @brief 原地计算 Hardswish，即 x × Hardsigmoid(x)。
 * @param[in,out] values 连续浮点数组，NULL 时直接返回。
 * @param[in] size 元素数，可为零。
 */
void cnn_hardswish_f32(float *values, uint32_t size);

/** @brief 原地计算带负半轴斜率的 ReLU。
 * @param[in,out] values 连续浮点数组，参数无效时保持原值。
 * @param[in] size 元素数，可为零。
 * @param[in] negative_slope 有限斜率，乘积需在单精度可表示范围内。
 * @return CNN_NORMAL 表示成功，空指针返回 CNN_POINTER_NULL，非法斜率返回 CNN_DATA_EXCEPTION。
 */
int32_t cnn_leaky_relu_f32(float *values, uint32_t size, float negative_slope);

/** @brief 对应 PyTorch GELU 的 approximate 选项。 */
typedef enum cnn_gelu_mode { CNN_GELU_ERF = 0, CNN_GELU_TANH = 1 } cnn_gelu_mode_t;

/** @brief 原地计算 GELU，使用与训练模型相同的公式。
 * @param[in,out] values 连续浮点数组，参数无效时保持原值。
 * @param[in] size 元素数，可为零。
 * @param[in] mode CNN_GELU_ERF 或 CNN_GELU_TANH。
 * @return CNN_NORMAL 表示成功，空指针返回 CNN_POINTER_NULL，非法模式返回 CNN_DATA_EXCEPTION。
 */
int32_t cnn_gelu_f32(float *values, uint32_t size, cnn_gelu_mode_t mode);

/** @brief 原地计算 Softplus。beta × x 大于 threshold 时使用线性分支。
 * @param[in,out] values 连续浮点数组，参数无效时保持原值。
 * @param[in] size 元素数，可为零。
 * @param[in] beta 有限正数，输出需在单精度可表示范围内。
 * @param[in] threshold 有限的线性切换阈值。
 * @return CNN_NORMAL 表示成功，空指针返回 CNN_POINTER_NULL，非法参数返回 CNN_DATA_EXCEPTION。
 */
int32_t cnn_softplus_f32(float *values, uint32_t size, float beta, float threshold);

/** @brief 原地计算对称 INT8 绝对值，-128 饱和到 127，输入和输出步长相同。
 * @param[in,out] codes 零点为 0 的有符号编码，NULL 时直接返回。
 * @param[in] size 元素数。
 */
void cnn_abs_s8(int8_t *codes, uint32_t size);

/** @brief 固定步长的 SiLU 输出编码表，下标为输入编码加 128。 */
typedef struct cnn_silu_s8_table {
    int8_t codes[256];
} cnn_silu_s8_table_t;

/** @brief 为固定步长准备 SiLU 表，可在推理前一次生成并供多个缓冲区共享。
 * @param[in] scale 输入和输出共用的有限正 FP32 步长，零点均为 0。
 * @param[out] table 保存每个 q 对应的最近整数 round(q × sigmoid(scale × q))。
 * @return CNN_NORMAL 表示成功；空指针或无效步长分别返回 CNN_POINTER_NULL、CNN_DATA_EXCEPTION。
 */
int32_t cnn_prepare_silu_s8(float scale, cnn_silu_s8_table_t *table);

/** @brief 使用已准备好的表原地计算 INT8 SiLU。
 * @param[in,out] codes 连续有符号编码数组，必须与 table 的存储区分离。
 * @param[in] size 元素数，非空缓冲区允许长度为零。
 * @param[in] table 与输入步长匹配的只读表。
 * @return CNN_NORMAL 表示成功；空指针或重叠缓冲区分别返回 CNN_POINTER_NULL、CNN_DATA_EXCEPTION。
 */
int32_t cnn_silu_s8(int8_t *codes, uint32_t size, const cnn_silu_s8_table_t *table);

/**
 * @brief 将每个通道的时间均值紧凑写回原数组的前 channels 项。
 * @param[in,out] values 连续 [channels][width] 浮点特征；所有元素须有限。
 * @param[in] channels 通道数。
 * @param[in] width 每通道的采样数。
 * @param[in] capacity values 可用的 float 元素数。
 * @return CNN_NORMAL 或 CNN_DATA_EXCEPTION。尺寸、容量或输入值非法时保持原数组。
 */
int32_t cnn_global_avgpool1d_f32(float *values, uint32_t channels, uint32_t width, size_t capacity);

/**
 * @brief 对各通道的 UINT8 编码取均值，用就近舍入（中点取偶数）写回原数组开头。
 * @param[in,out] values 连续 [channels][width] 编码。前 channels 项接收结果，
 *                       沿用输入的量化步长和零点。
 * @param[in] channels 通道数。
 * @param[in] width 每通道的采样数。
 * @param[in] capacity values 可用的字节数。
 * @return CNN_NORMAL 或 CNN_DATA_EXCEPTION。非法尺寸或容量保持原数组。
 */
int32_t cnn_global_avgpool1d_u8(uint8_t *values, uint32_t channels, uint32_t width,
                                size_t capacity);

/** @brief 在编译时标识一维 ECA 接口可用。 */
#define CNN_HAS_ECA1D 1

/** @brief ECA 几何及只读通道核。1..9 个有限 FP32 核元素、奇数宽、无偏置、两侧补零。 */
typedef struct cnn_eca1d_params {
    const float *kernel;
    uint32_t channels;
    uint32_t width;
    uint32_t kernel_size;
} cnn_eca1d_params_t;

/** @brief 调用方提供的 FP32 工作区，capacity 按 float 个数计，至少每通道一项。 */
typedef struct cnn_eca1d_workspace {
    float *data;
    size_t capacity;
} cnn_eca1d_workspace_t;

/**
 * @brief 使用 ECA 通道注意力逐通道缩放浮点特征，原地输出。
 * @param[in,out] data 连续 [通道][时间] 数组，须与 params、核、工作区分离。
 * @param[in] capacity data 可用的 float 元素数。
 * @param[in] params 通道数、时间宽度及跨通道互相关核，核宽为不超过 9 的正奇数。
 * @param[in] workspace 独立的 float 暂存区，至少每通道一项；调用后其内容不定。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。尺寸、对齐、重叠或非有限
 *         数值出错时 data 保持原值。
 */
int32_t cnn_eca1d_f32(float *data, size_t capacity, const cnn_eca1d_params_t *params,
                      cnn_eca1d_workspace_t workspace);

/**
 * @brief 按各通道的实数均值计算 ECA 门值，在相同量化步长和零点下原地输出。
 * @param[in,out] data 连续 [通道][时间] 的 UINT8 编码，须与 params、核、工作区分离。
 * @param[in] capacity data 可用的字节数。
 * @param[in] params 通道数、时间宽度和有限的跨通道卷积核。
 * @param[in] activation 有限的正量化步长和 [0,255] 零点。
 * @param[in] workspace 独立的 float 工作区，至少每通道一项，调用后内容不定。
 * @return CNN_NORMAL、CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。失败时 data 保持原值。
 *         输出编码为 zp + round_even((原编码 - zp) * 门值)。
 */
int32_t cnn_eca1d_u8(uint8_t *data, size_t capacity, const cnn_eca1d_params_t *params,
                     quant_param_t activation, cnn_eca1d_workspace_t workspace);

#ifdef __cplusplus
}
#endif

#endif // AI_BASEON_C_CNN_H_
