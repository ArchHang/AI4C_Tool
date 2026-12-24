/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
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

#include "nn_platform.h"
#include "nn_status.h"

/* 权重和入口必须同时选择。带点积扩展、严格标量或按体积优化时保留行主序。 */
#if NN_HAS_NEON && defined(__aarch64__) && !defined(__OPTIMIZE_SIZE__)                           \
    && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__                     \
    && (!defined(__ARM_FEATURE_DOTPROD) || !__ARM_FEATURE_DOTPROD)                              \
    && (!defined(NN_USE_NEON_PATCH) || NN_USE_NEON_PATCH)
#define CNN_HAS_POOL5_INTERLEAVED 1
#else
#define CNN_HAS_POOL5_INTERLEAVED 0
#endif /* NN_HAS_NEON */

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/**
 * @brief 卷积层输入/输出特征图
 *
 * data 指向连续内存，布局为 [channel][row][col]，
 * 容量至少 channel * row * col 个 float。
 * 一维特征（如 2048 点 FFT 幅度谱）表示为 row=1、col=长度。
 */
typedef struct conv2d_data {
    uint32_t row;     /*!< 高；一维特征恒为 1 */
    uint32_t col;     /*!< 宽（一维特征的长度） */
    uint32_t channel; /*!< 通道数 */
    float *data;      /*!< 单个样本的 CHW 连续数组 */
} conv2d_data_t;

/**
 * @brief 卷积层权重（卷积核）
 *
 * data 布局为 [filter_num][channel][row][col]，
 * 容量 filter_num * channel * row * col 个 float。
 * 一维卷积表示为 row=1、col=核宽。
 */
typedef struct conv2d_filter {
    uint32_t row;        /*!< 核高（一维为 1） */
    uint32_t col;        /*!< 核宽 */
    uint32_t channel;    /*!< 输入通道数（必须等于特征图通道数） */
    uint32_t filter_num; /*!< 输出通道数 */
    float *data;         /*!< 权重数据 */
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
    uint32_t size; /*!< 参数长度，必须等于 filter_num */
    float *mean;   /*!< 运行均值（running_mean），长度 size */
    float *var;    /*!< 运行方差（running_var），长度 size */
    float *gamma;  /*!< 缩放系数（weight），长度 size */
    float *beta;   /*!< 平移量（bias），长度 size */
} batch_norm2d_t;

/**
 * @brief 卷积层配置，包括卷积核、批归一化参数、滑动步幅和补零宽度。
 *
 * 卷积时将越界位置视为零，无需复制输入或另设补零缓冲区。
 * 一维信号只在左右补零，二维输入在四边等宽补零。
 */
typedef struct conv2d_config {
    uint32_t stride;         /*!< 步幅，至少为 1 */
    uint32_t pad;            /*!< 每侧补零宽度（行列相同，>=0） */
    conv2d_filter_t *filter; /*!< 卷积核 */
    batch_norm2d_t *bn;      /*!< BN 参数 */
} conv2d_config_t;

/**
 * @brief 全连接层（线性层）配置
 *
 * weight 布局为 [fea_size][inp_size]，bias 长度为 fea_size。
 */
typedef struct linear_param {
    uint32_t inp_size; /*!< 输入维度 */
    uint32_t fea_size; /*!< 输出维度 */
    float *weight;     /*!< 权重，[fea_size][inp_size] */
    float *bias;       /*!< 偏置，长度 fea_size */
} linear_param_t;

/**
 * @brief 最大池化配置
 *
 * 当前仅支持 pad=0（不补零）。
 * 一维池化表示为 row=1、col=核宽。
 */
typedef struct max_pool_config {
    uint32_t row;    /*!< 池化核高 */
    uint32_t col;    /*!< 池化核宽 */
    uint32_t stride; /*!< 步幅，至少为 1 */
    uint32_t pad;    /*!< 补零，当前仅支持 0 */
} max_pool_config_t;

/** @brief 已折叠的一维卷积，权重按 [输出通道][输入通道][核位置] 排列。 */
typedef struct conv1d_folded_filter {
    uint32_t kernel;          /*!< 核宽，按输入元素计。 */
    uint32_t input_channels;  /*!< 输入通道数。 */
    uint32_t output_channels; /*!< 输出通道数。 */
    const float *weights;     /*!< 折叠后的权重，按输出通道、输入通道和核列排列。 */
    const float *bias;        /*!< 每个输出通道一个偏置。 */
} conv1d_folded_filter_t;

/* 量化张量、权重和工作区 */

/**
 * @brief UINT8 激活量化参数（非对称量化域）
 *
 * scale 为量化步长（>0），zp 为零点（量化域中对应浮点 0 的值，[0,255]）。
 * zp == 0 时无需在点积中减去输入零点。
 */
typedef struct quant_param {
    float scale; /*!< 量化步长，>0 */
    int zp;      /*!< 零点，范围 [0, 255] */
} quant_param_t;

/**
 * @brief INT8 推理使用的量化特征图，激活值按 UINT8 编码。
 *
 * 布局与 conv2d_data_t 相同。数组按 [channel][row][col] 连续存放，
 * 至少容纳 channel * row * col 个字节。一维特征的 row 为 1。
 */
typedef struct conv2d_data_i8 {
    uint32_t row;     /*!< 高；一维特征恒为 1 */
    uint32_t col;     /*!< 宽（一维特征的长度） */
    uint32_t channel; /*!< 通道数 */
    uint8_t *data;    /*!< 单个样本的 CHW 连续数组 */
} conv2d_data_i8_t;

/**
 * @brief INT8 卷积核及每个输出通道的权重量化步长和偏置。
 *
 * data 按 [filter_num][channel][row][col] 连续存放。
 * scale 和 bias 各含 filter_num 个浮点数。若模型含批归一化，导出时将其合入权重和偏置。
 */
typedef struct conv2d_filter_i8 {
    uint32_t row;        /*!< 核高（一维为 1） */
    uint32_t col;        /*!< 核宽 */
    uint32_t channel;    /*!< 输入通道数（必须等于特征图通道数） */
    uint32_t filter_num; /*!< 输出通道数 */
    const int8_t *data;  /*!< INT8 权重 */
    const float *scale;  /*!< 各输出通道的权重量化步长，长度 filter_num */
    const float *bias;   /*!< BN 折叠后的偏置，长度 filter_num */
} conv2d_filter_i8_t;

/**
 * @brief INT8 卷积配置（量化参数内嵌，自动分派内核）
 *
 * 输入和卷积核均为单行时按一维信号处理，其余情况按二维输入处理。
 * 静态模式读取预先校准的输出量化参数。动态模式根据本次输入计算输出量化步长，
 * 并将输出零点设为 0。写回的参数可以直接作为下一层的输入量化参数。
 */
typedef struct conv2d_config_i8 {
    uint32_t stride;                  /*!< 步幅，至少为 1 */
    uint32_t pad;                     /*!< 每侧补零宽度（无需另设缓冲区） */
    const conv2d_filter_i8_t *filter; /*!< 卷积核 */
    quant_param_t in_act;             /*!< 输入激活量化参数 */
    int dynamic;                      /*!< 0=静态量化；1=动态量化（无需校准） */
    quant_param_t *out_act;           /*!< 静态模式读取尺度和零点，动态模式写回两者。 */
} conv2d_config_i8_t;

/** @brief 动态池化卷积的预展开权重和工作区；两项容量均以字节计。 */
typedef struct conv2d_packed_context {
    const int16_t *weights; /*!< 只读预展开权重；生命周期覆盖推理调用。 */
    size_t weights_size;    /*!< weights 容量，字节。 */
    int32_t *scratch;       /*!< 可在层间复用的池化后 INT32 累加值。 */
    size_t scratch_size;    /*!< scratch 容量，字节。 */
} conv2d_packed_context_t;

/** @brief 每输出行一对 Q28 系数，偏置已包含输出零点。 */
typedef struct cnn_requant_q28 {
    int64_t multiplier; /*!< 每单位点积对应的输出码增量，含 28 位小数。 */
    int64_t bias;       /*!< 与倍率同为 Q28 的偏置，已折入零点。 */
} cnn_requant_q28_t;

/** @brief 静态卷积的逐行校准系数，以及可选的只读预展开权重。 */
typedef struct cnn_static_conv_params {
    const cnn_requant_q28_t *coefficients; /*!< 按输出通道排列的重定标系数。 */
    size_t rows;                           /*!< 系数对数，须与滤波器数相同。 */
    const int16_t *packed_weights;         /*!< NULL 或由 conv2d_int8_pack_weights 初始化。 */
    size_t packed_bytes;                   /*!< 打包缓冲区长度，单位为字节。 */
} cnn_static_conv_params_t;

/**
 * @brief INT8 全连接配置
 *
 * weight 按 [fea_size][inp_size] 存放 INT8 权重。每个输出对应一个权重量化步长和偏置，
 * 因此 scale 和 bias 均包含 fea_size 个浮点数。
 */
typedef struct linear_param_i8 {
    uint32_t inp_size;    /*!< 输入维度 */
    uint32_t fea_size;    /*!< 输出维度 */
    const int8_t *weight; /*!< INT8 权重，[fea_size][inp_size] */
    const float *scale;   /*!< 各输出的权重量化步长，长度 fea_size */
    const float *bias;    /*!< float 偏置，长度 fea_size */
} linear_param_i8_t;

/** @brief 对应 PyTorch GELU 的 approximate 选项。 */
typedef enum cnn_gelu_mode {
    CNN_GELU_ERF = 0, /*!< 按高斯误差函数定义计算。 */
    CNN_GELU_TANH = 1 /*!< 按双曲正切近似计算。 */
} cnn_gelu_mode_t;

/** @brief 固定步长的 SiLU 输出编码表，下标为输入编码加 128。 */
typedef struct cnn_silu_s8_table {
    int8_t codes[256]; /*!< 按输入码从 -128 到 127 排列的输出码。 */
} cnn_silu_s8_table_t;

/** @brief ECA 几何及只读通道核。1..9 个有限 FP32 核元素、奇数宽、无偏置、两侧补零。 */
typedef struct cnn_eca1d_params {
    const float *kernel;  /*!< 沿通道方向滑动的有限浮点权重。 */
    uint32_t channels;    /*!< 通道数，至少为 1。 */
    uint32_t width;       /*!< 每通道的元素数，至少为 1。 */
    uint32_t kernel_size; /*!< 核宽，取 1 到 9 之间的奇数。 */
} cnn_eca1d_params_t;

/** @brief 调用方提供的 FP32 工作区，capacity 按 float 个数计，至少每通道一项。 */
typedef struct cnn_eca1d_workspace {
    float *data;     /*!< 通道均值与门值共用的缓冲区。 */
    size_t capacity; /*!< 可写 float 个数，至少等于通道数。 */
} cnn_eca1d_workspace_t;

/** @brief 在编译时标识一维 ECA 接口可用。 */
#define CNN_HAS_ECA1D 1

/* 浮点卷积与输出尺寸 */
uint32_t cal_conv_out_len(uint32_t raw_len, uint32_t pad_len, uint32_t filter_len, uint32_t stride);
int conv2d_bn_no_bias(conv2d_data_t *input, conv2d_config_t *config, conv2d_data_t *output);
int32_t conv1d_fp32_relu_maxpool2(const conv2d_data_t *input, const conv1d_folded_filter_t *filter,
                                  conv2d_data_t *output, size_t output_capacity);

/* 量化卷积与工作区查询 */
int conv2d_int8_run(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                    conv2d_data_i8_t *output);
size_t conv2d_int8_get_scratch_size(const conv2d_data_i8_t *input,
                                    const conv2d_config_i8_t *config);
int32_t conv2d_int8_run_with_scratch(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                     int32_t *scratch, size_t scratch_size);
size_t conv2d_int8_maxpool2_get_scratch_size(const conv2d_data_i8_t *input,
                                             const conv2d_config_i8_t *config);
int32_t conv2d_int8_maxpool2_run_with_scratch(const conv2d_data_i8_t *input,
                                              const conv2d_config_i8_t *config,
                                              conv2d_data_i8_t *output, int32_t *scratch,
                                              size_t scratch_size);
int32_t conv2d_int8_maxpool2_run_static(const conv2d_data_i8_t *input,
                                        const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                        size_t output_capacity,
                                        const cnn_static_conv_params_t *params);

#if CNN_HAS_POOL5_INTERLEAVED
/**
 * @brief 静态五点卷积专用入口。权重按 [输出组][输入通道][核位置][组内四行] 存储。
 * @param[in] input 单行 CHW 输入，每通道至少 12 列。
 * @param[in] config 步幅一、无填充、输入输出零点均为零，输出通道数是四的倍数。
 * @param[out] output 与输入及配置分离的池化结果。
 * @param[in] output_capacity 可写字节数。
 * @param[in] params 逐通道定点系数，不接受额外的半字权重缓存。
 * @return 与 conv2d_int8_maxpool2_run_static 相同。调用方负责保证权重顺序。
 */
int32_t conv2d_int8_maxpool2_run_interleaved(const conv2d_data_i8_t *input,
                                             const conv2d_config_i8_t *config,
                                             conv2d_data_i8_t *output, size_t output_capacity,
                                             const cnn_static_conv_params_t *params);
#endif /* CNN_HAS_POOL5_INTERLEAVED */

/* 权重打包与双窗口卷积 */
size_t conv2d_int8_packed_weights_size(const conv2d_filter_i8_t *filter);
int32_t conv2d_int8_pack_weights(const conv2d_filter_i8_t *filter, int16_t *output,
                                 size_t output_size);
int32_t conv2d_int8_maxpool2_run_packed(const conv2d_data_i8_t *input,
                                        const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                        const conv2d_packed_context_t *context);

/* 池化与通道注意力 */
int maxpool(conv2d_data_t *input, max_pool_config_t *param, conv2d_data_t *output);
int maxpool_u8_run(const conv2d_data_i8_t *input, const max_pool_config_t *param,
                   conv2d_data_i8_t *output);
int32_t cnn_global_avgpool1d_f32(float *values, uint32_t channels, uint32_t width, size_t capacity);
int32_t cnn_global_avgpool1d_u8(uint8_t *values, uint32_t channels, uint32_t width,
                                size_t capacity);
int32_t cnn_eca1d_f32(float *data, size_t capacity, const cnn_eca1d_params_t *params,
                      cnn_eca1d_workspace_t workspace);
int32_t cnn_eca1d_u8(uint8_t *data, size_t capacity, const cnn_eca1d_params_t *params,
                     quant_param_t activation, cnn_eca1d_workspace_t workspace);

/* 量化与全连接 */
void quantize_u8_run(const float *input, uint32_t element_count, const quant_param_t *quant,
                     uint8_t *output);
int linear_layer(float *input, linear_param_t *linear_config, float *output);
int linear_layer_dsp(float *input, linear_param_t *linear_config, float *output);
int linear_int8_run(const uint8_t *input, const linear_param_i8_t *config,
                    const quant_param_t *quant, float *output);
int32_t linear_int8_q28(const uint8_t *input, uint32_t columns, const int8_t *weights,
                        const cnn_requant_q28_t *coefficients, uint32_t rows, uint8_t *output);

/* 激活与分类结果 */
int leaky_relu(float negative_slope, float *input, uint32_t input_count, float *output);
void sigmoid(float *values, uint32_t element_count);
void cnn_abs_f32(float *values, uint32_t element_count);
void cnn_silu_f32(float *values, uint32_t element_count);
void cnn_hardsigmoid_f32(float *values, uint32_t element_count);
void cnn_hardswish_f32(float *values, uint32_t element_count);
int32_t cnn_leaky_relu_f32(float *values, uint32_t element_count, float negative_slope);
int32_t cnn_gelu_f32(float *values, uint32_t element_count, cnn_gelu_mode_t mode);
int32_t cnn_softplus_f32(float *values, uint32_t element_count, float beta, float threshold);
void cnn_abs_s8(int8_t *codes, uint32_t element_count);
int32_t cnn_prepare_silu_s8(float scale, cnn_silu_s8_table_t *table);
int32_t cnn_silu_s8(int8_t *codes, uint32_t element_count, const cnn_silu_s8_table_t *table);
int softmax(const float *input, uint32_t element_count, float *output);
uint32_t argmax(const float *input, uint32_t element_count, float *max_value);

/* 独立参数接口，与上述描述符接口共用计算内核 */
void quantize_u8(const float *input, uint32_t element_count, float scale, int zp, uint8_t *output);
int conv1d_int8(const uint8_t *input, uint32_t in_col, uint32_t in_chan, const int8_t *weights,
                uint32_t kernel, uint32_t stride, uint32_t pad, uint32_t out_chan,
                const float *weights_scale, const float *bias, float in_act_scale, int in_act_zp,
                float out_act_scale, int out_act_zp, uint8_t *output);
int conv2d_int8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint32_t in_chan,
                const int8_t *weights, uint32_t k_row, uint32_t k_col, uint32_t stride,
                uint32_t pad, uint32_t out_chan, const float *weights_scale, const float *bias,
                float in_act_scale, int in_act_zp, float out_act_scale, int out_act_zp,
                uint8_t *output);
int conv1d_int8_dynamic(const uint8_t *input, uint32_t in_col, uint32_t in_chan,
                        const int8_t *weights, uint32_t kernel, uint32_t stride, uint32_t pad,
                        uint32_t out_chan, const float *weights_scale, const float *bias,
                        float in_act_scale, int in_act_zp, float *out_act_scale, uint8_t *output);
int conv2d_int8_dynamic(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint32_t in_chan,
                        const int8_t *weights, uint32_t k_row, uint32_t k_col, uint32_t stride,
                        uint32_t pad, uint32_t out_chan, const float *weights_scale,
                        const float *bias, float in_act_scale, int in_act_zp, float *out_act_scale,
                        uint8_t *output);
void maxpool1d_u8(const uint8_t *input, uint32_t element_count, uint8_t *output, uint32_t kernel,
                  uint32_t stride);
void maxpool2d_u8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint8_t *output,
                  uint32_t k_row, uint32_t k_col, uint32_t stride);
void maxpool_u8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint8_t *output,
                uint32_t k_row, uint32_t k_col, uint32_t stride);
int linear_int8(const uint8_t *input, uint32_t input_count, const int8_t *weights,
                const float *weights_scale, const float *bias, uint32_t output_count,
                float in_act_scale, int in_act_zp, float *output);

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* AI_BASEON_C_CNN_H_ */
