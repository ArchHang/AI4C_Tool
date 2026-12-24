/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file cnn.c
 * @brief 可移植 CNN 张量算子库实现（FP32 与 INT8 量化推理）
 *
 * 特征按 [通道][行][列] 连续排列。浮点卷积按通道、核行、核列的顺序累加；
 * INT8 卷积先求 int32 点积，再按输出通道重定标。动态量化可复用调用方的
 * 累加缓冲，省去第二遍卷积。静态 Q28 系数在模型导出时确定。
 *
 * 调用顺序见 conv2d_int8_run_with_scratch。这里负责形状、读写范围和执行路径选择。
 * kernels/nn_conv_window.h 实现通用点积，nn_conv_patch.h 负责 DSP 和 NEON 双窗口，
 * nn_conv_requant.h 统一处理定点舍入和饱和。三个文件都由本编译单元引入。
 */

#include "../include/ai_baseon_c/cnn.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "kernels/nn_affine_u8.h"
#include "kernels/nn_dot.h"
#include "kernels/nn_fir_f32.h"
#if NN_HAS_NEON && defined(__aarch64__) && !defined(__OPTIMIZE_SIZE__)
#define NN_F32_DOT_NEON 1
#define NN_F32_WINDOW_NEON 1
#endif /* NN_HAS_NEON */
#include "kernels/nn_f32_dot.h"
#include "kernels/nn_f32_window.h"
#include "kernels/nn_requant.h"
#include "kernels/nn_silu_s8.h"
#include "nn_math.h"
#include "quantization.h"

#include "cnn_validation.h"
#include "kernels/nn_conv_window.h"
#include "kernels/nn_conv_requant.h"
#include "kernels/nn_conv_patch.h"

/* 卷积与池化的私有描述符 */

/** @brief 浮点卷积在各输出通道间共享的只读参数和预计算步长。 */
typedef struct nn_conv_f32_context {
    const conv2d_data_t *input;    /*!< CHW 输入。 */
    const conv2d_config_t *config; /*!< 卷积及批归一化配置。 */
    uint32_t rows;                 /*!< 输出高度。 */
    uint32_t columns;              /*!< 输出宽度。 */
    uint32_t input_plane;          /*!< 每个输入通道的元素数。 */
    uint32_t kernel_plane;         /*!< 单个输入通道对应的核元素数。 */
    uint32_t weights_per_filter;   /*!< 每个输出通道的权重数。 */
#if !defined(__OPTIMIZE_SIZE__)
    bool use_blocks; /*!< 当前滤波器能否分块处理相邻输出列。 */
#endif               /* __OPTIMIZE_SIZE__ */
} nn_conv_f32_context_t;

/** @brief 固定核列沿输出行移动所需的几何参数。 */
typedef struct nn_conv_f32_scan {
    uint32_t input_width;  /*!< 输入行元素数。 */
    uint32_t output_width; /*!< 输出行元素数。 */
    uint32_t stride;       /*!< 相邻输出的输入列间距。 */
    uint32_t padding;      /*!< 输入行两端的补零列数。 */
} nn_conv_f32_scan_t;

/** @brief 卷积写入区。输出按元素计，暂存区按字节计。 */
typedef struct nn_conv_io {
    conv2d_data_i8_t *output; /*!< 可写输出描述符。 */
    size_t output_count;      /*!< 需写入的字节编码数。 */
    int32_t *scratch;         /*!< 可选的点积缓冲区。 */
    size_t scratch_size;      /*!< 暂存区容量，单位为字节。 */
} nn_conv_io_t;

/** @brief 在构造窗口前绑定预展开权重、量化配置和暂存区。 */
typedef struct nn_packed_conv {
    const conv2d_data_i8_t *input;          /*!< 一维输入特征图。 */
    const conv2d_config_i8_t *config;       /*!< 卷积核及激活量化参数。 */
    const nn_conv_shape_t *shape;           /*!< 经检查的卷积几何。 */
    const conv2d_packed_context_t *context; /*!< 打包权重与可复用的点积缓冲。 */
} nn_packed_conv_t;

/** @brief 两列窗口共用一块对齐的半字缓冲区。 */
typedef union nn_packed_windows {
    int16_t values[2][64]; /*!< 相邻两个窗口，每行最多 64 个半字。 */
    int32_t alignment;     /*!< 只保证字对齐，不通过此成员读取数据。 */
} nn_packed_windows_t;

/** @brief 单个池化通道的输入和输出几何。 */
typedef struct nn_pool_shape {
    uint32_t input_rows;   /*!< 输入高度。 */
    uint32_t input_cols;   /*!< 输入宽度。 */
    uint32_t input_plane;  /*!< 每个输入平面的元素数。 */
    uint32_t output_rows;  /*!< 输出高度。 */
    uint32_t output_cols;  /*!< 输出宽度。 */
    uint32_t output_plane; /*!< 每个输出平面的元素数。 */
    uint32_t group_count;  /*!< 独立处理的通道组数，合并全部通道时为 1。 */
    uint32_t pair_rows;    /*!< 每组 2×2 池化的输出行数，0 表示通用窗口。 */
} nn_pool_shape_t;

/* 批归一化使用与训练端相同的方差稳定项。 */
#define NN_BATCH_NORM_EPSILON (1e-5f)

/* 三种动态卷积共用此下限。全零输出仍要为下一层保留正的量化步长。 */
#define NN_CONV_MIN_RELU_SCALE 1e-9f

/* 通道注意力的原地处理边界 */
enum {
    NN_ECA_MAX_TAPS = 9u,     /*!< 只接受不超过九个系数的奇数宽通道核。 */
    NN_ECA_PENDING_SIZE = 8u, /*!< 必须为二的幂且大于最大核半径，才能延迟写回门值。 */
    NN_ECA_SHORT_ROW = 256u   /*!< 不超过此长度的浮点行优先用单精度累加。 */
};

/* 私有函数声明 */

/* 浮点卷积的尺寸校验与行内滑窗 */
static int32_t nn_conv_f32_validate(const conv2d_data_t *input, const conv2d_config_t *config,
                                    const conv2d_data_t *output, nn_conv_f32_context_t *geometry);
static inline void nn_conv_f32_add_tap(const float *restrict input, float weight, uint32_t tap,
                                       const nn_conv_f32_scan_t *scan, float *restrict output);
#if !defined(__OPTIMIZE_SIZE__)
static bool nn_conv_f32_can_use_blocks(const nn_conv_f32_context_t *geometry, const float *weights);

static void nn_conv_f32_block_row(const nn_conv_f32_context_t *geometry, const float *weights,
                                  int32_t y, float *output);
#endif /* __OPTIMIZE_SIZE__ */
static void nn_conv_f32_row(const nn_conv_f32_context_t *geometry, const float *weights,
                            int32_t origin_row, float *output);

/* 动态卷积的缓冲区、峰值与重定标 */
static int32_t nn_conv_check_buffers(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                                     const nn_conv_io_t *io);
static int32_t nn_conv_collect(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                               const nn_conv_shape_t *shape, int32_t *scratch, float *maximum);
static void nn_conv_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                           const nn_conv_shape_t *shape, const int32_t *scratch, uint8_t *output);
static int32_t nn_conv_pool2_validate(const conv2d_data_i8_t *input,
                                      const conv2d_config_i8_t *config, nn_conv_shape_t *shape);
static int32_t nn_conv_pool2_collect(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                                     int32_t *scratch, float *maximum);
static void nn_conv_pool2_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                 const nn_conv_shape_t *shape, const int32_t *scratch,
                                 uint8_t *output);

/* 静态定点系数与池化输出 */
static bool nn_q28_rows_are_valid(const cnn_requant_q28_t *coefficients, uint32_t rows,
                                  uint32_t columns);
static bool nn_static_weights_are_valid(const cnn_static_conv_params_t *params,
                                        const conv2d_filter_i8_t *filter,
                                        const nn_memory_span_t *writes);
static void nn_q28_pool_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                               const nn_conv_shape_t *shape, const cnn_requant_q28_t *coefficients,
                               uint8_t *output);
static void nn_q28_packed_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                 const nn_conv_shape_t *shape,
                                 const cnn_static_conv_params_t *params, uint8_t *output);

/* 预展开权重的地址检查和窗口复用 */
static int32_t nn_packed_validate_metadata(const conv2d_data_i8_t *input,
                                           const conv2d_config_i8_t *config,
                                           const conv2d_data_i8_t *output,
                                           const conv2d_packed_context_t *context);
static int32_t nn_packed_validate_buffers(const nn_packed_conv_t *conv,
                                          const conv2d_data_i8_t *output);
static void nn_packed_patch_fill(const nn_packed_conv_t *conv, uint32_t col,
                                 int16_t patches[2][64]);
static void nn_packed_patch_pair(const int16_t patches[2][64], const int16_t *const weights[2],
                                 uint32_t packed_count, int32_t sums[4]);
static int32_t nn_packed_patch_collect(const nn_packed_conv_t *conv, float *maximum);

/* 最大池化的平面与行处理 */
static inline bool nn_pool_shape_is_valid(nn_pool_shape_t *shape, const max_pool_config_t *param,
                                          uint32_t channels, uint32_t element_limit);
static void nn_maxpool_row_u8(const uint8_t *input, uint32_t count, const max_pool_config_t *param,
                              uint8_t *output);
static void nn_maxpool2x2_u8(const uint8_t *input, uint32_t input_cols, uint32_t rows,
                             uint32_t cols, uint8_t *output);
static void nn_maxpool_group_u8(const uint8_t *input, const nn_pool_shape_t *shape,
                                const max_pool_config_t *param, uint8_t *output);
static void nn_maxpool2x2_f32(const float *input, uint32_t input_cols, uint32_t rows, uint32_t cols,
                              float *output);
static void nn_maxpool_group_f32(const float *input, const nn_pool_shape_t *shape,
                                 const max_pool_config_t *param, float *output);

/* 全局均值与通道门控 */
static float nn_finite_row_mean(const float *row, uint32_t width);
static int32_t nn_eca_validate(const void *data, size_t capacity, size_t element_size,
                               const cnn_eca1d_params_t *params, cnn_eca1d_workspace_t workspace);
static int32_t nn_eca_prepare_gates(float *means, const cnn_eca1d_params_t *params);
static float nn_eca_centered_sum(const uint8_t *row, uint32_t width, int32_t zero_point);

/* 公开接口 · 浮点卷积与输出尺寸 */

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
uint32_t cal_conv_out_len(uint32_t raw_len, uint32_t pad_len, uint32_t filter_len, uint32_t stride)
{
    if (raw_len == 0u || filter_len == 0u || stride == 0u || pad_len > (UINT32_MAX - raw_len) / 2u
        || filter_len > raw_len + 2u * pad_len) {
        return 0u;
    }

    const uint32_t extent = (raw_len + 2u * pad_len - filter_len) / stride;

    return extent == UINT32_MAX ? 0u : extent + 1u;
}

/**
 * @brief 计算不带卷积偏置的 FP32 卷积，并对输出做批归一化。
 *
 * 支持一维和二维卷积，可补零，步幅至少为 1。每个输出通道只计算一次
 * 批归一化的缩放系数和平移量。卷积按输入通道、核行、核列的顺序累加。
 *
 * @param[in] input 输入特征图；一维时 row=1。
 * @param[in] config 卷积配置，包含步幅、填充、权重和必需的批归一化参数。
 * @param[out] output 输出特征图；data 由调用方提供，
 *                    容量至少 filter_num * out_row * out_col 个 float。描述符和输出数组
 *                    各自独占存储。BN 折叠溢出时，先前的输出通道可能已写入。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int conv2d_bn_no_bias(conv2d_data_t *input, conv2d_config_t *config, conv2d_data_t *output)
{
    nn_conv_f32_context_t geometry;
    const int32_t status = nn_conv_f32_validate(input, config, output, &geometry);

    if (status != CNN_NORMAL) {
        return status;
    }

    const batch_norm2d_t *bn = config->bn;
    const conv2d_filter_t *filter = config->filter;
    const bool is_1d = input->row == 1u && filter->row == 1u;

    /* 单行输入配单行卷积核时按一维信号处理，只在左右补零。 */
    const int32_t pad_rows = is_1d ? 0 : (int32_t)config->pad;

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        /* 把推理时的 BN 写成 scale * 卷积和 + shift。每个通道只需求一次平方根。 */
        const float scale = bn->gamma[channel] / sqrtf(bn->var[channel] + NN_BATCH_NORM_EPSILON);
        const float shift = bn->beta[channel] - bn->mean[channel] * scale;

        if (!isfinite(scale) || !isfinite(shift)) {
            return CNN_DATA_EXCEPTION;
        }

        const float *weights = filter->data + channel * geometry.weights_per_filter;
        float *plane = output->data + (size_t)channel * geometry.rows * geometry.columns;

        /* 一维卷积无补零且步幅为 1 时可连续扫描整行，其余情况逐行确定有效范围。 */
        if (is_1d && config->pad == 0u && config->stride == 1u) {
            const nn_fir_param_t fir = {
                input->col, geometry.columns, input->channel, filter->col, scale, shift};

            nn_fir_accumulate(input->data, weights, plane, &fir);
        } else {
#if !defined(__OPTIMIZE_SIZE__)
            geometry.use_blocks = nn_conv_f32_can_use_blocks(&geometry, weights);
#endif /* __OPTIMIZE_SIZE__ */

            for (uint32_t row = 0u; row < geometry.rows; row++) {
                float *result = plane + row * geometry.columns;
                const int32_t origin = (int32_t)(row * config->stride) - pad_rows;

                nn_conv_f32_row(&geometry, weights, origin, result);

                for (uint32_t col = 0u; col < geometry.columns; col++) {
                    result[col] = result[col] * scale + shift;
                }
            }
        }
    }

    output->row = geometry.rows;
    output->col = geometry.columns;
    output->channel = filter->filter_num;

    return CNN_NORMAL;
}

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
                                  conv2d_data_t *output, size_t output_capacity)
{
    if (input == NULL || filter == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)input % NN_ALIGN(conv2d_data_t) != 0u
        || (uintptr_t)filter % NN_ALIGN(conv1d_folded_filter_t) != 0u
        || (uintptr_t)output % NN_ALIGN(conv2d_data_t) != 0u
        || !nn_memory_span_is_valid((nn_memory_span_t){input, sizeof(*input)})
        || !nn_memory_span_is_valid((nn_memory_span_t){filter, sizeof(*filter)})
        || !nn_memory_span_is_valid((nn_memory_span_t){output, sizeof(*output)})) {
        return CNN_DATA_EXCEPTION;
    }

    if (input->data == NULL || filter->weights == NULL || filter->bias == NULL
        || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    if (input->row != 1u || input->channel != filter->input_channels || filter->kernel == 0u
        || filter->kernel >= input->col || (uintptr_t)input->data % NN_ALIGN(float) != 0u
        || (uintptr_t)filter->weights % NN_ALIGN(float) != 0u
        || (uintptr_t)filter->bias % NN_ALIGN(float) != 0u
        || (uintptr_t)output->data % NN_ALIGN(float) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    /* 池化只保留完整的两点窗口。后面只计算 2 * pooled 个卷积值，省去落单的末列。 */
    const uint32_t pooled = (input->col - filter->kernel + 1u) / 2u;
    uint32_t input_count, kernel_count, weight_count, output_count;

    if (!nn_shape_product_fits(input->col, input->channel, &input_count)
        || !nn_shape_product_fits(filter->kernel, input->channel, &kernel_count)
        || !nn_shape_product_fits(kernel_count, filter->output_channels, &weight_count)
        || !nn_shape_product_fits(pooled, filter->output_channels, &output_count)
        || input_count > (uint32_t)INT32_MAX / sizeof(float)
        || weight_count > (uint32_t)INT32_MAX / sizeof(float)
        || output_count > (uint32_t)INT32_MAX / sizeof(float) || output_count > output_capacity) {
        return CNN_DATA_EXCEPTION;
    }

    /* 先检查地址范围和所有偏置，避免写了部分通道后才发现错误。 */
    const nn_memory_span_t regions[] = {{output->data, output_count * sizeof(float)},
                                        {output, sizeof(*output)},
                                        {input->data, input_count * sizeof(float)},
                                        {filter->weights, weight_count * sizeof(float)},
                                        {filter->bias, filter->output_channels * sizeof(float)},
                                        {input, sizeof(*input)},
                                        {filter, sizeof(*filter)}};

    if (!nn_output_spans_are_valid(regions, sizeof(regions) / sizeof(regions[0]))) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t channel = 0u; channel < filter->output_channels; channel++) {
        if (!isfinite(filter->bias[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    /* 缩放已合入权重，各位置只需再加本通道的偏置。 */
    for (uint32_t channel = 0u; channel < filter->output_channels; channel++) {
        const nn_fir_param_t fir = {input->col,     pooled * 2u, input->channel,
                                    filter->kernel, 1.0f,        filter->bias[channel]};

        nn_folded_pool_channel(input->data, filter->weights + (size_t)channel * kernel_count,
                               output->data + (size_t)channel * pooled, &fir);
    }

    output->row = 1u;
    output->col = pooled;
    output->channel = filter->output_channels;

    return CNN_NORMAL;
}

/* 公开接口 · 量化卷积与工作区查询 */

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
                    conv2d_data_i8_t *output)
{
    return (int)conv2d_int8_run_with_scratch(input, config, output, NULL, 0u);
}

/**
 * @brief 查询动态卷积的可选累加缓冲字节数。
 *
 * 静态模式或非法配置返回 0；动态模式返回输出元素数乘 sizeof(int32_t)。
 * @param[in] input 单样本 CHW 输入特征。
 * @param[in] config 卷积配置，包含非空权重和量化参数。
 * @return 可复用的工作缓冲字节数，库内部不分配内存。
 */
size_t conv2d_int8_get_scratch_size(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config)
{
    nn_conv_shape_t shape;

    if (nn_conv_validate(input, config, &shape) != CNN_NORMAL || !config->dynamic) {
        return 0u;
    }

    return (size_t)shape.output_count * sizeof(int32_t);
}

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
                                     int32_t *scratch, size_t scratch_size)
{
    nn_conv_shape_t shape;
    int32_t status;

    if ((uintptr_t)output % NN_ALIGN(conv2d_data_i8_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (output == NULL || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    status = nn_conv_validate(input, config, &shape);
    if (status != CNN_NORMAL) {
        return status;
    }

    const nn_conv_io_t io = {output, shape.output_count, scratch, scratch_size};

    status = nn_conv_check_buffers(input, config, &shape, &io);
    if (status != CNN_NORMAL) {
        return status;
    }

    /* 调用方可以让 out_act 指向 in_act。先保存输入尺度和零点，避免写回后用错参数。 */
    const conv2d_config_i8_t config_snapshot = *config;

    config = &config_snapshot;
    if (config->dynamic) {
        float maximum;

        status = nn_conv_collect(input, config, &shape, scratch, &maximum);
        if (status != CNN_NORMAL) {
            return status;
        }

        /* ReLU 的输出范围从零开始。正峰值映射到最大输出码，负值在写出时归零。 */
        config->out_act->scale = fmaxf(maximum / 255.0f, NN_CONV_MIN_RELU_SCALE);
        config->out_act->zp = 0;

        if (maximum <= 0.0f) {
            memset(output->data, 0, shape.output_count);
        } else {
            nn_conv_output(input, config, &shape, scratch, output->data);
        }
    } else {
        nn_conv_output(input, config, &shape, NULL, output->data);
    }

    output->row = shape.output_row;
    output->col = shape.output_col;
    output->channel = config->filter->filter_num;

    return CNN_NORMAL;
}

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
                                             const conv2d_config_i8_t *config)
{
    nn_conv_shape_t shape;

    if (nn_conv_pool2_validate(input, config, &shape) != CNN_NORMAL) {
        return 0u;
    }

    return (size_t)(shape.output_col / 2u) * config->filter->filter_num * sizeof(int32_t);
}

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
                                              size_t scratch_size)
{
    nn_conv_shape_t shape;

    if ((uintptr_t)output % NN_ALIGN(conv2d_data_i8_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (output == NULL || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    int32_t status = nn_conv_pool2_validate(input, config, &shape);

    if (status != CNN_NORMAL) {
        return status;
    }

    const uint32_t output_col = shape.output_col / 2u;
    const size_t output_count = (size_t)output_col * config->filter->filter_num;
    const nn_conv_io_t io = {output, output_count, scratch, scratch_size};

    status = nn_conv_check_buffers(input, config, &shape, &io);
    if (status != CNN_NORMAL) {
        return status;
    }

    /* out_act 可以指向 in_act。先复制输入量化参数，避免第二遍误用输出量化步长。 */
    const conv2d_config_i8_t config_snapshot = *config;

    config = &config_snapshot;

    float maximum;

    status = nn_conv_pool2_collect(input, config, &shape, scratch, &maximum);
    if (status != CNN_NORMAL) {
        return status;
    }

    /* 定标使用池化前的峰值。每个窗口只需对较大的点积执行一次重定标。 */
    config->out_act->scale = fmaxf(maximum / 255.0f, NN_CONV_MIN_RELU_SCALE);
    config->out_act->zp = 0;

    if (maximum <= 0.0f) {
        memset(output->data, 0, output_count);
    } else {
        nn_conv_pool2_output(input, config, &shape, scratch, output->data);
    }

    output->row = 1u;
    output->col = output_col;
    output->channel = config->filter->filter_num;

    return CNN_NORMAL;
}

/**
 * @brief 两种权重顺序共用同一套尺寸、系数和内存检查，失败时不写输出。
 * @param[in] input 单行 UINT8 特征。
 * @param[in] config 卷积及量化配置。
 * @param[in] output 待检查的输出缓冲与描述符。
 * @param[in] output_capacity 可用字节数。
 * @param[in] params 逐通道系数和可选的展开权重。
 * @param[out] shape 已验证的卷积几何。
 * @return 成功为 CNN_NORMAL，失败返回对应参数错误。
 */
/* 两种 AArch64 权重顺序共用一份检查代码，避免重复展开地址区间检查。 */
#if CNN_HAS_POOL5_INTERLEAVED && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline))
#endif /* CNN_HAS_POOL5_INTERLEAVED */
static int32_t nn_static_pool_validate(const conv2d_data_i8_t *input,
                                       const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                       size_t output_capacity,
                                       const cnn_static_conv_params_t *params,
                                       nn_conv_shape_t *shape)
{
    if (output == NULL || input == NULL || params == NULL || config == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)input % NN_ALIGN(conv2d_data_i8_t) != 0u
        || (uintptr_t)output % NN_ALIGN(conv2d_data_i8_t) != 0u
        || (uintptr_t)params % NN_ALIGN(cnn_static_conv_params_t) != 0u
        || (uintptr_t)config % NN_ALIGN(conv2d_config_i8_t) != 0u
        || (uintptr_t)config->filter % NN_ALIGN(conv2d_filter_i8_t) != 0u
        || (uintptr_t)config->out_act % NN_ALIGN(quant_param_t) != 0u
        || (uintptr_t)params->coefficients % NN_ALIGN(cnn_requant_q28_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (output->data == NULL || params->coefficients == NULL) {
        return CNN_POINTER_NULL;
    }

    const int32_t status = nn_conv_validate_params(input, config, shape, false);

    if (status != CNN_NORMAL) {
        return status;
    }

    const conv2d_filter_i8_t *filter = config->filter;

    if (config->dynamic != 0 || config->out_act->zp != 0 || input->row != 1u || filter->row != 1u
        || config->stride != 1u || config->pad != 0u || shape->output_col < 2u
        || params->rows != filter->filter_num
        || params->rows > SIZE_MAX / sizeof(*params->coefficients)) {
        return CNN_DATA_EXCEPTION;
    }

    const uint32_t pooled = shape->output_col / 2u;
    const size_t output_count = (size_t)pooled * filter->filter_num;

    /* 前两项是本次写入的区域。先排除重叠并检查所有通道的系数，再写第一个输出。 */
    const nn_memory_span_t spans[] = {
        {output->data, output_count},
        {output, sizeof(*output)},
        {input, sizeof(*input)},
        {input->data, (size_t)shape->input_plane * input->channel},
        {config, sizeof(*config)},
        {config->out_act, sizeof(*config->out_act)},
        {filter, sizeof(*filter)},
        {filter->data, (size_t)shape->kernel_count * filter->filter_num},
        {params, sizeof(*params)},
        {params->coefficients, params->rows * sizeof(*params->coefficients)}};

    if (output_capacity < output_count
        || !nn_output_spans_are_valid(spans, sizeof(spans) / sizeof(spans[0]))
        || !nn_q28_rows_are_valid(params->coefficients, filter->filter_num, shape->kernel_count)
        || !nn_static_weights_are_valid(params, filter, spans)) {
        return CNN_DATA_EXCEPTION;
    }

    return CNN_NORMAL;
}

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
                                        const cnn_static_conv_params_t *params)
{
    nn_conv_shape_t shape;
    const int32_t status = nn_static_pool_validate(input, config, output, output_capacity, params,
                                                   &shape);

    if (status != CNN_NORMAL) {
        return status;
    }

    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled = shape.output_col / 2u;

    /* 优先使用预展开权重。原始权重按形状选择 NEON、DSP 或通用内核，舍入规则相同。 */
    if (params->packed_weights != NULL) {
        nn_q28_packed_output(input, config, &shape, params, output->data);
#if defined(NN_NEON_POOL_PATCH)
    } else if (filter->col == NN_POOL5_TAPS && pooled >= NN_POOL5_OUTPUTS
               && filter->filter_num % NN_POOL5_ROWS == 0u) {
        nn_neon_pool5(input, config, params->coefficients, output->data, false);
#endif /* NN_NEON_POOL_PATCH */
#if NN_HAS_ARM_DSP
    } else if (nn_conv_patch_is_eligible(input, config, &shape)) {
        const nn_conv_patch_context_t context = {input, config, &shape};

        nn_conv_patch_q28(&context, params->coefficients, output->data);
#endif /* NN_HAS_ARM_DSP */
    } else {
        nn_q28_pool_output(input, config, &shape, params->coefficients, output->data);
    }

    output->row = 1u;
    output->col = pooled;
    output->channel = filter->filter_num;

    return CNN_NORMAL;
}

#if CNN_HAS_POOL5_INTERLEAVED
/**
 * @brief 执行导出器固定为四行交错顺序的五点静态卷积，不允许回退到行主序内核。
 * @param[in] input 无需减零点的单行输入。
 * @param[in] config 五点卷积及交错权重。
 * @param[out] output 池化后输出及形状。
 * @param[in] output_capacity 可用字节数。
 * @param[in] params 已折叠零点修正的定点系数。
 * @return 成功为 CNN_NORMAL，权重布局条件不满足时返回 CNN_DATA_EXCEPTION。
 */
int32_t conv2d_int8_maxpool2_run_interleaved(const conv2d_data_i8_t *input,
                                             const conv2d_config_i8_t *config,
                                             conv2d_data_i8_t *output, size_t output_capacity,
                                             const cnn_static_conv_params_t *params)
{
    nn_conv_shape_t shape;
    const int32_t status = nn_static_pool_validate(input, config, output, output_capacity, params,
                                                   &shape);

    if (status != CNN_NORMAL) {
        return status;
    }

    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled = shape.output_col / 2u;

    if (filter->col != NN_POOL5_TAPS || filter->filter_num % NN_POOL5_ROWS != 0u
        || pooled < NN_POOL5_OUTPUTS || config->in_act.zp != 0 || params->packed_weights != NULL) {
        return CNN_DATA_EXCEPTION;
    }

    nn_neon_pool5(input, config, params->coefficients, output->data, true);
    output->row = 1u;
    output->col = pooled;
    output->channel = filter->filter_num;

    return CNN_NORMAL;
}
#endif /* CNN_HAS_POOL5_INTERLEAVED */

/* 公开接口 · 权重打包与双窗口卷积 */

/**
 * @brief 查询受支持卷积核预展开后的字节数，不分配内存。
 *
 * 仅支持 row=1、每输出通道 1..64 个权重、1..32 个输出通道。
 * @param[in] filter 原始卷积核；data 必须非空，scale/bias 不参与此查询。
 * @return 每通道补齐后的 int16_t 权重总字节数；非法或不支持时为 0。
 */
size_t conv2d_int8_packed_weights_size(const conv2d_filter_i8_t *filter)
{
    if (filter == NULL || (uintptr_t)filter % NN_ALIGN(conv2d_filter_i8_t) != 0u) {
        return 0u;
    }

    /* 这两个上限对应栈上的 64 项输入窗口和 32 项通道峰值数组。 */
    if (filter->data == NULL || filter->row != 1u || filter->col == 0u || filter->channel == 0u
        || filter->col > 64u || filter->channel > 64u / filter->col || filter->filter_num == 0u
        || filter->filter_num > 32u) {
        return 0u;
    }

    const uint32_t kernel_count = filter->col * filter->channel;

    return (size_t)((kernel_count + 3u) & ~3u) * filter->filter_num * sizeof(int16_t);
}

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
                                 size_t output_size)
{
    if (filter == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)filter % NN_ALIGN(conv2d_filter_i8_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (filter->data == NULL) {
        return CNN_POINTER_NULL;
    }

    const size_t required = conv2d_int8_packed_weights_size(filter);

    if (required == 0u || output_size < required || (uintptr_t)output % NN_ALIGN(int32_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    const uint32_t kernel_count = filter->col * filter->channel;
    const uint32_t packed_count = (kernel_count + 3u) & ~3u;
    const nn_memory_span_t destination = {output, required};
    const nn_memory_span_t sources[] = {{filter, sizeof(*filter)},
                                        {filter->data, (size_t)kernel_count * filter->filter_num},
                                        {filter->scale, (size_t)filter->filter_num * sizeof(float)},
                                        {filter->bias, (size_t)filter->filter_num * sizeof(float)}};

    if (!nn_memory_span_is_valid(destination)) {
        return CNN_DATA_EXCEPTION;
    }

    for (size_t index = 0u; index < sizeof(sources) / sizeof(sources[0]); index++) {
        if (sources[index].data != NULL
            && (!nn_memory_span_is_valid(sources[index])
                || nn_memory_spans_overlap(destination, sources[index]))) {
            return CNN_DATA_EXCEPTION;
        }
    }

    /*
     * 每四个权重按原下标 [0, 2, 1, 3] 排列，方便 DSP 成对读取偶数项和奇数项。
     * 先清零整块空间，最后一组中因重排留下的空位也会补零。
     */
    memset(output, 0, required);

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        for (uint32_t index = 0u; index < kernel_count; index++) {
            const uint32_t shuffled = nn_patch_lane(index);

            output[(size_t)channel * packed_count + shuffled] =
                (int16_t)filter->data[(size_t)channel * kernel_count + index];
        }
    }

    return CNN_NORMAL;
}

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
                                        const conv2d_packed_context_t *context)
{
    int32_t status = nn_packed_validate_metadata(input, config, output, context);

    if (status != CNN_NORMAL) {
        return status;
    }

    nn_conv_shape_t shape;

    status = nn_conv_pool2_validate(input, config, &shape);
    if (status != CNN_NORMAL) {
        return status;
    }

    const nn_packed_conv_t validation = {input, config, &shape, context};

    status = nn_packed_validate_buffers(&validation, output);
    if (status != CNN_NORMAL) {
        return status;
    }

    /*
     * 各平台执行相同的缓冲区检查。未启用 Arm DSP 时，使用原始权重和同一工作区，
     * 由普通卷积路径选择当前平台可用的向量或标量实现。
     */
    if (!NN_HAS_ARM_DSP) {
        return conv2d_int8_maxpool2_run_with_scratch(input, config, output, context->scratch,
                                                     context->scratch_size);
    }

    /* 写回 out_act 可能覆盖 in_act。保留本次输入量化步长，供池化结果重新量化。 */
    const conv2d_config_i8_t config_snapshot = *config;
    const conv2d_packed_context_t context_snapshot = *context;
    const nn_packed_conv_t conv = {input, &config_snapshot, &shape, &context_snapshot};
    float maximum;

    status = nn_packed_patch_collect(&conv, &maximum);
    if (status != CNN_NORMAL) {
        return status;
    }

    /* 预打包只改变点积的读取顺序，输出步长与普通池化路径相同。 */
    config->out_act->scale = fmaxf(maximum / 255.0f, NN_CONV_MIN_RELU_SCALE);
    config->out_act->zp = 0;

    const size_t output_count = (size_t)(shape.output_col / 2u) * config->filter->filter_num;

    if (maximum <= 0.0f) {
        memset(output->data, 0, output_count);
    } else {
        nn_conv_pool2_output(input, &config_snapshot, &shape, context_snapshot.scratch,
                             output->data);
    }

    output->row = 1u;
    output->col = shape.output_col / 2u;
    output->channel = config->filter->filter_num;

    return CNN_NORMAL;
}

/* 公开接口 · 池化与通道注意力 */

/**
 * @brief FP32 最大池化（通用一维或二维，任意核大小与步幅）
 *
 * 输入和池化核均为单行时沿列滑动，其他情况沿行列滑动。只支持不补零的池化。
 * 支持原地计算（input->data == output->data）。每次先读完整个窗口，再按下标
 * 递增的顺序写入结果，因此任意正步幅都不会覆盖后续窗口要读取的值。
 *
 * @param[in] input 输入特征图
 * @param[in] param 池化配置（row/col/stride/pad=0）
 * @param[out] output 调用方提供至少 channel * out_row * out_col 个 float，
 *                         成功后写回输出形状。可与 input 使用相同的描述符和数据。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int maxpool(conv2d_data_t *input, max_pool_config_t *param, conv2d_data_t *output)
{
    if (input == NULL || input->data == NULL || param == NULL || output == NULL
        || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    nn_pool_shape_t shape = {.input_rows = input->row, .input_cols = input->col};

    if (!nn_pool_shape_is_valid(&shape, param, input->channel,
                                (uint32_t)INT32_MAX / sizeof(*input->data))) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t channel = 0u; channel < shape.group_count; channel++) {
        const float *source = input->data + channel * shape.input_plane;
        float *destination = output->data + channel * shape.output_plane;

        nn_maxpool_group_f32(source, &shape, param, destination);
    }

    output->row = shape.output_rows;
    output->col = shape.output_cols;
    output->channel = input->channel;

    return CNN_NORMAL;
}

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
                   conv2d_data_i8_t *output)
{
    if (input == NULL || input->data == NULL || param == NULL || output == NULL
        || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    nn_pool_shape_t shape = {.input_rows = input->row, .input_cols = input->col};

    if (!nn_pool_shape_is_valid(&shape, param, input->channel,
                                (uint32_t)INT32_MAX / sizeof(*input->data))) {
        return CNN_DATA_EXCEPTION;
    }

    /*
     * 按通道、行、列顺序写回。输入输出同址时，写指针至多到达刚读完的窗口起点，
     * 不会覆盖后续窗口或通道。浮点池化也遵循这一顺序。
     */
    for (uint32_t channel = 0u; channel < shape.group_count; channel++) {
        const uint8_t *source = input->data + channel * shape.input_plane;
        uint8_t *destination = output->data + channel * shape.output_plane;

        nn_maxpool_group_u8(source, &shape, param, destination);
    }

    output->row = shape.output_rows;
    output->col = shape.output_cols;
    output->channel = input->channel;

    return CNN_NORMAL;
}

/**
 * @brief 将每个通道的时间均值紧凑写回原数组的前 channels 项。
 * @param[in,out] values 连续 [channels][width] 浮点特征；所有元素须有限。
 * @param[in] channels 通道数。
 * @param[in] width 每通道的采样数。
 * @param[in] capacity values 可用的 float 元素数。
 * @return CNN_NORMAL 或 CNN_DATA_EXCEPTION。尺寸、容量或输入值非法时保持原数组。
 */
int32_t cnn_global_avgpool1d_f32(float *values, uint32_t channels, uint32_t width, size_t capacity)
{
    uint32_t count;

    if (!nn_shape_product_fits(channels, width, &count) || count > capacity
        || count > (uint32_t)INT32_MAX / sizeof(float) || (uintptr_t)values % NN_ALIGN(float) != 0u
        || !nn_memory_span_is_valid((nn_memory_span_t){values, count * sizeof(float)})) {
        return CNN_DATA_EXCEPTION;
    }

    /* 均值会从数组头部原地写回。先扫描全部输入，避免遇到非有限值时已覆盖部分数据。 */
    for (uint32_t index = 0u; index < count; index++) {
        if (!isfinite(values[index])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    if (width == 1u) {
        return CNN_NORMAL;
    }

    for (uint32_t channel = 0u; channel < channels; channel++) {
        const float *row = values + (size_t)channel * width;

        values[channel] = nn_finite_row_mean(row, width);
    }

    return CNN_NORMAL;
}

/**
 * @brief 对各通道的 UINT8 编码取均值，用就近舍入（中点取偶数）写回原数组开头。
 * @param[in,out] values 连续 [channels][width] 编码。前 channels 项接收结果，
 *                       沿用输入的量化步长和零点。
 * @param[in] channels 通道数。
 * @param[in] width 每通道的采样数。
 * @param[in] capacity values 可用的字节数。
 * @return CNN_NORMAL 或 CNN_DATA_EXCEPTION。非法尺寸或容量保持原数组。
 */
int32_t cnn_global_avgpool1d_u8(uint8_t *values, uint32_t channels, uint32_t width, size_t capacity)
{
    uint32_t count;

    if (!nn_shape_product_fits(channels, width, &count) || count > capacity
        || !nn_memory_span_is_valid((nn_memory_span_t){values, count})) {
        return CNN_DATA_EXCEPTION;
    }

    if (width == 1u) {
        return CNN_NORMAL;
    }

    for (uint32_t channel = 0u; channel < channels; channel++) {
        const uint8_t *row = values + (size_t)channel * width;
        uint32_t whole;
        uint32_t remainder;

        /* 输入输出量化参数相同，可直接求编码均值。仅当 255 × width 可能溢出才用 64 位。 */
        if (width <= UINT32_MAX / UINT8_MAX) {
            uint32_t sum = 0u;

            for (uint32_t index = 0u; index < width; index++) {
                sum += row[index];
            }

            whole = sum / width;
            remainder = sum - whole * width;
        } else {
            uint64_t sum = 0u;

            for (uint32_t index = 0u; index < width; index++) {
                sum += row[index];
            }

            whole = (uint32_t)(sum / width);
            remainder = (uint32_t)(sum - (uint64_t)whole * width);
        }

        /* 比较余数与距下一整数的差，避免将余数乘二。恰好在中点时取偶数。 */
        if (remainder > width - remainder
            || (remainder == width - remainder && (whole & 1u) != 0u)) {
            whole++;
        }

        values[channel] = (uint8_t)whole;
    }

    return CNN_NORMAL;
}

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
                      cnn_eca1d_workspace_t workspace)
{
    int32_t status = nn_eca_validate(data, capacity, sizeof(*data), params, workspace);

    if (status != CNN_NORMAL) {
        return status;
    }

    for (uint32_t channel = 0u; channel < params->channels; channel++) {
        const float *row = data + (size_t)channel * params->width;

        /* 短行优先使用单精度累加，减少只有单精度 FPU 的 MCU 上的软件浮点开销。 */
        if (params->width <= NN_ECA_SHORT_ROW) {
            float sum = 0.0f;

            for (uint32_t index = 0u; index < params->width; index++) {
                sum += row[index];
            }

            if (isfinite(sum)) {
                workspace.data[channel] = sum / (float)params->width;
                continue;
            }
        }

        /* 长行或单精度累加异常时，先排除非法输入，再用更宽的累加器或归一化求均值。 */
        for (uint32_t index = 0u; index < params->width; index++) {
            if (!isfinite(row[index])) {
                return CNN_DATA_EXCEPTION;
            }
        }

        workspace.data[channel] = nn_finite_row_mean(row, params->width);
    }

    /* 所有增益求出后再改写特征。前两步失败时输入仍保持完整。 */
    status = nn_eca_prepare_gates(workspace.data, params);
    if (status != CNN_NORMAL) {
        return status;
    }

    for (uint32_t channel = 0u; channel < params->channels; channel++) {
        float *row = data + (size_t)channel * params->width;
        const float gain = workspace.data[channel];

        for (uint32_t index = 0u; index < params->width; index++) {
            row[index] *= gain;
        }
    }

    return CNN_NORMAL;
}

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
                     quant_param_t activation, cnn_eca1d_workspace_t workspace)
{
    int32_t status = nn_eca_validate(data, capacity, sizeof(*data), params, workspace);

    if (status != CNN_NORMAL) {
        return status;
    }

    if (!nn_quant_metadata_is_valid(activation.scale, activation.zp)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 注意力卷积使用实数均值。逐通道乘回输入量化步长，无需把整张特征图转成 float。 */
    for (uint32_t channel = 0u; channel < params->channels; channel++) {
        const uint8_t *row = data + (size_t)channel * params->width;
        const float centered = nn_eca_centered_sum(row, params->width, activation.zp);

        workspace.data[channel] = (centered / (float)params->width) * activation.scale;
        if (!isfinite(workspace.data[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    status = nn_eca_prepare_gates(workspace.data, params);
    if (status != CNN_NORMAL) {
        return status;
    }

    /*
     * 输入输出量化步长相同，缩放时相互抵消。增益在 [0, 1] 内，量化值只会向零点靠近，
     * 因此对 (q - zp) × gain 舍入再加回零点，结果仍在 uint8_t 范围内。
     */
    for (uint32_t channel = 0u; channel < params->channels; channel++) {
        uint8_t *row = data + (size_t)channel * params->width;
        const float gain = workspace.data[channel];

        for (uint32_t index = 0u; index < params->width; index++) {
            const float centered = (float)((int32_t)row[index] - activation.zp);

            row[index] = (uint8_t)(activation.zp + nn_round_bounded_i32(centered * gain));
        }
    }

    return CNN_NORMAL;
}

/* 公开接口 · 量化与全连接 */

/**
 * @brief float -> UINT8 量化统一入口
 *
 * 编码为 clamp(round(x / quant->scale) + quant->zp, 0, 255)。舍入遵循当前浮点模式。
 * 部署时使用就近舍入，中点取偶数。M4/M7 硬件指令和 lrintf 遵循同一规则。参数无效时不写输出。
 *
 * @param[in] input 输入 float 数组，长度 element_count
 * @param[in] element_count 元素个数，必须 >0
 * @param[in] quant 量化参数（scale 必须大于 0）
 * @param[out] output 输出 UINT8 数组，长度 element_count
 * @return 无返回值。空指针或非法参数使调用直接返回。
 */
void quantize_u8_run(const float *input, uint32_t element_count, const quant_param_t *quant,
                     uint8_t *output)
{
    if (input == NULL || output == NULL || quant == NULL || !nn_quant_is_valid(quant)) {
        return;
    }

    nn_quantize_u8_row(input, element_count, quant->scale, quant->zp, output);
}

/**
 * @brief FP32 全连接层（线性层）
 *
 * output = weights * input + bias。内部对输出行做 4 行分块累加（多独立累加器），
 * 以打破乘加链依赖、便于编译器向量化；累加顺序与朴素实现一致。
 *
 * @param[in] input 连续输入，至少 linear_config->inp_size 个 float。
 * @param[in] linear_config 全连接配置
 * @param[out] output 至少 linear_config->fea_size 个 float，与各输入、描述符分离。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION。尺寸无效或结果非有限时
 *         返回 CNN_DATA_EXCEPTION，输出可能已有部分行写入。
 */
int linear_layer(float *input, linear_param_t *linear_config, float *output)
{
    if (input == NULL || linear_config == NULL || linear_config->weight == NULL
        || linear_config->bias == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    const uint32_t rows = linear_config->fea_size;
    const uint32_t columns = linear_config->inp_size;
    uint32_t weight_count;

    if (!nn_shape_product_fits(columns, rows, &weight_count)
        || weight_count > (uint32_t)INT32_MAX / sizeof(float)) {
        return CNN_DATA_EXCEPTION;
    }

    const float *restrict weights = linear_config->weight;
    const float *restrict values = input;
    float *restrict result = output;
    uint32_t row = 0u;

    /* 每次读入一个特征，同时更新四行。各行仍从偏置开始按列累加，保留浮点求和顺序。 */
    for (; rows - row >= 4u; row += 4u) {
        float sums[4];

        memcpy(sums, linear_config->bias + row, sizeof(sums));
        nn_f32_dot_four(values, weights + row * columns, columns, sums);

        if (!isfinite(sums[0]) || !isfinite(sums[1]) || !isfinite(sums[2]) || !isfinite(sums[3])) {
            return CNN_DATA_EXCEPTION;
        }

        memcpy(result + row, sums, sizeof(sums));
    }

    for (; row < rows; row++) {
        const float acc =
            nn_f32_dot(values, weights + row * columns, columns, linear_config->bias[row]);

        if (!isfinite(acc)) {
            return CNN_DATA_EXCEPTION;
        }

        result[row] = acc;
    }

    return CNN_NORMAL;
}

/**
 * @brief 线性层 DSP 加速入口
 *
 * 采用 linear_layer 的四行分块计算，各后端的数值和缓冲区约定相同。
 *
 * @param[in] input 输入 float
 * @param[in] linear_config 全连接配置
 * @param[out] output 输出 float
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION，详见 linear_layer。
 */
int linear_layer_dsp(float *input, linear_param_t *linear_config, float *output)
{
    return linear_layer(input, linear_config, output);
}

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
 * @param[in] config 连续权重 [fea_size][input_count]，每输出行一个尺度和偏置。
 * @param[in] quant 输入激活量化参数
 * @param[out] output 与输入及权重分离的 FP32 数组，长度 config->fea_size。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int linear_int8_run(const uint8_t *input, const linear_param_i8_t *config,
                    const quant_param_t *quant, float *output)
{
    if (config == NULL || quant == NULL) {
        return CNN_POINTER_NULL;
    }

    const nn_vector_u8_t vector = {input, quant->scale, quant->zp};
    const nn_affine_s8_t head = {config->inp_size, config->fea_size, config->weight, config->scale,
                                 config->bias};

    return nn_affine_u8_run(&vector, &head, output);
}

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
                        const cnn_requant_q28_t *coefficients, uint32_t rows, uint8_t *output)
{
    uint32_t total;

    if (input == NULL || weights == NULL || coefficients == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)coefficients % NN_ALIGN(cnn_requant_q28_t) != 0u
        || !nn_shape_product_fits(columns, rows, &total) || columns > NN_MAX_MACS
        || rows > (uint32_t)INT32_MAX / sizeof(*coefficients)) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_memory_span_t destination = {output, rows};
    const nn_memory_span_t sources[] = {
        {input, columns}, {weights, total}, {coefficients, rows * sizeof(*coefficients)}};

    if (!nn_memory_span_is_valid(destination)) {
        return CNN_DATA_EXCEPTION;
    }

    for (size_t index = 0u; index < sizeof(sources) / sizeof(sources[0]); index++) {
        if (!nn_memory_span_is_valid(sources[index])
            || nn_memory_spans_overlap(destination, sources[index])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    if (!nn_q28_rows_are_valid(coefficients, rows, columns)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 四个输出共用输入向量。输入零点为 0，输出零点已折入逐行 Q28 偏置。 */
    uint32_t row = 0u;

    for (; rows - row >= 4u; row += 4u) {
        const int8_t *base = weights + (size_t)row * columns;
        const int8_t *const group[4] = {base, base + columns, base + (size_t)2u * columns,
                                        base + (size_t)3u * columns};
        int32_t sums[4] = {0};

        nn_dot4_u8_s8(input, group, columns, sums);

        for (uint32_t lane = 0u; lane < 4u; lane++) {
            const cnn_requant_q28_t quant = coefficients[row + lane];

            output[row + lane] = nn_q28_to_u8(sums[lane] * quant.multiplier + quant.bias);
        }
    }

    for (; row < rows; row++) {
        const int32_t sum = nn_dot_u8_s8(input, weights + (size_t)row * columns, columns);

        output[row] = nn_q28_to_u8(sum * coefficients[row].multiplier + coefficients[row].bias);
    }

    return CNN_NORMAL;
}

/* 公开接口 · 激活与分类结果 */

/**
 * @brief LeakyReLU 激活函数
 *
 * y = x >= 0 ? x : x * negative_slope
 *
 * @param[in] negative_slope 负半轴斜率；传 0 即 ReLU
 * @param[in] input 输入数据
 * @param[in] input_count 输入和输出的 float 元素数，允许为零。
 * @param[out] output 能容纳 input_count 个 float，可与 input 完全相同或完全分离。
 * @return CNN_NORMAL / CNN_POINTER_NULL
 */
int leaky_relu(float negative_slope, float *input, uint32_t input_count, float *output)
{
    if (input == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if (input == output) {
        for (uint32_t index = 0u; index < input_count; index++) {
            const float value = input[index];

            input[index] = value < 0.0f ? value * negative_slope : value;
        }
    } else {
        /* 输入和输出分开时，用 restrict 告知编译器两者不重叠，便于向量化。 */
        const float *restrict values = input;
        float *restrict result = output;

        for (uint32_t index = 0u; index < input_count; index++) {
            const float value = values[index];

            result[index] = value < 0.0f ? value * negative_slope : value;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief Sigmoid 激活（原地计算）
 *
 * y = 1 / (1 + exp(-x))
 *
 * @param[in,out] values 原地更新的浮点元素数组；NULL 时直接返回。
 * @param[in] element_count 长度
 * @return 无返回值。values 为 NULL 时直接返回。
 */
void sigmoid(float *values, uint32_t element_count)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t index = 0u; index < element_count; index++) {
        values[index] = nn_math_sigmoid(values[index]);
    }
}

/** @brief 原地计算 FP32 绝对值，负零变为正零。
 * @param[in,out] values 连续元素数组，NULL 时直接返回。
 * @param[in] element_count 元素数。
 * @return 无。
 */
void cnn_abs_f32(float *values, uint32_t element_count)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t i = 0u; i < element_count; i++) {
        values[i] = fabsf(values[i]);
    }
}

/** @brief 原地计算 FP32 SiLU，即 x × sigmoid(x)。
 * @param[in,out] values 连续元素数组，NULL 时直接返回。
 * @param[in] element_count 元素数。
 * @return 无。
 */
void cnn_silu_f32(float *values, uint32_t element_count)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t i = 0u; i < element_count; i++) {
        values[i] = nn_math_silu(values[i]);
    }
}

/** @brief 原地计算分段线性门函数 Hardsigmoid，输出范围为 [0, 1]。
 * @param[in,out] values 连续浮点数组，NULL 时直接返回。
 * @param[in] element_count 元素数，可为零。
 * @return 无。
 */
void cnn_hardsigmoid_f32(float *values, uint32_t element_count)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t i = 0u; i < element_count; i++) {
        values[i] = nn_math_hardsigmoid(values[i]);
    }
}

/** @brief 原地计算 Hardswish，即 x × Hardsigmoid(x)。
 * @param[in,out] values 连续浮点数组，NULL 时直接返回。
 * @param[in] element_count 元素数，可为零。
 * @return 无。
 */
void cnn_hardswish_f32(float *values, uint32_t element_count)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t i = 0u; i < element_count; i++) {
        values[i] = nn_math_hardswish(values[i]);
    }
}

/** @brief 原地计算带负半轴斜率的 ReLU。
 * @param[in,out] values 连续浮点数组，参数无效时保持原值。
 * @param[in] element_count 元素数，可为零。
 * @param[in] negative_slope 有限斜率，乘积需在单精度可表示范围内。
 * @return CNN_NORMAL 表示成功，空指针返回 CNN_POINTER_NULL，非法斜率返回 CNN_DATA_EXCEPTION。
 */
int32_t cnn_leaky_relu_f32(float *values, uint32_t element_count, float negative_slope)
{
    if (values == NULL) {
        return CNN_POINTER_NULL;
    }

    if (!isfinite(negative_slope)) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t i = 0u; i < element_count; i++) {
        values[i] = nn_math_leaky_relu(values[i], negative_slope);
    }

    return CNN_NORMAL;
}

/** @brief 原地计算 GELU，使用与训练模型相同的公式。
 * @param[in,out] values 连续浮点数组，参数无效时保持原值。
 * @param[in] element_count 元素数，可为零。
 * @param[in] mode CNN_GELU_ERF 或 CNN_GELU_TANH。
 * @return CNN_NORMAL 表示成功，空指针返回 CNN_POINTER_NULL，非法模式返回 CNN_DATA_EXCEPTION。
 */
int32_t cnn_gelu_f32(float *values, uint32_t element_count, cnn_gelu_mode_t mode)
{
    if (values == NULL) {
        return CNN_POINTER_NULL;
    }

    /* 在循环外选择公式，避免每个元素都检查模式。 */
    if (mode == CNN_GELU_ERF) {
        for (uint32_t i = 0u; i < element_count; i++) {
            values[i] = nn_math_gelu(values[i]);
        }
    } else if (mode == CNN_GELU_TANH) {
        for (uint32_t i = 0u; i < element_count; i++) {
            values[i] = nn_math_gelu_tanh(values[i]);
        }
    } else {
        return CNN_DATA_EXCEPTION;
    }

    return CNN_NORMAL;
}

/** @brief 原地计算 Softplus。beta × x 大于 threshold 时使用线性分支。
 * @param[in,out] values 连续浮点数组，参数无效时保持原值。
 * @param[in] element_count 元素数，可为零。
 * @param[in] beta 有限正数，输出需在单精度可表示范围内。
 * @param[in] threshold 有限的线性切换阈值。
 * @return CNN_NORMAL 表示成功，空指针返回 CNN_POINTER_NULL，非法参数返回 CNN_DATA_EXCEPTION。
 */
int32_t cnn_softplus_f32(float *values, uint32_t element_count, float beta, float threshold)
{
    if (values == NULL) {
        return CNN_POINTER_NULL;
    }

    if (!isfinite(beta) || beta <= 0.0f || !isfinite(threshold)) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t i = 0u; i < element_count; i++) {
        values[i] = nn_math_softplus(values[i], beta, threshold);
    }

    return CNN_NORMAL;
}

/** @brief 原地计算对称 INT8 绝对值，-128 饱和到 127，输入和输出步长相同。
 * @param[in,out] codes 零点为 0 的有符号编码，NULL 时直接返回。
 * @param[in] element_count 元素数。
 * @return 无。
 */
void cnn_abs_s8(int8_t *codes, uint32_t element_count)
{
    if (codes == NULL) {
        return;
    }

    for (uint32_t i = 0u; i < element_count; i++) {
        codes[i] = nn_abs_s8_code(codes[i]);
    }
}

/** @brief 为固定步长准备 SiLU 表，可在推理前一次生成并供多个缓冲区共享。
 * @param[in] scale 输入和输出共用的有限正 FP32 步长，零点均为 0。
 * @param[out] table 保存每个 q 对应的最近整数 round(q × sigmoid(scale × q))。
 * @return CNN_NORMAL 表示成功；空指针或无效步长分别返回 CNN_POINTER_NULL、CNN_DATA_EXCEPTION。
 */
int32_t cnn_prepare_silu_s8(float scale, cnn_silu_s8_table_t *table)
{
    if (table == NULL) {
        return CNN_POINTER_NULL;
    }

    if (!isfinite(scale) || scale <= 0.0f) {
        return CNN_DATA_EXCEPTION;
    }

    nn_build_silu_s8_table(nn_silu_scale_q48(scale), table->codes);

    return CNN_NORMAL;
}

/** @brief 使用已准备好的表原地计算 INT8 SiLU。
 * @param[in,out] codes 连续有符号编码数组，必须与 table 的存储区分离。
 * @param[in] element_count 元素数，非空缓冲区允许长度为零。
 * @param[in] table 与输入步长匹配的只读表。
 * @return CNN_NORMAL 表示成功；空指针或重叠缓冲区分别返回 CNN_POINTER_NULL、CNN_DATA_EXCEPTION。
 */
int32_t cnn_silu_s8(int8_t *codes, uint32_t element_count, const cnn_silu_s8_table_t *table)
{
    if (codes == NULL || table == NULL) {
        return CNN_POINTER_NULL;
    }

    const nn_memory_span_t spans[] = {{codes, element_count}, {table, sizeof(*table)}};

    if (element_count != 0u && !nn_output_spans_are_valid(spans, 2u)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 有符号输入映射到连续下标，推理循环只读一个输出编码。 */
    for (uint32_t i = 0u; i < element_count; i++) {
        codes[i] = table->codes[(int32_t)codes[i] + 128];
    }

    return CNN_NORMAL;
}

/**
 * @brief Softmax 激活（数值稳定：先减最大值再求指数，避免溢出）
 *
 * @param[in] input 输入数据，长度 element_count
 * @param[in] element_count 输入长度，必须 >0
 * @param[out] output 至少 element_count 个 float。可与 input 完全相同或完全分离。
 * @return 成功返回 CNN_NORMAL；空指针或零长度返回 CNN_POINTER_NULL。
 *         输入含 NaN 或无穷时返回 CNN_DATA_EXCEPTION，保持输出不变。
 */
int softmax(const float *input, uint32_t element_count, float *output)
{
    if (input == NULL || output == NULL || element_count == 0u) {
        return CNN_POINTER_NULL;
    }

    /* 寻找最大值时一并检查所有输入。这样即使原地计算遇到非法值，也能保留原数据。 */
    float maximum = input[0];

    if (!isfinite(maximum)) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t index = 1u; index < element_count; index++) {
        if (!isfinite(input[index])) {
            return CNN_DATA_EXCEPTION;
        }

        if (input[index] > maximum) {
            maximum = input[index];
        }
    }

    /* 统一减去最大值不改变归一化结果。指数项都不超过 1，且至少有一项为 1。 */
    float sum = 0.0f;

    for (uint32_t index = 0u; index < element_count; index++) {
        output[index] = nn_math_exp_nonpositive(input[index] - maximum);
        sum += output[index];
    }

    for (uint32_t index = 0u; index < element_count; index++) {
        output[index] /= sum;
    }

    return CNN_NORMAL;
}

/**
 * @brief 返回最大值所在下标（argmax）
 *
 * 并列时返回第一个最大值下标。
 *
 * @param[in] input 输入数据
 * @param[in] element_count 输入长度，必须 >0
 * @param[out] max_value 可选；返回最大值，传 NULL 可忽略
 * @return 第一个最大值下标；空输入或长度为 0 时返回 0，并将可选 max_value 置零。
 */
uint32_t argmax(const float *input, uint32_t element_count, float *max_value)
{
    uint32_t i, idx = 0u;
    float m;

    if (!input || element_count == 0u) {
        if (max_value) {
            *max_value = 0.0f;
        }

        return 0u;
    }

    m = input[0];

    /* 只在严格变大时更新，让并列最大值稳定地返回第一个下标。 */
    for (i = 1u; i < element_count; i++) {
        if (input[i] > m) {
            m = input[i];
            idx = i;
        }
    }

    if (max_value) {
        *max_value = m;
    }

    return idx;
}

/* 公开接口 · 独立参数接口，与上述描述符接口共用计算内核 */

/**
 * @brief float -> UINT8 非对称量化，分别传入量化步长和零点。
 *
 * 公式：
 *   quant = clamp(round(x / scale) + zp, 0, 255)
 *
 * 部署时使用就近舍入，中点取偶数。参数无效时直接返回，保留输出原值。
 *
 * @param[in] input 输入 float 数组，长度 element_count
 * @param[in] element_count 元素个数，必须 >0
 * @param[in] scale 量化步长，必须 >0
 * @param[in] zp 零点（量化域中对应浮点 0 的值）
 * @param[out] output 输出 UINT8 数组，长度 element_count
 * @return 无返回值。空指针或非法参数使调用直接返回。
 */
void quantize_u8(const float *input, uint32_t element_count, float scale, int zp, uint8_t *output)
{
    const quant_param_t quant = {scale, zp};

    quantize_u8_run(input, element_count, &quant, output);
}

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
                float out_act_scale, int out_act_zp, uint8_t *output)
{
    /* 每个输入通道和卷积核都只有一行，可直接复用二维内核，无需复制或转置。 */
    conv2d_data_i8_t in_feat = {1u, in_col, in_chan, (uint8_t *)input};
    conv2d_filter_i8_t filter = {1u, kernel, in_chan, out_chan, weights, weights_scale, bias};
    quant_param_t out_quant = {out_act_scale, out_act_zp};
    conv2d_config_i8_t config = {stride, pad, &filter, {in_act_scale, in_act_zp}, 0, &out_quant};
    conv2d_data_i8_t out_feat = {1u, 0u, 0u, output};

    return conv2d_int8_run(&in_feat, &config, &out_feat);
}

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
                uint8_t *output)
{
    conv2d_data_i8_t in_feat = {in_row, in_col, in_chan, (uint8_t *)input};
    conv2d_filter_i8_t filter = {k_row, k_col, in_chan, out_chan, weights, weights_scale, bias};
    quant_param_t out_quant = {out_act_scale, out_act_zp};
    conv2d_config_i8_t config = {stride, pad, &filter, {in_act_scale, in_act_zp}, 0, &out_quant};
    conv2d_data_i8_t out_feat = {0u, 0u, 0u, output};

    return conv2d_int8_run(&in_feat, &config, &out_feat);
}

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
                        float in_act_scale, int in_act_zp, float *out_act_scale, uint8_t *output)
{
    if (out_act_scale == NULL) {
        return CNN_POINTER_NULL;
    }

    conv2d_data_i8_t in_feat = {1u, in_col, in_chan, (uint8_t *)input};
    conv2d_filter_i8_t filter = {1u, kernel, in_chan, out_chan, weights, weights_scale, bias};
    quant_param_t quant = {0.0f, 0};
    conv2d_config_i8_t config = {stride, pad, &filter, {in_act_scale, in_act_zp}, 1, &quant};
    conv2d_data_i8_t out_feat = {1u, 0u, 0u, output};
    const int32_t status = conv2d_int8_run(&in_feat, &config, &out_feat);

    if (status == CNN_NORMAL) {
        *out_act_scale = quant.scale;
    }

    return status;
}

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
                        uint8_t *output)
{
    if (out_act_scale == NULL) {
        return CNN_POINTER_NULL;
    }

    conv2d_data_i8_t in_feat = {in_row, in_col, in_chan, (uint8_t *)input};
    conv2d_filter_i8_t filter = {k_row, k_col, in_chan, out_chan, weights, weights_scale, bias};
    quant_param_t quant = {0.0f, 0};
    conv2d_config_i8_t config = {stride, pad, &filter, {in_act_scale, in_act_zp}, 1, &quant};
    conv2d_data_i8_t out_feat = {0u, 0u, 0u, output};
    const int32_t status = conv2d_int8_run(&in_feat, &config, &out_feat);

    if (status == CNN_NORMAL) {
        *out_act_scale = quant.scale;
    }

    return status;
}

/**
 * @brief UINT8 一维最大池化（直接比较量化编码）
 *
 * 输出长度：out_n = (element_count - kernel) / stride + 1（不补零）。
 *
 * @param[in] input 输入 UINT8，长度 element_count
 * @param[in] element_count 输入长度
 * @param[out] output 输出 UINT8，长度 out_n
 * @param[in] kernel 核宽
 * @param[in] stride 步幅
 * @return 无返回值。空指针或非法参数使调用直接返回。
 */
void maxpool1d_u8(const uint8_t *input, uint32_t element_count, uint8_t *output, uint32_t kernel,
                  uint32_t stride)
{
    if (input == NULL || output == NULL || kernel == 0u || stride == 0u || kernel > element_count) {
        return;
    }

    const max_pool_config_t param = {1u, kernel, stride, 0u};

    nn_maxpool_row_u8(input, (element_count - kernel) / stride + 1u, &param, output);
}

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
                  uint32_t k_row, uint32_t k_col, uint32_t stride)
{
    const max_pool_config_t param = {k_row, k_col, stride, 0u};
    nn_pool_shape_t shape = {.input_rows = in_row, .input_cols = in_col};

    /* 独立单平面接口允许完整的无符号下标范围。 */
    if (input == NULL || output == NULL
        || !nn_pool_shape_is_valid(&shape, &param, 1u, UINT32_MAX)) {
        return;
    }

    nn_maxpool_group_u8(input, &shape, &param, output);
}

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
                uint32_t k_row, uint32_t k_col, uint32_t stride)
{
    maxpool2d_u8(input, in_row, in_col, output, k_row, k_col, stride);
}

/**
 * @brief INT8 全连接层：UINT8 输入 -> FP32 输出（不做输出量化）
 *
 * 计算流程：
 *   1) 整数域累加：acc += w_q * (in_q - zp)，INT32 累加
 *   2) 反量化：output = acc * (weights_scale * in_act_scale) + bias
 *
 * @param[in] input 输入 UINT8，长度 input_count
 * @param[in] input_count 输入维度，>0
 * @param[in] weights INT8 权重，布局 [output_count][input_count]
 * @param[in] weights_scale 各输出的权重量化步长，长度 output_count
 * @param[in] bias float 偏置，长度 output_count
 * @param[in] output_count 输出维度，>0
 * @param[in] in_act_scale 输入激活量化步长
 * @param[in] in_act_zp 输入激活零点
 * @param[out] output 与输入及权重分离的 FP32 数组，长度 output_count。
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int linear_int8(const uint8_t *input, uint32_t input_count, const int8_t *weights,
                const float *weights_scale, const float *bias, uint32_t output_count,
                float in_act_scale, int in_act_zp, float *output)
{
    const linear_param_i8_t config = {input_count, output_count, weights, weights_scale, bias};
    const quant_param_t ia = {in_act_scale, in_act_zp};

    return linear_int8_run(input, &config, &ia, output);
}

/* 内部实现 · 浮点卷积的尺寸校验与行内滑窗 */

/**
 * @brief 在写输出前检查 CHW 尺寸并预计算平面步长。
 * @param[in] input 输入特征图。
 * @param[in] config 权重、步幅、填充及批归一化。
 * @param[in] output 待检查的输出描述符。
 * @param[out] geometry 供滑窗复用的几何参数。
 * @return 成功为 CNN_NORMAL，缺少指针或尺寸无效时返回相应错误码。
 */
static int32_t nn_conv_f32_validate(const conv2d_data_t *input, const conv2d_config_t *config,
                                    const conv2d_data_t *output, nn_conv_f32_context_t *geometry)
{
    if (input == NULL || input->data == NULL || config == NULL || config->filter == NULL
        || config->bn == NULL || output == NULL || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    const conv2d_filter_t *filter = config->filter;
    const batch_norm2d_t *bn = config->bn;

    geometry->input = input;
    geometry->config = config;
    if (filter->data == NULL || bn->mean == NULL || bn->var == NULL || bn->gamma == NULL
        || bn->beta == NULL) {
        return CNN_POINTER_NULL;
    }

    if (config->stride == 0u || config->stride > (uint32_t)INT32_MAX
        || input->row > (uint32_t)INT32_MAX || input->col > (uint32_t)INT32_MAX
        || config->pad > ((uint32_t)INT32_MAX - input->row) / 2u
        || config->pad > ((uint32_t)INT32_MAX - input->col) / 2u
        || filter->channel != input->channel || filter->filter_num != bn->size) {
        return CNN_DATA_EXCEPTION;
    }

    geometry->rows = input->row == 1u && filter->row == 1u
                         ? 1u
                         : cal_conv_out_len(input->row, config->pad, filter->row, config->stride);
    geometry->columns = cal_conv_out_len(input->col, config->pad, filter->col, config->stride);

    /* 先验证各维乘积和字节数，后续才能安全地用通道号计算地址。 */
    uint32_t input_count, weight_count, output_count;

    if (!nn_shape_product_fits(input->row, input->col, &geometry->input_plane)
        || !nn_shape_product_fits(geometry->input_plane, input->channel, &input_count)
        || !nn_shape_product_fits(filter->row, filter->col, &geometry->kernel_plane)
        || !nn_shape_product_fits(geometry->kernel_plane, filter->channel,
                                  &geometry->weights_per_filter)
        || !nn_shape_product_fits(geometry->weights_per_filter, filter->filter_num, &weight_count)
        || !nn_shape_product_fits(geometry->rows, geometry->columns, &output_count)
        || !nn_shape_product_fits(output_count, filter->filter_num, &output_count)
        || input_count > (uint32_t)INT32_MAX / sizeof(float)
        || weight_count > (uint32_t)INT32_MAX / sizeof(float)
        || output_count > (uint32_t)INT32_MAX / sizeof(float)) {
        return CNN_DATA_EXCEPTION;
    }

    const size_t bn_bytes = bn->size * sizeof(float);
    const nn_memory_span_t spans[] = {{output->data, output_count * sizeof(float)},
                                      {output, sizeof(*output)},
                                      {input->data, input_count * sizeof(float)},
                                      {filter->data, weight_count * sizeof(float)},
                                      {bn->mean, bn_bytes},
                                      {bn->var, bn_bytes},
                                      {bn->gamma, bn_bytes},
                                      {bn->beta, bn_bytes},
                                      {input, sizeof(*input)},
                                      {config, sizeof(*config)},
                                      {filter, sizeof(*filter)},
                                      {bn, sizeof(*bn)}};

    if (!nn_output_spans_are_valid(spans, sizeof(spans) / sizeof(spans[0]))) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t channel = 0u; channel < bn->size; channel++) {
        if (!isfinite(bn->mean[channel]) || !isfinite(bn->var[channel])
            || bn->var[channel] + NN_BATCH_NORM_EPSILON <= 0.0f || !isfinite(bn->gamma[channel])
            || !isfinite(bn->beta[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief 让一个核系数沿输出行滑动，跳过落在填充区的输入。
 * @param[in] input 当前输入行。
 * @param[in] weight 本次复用的系数。
 * @param[in] tap 核内列号。
 * @param[in] scan 行宽、步幅与填充。
 * @param[in,out] output 当前输出行的部分和。
 * @return 无。
 */
static inline void nn_conv_f32_add_tap(const float *restrict input, float weight, uint32_t tap,
                                       const nn_conv_f32_scan_t *scan, float *restrict output)
{
    /* 输出列 col 读取的输入列为 origin + col * stride。合法范围是 [0, input_width)。 */
    const int32_t origin = (int32_t)tap - (int32_t)scan->padding;

    if (origin >= (int32_t)scan->input_width) {
        return;
    }

    const uint32_t skipped = origin < 0 ? (uint32_t)-origin : 0u;
    const uint32_t past_last = (uint32_t)((int32_t)scan->input_width - origin);

    if (scan->stride == 1u) {
        const uint32_t end = past_last < scan->output_width ? past_last : scan->output_width;

        /* 步长为 1 时两行都连续。仅在区间非空时访问输入，避免构造越界指针。 */
        for (uint32_t col = skipped; col < end; col++) {
            output[col] += weight * input[(uint32_t)((int32_t)col + origin)];
        }
    } else {
        /* 步长大于 1 时，将左右边界分别除以步长并向上取整，右端仍不包含在内。 */
        const uint32_t first = (skipped + scan->stride - 1u) / scan->stride;
        const uint32_t limit = (past_last - 1u) / scan->stride + 1u;
        const uint32_t end = limit < scan->output_width ? limit : scan->output_width;

        for (uint32_t col = first; col < end; col++) {
            output[col] += weight * input[(uint32_t)((int32_t)(col * scan->stride) + origin)];
        }
    }
}

#if !defined(__OPTIMIZE_SIZE__)
/**
 * @brief 判断能否用显式补零的连续列内核保持通用路径的语义。
 * @param[in] geometry 已检查的卷积尺寸。
 * @param[in] weights 当前滤波器的全部权重。
 * @return 满足滑窗形状且权重有限时为真。
 */
static bool nn_conv_f32_can_use_blocks(const nn_conv_f32_context_t *geometry, const float *weights)
{
    const conv2d_config_t *config = geometry->config;
    const uint32_t k = config->filter->col;

    if (config->stride != 1u || (k != 3u && k != 5u) || config->pad != k / 2u
        || config->filter->row != k || geometry->columns % 4u != 0u) {
        return false;
    }

    for (uint32_t i = 0u; i < geometry->weights_per_filter; i++) {
        if (!isfinite(weights[i])) {
            return false;
        }
    }

    return true;
}

/**
 * @brief 按输入通道及核行顺序累加相邻输出列，共享重叠窗口。
 * @param[in] geometry 输入与卷积尺寸。
 * @param[in] weights 当前滤波器首地址。
 * @param[in] y 首个核行在输入中的有符号坐标。
 * @param[out] output 长度为输出列数的卷积行。
 * @return 无。
 */
static void nn_conv_f32_block_row(const nn_conv_f32_context_t *geometry, const float *weights,
                                  int32_t y, float *output)
{
    const conv2d_data_t *input = geometry->input;
    const int32_t width = (int32_t)input->col;
    const int32_t k = (int32_t)geometry->config->filter->col;
    const int32_t first = y < 0 ? -y : 0;
    const int32_t available = (int32_t)input->row - y;
    const int32_t end = available < k ? available : k;

    for (int32_t x = 0; x < width;) {
        const nn_f32_window_t win = {x, width, k};
        float sums[4] = {0};
#if defined(NN_F32_WINDOW_NEON) && NN_F32_WINDOW_NEON
        float32x4x2_t pair = {0};
#endif /* NN_F32_WINDOW_NEON */

        for (uint32_t ic = 0u; ic < input->channel; ic++) {
            const float *plane = input->data + ic * geometry->input_plane;
            const float *kernel = weights + ic * geometry->kernel_plane;

            for (int32_t ky = first; ky < end; ky++) {
                const float *row = plane + (y + ky) * width + x;
                const float *tap = kernel + ky * k;

#if defined(NN_F32_WINDOW_NEON) && NN_F32_WINDOW_NEON
                if (width - x >= 8) {
                    nn_f32_window8(&pair, row, tap, &win);
                    continue;
                }

#endif /* NN_F32_WINDOW_NEON */
                nn_f32_window4(sums, row, tap, &win);
            }
        }

#if defined(NN_F32_WINDOW_NEON) && NN_F32_WINDOW_NEON
        if (width - x >= 8) {
            vst1q_f32(output + x, pair.val[0]);
            vst1q_f32(output + x + 4, pair.val[1]);
            x += 8;
            continue;
        }

#endif /* NN_F32_WINDOW_NEON */
        memcpy(output + x, sums, sizeof(sums));
        x += 4;
    }
}
#endif /* __OPTIMIZE_SIZE__ */

/**
 * @brief 按步幅计算一行卷积并在访问前剔除越界的核行。
 * @param[in] geometry 输入与卷积尺寸。
 * @param[in] weights 当前滤波器首地址。
 * @param[in] origin_row 窗口首行在输入中的有符号坐标。
 * @param[in,out] output 当前输出行。
 * @return 无。
 */
static void nn_conv_f32_row(const nn_conv_f32_context_t *geometry, const float *weights,
                            int32_t origin_row, float *output)
{
    const conv2d_data_t *input = geometry->input;
    const conv2d_config_t *config = geometry->config;
    const conv2d_filter_t *filter = config->filter;
    const nn_conv_f32_scan_t scan = {input->col, geometry->columns, config->stride, config->pad};

#if !defined(__OPTIMIZE_SIZE__)
    if (geometry->use_blocks) {
        nn_conv_f32_block_row(geometry, weights, origin_row, output);
        return;
    }
#endif /* __OPTIMIZE_SIZE__ */

    for (uint32_t col = 0u; col < geometry->columns; col++) {
        output[col] = 0.0f;
    }

    /* 只累加与输入相交的核行。窗口完全落在补零区时卷积和为零，调用方仍会应用 BN。 */
    if (origin_row >= (int32_t)input->row) {
        return;
    }

    const uint32_t first = origin_row < 0 ? (uint32_t)-origin_row : 0u;
    const uint32_t available = (uint32_t)((int32_t)input->row - origin_row);
    const uint32_t end = available < filter->row ? available : filter->row;

    for (uint32_t channel = 0u; channel < input->channel; channel++) {
        const float *plane = input->data + channel * geometry->input_plane;
        const float *kernel = weights + channel * geometry->kernel_plane;

        for (uint32_t row = first; row < end; row++) {
            const uint32_t in_row = (uint32_t)(origin_row + (int32_t)row);
            const float *values = plane + in_row * input->col;
            const float *taps = kernel + row * filter->col;

            for (uint32_t tap = 0u; tap < filter->col; tap++) {
                nn_conv_f32_add_tap(values, taps[tap], tap, &scan, output);
            }
        }
    }
}

/* 内部实现 · 动态卷积的缓冲区、峰值与重定标 */

/**
 * @brief 检查输出、工作区与只读数据的地址边界和重叠关系。
 * @param[in] input 输入特征图。
 * @param[in] config 卷积与量化参数。
 * @param[in] shape 已验证的尺寸。
 * @param[in] io 输出和可选暂存区的地址与字节数。
 * @return 成功为 CNN_NORMAL，失败为相应的缓冲区错误码。
 */
static int32_t nn_conv_check_buffers(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                                     const nn_conv_io_t *io)
{
    if (io->scratch == NULL && io->scratch_size != 0u) {
        return CNN_POINTER_NULL;
    }

    const size_t work_bytes = io->output_count * sizeof(*io->scratch);

    if (io->scratch != NULL
        && (io->scratch_size < work_bytes || (uintptr_t)io->scratch % NN_ALIGN(int32_t) != 0u)) {
        return CNN_DATA_EXCEPTION;
    }

    const conv2d_filter_i8_t *filter = config->filter;
    const nn_memory_span_t sources[] = {
        {input, sizeof(*input)},
        {input->data, (size_t)shape->input_plane * input->channel},
        {filter, sizeof(*filter)},
        {filter->data, (size_t)shape->kernel_count * filter->filter_num},
        {filter->scale, (size_t)filter->filter_num * sizeof(*filter->scale)},
        {filter->bias, (size_t)filter->filter_num * sizeof(*filter->bias)}};
    const nn_memory_span_t quant = {config->out_act, sizeof(*config->out_act)};
    const nn_memory_span_t settings = {config, sizeof(*config)};
    const nn_memory_span_t writes[] = {{io->output, sizeof(*io->output)},
                                       {io->output->data, io->output_count},
                                       {io->scratch, work_bytes}};
    const size_t count = io->scratch != NULL ? 3u : 2u;

    /* 动态模式会写回量化参数。允许恰好复用 in_act，部分重叠则可能破坏其他配置。 */
    if (config->dynamic && config->out_act != &config->in_act
        && nn_memory_spans_overlap(quant, settings)) {
        return CNN_DATA_EXCEPTION;
    }

    for (size_t first = 0u; first < count; first++) {
        if (!nn_memory_span_is_valid(writes[first])
            || nn_memory_spans_overlap(writes[first], settings)
            || nn_memory_spans_overlap(writes[first], quant)) {
            return CNN_DATA_EXCEPTION;
        }

        for (size_t other = 0u; other < first; other++) {
            if (nn_memory_spans_overlap(writes[first], writes[other])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    /* 只读区可以共享存储，但输出、暂存区及动态写回的量化参数都不能覆盖它们。 */
    for (size_t index = 0u; index < sizeof(sources) / sizeof(sources[0]); index++) {
        if (!nn_memory_span_is_valid(sources[index])
            || (config->dynamic && nn_memory_spans_overlap(quant, sources[index]))) {
            return CNN_DATA_EXCEPTION;
        }

        for (size_t writer = 0u; writer < count; writer++) {
            if (nn_memory_spans_overlap(writes[writer], sources[index])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief 收集各通道的点积峰值，提供暂存区时保留全部点积供重定标。
 * @param[in] input 量化特征图。
 * @param[in] config 卷积与量化参数。
 * @param[in] shape 已校验的尺寸。
 * @param[out] scratch 可选，每个输出元素一个 INT32。
 * @param[out] maximum 应用通道步长和偏置后的 ReLU 峰值。
 * @return 成功为 CNN_NORMAL，峰值无效时为 CNN_DATA_EXCEPTION。
 */
static int32_t nn_conv_collect(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                               const nn_conv_shape_t *shape, int32_t *scratch, float *maximum)
{
#if NN_HAS_ARM_DSP
    if (scratch != NULL && nn_conv_patch_is_eligible(input, config, shape)) {
        const nn_conv_patch_context_t context = {input, config, shape};

        return nn_conv_patch_collect(&context, scratch, 0, maximum);
    }
#endif /* NN_HAS_ARM_DSP */

    const conv2d_filter_i8_t *filter = config->filter;

    /* 通道内尺度为正，只需将各通道的整数峰值还原到实数域，就能确定整层范围。 */
    *maximum = 0.0f;

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_count;
        const int32_t correction =
            nn_dot_correction(weights, shape->kernel_count, config->in_act.zp);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        int32_t channel_maximum = INT32_MIN;

        for (uint32_t row = 0u; row < shape->output_row; row++) {
            for (uint32_t col = 0u; col < shape->output_col;) {
                int32_t sums[8];
                const uint32_t count = nn_conv_sums(&context, row, col, sums);

                for (uint32_t lane = 0u; lane < count; lane++) {
                    if (sums[lane] > channel_maximum) {
                        channel_maximum = sums[lane];
                    }

                    if (scratch != NULL) {
                        scratch[(size_t)channel * shape->output_plane
                                + (size_t)row * shape->output_col + col + lane] = sums[lane];
                    }
                }

                col += count;
            }
        }

        const float value = (float)channel_maximum * (filter->scale[channel] * config->in_act.scale)
                            + filter->bias[channel];

        if (!isfinite(value)) {
            return CNN_DATA_EXCEPTION;
        }

        if (value > *maximum) {
            *maximum = value;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief 用已确定的步长编码输出，未提供暂存区时重算点积。
 * @param[in] input 量化特征图。
 * @param[in] config 含输出步长的配置。
 * @param[in] shape 已校验的尺寸。
 * @param[in] scratch 可选的完整点积数组。
 * @param[out] output 按 CHW 排列的输出编码。
 * @return 无。
 */
static void nn_conv_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                           const nn_conv_shape_t *shape, const int32_t *scratch, uint8_t *output)
{
    const conv2d_filter_i8_t *filter = config->filter;

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_count;
        const float multiplier = filter->scale[channel] * config->in_act.scale;
        const float bias = filter->bias[channel];
        const nn_affine_t quant = config->dynamic
                                      ? nn_prepare_requant(multiplier, bias, config->out_act->scale)
                                      : (nn_affine_t){.multiplier = 0};

        /* 有暂存区就复用点积。否则动态模式重算，静态模式在这里完成唯一一次卷积。 */
        if (scratch != NULL) {
            const size_t offset = (size_t)channel * shape->output_plane;

            nn_requantize_buffer(scratch + offset, shape->output_plane, &quant, output + offset);
            continue;
        }

        const int32_t correction =
            nn_dot_correction(weights, shape->kernel_count, config->in_act.zp);
        const nn_conv_context_t context = {input, config, weights, shape, correction};

        for (uint32_t row = 0u; row < shape->output_row; row++) {
            for (uint32_t col = 0u; col < shape->output_col;) {
                int32_t sums[8];
                const size_t offset =
                    (size_t)channel * shape->output_plane + (size_t)row * shape->output_col + col;
                const uint32_t count = nn_conv_sums(&context, row, col, sums);

                for (uint32_t lane = 0u; lane < count; lane++) {
                    const int32_t sum = sums[lane];

                    if (config->dynamic) {
                        output[offset + lane] = nn_requantize(sum, &quant);
                    } else {
                        const float value = (float)sum * multiplier + bias;

                        output[offset + lane] =
                            nn_quantize_u8_scalar(value > 0.0f ? value : 0.0f,
                                                  config->out_act->scale, config->out_act->zp);
                    }
                }

                col += count;
            }
        }
    }
}

/**
 * @brief 确认卷积结果可沿宽度按两点一组池化。
 * @param[in] input 一维输入特征图。
 * @param[in] config 卷积与量化参数。
 * @param[out] shape 卷积及池化尺寸。
 * @return 成功为 CNN_NORMAL，否则返回形状或参数错误码。
 */
static int32_t nn_conv_pool2_validate(const conv2d_data_i8_t *input,
                                      const conv2d_config_i8_t *config, nn_conv_shape_t *shape)
{
    const int32_t status = nn_conv_validate(input, config, shape);

    if (status != CNN_NORMAL) {
        return status;
    }

    if (input->row != 1u || config->filter->row != 1u || config->stride != 1u || config->pad != 0u
        || config->dynamic != 1 || shape->output_col < 2u) {
        return CNN_DATA_EXCEPTION;
    }

    return CNN_NORMAL;
}

/**
 * @brief 成对保存较大点积，奇数末列仍参与卷积峰值统计。
 * @param[in] input 一维输入。
 * @param[in] config 动态量化配置。
 * @param[in] shape 卷积与池化尺寸。
 * @param[out] scratch 可选，每个池化输出对应一个 INT32。
 * @param[out] maximum 池化前的 ReLU 峰值。
 * @return 成功为 CNN_NORMAL，数值无效时为 CNN_DATA_EXCEPTION。
 */
static int32_t nn_conv_pool2_collect(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                                     int32_t *scratch, float *maximum)
{
    /* 第一遍统计池化前的卷积峰值。有工作区时顺便保存每对位置的较大累加值。 */
#if NN_HAS_ARM_DSP
    if (scratch != NULL && nn_conv_patch_is_eligible(input, config, shape)) {
        const nn_conv_patch_context_t context = {input, config, shape};

        return nn_conv_patch_collect(&context, scratch, 1, maximum);
    }
#elif defined(NN_NEON_POOL_PATCH)
    const conv2d_filter_i8_t *candidate = config->filter;

    /* 仅在完整的通道组内复用短窗口。小栈、无工作区和非整块形状沿用滑窗。 */
    if (scratch != NULL && (candidate->col == 5u || candidate->col == 3u)
        && shape->kernel_count <= NN_NEON_PATCH_TERMS && shape->kernel_count % 8u == 0u
        && candidate->filter_num >= 8u && candidate->filter_num <= NN_NEON_PATCH_ROWS
        && candidate->filter_num % 4u == 0u) {
        return nn_neon_pool_collect(input, config, shape, scratch, maximum);
    }
#endif /* NN_HAS_ARM_DSP */

    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled_col = shape->output_col / 2u;

    *maximum = 0.0f;

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_count;
        const int32_t correction =
            nn_dot_correction(weights, shape->kernel_count, config->in_act.zp);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        int32_t channel_maximum = INT32_MIN;
        int32_t first = 0;

        for (uint32_t col = 0u; col < shape->output_col;) {
            int32_t sums[8];
            const uint32_t count = nn_conv_sums(&context, 0u, col, sums);

            for (uint32_t lane = 0u; lane < count; lane++) {
                const uint32_t position = col + lane;
                const int32_t sum = sums[lane];

                if (sum > channel_maximum) {
                    channel_maximum = sum;
                }

                /* 单点路径可能分两次返回同一窗口的值，按全局列号配对。 */
                if ((position & 1u) == 0u) {
                    first = sum;
                } else if (scratch != NULL) {
                    scratch[(size_t)channel * pooled_col + position / 2u] =
                        sum > first ? sum : first;
                }
            }

            col += count;
        }

        /*
         * 各通道的尺度和偏置不同，先还原通道峰值才能比较。
         * 奇数宽度的末列虽被池化丢弃，仍参与定标，保持与单独执行卷积一致。
         */
        const float value = (float)channel_maximum * (filter->scale[channel] * config->in_act.scale)
                            + filter->bias[channel];

        if (!isfinite(value)) {
            return CNN_DATA_EXCEPTION;
        }

        if (value > *maximum) {
            *maximum = value;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief 将相邻窗口的较大点积直接编码，避免保存完整卷积输出。
 * @param[in] input 一维输入。
 * @param[in] config 含输出步长的配置。
 * @param[in] shape 卷积与池化尺寸。
 * @param[in] scratch 可选的池化后点积。
 * @param[out] output 逐通道排列的池化结果。
 * @return 无。
 */
static void nn_conv_pool2_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                 const nn_conv_shape_t *shape, const int32_t *scratch,
                                 uint8_t *output)
{
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled_col = shape->output_col / 2u;

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_count;
        const float multiplier = filter->scale[channel] * config->in_act.scale;
        const nn_affine_t quant =
            nn_prepare_requant(multiplier, filter->bias[channel], config->out_act->scale);
        uint8_t *destination = output + (size_t)channel * pooled_col;

        /* 输出量化步长已确定。缓存里的每个整数恰好对应一个池化输出。 */
        if (scratch != NULL) {
            const int32_t *source = scratch + (size_t)channel * pooled_col;

            nn_requantize_buffer(source, pooled_col, &quant, destination);
            continue;
        }

        /* 省 RAM 的路径重新计算完整窗口，直接量化较大值，无需保存整层卷积结果。 */
        const int32_t correction =
            nn_dot_correction(weights, shape->kernel_count, config->in_act.zp);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        int32_t first = 0;

        for (uint32_t col = 0u; col < pooled_col * 2u;) {
            int32_t sums[8];
            const uint32_t count = nn_conv_sums(&context, 0u, col, sums);

            for (uint32_t lane = 0u; lane < count; lane++) {
                const uint32_t position = col + lane;

                if ((position & 1u) == 0u) {
                    first = sums[lane];
                } else {
                    const int32_t maximum = sums[lane] > first ? sums[lane] : first;

                    destination[position / 2u] = nn_requantize(maximum, &quant);
                }
            }

            col += count;
        }
    }
}

/* 内部实现 · 静态定点系数与池化输出 */

/**
 * @brief 在进入整数循环前检查每行乘加的最坏情况是否可表示。
 * @param[in] coefficients 逐行定点倍率和偏置。
 * @param[in] rows 输出行数。
 * @param[in] columns 单行点积项数。
 * @return 所有行都满足系数和累加范围限制时为真。
 */
static bool nn_q28_rows_are_valid(const cnn_requant_q28_t *coefficients, uint32_t rows,
                                  uint32_t columns)
{
    /*
     * 单项乘积的绝对值最多为 255 × 128 = 32640。把 int64_t 的正范围平分给
     * 点积乘以 Q28 系数的结果和偏置，用除法先求系数上限，避免检查本身溢出。
     */
    const int64_t half = INT64_MAX / 2;
    const int64_t limit = half / ((int64_t)columns * 32640);

    for (uint32_t row = 0u; row < rows; row++) {
        if (coefficients[row].multiplier < 0 || coefficients[row].multiplier > limit
            || coefficients[row].bias < -half || coefficients[row].bias > half) {
            return false;
        }
    }

    return true;
}

/**
 * @brief 验证可选的预展开权重及其与写入区的关系。
 * @param[in] params 静态系数及可选权重。
 * @param[in] filter 原始卷积核描述。
 * @param[in] writes 输出数据与描述符的两个可写区间。
 * @return 权重表示及地址范围合法时为真。
 */
static bool nn_static_weights_are_valid(const cnn_static_conv_params_t *params,
                                        const conv2d_filter_i8_t *filter,
                                        const nn_memory_span_t *writes)
{
    if (params->packed_weights == NULL) {
        return params->packed_bytes == 0u;
    }

    const size_t bytes = conv2d_int8_packed_weights_size(filter);
    const nn_memory_span_t packed = {params->packed_weights, bytes};

    if (params->packed_bytes < bytes || !nn_memory_span_is_valid(packed)
        || (uintptr_t)packed.data % NN_ALIGN(int32_t) != 0u
        || nn_memory_spans_overlap(writes[0], packed)
        || nn_memory_spans_overlap(writes[1], packed)) {
        return false;
    }

    /* 展开权重用 int16_t 存放，仍须满足上面推导累加上限时使用的 int8_t 范围。 */
    for (size_t index = 0u; index < bytes / sizeof(*params->packed_weights); index++) {
        if (params->packed_weights[index] < INT8_MIN || params->packed_weights[index] > INT8_MAX) {
            return false;
        }
    }

    return true;
}

/**
 * @brief 对池化结果使用逐通道定点系数，省去峰值扫描。
 * @param[in] input 一维输入。
 * @param[in] config 卷积配置。
 * @param[in] shape 卷积与池化尺寸。
 * @param[in] coefficients 每个输出通道一组系数。
 * @param[out] output 每对相邻窗口一个输出码。
 * @return 无。
 */
static void nn_q28_pool_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                               const nn_conv_shape_t *shape, const cnn_requant_q28_t *coefficients,
                               uint8_t *output)
{
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled = shape->output_col / 2u;

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_count;
        const int32_t correction =
            nn_dot_correction(weights, shape->kernel_count, config->in_act.zp);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        const cnn_requant_q28_t quant = coefficients[channel];
        uint8_t *destination = output + (size_t)channel * pooled;

        /*
         * 同一通道的乘数非负，舍入和限幅也保持单调。每对累加值只需量化较大者。
         * 静态量化步长已知，末尾落单的位置无需参与定标。
         */
        int32_t first = 0;

        for (uint32_t col = 0u; col < pooled * 2u;) {
            int32_t sums[8];
            const uint32_t count = nn_conv_sums(&context, 0u, col, sums);

            for (uint32_t lane = 0u; lane < count; lane++) {
                const uint32_t position = col + lane;

                if ((position & 1u) == 0u) {
                    first = sums[lane];
                } else {
                    const int32_t maximum = sums[lane] > first ? sums[lane] : first;

                    destination[position / 2u] =
                        nn_q28_to_u8(maximum * quant.multiplier + quant.bias);
                }
            }

            col += count;
        }
    }
}

/**
 * @brief 复用预展开权重并将成对点积直接重定标。
 * @param[in] input 一维输入。
 * @param[in] config 卷积配置。
 * @param[in] shape 卷积与池化尺寸。
 * @param[in] params 静态系数和打包权重。
 * @param[out] output 连续的池化输出编码。
 * @return 无。
 */
static void nn_q28_packed_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                 const nn_conv_shape_t *shape,
                                 const cnn_static_conv_params_t *params, uint8_t *output)
{
    const nn_packed_conv_t conv = {input, config, shape, NULL};
    const uint32_t width = shape->output_col / 2u;
    const uint32_t row_stride = (shape->kernel_count + 3u) & ~3u;
    const uint32_t rows = config->filter->filter_num;

    /* 填窗只更新有效位置。补齐到四的倍数所需的空位在整个循环中保持为零。 */
    nn_packed_windows_t patches = {.values = {{0}}};

    for (uint32_t col = 0u; col < width; col++) {
        nn_packed_patch_fill(&conv, col * 2u, patches.values);

        for (uint32_t row = 0u; row < rows; row += 2u) {
            /* 通道数为奇数时，最后一组重复读取同一行权重，只写回一个通道。 */
            const int16_t *first = params->packed_weights + (size_t)row * row_stride;
            const int16_t *weights[2] = {first, row + 1u < rows ? first + row_stride : first};
            int32_t sums[4];

            nn_packed_patch_pair((const int16_t(*)[64])patches.values, weights, row_stride, sums);

            for (uint32_t lane = 0u; lane < 2u && row + lane < rows; lane++) {
                const cnn_requant_q28_t quant = params->coefficients[row + lane];
                const int32_t a = sums[lane * 2u], b = sums[lane * 2u + 1u];
                const int32_t peak = a > b ? a : b;

                output[(size_t)(row + lane) * width + col] =
                    nn_q28_to_u8(peak * quant.multiplier + quant.bias);
            }
        }
    }
}

/* 内部实现 · 预展开权重的地址检查和窗口复用 */

/**
 * @brief 读取打包内容前检查张量、配置和缓冲区描述符。
 * @param[in] input 输入描述符。
 * @param[in] config 卷积配置。
 * @param[in] output 输出描述符。
 * @param[in] context 打包权重和暂存区。
 * @return 成功为 CNN_NORMAL，否则返回指针或参数错误码。
 */
static int32_t nn_packed_validate_metadata(const conv2d_data_i8_t *input,
                                           const conv2d_config_i8_t *config,
                                           const conv2d_data_i8_t *output,
                                           const conv2d_packed_context_t *context)
{
    if (input == NULL || config == NULL || output == NULL || context == NULL) {
        return CNN_POINTER_NULL;
    }

    /* 逐级检查描述符的地址与对齐，再读取它所指向的下一层字段。 */
    if ((uintptr_t)input % NN_ALIGN(conv2d_data_i8_t) != 0u
        || (uintptr_t)config % NN_ALIGN(conv2d_config_i8_t) != 0u
        || (uintptr_t)output % NN_ALIGN(conv2d_data_i8_t) != 0u
        || (uintptr_t)context % NN_ALIGN(conv2d_packed_context_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (input->data == NULL || output->data == NULL || config->filter == NULL
        || config->out_act == NULL || context->weights == NULL || context->scratch == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)config->filter % NN_ALIGN(conv2d_filter_i8_t) != 0u
        || (uintptr_t)config->out_act % NN_ALIGN(quant_param_t) != 0u
        || (uintptr_t)context->weights % NN_ALIGN(int32_t) != 0u
        || (uintptr_t)context->scratch % NN_ALIGN(int32_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (config->filter->scale == NULL || config->filter->bias == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)config->filter->scale % NN_ALIGN(float) != 0u
        || (uintptr_t)config->filter->bias % NN_ALIGN(float) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    return CNN_NORMAL;
}

/**
 * @brief 检查打包权重和暂存区的容量、对齐及读写冲突。
 * @param[in] conv 尺寸已确定的卷积。
 * @param[in] output 待写入的输出张量。
 * @return 成功为 CNN_NORMAL，检查失败时返回缓冲区错误码。
 */
static int32_t nn_packed_validate_buffers(const nn_packed_conv_t *conv,
                                          const conv2d_data_i8_t *output)
{
    const conv2d_filter_i8_t *filter = conv->config->filter;
    const size_t output_count = (size_t)(conv->shape->output_col / 2u) * filter->filter_num;
    const size_t weights_size = conv2d_int8_packed_weights_size(filter);

    if (weights_size == 0u || conv->context->weights_size < weights_size
        || conv->context->scratch_size < output_count * sizeof(int32_t)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 四块数据区必须彼此分离，也不能覆盖推理期间仍要读取的描述符和模型参数。 */
    const nn_memory_span_t buffers[] = {
        {conv->input->data, (size_t)conv->input->col * conv->input->channel},
        {output->data, output_count},
        {conv->context->weights, weights_size},
        {conv->context->scratch, output_count * sizeof(int32_t)}};
    const nn_memory_span_t metadata[] = {
        {conv->input, sizeof(*conv->input)},
        {conv->config, sizeof(*conv->config)},
        {output, sizeof(*output)},
        {conv->context, sizeof(*conv->context)},
        {filter, sizeof(*filter)},
        {filter->data, (size_t)conv->shape->kernel_count * filter->filter_num},
        {filter->scale, (size_t)filter->filter_num * sizeof(float)},
        {filter->bias, (size_t)filter->filter_num * sizeof(float)},
        {conv->config->out_act, sizeof(*conv->config->out_act)}};

    for (size_t index = 0u; index < sizeof(buffers) / sizeof(buffers[0]); index++) {
        if (!nn_memory_span_is_valid(buffers[index])) {
            return CNN_DATA_EXCEPTION;
        }

        for (size_t other = 0u; other < index; other++) {
            if (nn_memory_spans_overlap(buffers[index], buffers[other])) {
                return CNN_DATA_EXCEPTION;
            }
        }

        for (size_t other = 0u; other < sizeof(metadata) / sizeof(metadata[0]); other++) {
            if (!nn_memory_span_is_valid(metadata[other])
                || nn_memory_spans_overlap(buffers[index], metadata[other])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    /* 写回输出量化参数时允许复用整个 in_act 字段，部分重叠会破坏相邻配置。 */
    const nn_memory_span_t quant = metadata[8];

    if (nn_memory_spans_overlap(quant, metadata[0])
        || (nn_memory_spans_overlap(quant, metadata[1])
            && conv->config->out_act != &conv->config->in_act)) {
        return CNN_DATA_EXCEPTION;
    }

    for (size_t index = 2u; index < 8u; index++) {
        if (nn_memory_spans_overlap(quant, metadata[index])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief 按打包权重的列顺序展开相邻窗口，使后续点积可以顺序读。
 * @param[in] conv 已检查的卷积与缓冲区。
 * @param[in] col 首个窗口的列号。
 * @param[out] patches 两行各 64 个半字的缓冲区。
 * @return 无。
 */
static void nn_packed_patch_fill(const nn_packed_conv_t *conv, uint32_t col, int16_t patches[2][64])
{
    const conv2d_data_i8_t *input = conv->input;
    const conv2d_config_i8_t *config = conv->config;

    /* 奇数宽度的末列只参与动态定标。复制该列供双窗口内核读取，峰值不变。 */
    const uint32_t second_col = col + 1u < conv->shape->output_col ? col + 1u : col;

    /* 输入按权重的顺序重排并减去零点一次，随后所有输出通道共享这两个窗口。 */
    for (uint32_t channel = 0u; channel < input->channel; channel++) {
        const uint8_t *source = input->data + (size_t)channel * input->col;

        for (uint32_t kc = 0u; kc < config->filter->col; kc++) {
            const uint32_t index = channel * config->filter->col + kc;
            const uint32_t shuffled = nn_patch_lane(index);

            patches[0][shuffled] = (int16_t)((int32_t)source[col + kc] - config->in_act.zp);
            patches[1][shuffled] = (int16_t)((int32_t)source[second_col + kc] - config->in_act.zp);
        }
    }
}

/**
 * @brief 两个输出通道复用两个输入窗口，交错计算四个点积。
 * @param[in] patches 两个已展开的窗口。
 * @param[in] weights 两行预展开权重。
 * @param[in] packed_count 补齐后每行的半字数，须为四的倍数。
 * @param[out] sums 按通道再按窗口排列的四个点积。
 * @return 无。
 */
static void nn_packed_patch_pair(const int16_t patches[2][64], const int16_t *const weights[2],
                                 uint32_t packed_count, int32_t sums[4])
{
    /* 两个输出通道分别与两个相邻窗口做点积。sum 的首位下标选通道，次位选窗口。 */
    int32_t sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;

    for (uint32_t index = 0u; index < packed_count; index += 4u) {
#if NN_HAS_ARM_DSP
        /* 一个 32 位字容纳两个有符号半字。每个点积用两条 SMLAD 累加四项。 */
        const uint32_t input00 = nn_read_u32(patches[0] + index);
        const uint32_t input01 = nn_read_u32(patches[0] + index + 2);
        const uint32_t input10 = nn_read_u32(patches[1] + index);
        const uint32_t input11 = nn_read_u32(patches[1] + index + 2);
        const uint32_t first_even = nn_read_u32(weights[0] + index);
        const uint32_t first_odd = nn_read_u32(weights[0] + index + 2);
        const uint32_t second_even = nn_read_u32(weights[1] + index);
        const uint32_t second_odd = nn_read_u32(weights[1] + index + 2);

        sum00 = nn_arm_smlad(input00, first_even, sum00);
        sum00 = nn_arm_smlad(input01, first_odd, sum00);
        sum01 = nn_arm_smlad(input10, first_even, sum01);
        sum01 = nn_arm_smlad(input11, first_odd, sum01);
        sum10 = nn_arm_smlad(input00, second_even, sum10);
        sum10 = nn_arm_smlad(input01, second_odd, sum10);
        sum11 = nn_arm_smlad(input10, second_even, sum11);
        sum11 = nn_arm_smlad(input11, second_odd, sum11);
#else
        /* 输入和权重做了同样的重排，标量实现可以按存储顺序直接相乘。 */
        for (uint32_t lane = 0u; lane < 4u; lane++) {
            const int32_t first_input = (int32_t)patches[0][index + lane];
            const int32_t second_input = (int32_t)patches[1][index + lane];

            sum00 += first_input * (int32_t)weights[0][index + lane];
            sum01 += second_input * (int32_t)weights[0][index + lane];
            sum10 += first_input * (int32_t)weights[1][index + lane];
            sum11 += second_input * (int32_t)weights[1][index + lane];
        }
#endif /* NN_HAS_ARM_DSP */
    }

    sums[0] = sum00;
    sums[1] = sum01;
    sums[2] = sum10;
    sums[3] = sum11;
}

/**
 * @brief 将预展开权重的池化点积写入暂存区并统计峰值。
 * @param[in] conv 包含可写暂存区的卷积上下文。
 * @param[out] maximum 用于动态定标的峰值。
 * @return 成功为 CNN_NORMAL，数值无效时为 CNN_DATA_EXCEPTION。
 */
static int32_t nn_packed_patch_collect(const nn_packed_conv_t *conv, float *maximum)
{
    const conv2d_filter_i8_t *filter = conv->config->filter;
    const uint32_t packed_count = (conv->shape->kernel_count + 3u) & ~3u;
    const uint32_t pooled_col = conv->shape->output_col / 2u;

    nn_packed_windows_t patches = {.values = {{0}}};
    int32_t channel_maximum[32];

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        channel_maximum[channel] = INT32_MIN;
    }

    for (uint32_t col = 0u; col < conv->shape->output_col; col += 2u) {
        nn_packed_patch_fill(conv, col, patches.values);

        for (uint32_t channel = 0u; channel < filter->filter_num; channel += 2u) {
            const bool has_second = channel + 1u < filter->filter_num;
            const int16_t *first = conv->context->weights + (size_t)channel * packed_count;
            const int16_t *weights[2] = {first, has_second ? first + packed_count : first};
            int32_t sums[4];

            nn_packed_patch_pair((const int16_t(*)[64])patches.values, weights, packed_count, sums);

            const int32_t first_maximum = sums[0] > sums[1] ? sums[0] : sums[1];
            const int32_t second_maximum = sums[2] > sums[3] ? sums[2] : sums[3];

            if (first_maximum > channel_maximum[channel]) {
                channel_maximum[channel] = first_maximum;
            }

            if (has_second && second_maximum > channel_maximum[channel + 1u]) {
                channel_maximum[channel + 1u] = second_maximum;
            }

            /* 峰值统计覆盖全部位置，工作区只保留完整池化窗口的结果。 */
            if (col + 1u < conv->shape->output_col) {
                const size_t offset = (size_t)channel * pooled_col + col / 2u;

                conv->context->scratch[offset] = first_maximum;
                if (has_second) {
                    conv->context->scratch[offset + pooled_col] = second_maximum;
                }
            }
        }
    }

    /* 循环外每通道只还原一次实数峰值。以零为下限，等价于对峰值应用 ReLU。 */
    *maximum = 0.0f;

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        const float value =
            (float)channel_maximum[channel] * (filter->scale[channel] * conv->config->in_act.scale)
            + filter->bias[channel];

        if (!isfinite(value)) {
            return CNN_DATA_EXCEPTION;
        }

        if (value > *maximum) {
            *maximum = value;
        }
    }

    return CNN_NORMAL;
}

/* 内部实现 · 最大池化的平面与行处理 */

/**
 * @brief 验证尺寸并一次算出池化分组，保留对外返回的单通道输出高度。
 * @param[in,out] shape 输入平面与待填充的输出尺寸。
 * @param[in] param 窗口和步幅。
 * @param[in] channels 独立池化的通道数。
 * @param[in] element_limit 当前接口允许的最大输入元素数。
 * @return 所有平面能安全寻址时为真。
 */
static inline bool nn_pool_shape_is_valid(nn_pool_shape_t *shape, const max_pool_config_t *param,
                                          uint32_t channels, uint32_t element_limit)
{
    if (param->row == 0u || param->col == 0u || param->stride == 0u || param->pad != 0u
        || param->row > shape->input_rows || param->col > shape->input_cols || channels == 0u
        || shape->input_rows > UINT32_MAX / shape->input_cols) {
        return false;
    }

    shape->input_plane = shape->input_rows * shape->input_cols;
    if (shape->input_plane > element_limit / channels) {
        return false;
    }

    /* 只计入完整窗口。无填充且池化步幅至少为 1，输出平面不会超过已核验的输入平面。 */
    shape->output_rows = (shape->input_rows - param->row) / param->stride + 1u;
    shape->output_cols = (shape->input_cols - param->col) / param->stride + 1u;
    shape->output_plane = shape->output_rows * shape->output_cols;

    /* 仅在行对恰好覆盖每个平面时跨通道连读。奇数高度的末行必须跳过，
     * 否则末行会和下一通道的首行组成一个并不存在的池化窗口。 */
    shape->group_count = channels;
    shape->pair_rows = 0u;
    if (param->row == 2u && param->col == 2u && param->stride == 2u) {
        if (shape->input_rows % 2u == 0u) {
            shape->group_count = 1u;
            shape->pair_rows = shape->output_rows * channels;
        } else {
            shape->pair_rows = shape->output_rows;
        }
    }

    return true;
}

/**
 * @brief 沿单行滑动窗口并选取最大的无符号编码。
 * @param[in] input 当前输入行。
 * @param[in] count 需要写入的输出元素数。
 * @param[in] param 池化核与步幅。
 * @param[out] output 一行池化结果。
 * @return 无。
 */
static void nn_maxpool_row_u8(const uint8_t *input, uint32_t count, const max_pool_config_t *param,
                              uint8_t *output)
{
    if (param->col == 2u && param->stride == 2u) {
        for (uint32_t col = 0u; col < count; col++) {
            const uint8_t first = input[col * 2u];
            const uint8_t second = input[col * 2u + 1u];

            output[col] = second > first ? second : first;
        }

        return;
    }

    for (uint32_t col = 0u; col < count; col++) {
        const uint8_t *window = input + col * param->stride;
        uint8_t maximum = window[0];

        for (uint32_t tap = 1u; tap < param->col; tap++) {
            if (window[tap] > maximum) {
                maximum = window[tap];
            }
        }

        output[col] = maximum;
    }
}

/**
 * @brief 按行配对读取四个编码，计算步幅为二的最大池化。
 * @param[in] input 连续的输入行对，通道边界不会截断行对。
 * @param[in] input_cols 输入行跨度，按元素计。
 * @param[in] rows 本组所有通道的输出行数。
 * @param[in] cols 输出列数。
 * @param[out] output 至少可写入 rows × cols 个元素的连续输出区。
 * @return 无。
 */
static void nn_maxpool2x2_u8(const uint8_t *input, uint32_t input_cols, uint32_t rows,
                             uint32_t cols, uint8_t *output)
{
    for (uint32_t row = 0u; row < rows; row++) {
        const uint8_t *top = input + (size_t)row * 2u * input_cols;
        const uint8_t *bottom = top + input_cols;

        for (uint32_t col = 0u; col < cols; col++) {
            const uint32_t left = 2u * col;
            const uint8_t upper = top[left] > top[left + 1u] ? top[left] : top[left + 1u];
            const uint8_t lower =
                bottom[left] > bottom[left + 1u] ? bottom[left] : bottom[left + 1u];

            output[col] = upper > lower ? upper : lower;
        }

        output += cols;
    }
}

/**
 * @brief 按已验证的通道分组执行字节最大池化。
 * @param[in] input 本组首个通道的输入数据。
 * @param[in] shape 单通道尺寸与每组配对行数。
 * @param[in] param 窗口和步幅。
 * @param[out] output 本组所有通道的连续输出区。
 * @return 无。
 */
static void nn_maxpool_group_u8(const uint8_t *input, const nn_pool_shape_t *shape,
                                const max_pool_config_t *param, uint8_t *output)
{
    if (shape->pair_rows != 0u) {
        nn_maxpool2x2_u8(input, shape->input_cols, shape->pair_rows, shape->output_cols, output);
        return;
    }

    /* 单行输入只需沿列滑动窗口。 */
    if (shape->input_rows == 1u) {
        nn_maxpool_row_u8(input, shape->output_cols, param, output);
        return;
    }

    for (uint32_t row = 0u; row < shape->output_rows; row++) {
        const uint8_t *row_start = input + row * param->stride * shape->input_cols;

        for (uint32_t col = 0u; col < shape->output_cols; col++) {
            const uint8_t *window = row_start + col * param->stride;
            uint8_t maximum = 0u;

            for (uint32_t y = 0u; y < param->row; y++) {
                const uint8_t *line = window + y * shape->input_cols;

                for (uint32_t x = 0u; x < param->col; x++) {
                    if (line[x] > maximum) {
                        maximum = line[x];
                    }
                }
            }

            output[row * shape->output_cols + col] = maximum;
        }
    }
}

/**
 * @brief 保持浮点比较次序，计算步幅为二的二乘二最大池化。
 * @param[in] input 连续的输入行对，通道边界不会截断行对。
 * @param[in] input_cols 输入行跨度，按元素计。
 * @param[in] rows 本组所有通道的输出行数。
 * @param[in] cols 输出列数。
 * @param[out] output 至少可写入 rows × cols 个元素的连续输出区。
 * @return 无。
 */
static void nn_maxpool2x2_f32(const float *input, uint32_t input_cols, uint32_t rows, uint32_t cols,
                              float *output)
{
    /*
     * 与通用路径一样按行用严格大于比较。并列时保留首值（包括正负零的符号）。
     * 首值为 NaN 时结果为 NaN，其他位置的 NaN 不更新峰值。读完整个窗口后才能原地写回。
     */
    for (uint32_t row = 0u; row < rows; row++) {
        const float *top = input + (size_t)row * 2u * input_cols;
        const float *bottom = top + input_cols;

        for (uint32_t col = 0u; col < cols; col++) {
            const uint32_t left = 2u * col;
            float maximum = top[left];

            if (top[left + 1u] > maximum) {
                maximum = top[left + 1u];
            }

            if (bottom[left] > maximum) {
                maximum = bottom[left];
            }

            if (bottom[left + 1u] > maximum) {
                maximum = bottom[left + 1u];
            }

            output[col] = maximum;
        }

        output += cols;
    }
}

/**
 * @brief 按已验证的通道分组执行浮点最大池化。
 * @param[in] input 本组首个通道的输入数据。
 * @param[in] shape 单通道尺寸与每组配对行数。
 * @param[in] param 窗口和步幅。
 * @param[out] output 本组所有通道的连续输出区。
 * @return 无。
 */
static void nn_maxpool_group_f32(const float *input, const nn_pool_shape_t *shape,
                                 const max_pool_config_t *param, float *output)
{
    if (shape->pair_rows != 0u) {
        nn_maxpool2x2_f32(input, shape->input_cols, shape->pair_rows, shape->output_cols, output);
        return;
    }

    if (shape->input_rows == 1u) {
        for (uint32_t col = 0u; col < shape->output_cols; col++) {
            const float *window = input + col * param->stride;
            float maximum = window[0];

            for (uint32_t tap = 1u; tap < param->col; tap++) {
                if (window[tap] > maximum) {
                    maximum = window[tap];
                }
            }

            output[col] = maximum;
        }

        return;
    }

    for (uint32_t row = 0u; row < shape->output_rows; row++) {
        const float *row_start = input + row * param->stride * shape->input_cols;

        for (uint32_t col = 0u; col < shape->output_cols; col++) {
            /* 以首个样本初始化才能处理全负窗口。仅第一行从第二列开始比较。 */
            const float *window = row_start + col * param->stride;
            float maximum = window[0];

            for (uint32_t dy = 0u; dy < param->row; dy++) {
                const float *line = window + dy * shape->input_cols;

                for (uint32_t dx = dy == 0u ? 1u : 0u; dx < param->col; dx++) {
                    if (line[dx] > maximum) {
                        maximum = line[dx];
                    }
                }
            }

            output[row * shape->output_cols + col] = maximum;
        }
    }
}

/* 内部实现 · 全局均值与通道门控 */

/**
 * @brief 计算有限浮点输入的通道均值，处理大幅值求和的溢出风险。
 * @param[in] row 非空的连续通道数据。
 * @param[in] width 通道内元素数。
 * @return 该通道的算术平均值。
 */
static float nn_finite_row_mean(const float *row, uint32_t width)
{
    double sum = 0.0;

#if DBL_MAX_EXP - FLT_MAX_EXP >= 31
    /* 指数范围足以累加最多 INT32_MAX 个有限的 float，最后一次除法后再转回 float。 */
    for (uint32_t index = 0u; index < width; index++) {
        sum += (double)row[index];
    }

    return (float)(sum / width);
#else
    /* 部分平台的 double 范围较小。先按行内最大绝对值归一化，避免中间和溢出。 */
    float magnitude = 0.0f;

    for (uint32_t index = 0; index < width; index++) {
        magnitude = fmaxf(magnitude, fabsf(row[index]));
    }

    if (magnitude != 0.0f) {
        for (uint32_t index = 0; index < width; index++) {
            sum += (double)row[index] / magnitude;
        }
    }

    /* 抵消累加舍入造成的轻微越界，确保恢复量纲后不超过原行的最大绝对值。 */
    return (float)(fmax(-1.0, fmin(1.0, sum / width)) * magnitude);
#endif /* DBL_MAX_EXP */
}

/**
 * @brief 在原地更新前检查通道核、张量和工作区的读写边界。
 * @param[in] data 特征图。
 * @param[in] capacity 特征图可用元素数。
 * @param[in] element_size 单个元素的字节数。
 * @param[in] params 通道数量、宽度及卷积核。
 * @param[in] workspace 每通道至少一个浮点元素的工作区。
 * @return 成功为 CNN_NORMAL，否则返回指针或参数错误码。
 */
static int32_t nn_eca_validate(const void *data, size_t capacity, size_t element_size,
                               const cnn_eca1d_params_t *params, cnn_eca1d_workspace_t workspace)
{
    if (data == NULL || params == NULL || workspace.data == NULL) {
        return CNN_POINTER_NULL;
    }

    const nn_memory_span_t descriptor = {params, sizeof(*params)};

    if ((uintptr_t)params % NN_ALIGN(cnn_eca1d_params_t) != 0u
        || !nn_memory_span_is_valid(descriptor)) {
        return CNN_DATA_EXCEPTION;
    }

    if (params->kernel == NULL) {
        return CNN_POINTER_NULL;
    }

    uint32_t count;

    if (!nn_shape_product_fits(params->channels, params->width, &count)
        || count > (size_t)INT32_MAX / element_size || count > capacity
        || params->channels > (uint32_t)INT32_MAX / sizeof(float)
        || params->channels > workspace.capacity || params->kernel_size > NN_ECA_MAX_TAPS
        || (params->kernel_size & 1u) == 0u
        || (element_size == sizeof(float) && (uintptr_t)data % NN_ALIGN(float) != 0u)
        || (uintptr_t)workspace.data % NN_ALIGN(float) != 0u
        || (uintptr_t)params->kernel % NN_ALIGN(float) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    /* 特征和工作区都会被改写。工作区每通道只需一个 float，先存均值，后存增益。 */
    const nn_memory_span_t spans[] = {{data, count * element_size},
                                      {workspace.data, params->channels * sizeof(float)},
                                      {params->kernel, params->kernel_size * sizeof(float)},
                                      descriptor};

    if (!nn_output_spans_are_valid(spans, sizeof(spans) / sizeof(spans[0]))) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t tap = 0u; tap < params->kernel_size; tap++) {
        if (!isfinite(params->kernel[tap])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief 延迟写回通道门值，避免覆盖相邻通道仍需读取的均值。
 * @param[in,out] means 每通道一个均值，完成后替换成门值。
 * @param[in] params 通道核及其有效长度。
 * @return 成功为 CNN_NORMAL，结果异常时为 CNN_DATA_EXCEPTION。
 */
static int32_t nn_eca_prepare_gates(float *means, const cnn_eca1d_params_t *params)
{
    const uint32_t radius = params->kernel_size / 2u;

    /*
     * 计算通道 c 时仍会读到 c - radius 的均值，故增益延迟 radius 个通道再写回。
     * 最大半径为 4，连同当前增益最多暂存 5 项。环形数组取 8 项，便于按位与回绕。
     */
    float pending[NN_ECA_PENDING_SIZE];
    const uint32_t mask = NN_ECA_PENDING_SIZE - 1u;

    for (uint32_t channel = 0u; channel < params->channels; channel++) {
        /* 首尾越界的通道视为零，只遍历落在有效范围内的核下标 [first, end)。 */
        const uint32_t first = channel < radius ? radius - channel : 0u;
        const uint32_t remaining = params->channels - channel;
        const uint32_t end = remaining <= radius ? remaining + radius : params->kernel_size;
        const uint32_t base = channel + first - radius;
        float logit = 0.0f;

        for (uint32_t tap = first; tap < end; tap++) {
            logit += means[base + (tap - first)] * params->kernel[tap];
        }

        if (!isfinite(logit)) {
            return CNN_DATA_EXCEPTION;
        }

        pending[channel & mask] = nn_math_sigmoid_stable(logit);

        if (channel >= radius) {
            means[channel - radius] = pending[(channel - radius) & mask];
        }
    }

    /* 最后一个窗口已读完。通道数小于半径时，所有增益都还在环形数组中。 */
    const uint32_t first_pending = params->channels > radius ? params->channels - radius : 0u;

    for (uint32_t channel = first_pending; channel < params->channels; channel++) {
        means[channel] = pending[channel & mask];
    }

    return CNN_NORMAL;
}

/**
 * @brief 按通道长度选择累加宽度，将零点修正移到循环外。
 * @param[in] row 通道起始位置。
 * @param[in] width 通道元素数。
 * @param[in] zero_point 激活零点。
 * @return 尚未乘量化步长的中心化总和。
 */
static float nn_eca_centered_sum(const uint8_t *row, uint32_t width, int32_t zero_point)
{
    /* 将逐项减零点合并为一次减法。按最坏情况 255 × width 选择有符号累加宽度。 */
    if (width <= (uint32_t)INT32_MAX / UINT8_MAX) {
        int32_t sum = 0;

        for (uint32_t index = 0u; index < width; index++) {
            sum += row[index];
        }

        return (float)(sum - zero_point * (int32_t)width);
    }

    int64_t sum = 0;

    for (uint32_t index = 0u; index < width; index++) {
        sum += row[index];
    }

    return (float)(sum - (int64_t)zero_point * width);
}
