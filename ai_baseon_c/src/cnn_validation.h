/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file cnn_validation.h
 * @brief CNN 私有的地址、张量大小和点积范围检查。
 *
 * 地址区间使用字节，张量形状使用元素。检查乘积上限后再计算指针偏移。
 * 调用方仍需保证实际容量，地址未回绕并不能证明对应的内存已分配。
 */

#ifndef AI_BASEON_C_CNN_VALIDATION_H_
#define AI_BASEON_C_CNN_VALIDATION_H_

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../include/ai_baseon_c/cnn.h"
#include "quantization.h"

/** @brief 只描述地址范围，不取得内存所有权。 */
typedef struct nn_memory_span {
    const void *data; /*!< 区域首地址。 */
    size_t size;      /*!< 区域长度，单位为字节。 */
} nn_memory_span_t;

/** @brief 已检查乘积的卷积几何，长度均以元素计。 */
typedef struct nn_conv_shape {
    uint32_t output_row;   /*!< 输出行数。 */
    uint32_t output_col;   /*!< 输出列数。 */
    uint32_t input_plane;  /*!< 每个输入通道的元素数。 */
    uint32_t output_plane; /*!< 每个输出通道的元素数。 */
    uint32_t kernel_plane; /*!< 单个通道的核面积。 */
    uint32_t kernel_count; /*!< 全部输入通道参与一次点积的权重数。 */
    uint32_t output_count; /*!< 全部输出通道的元素数。 */
} nn_conv_shape_t;

/**
 * @brief 以单字节前缀探测目标 ABI 的成员对齐，无需分配运行时对象。
 * @param[in] type 可拼接成结构体标签的单个类型名。
 */
#define NN_DECLARE_ALIGNMENT(type)                                                                 \
    struct nn_alignment_##type {                                                                   \
        unsigned char prefix;                                                                      \
        type value;                                                                                \
    }

/**
 * @brief 取得已声明探测类型的自然对齐间距，供地址检查使用。
 * @param[in] type 已通过 NN_DECLARE_ALIGNMENT 声明的类型名。
 * @return 从结构体起点到目标成员的字节偏移量。
 */
#define NN_ALIGN(type) (offsetof(struct nn_alignment_##type, value))

NN_DECLARE_ALIGNMENT(float);
NN_DECLARE_ALIGNMENT(int32_t);
NN_DECLARE_ALIGNMENT(quant_param_t);
NN_DECLARE_ALIGNMENT(conv2d_data_t);
NN_DECLARE_ALIGNMENT(conv2d_data_i8_t);
NN_DECLARE_ALIGNMENT(conv2d_filter_i8_t);
NN_DECLARE_ALIGNMENT(conv2d_config_i8_t);
NN_DECLARE_ALIGNMENT(conv2d_packed_context_t);
NN_DECLARE_ALIGNMENT(conv1d_folded_filter_t);
NN_DECLARE_ALIGNMENT(cnn_static_conv_params_t);
NN_DECLARE_ALIGNMENT(cnn_requant_q28_t);
NN_DECLARE_ALIGNMENT(cnn_eca1d_params_t);

#undef NN_DECLARE_ALIGNMENT

/**
 * @brief 先检查范围再计算尺寸乘积，保证有符号滑窗坐标可表示。
 *
 * 补零时输入坐标可能为负。乘法前先检查上限，保证尺寸也能用 int32_t 表示。
 * @param[in] first 第一个维度。
 * @param[in] second 第二个维度。
 * @param[out] result 检查成功时写入元素个数。
 * @return 两个维度和乘积均有效时为真。
 */
static bool nn_shape_product_fits(uint32_t first, uint32_t second, uint32_t *result)
{
    if (first == 0u || second == 0u || first > (uint32_t)INT32_MAX / second) {
        return false;
    }

    *result = first * second;

    return true;
}

/**
 * @brief 在构造尾地址前排除空区间和地址回绕。
 * @param[in] memory 按字节描述的存储区。
 * @return 区间非空且最后一个字节可寻址时为真。
 */
static bool nn_memory_span_is_valid(nn_memory_span_t memory)
{
    return memory.data != NULL && memory.size != 0u
           && memory.size - 1u <= UINTPTR_MAX - (uintptr_t)memory.data;
}

/**
 * @brief 比较起点距离与区间长度，避免先计算越界的尾指针。
 * @param[in] first 第一个已校验区间。
 * @param[in] second 第二个已校验区间。
 * @return 两个区间至少共享一个字节时为真。
 */
static bool nn_memory_spans_overlap(nn_memory_span_t first, nn_memory_span_t second)
{
    const uintptr_t first_address = (uintptr_t)first.data;
    const uintptr_t second_address = (uintptr_t)second.data;

    /* 比较起点间距，避免计算末尾地址时回绕。间距恰好等于长度时两段相邻。 */
    return first_address <= second_address ? second_address - first_address < first.size
                                           : first_address - second_address < second.size;
}

/**
 * @brief 检查输出数据、输出描述符及只读区间之间的写入冲突。
 *
 * 前两段分别写入输出数据和描述符，必须彼此独立，也不能覆盖任何只读段。
 * @param[in] spans 前两项可写，其余项只读。
 * @param[in] count 区间数，至少为二。
 * @return 所有区间有效且写入互不干扰时为真。
 */
static bool nn_output_spans_are_valid(const nn_memory_span_t *spans, size_t count)
{
    for (size_t index = 0u; index < count; index++) {
        if (!nn_memory_span_is_valid(spans[index])
            || (index > 0u && nn_memory_spans_overlap(spans[0], spans[index]))
            || (index > 1u && nn_memory_spans_overlap(spans[1], spans[index]))) {
            return false;
        }
    }

    return true;
}

/**
 * @brief 按字节激活的编码范围检查量化参数。
 * @param[in] quant 有效的参数描述符。
 * @return 步长有限且为正、零点可表示时为真。
 */
static bool nn_quant_is_valid(const quant_param_t *quant)
{
    return nn_quant_metadata_is_valid(quant->scale, quant->zp);
}

/**
 * @brief 检查卷积几何、点积上界和所选路径需读取的参数。
 *
 * 使用预先生成的定点系数时，调用方单独校验系数，可省略逐通道浮点参数。
 * @param[in] input 量化输入。
 * @param[in] config 卷积描述符。
 * @param[out] shape 安全的平面与总元素数。
 * @param[in] require_float_params 非零时检查逐通道浮点参数。
 * @return 成功为 CNN_NORMAL，否则返回相应的指针或数据错误码。
 */
static int32_t nn_conv_validate_params(const conv2d_data_i8_t *input,
                                       const conv2d_config_i8_t *config, nn_conv_shape_t *shape,
                                       bool require_float_params)
{
    uint32_t total, weight_count;

    if (input == NULL || config == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)input % NN_ALIGN(conv2d_data_i8_t) != 0u
        || (uintptr_t)config % NN_ALIGN(conv2d_config_i8_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    const conv2d_filter_i8_t *filter = config->filter;

    if (input->data == NULL || filter == NULL || config->out_act == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)filter % NN_ALIGN(conv2d_filter_i8_t) != 0u
        || (uintptr_t)config->out_act % NN_ALIGN(quant_param_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (filter->data == NULL
        || (require_float_params && (filter->scale == NULL || filter->bias == NULL))) {
        return CNN_POINTER_NULL;
    }

    /* 动态模式会根据本帧重新写出量化参数，只有静态模式要求调用方预先填好输出尺度。 */
    if (!nn_quant_is_valid(&config->in_act) || (config->dynamic != 0 && config->dynamic != 1)
        || (!config->dynamic && !nn_quant_is_valid(config->out_act)) || input->row == 0u
        || input->col == 0u || input->channel == 0u || filter->row == 0u || filter->col == 0u
        || filter->filter_num == 0u || filter->channel != input->channel || config->stride == 0u
        || config->stride > (uint32_t)INT32_MAX || input->row > (uint32_t)INT32_MAX
        || input->col > (uint32_t)INT32_MAX || config->pad > ((uint32_t)INT32_MAX - input->row) / 2u
        || config->pad > ((uint32_t)INT32_MAX - input->col) / 2u
        || filter->row > input->row + 2u * config->pad
        || filter->col > input->col + 2u * config->pad) {
        return CNN_DATA_EXCEPTION;
    }

    shape->output_row =
        input->row == 1u && filter->row == 1u
            ? 1u
            : cal_conv_out_len(input->row, config->pad, filter->row, config->stride);
    shape->output_col = cal_conv_out_len(input->col, config->pad, filter->col, config->stride);

    /* 核大小限制单次点积的累加范围。输出总量还要能换算成 int32_t 暂存区的字节数。 */
    if (!nn_shape_product_fits(input->row, input->col, &shape->input_plane)
        || !nn_shape_product_fits(shape->input_plane, input->channel, &total)
        || !nn_shape_product_fits(filter->row, filter->col, &shape->kernel_plane)
        || !nn_shape_product_fits(shape->kernel_plane, input->channel, &shape->kernel_count)
        || shape->kernel_count > NN_MAX_MACS
        || !nn_shape_product_fits(shape->kernel_count, filter->filter_num, &weight_count)
        || !nn_shape_product_fits(shape->output_row, shape->output_col, &shape->output_plane)
        || !nn_shape_product_fits(shape->output_plane, filter->filter_num, &shape->output_count)
        || shape->output_count > (uint32_t)INT32_MAX / sizeof(int32_t)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 使用预计算定点系数的路径不读取浮点权重尺度和偏置。 */
    if (!require_float_params) {
        return CNN_NORMAL;
    }

    const size_t row_bytes = (size_t)filter->filter_num * sizeof(float);

    if ((uintptr_t)filter->scale % NN_ALIGN(float) != 0u
        || (uintptr_t)filter->bias % NN_ALIGN(float) != 0u
        || !nn_memory_span_is_valid((nn_memory_span_t){filter->scale, row_bytes})
        || !nn_memory_span_is_valid((nn_memory_span_t){filter->bias, row_bytes})) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t channel = 0u; channel < filter->filter_num; channel++) {
        const float multiplier = filter->scale[channel] * config->in_act.scale;

        if (!isfinite(filter->scale[channel]) || filter->scale[channel] <= 0.0f
            || !isfinite(multiplier) || multiplier <= 0.0f || !isfinite(filter->bias[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief 为需要浮点步长的卷积校验张量和逐通道参数。
 * @param[in] input 量化输入。
 * @param[in] config 卷积描述符。
 * @param[out] shape 校验得到的几何参数。
 * @return 成功为 CNN_NORMAL，否则返回参数校验错误码。
 */
static int32_t nn_conv_validate(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                nn_conv_shape_t *shape)
{
    return nn_conv_validate_params(input, config, shape, true);
}

#endif /* AI_BASEON_C_CNN_VALIDATION_H_ */
