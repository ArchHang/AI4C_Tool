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
 * @file cnn_validation.h
 * @brief CNN 私有的地址、张量大小和点积范围检查。
 *
 * 地址区间使用字节，张量形状使用元素。检查乘积上限后再计算指针偏移。
 * 调用方仍需保证实际容量，地址未回绕并不能证明对应的内存已分配。
 */

#ifndef AI_BASEON_C_CNN_VALIDATION_H_
#define AI_BASEON_C_CNN_VALIDATION_H_

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "../include/ai_baseon_c/cnn.h"
#include "quantization.h"

/* 在目标 ABI 上用字节前缀后的成员偏移检查自然对齐。探测类型不占用运行内存。 */
#define NN_DECLARE_ALIGNMENT(type)                                                                 \
    struct nn_alignment_##type {                                                                   \
        unsigned char prefix;                                                                      \
        type value;                                                                                \
    }
#define NN_ALIGN(type) offsetof(struct nn_alignment_##type, value)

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

/* 补零时输入坐标可能为负。乘法前先检查上限，保证尺寸也能用 int32_t 表示。 */
static int32_t nn_shape_product(uint32_t first, uint32_t second, uint32_t *result)
{
    if (first == 0u || second == 0u || first > (uint32_t)INT32_MAX / second) {
        return 0;
    }

    *result = first * second;

    return 1;
}

typedef struct nn_memory_span {
    const void *data;
    size_t size;
} nn_memory_span_t;

static int32_t nn_memory_span_valid(nn_memory_span_t memory)
{
    return memory.data != NULL && memory.size != 0
           && memory.size - 1 <= UINTPTR_MAX - (uintptr_t)memory.data;
}

static int32_t nn_memory_span_overlap(nn_memory_span_t first, nn_memory_span_t second)
{
    const uintptr_t first_address = (uintptr_t)first.data;
    const uintptr_t second_address = (uintptr_t)second.data;

    /* 比较起点间距，避免计算末尾地址时回绕。间距恰好等于长度时两段相邻。 */
    return first_address <= second_address ? second_address - first_address < first.size
                                           : first_address - second_address < second.size;
}

/* 前两段分别写入输出数据和描述符，必须彼此独立，也不能覆盖任何只读段。 */
static int32_t nn_output_spans_valid(const nn_memory_span_t *spans, size_t count)
{
    for (size_t index = 0; index < count; index++) {
        if (!nn_memory_span_valid(spans[index])
            || (index > 0 && nn_memory_span_overlap(spans[0], spans[index]))
            || (index > 1 && nn_memory_span_overlap(spans[1], spans[index]))) {
            return 0;
        }
    }

    return 1;
}

/* 平面大小、卷积核大小和输出大小均以元素计。kernel_size 包含所有输入通道。 */
typedef struct nn_conv_shape {
    uint32_t output_row;
    uint32_t output_col;
    uint32_t input_plane;
    uint32_t output_plane;
    uint32_t kernel_plane;
    uint32_t kernel_size;
    uint32_t output_size;
} nn_conv_shape_t;

static int32_t nn_quant_valid(const quant_param_t *quant)
{
    return nn_quant_metadata_is_valid(quant->scale, quant->zp);
}

/* 使用预先生成的定点系数时，调用方单独校验系数，可省略逐通道浮点参数。 */
static int32_t nn_conv_validate_params(const conv2d_data_i8_t *input,
                                       const conv2d_config_i8_t *config, nn_conv_shape_t *shape,
                                       int32_t float_params)
{
    uint32_t total, weight_size;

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

    if (filter->data == NULL || (float_params && (filter->scale == NULL || filter->bias == NULL))) {
        return CNN_POINTER_NULL;
    }

    /* 动态模式会根据本帧重新写出量化参数，只有静态模式要求调用方预先填好输出尺度。 */
    if (!nn_quant_valid(&config->in_act) || (config->dynamic != 0 && config->dynamic != 1)
        || (!config->dynamic && !nn_quant_valid(config->out_act)) || input->row == 0
        || input->col == 0 || input->channel == 0 || filter->row == 0 || filter->col == 0
        || filter->filter_num == 0 || filter->channel != input->channel || config->stride == 0
        || config->stride > (uint32_t)INT32_MAX || input->row > (uint32_t)INT32_MAX
        || input->col > (uint32_t)INT32_MAX || config->pad > ((uint32_t)INT32_MAX - input->row) / 2
        || config->pad > ((uint32_t)INT32_MAX - input->col) / 2
        || filter->row > input->row + 2 * config->pad
        || filter->col > input->col + 2 * config->pad) {
        return CNN_DATA_EXCEPTION;
    }

    shape->output_row =
        input->row == 1 && filter->row == 1
            ? 1
            : cal_conv_out_len(input->row, config->pad, filter->row, config->stride);
    shape->output_col = cal_conv_out_len(input->col, config->pad, filter->col, config->stride);

    /* 核大小限制单次点积的累加范围。输出总量还要能换算成 int32_t 暂存区的字节数。 */
    if (!nn_shape_product(input->row, input->col, &shape->input_plane)
        || !nn_shape_product(shape->input_plane, input->channel, &total)
        || !nn_shape_product(filter->row, filter->col, &shape->kernel_plane)
        || !nn_shape_product(shape->kernel_plane, input->channel, &shape->kernel_size)
        || shape->kernel_size > NN_MAX_MACS
        || !nn_shape_product(shape->kernel_size, filter->filter_num, &weight_size)
        || !nn_shape_product(shape->output_row, shape->output_col, &shape->output_plane)
        || !nn_shape_product(shape->output_plane, filter->filter_num, &shape->output_size)
        || shape->output_size > (uint32_t)INT32_MAX / sizeof(int32_t)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 使用预计算定点系数的路径不读取浮点权重尺度和偏置。 */
    if (!float_params) {
        return CNN_NORMAL;
    }

    const size_t row_bytes = (size_t)filter->filter_num * sizeof(float);

    if ((uintptr_t)filter->scale % NN_ALIGN(float) != 0u
        || (uintptr_t)filter->bias % NN_ALIGN(float) != 0u
        || !nn_memory_span_valid((nn_memory_span_t){filter->scale, row_bytes})
        || !nn_memory_span_valid((nn_memory_span_t){filter->bias, row_bytes})) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const float multiplier = filter->scale[channel] * config->in_act.scale;

        if (!isfinite(filter->scale[channel]) || filter->scale[channel] <= 0.0f
            || !isfinite(multiplier) || multiplier <= 0.0f || !isfinite(filter->bias[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

static int32_t nn_conv_validate(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                nn_conv_shape_t *shape)
{
    return nn_conv_validate_params(input, config, shape, 1);
}

#endif /* AI_BASEON_C_CNN_VALIDATION_H_ */
