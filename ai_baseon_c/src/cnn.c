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
 * @file cnn.c
 * @brief 可移植 CNN 张量算子库实现（fp32 与 int8 量化推理）
 *
 * 特征按 [通道][行][列] 连续排列。浮点卷积按通道、核行、核列的顺序累加；
 * INT8 卷积先求 int32 点积，再按输出通道重定标。动态量化可复用调用方的
 * 累加缓冲，省去第二遍卷积。静态 Q28 系数在模型导出时确定。
 */

#include "../include/ai_baseon_c/cnn.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

#include "kernels/nn_dot.h"
#include "kernels/nn_silu_s8.h"
#include "nn_math.h"
#include "quantization.h"

#define BN_EPS (1e-5f)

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

typedef struct nn_fir_param {
    uint32_t input_size;
    uint32_t output_size;
    uint32_t channels;
    uint32_t kernel;
    float scale;
    float shift;
} nn_fir_param_t;

/* 单独编译连续的一维卷积循环，便于 GCC 在不受外层检查干扰的情况下向量化。 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void nn_fir_sums(const float *restrict input, const float *restrict weights,
                        float *restrict output, const nn_fir_param_t *param)
{
    const uint32_t output_size = param->output_size;

    for (uint32_t index = 0; index < output_size; index++) {
        output[index] = 0.0f;
    }

    /* 固定一个核系数，沿输出行连续读写。相邻输出可以并行，每个点的累加顺序不变。 */
    for (uint32_t channel = 0; channel < param->channels; channel++) {
        const float *values = input + (size_t)channel * param->input_size;
        const float *kernel = weights + (size_t)channel * param->kernel;

        for (uint32_t tap = 0; tap < param->kernel; tap++) {
            const float weight = kernel[tap];
            const float *source = values + tap;

            for (uint32_t index = 0; index < output_size; index++) {
                output[index] += weight * source[index];
            }
        }
    }
}

static void nn_fir_accumulate(const float *restrict input, const float *restrict weights,
                              float *restrict output, const nn_fir_param_t *param)
{
    nn_fir_sums(input, weights, output, param);

    /* 等所有输入通道累加完，再对每个输出值做一次批归一化（BN）的缩放和平移。 */
    for (uint32_t index = 0; index < param->output_size; index++) {
        output[index] = output[index] * param->scale + param->shift;
    }
}

/* 每块暂存 64 个浮点累加值，占 256 字节。块长取偶数，池化窗口不会跨块。 */
enum { NN_FP32_POOL_TILE = 64 };

static float nn_pool_relu_pair(float first, float second)
{
    /* 与分开执行 leaky_relu(0) 和最大池化保持一致，包括负零和相等时取第一个值。 */
    first = first < 0.0f ? first * 0.0f : first;
    second = second < 0.0f ? second * 0.0f : second;

    return second > first ? second : first;
}

static void nn_folded_pool_channel(const float *restrict input, const float *restrict weights,
                                   float *restrict output, const nn_fir_param_t *param)
{
    /* 单通道、长度为 5 的卷积核直接算相邻两点，随即加偏置、激活并池化。 */
    if (param->channels == 1 && param->kernel == 5) {
        for (uint32_t position = 0; position < param->output_size; position += 2) {
            float first = 0.0f;
            float second = 0.0f;

            for (uint32_t tap = 0; tap < 5; tap++) {
                first += weights[tap] * input[position + tap];
                second += weights[tap] * input[position + tap + 1];
            }

            output[position / 2] = nn_pool_relu_pair(first + param->shift, second + param->shift);
        }

        return;
    }

    /* 其他核分块复用同一数组。只移动首列，跨通道的间距仍是整行输入长度。 */
    float sums[NN_FP32_POOL_TILE];
    nn_fir_param_t tile = *param;

    for (uint32_t start = 0; start < param->output_size; start += tile.output_size) {
        const uint32_t remaining = param->output_size - start;

        tile.output_size = remaining < NN_FP32_POOL_TILE ? remaining : NN_FP32_POOL_TILE;
        nn_fir_sums(input + start, weights, sums, &tile);

        for (uint32_t lane = 0; lane < tile.output_size; lane += 2) {
            output[(start + lane) / 2] =
                nn_pool_relu_pair(sums[lane] + tile.shift, sums[lane + 1] + tile.shift);
        }
    }
}

int32_t conv1d_fp32_relu_maxpool2(const conv2d_data_t *input, const conv1d_folded_filter_t *filter,
                                  conv2d_data_t *output, size_t output_capacity)
{
    if (input == NULL || filter == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)input % _Alignof(conv2d_data_t) != 0
        || (uintptr_t)filter % _Alignof(conv1d_folded_filter_t) != 0
        || (uintptr_t)output % _Alignof(conv2d_data_t) != 0
        || !nn_memory_span_valid((nn_memory_span_t){input, sizeof(*input)})
        || !nn_memory_span_valid((nn_memory_span_t){filter, sizeof(*filter)})
        || !nn_memory_span_valid((nn_memory_span_t){output, sizeof(*output)})) {
        return CNN_DATA_EXCEPTION;
    }

    if (input->data == NULL || filter->weights == NULL || filter->bias == NULL
        || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    if (input->row != 1 || input->channel != filter->input_channels || filter->kernel == 0
        || filter->kernel >= input->col || (uintptr_t)input->data % _Alignof(float) != 0
        || (uintptr_t)filter->weights % _Alignof(float) != 0
        || (uintptr_t)filter->bias % _Alignof(float) != 0
        || (uintptr_t)output->data % _Alignof(float) != 0) {
        return CNN_DATA_EXCEPTION;
    }

    /* 池化只保留完整的两点窗口。后面只计算 2 * pooled 个卷积值，省去落单的末列。 */
    const uint32_t pooled = (input->col - filter->kernel + 1u) / 2u;
    uint32_t input_size, kernel_size, weight_size, output_size;

    if (!nn_shape_product(input->col, input->channel, &input_size)
        || !nn_shape_product(filter->kernel, input->channel, &kernel_size)
        || !nn_shape_product(kernel_size, filter->output_channels, &weight_size)
        || !nn_shape_product(pooled, filter->output_channels, &output_size)
        || input_size > (uint32_t)INT32_MAX / sizeof(float)
        || weight_size > (uint32_t)INT32_MAX / sizeof(float)
        || output_size > (uint32_t)INT32_MAX / sizeof(float) || output_size > output_capacity) {
        return CNN_DATA_EXCEPTION;
    }

    /* 先检查地址范围和所有偏置，避免写了部分通道后才发现错误。 */
    const nn_memory_span_t regions[] = {{output->data, output_size * sizeof(float)},
                                        {output, sizeof(*output)},
                                        {input->data, input_size * sizeof(float)},
                                        {filter->weights, weight_size * sizeof(float)},
                                        {filter->bias, filter->output_channels * sizeof(float)},
                                        {input, sizeof(*input)},
                                        {filter, sizeof(*filter)}};

    if (!nn_output_spans_valid(regions, sizeof(regions) / sizeof(regions[0]))) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t channel = 0; channel < filter->output_channels; channel++) {
        if (!isfinite(filter->bias[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    /* 缩放已合入权重，各位置只需再加本通道的偏置。 */
    for (uint32_t channel = 0; channel < filter->output_channels; channel++) {
        const nn_fir_param_t fir = {input->col,     pooled * 2u, input->channel,
                                    filter->kernel, 1.0f,        filter->bias[channel]};

        nn_folded_pool_channel(input->data, filter->weights + (size_t)channel * kernel_size,
                               output->data + (size_t)channel * pooled, &fir);
    }

    output->row = 1;
    output->col = pooled;
    output->channel = filter->output_channels;

    return CNN_NORMAL;
}

uint32_t cal_conv_out_len(uint32_t raw_len, uint32_t pad_len, uint32_t filter_len, uint32_t stride)
{
    if (raw_len == 0 || filter_len == 0 || stride == 0 || pad_len > (UINT32_MAX - raw_len) / 2
        || filter_len > raw_len + 2 * pad_len) {
        return 0;
    }

    const uint32_t extent = (raw_len + 2 * pad_len - filter_len) / stride;

    return extent == UINT32_MAX ? 0 : extent + 1;
}

/* =============================== fp32 算子 =============================== */

typedef struct nn_conv_f32_context {
    const conv2d_data_t *input;
    const conv2d_config_t *config;
    uint32_t rows;
    uint32_t columns;
    uint32_t input_plane;
    uint32_t kernel_plane;
    uint32_t weights_per_filter;
} nn_conv_f32_context_t;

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

    if (config->stride == 0 || config->stride > (uint32_t)INT32_MAX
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

    if (!nn_shape_product(input->row, input->col, &geometry->input_plane)
        || !nn_shape_product(geometry->input_plane, input->channel, &input_count)
        || !nn_shape_product(filter->row, filter->col, &geometry->kernel_plane)
        || !nn_shape_product(geometry->kernel_plane, filter->channel, &geometry->weights_per_filter)
        || !nn_shape_product(geometry->weights_per_filter, filter->filter_num, &weight_count)
        || !nn_shape_product(geometry->rows, geometry->columns, &output_count)
        || !nn_shape_product(output_count, filter->filter_num, &output_count)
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

    if (!nn_output_spans_valid(spans, sizeof(spans) / sizeof(spans[0]))) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t channel = 0; channel < bn->size; channel++) {
        if (!isfinite(bn->mean[channel]) || !isfinite(bn->var[channel])
            || bn->var[channel] + BN_EPS <= 0.0f || !isfinite(bn->gamma[channel])
            || !isfinite(bn->beta[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

typedef struct nn_conv_f32_scan {
    uint32_t input_width;
    uint32_t output_width;
    uint32_t stride;
    uint32_t padding;
} nn_conv_f32_scan_t;

/* 固定一个核系数，只遍历落在输入行内的输出列，省去内层逐点判断补零的开销。 */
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

static void nn_conv_f32_row(const nn_conv_f32_context_t *geometry, const float *weights,
                            int32_t origin_row, float *output)
{
    const conv2d_data_t *input = geometry->input;
    const conv2d_config_t *config = geometry->config;
    const conv2d_filter_t *filter = config->filter;
    const nn_conv_f32_scan_t scan = {input->col, geometry->columns, config->stride, config->pad};

    for (uint32_t col = 0; col < geometry->columns; col++) {
        output[col] = 0.0f;
    }

    /* 只累加与输入相交的核行。窗口完全落在补零区时卷积和为零，调用方仍会应用 BN。 */
    if (origin_row >= (int32_t)input->row) {
        return;
    }

    const uint32_t first = origin_row < 0 ? (uint32_t)-origin_row : 0u;
    const uint32_t available = (uint32_t)((int32_t)input->row - origin_row);
    const uint32_t end = available < filter->row ? available : filter->row;

    for (uint32_t channel = 0; channel < input->channel; channel++) {
        const float *plane = input->data + channel * geometry->input_plane;
        const float *kernel = weights + channel * geometry->kernel_plane;

        for (uint32_t row = first; row < end; row++) {
            const uint32_t in_row = (uint32_t)(origin_row + (int32_t)row);
            const float *values = plane + in_row * input->col;
            const float *taps = kernel + row * filter->col;

            for (uint32_t tap = 0; tap < filter->col; tap++) {
                nn_conv_f32_add_tap(values, taps[tap], tap, &scan, output);
            }
        }
    }
}

int conv2d_bn_no_bias(conv2d_data_t *input, conv2d_config_t *config, conv2d_data_t *output)
{
    nn_conv_f32_context_t geometry;
    const int32_t status = nn_conv_f32_validate(input, config, output, &geometry);

    if (status != CNN_NORMAL) {
        return status;
    }

    const batch_norm2d_t *bn = config->bn;
    const conv2d_filter_t *filter = config->filter;
    const int32_t is_1d = input->row == 1u && filter->row == 1u;

    /* 单行输入配单行卷积核时按一维信号处理，只在左右补零。 */
    const int32_t pad_rows = is_1d ? 0 : (int32_t)config->pad;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        /* 把推理时的 BN 写成 scale * 卷积和 + shift。每个通道只需求一次平方根。 */
        const float scale = bn->gamma[channel] / sqrtf(bn->var[channel] + BN_EPS);
        const float shift = bn->beta[channel] - bn->mean[channel] * scale;

        if (!isfinite(scale) || !isfinite(shift)) {
            return CNN_DATA_EXCEPTION;
        }

        const float *weights = filter->data + channel * geometry.weights_per_filter;
        float *plane = output->data + (size_t)channel * geometry.rows * geometry.columns;

        /* 一维卷积无补零且步幅为 1 时可连续扫描整行，其余情况逐行确定有效范围。 */
        if (is_1d && config->pad == 0 && config->stride == 1u) {
            const nn_fir_param_t fir = {
                input->col, geometry.columns, input->channel, filter->col, scale, shift};

            nn_fir_accumulate(input->data, weights, plane, &fir);
        } else {
            for (uint32_t row = 0; row < geometry.rows; row++) {
                float *result = plane + row * geometry.columns;
                const int32_t origin = (int32_t)(row * config->stride) - pad_rows;

                nn_conv_f32_row(&geometry, weights, origin, result);

                for (uint32_t col = 0; col < geometry.columns; col++) {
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

int leaky_relu(float neg_slope, float *inp, uint32_t inp_size, float *output)
{
    if (inp == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if (inp == output) {
        for (uint32_t index = 0; index < inp_size; index++) {
            const float value = inp[index];

            inp[index] = value < 0.0f ? value * neg_slope : value;
        }
    } else {
        /* 输入和输出分开时，用 restrict 告知编译器两者不重叠，便于向量化。 */
        const float *restrict values = inp;
        float *restrict result = output;

        for (uint32_t index = 0; index < inp_size; index++) {
            const float value = values[index];

            result[index] = value < 0.0f ? value * neg_slope : value;
        }
    }

    return CNN_NORMAL;
}

int softmax(const float *inp, uint32_t size, float *output)
{
    if (inp == NULL || output == NULL || size == 0u) {
        return CNN_POINTER_NULL;
    }

    /* 寻找最大值时一并检查所有输入。这样即使原地计算遇到非法值，也能保留原数据。 */
    float maximum = inp[0];

    if (!isfinite(maximum)) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t index = 1; index < size; index++) {
        if (!isfinite(inp[index])) {
            return CNN_DATA_EXCEPTION;
        }

        if (inp[index] > maximum) {
            maximum = inp[index];
        }
    }

    /* 统一减去最大值不改变归一化结果。指数项都不超过 1，且至少有一项为 1。 */
    float sum = 0.0f;

    for (uint32_t index = 0; index < size; index++) {
        output[index] = nn_math_exp_nonpositive(inp[index] - maximum);
        sum += output[index];
    }

    for (uint32_t index = 0; index < size; index++) {
        output[index] /= sum;
    }

    return CNN_NORMAL;
}

uint32_t argmax(const float *inp, uint32_t size, float *max_val)
{
    uint32_t i, idx = 0;
    float m;

    if (!inp || size == 0) {
        if (max_val) {
            *max_val = 0.0f;
        }

        return 0;
    }

    m = inp[0];

    /* 只在严格变大时更新，让并列最大值稳定地返回第一个下标。 */
    for (i = 1; i < size; i++) {
        if (inp[i] > m) {
            m = inp[i];
            idx = i;
        }
    }

    if (max_val) {
        *max_val = m;
    }

    return idx;
}

/* ============================= 量化算子 ============================= */

typedef struct nn_conv_shape {
    uint32_t output_row;
    uint32_t output_col;
    uint32_t input_plane;
    uint32_t output_plane;
    uint32_t kernel_plane;
    uint32_t kernel_size;
    uint32_t output_size;
} nn_conv_shape_t;

typedef struct nn_requant {
    int64_t multiplier;
    int64_t bias;
    float real_multiplier;
    float real_bias;
    float scale;
    int32_t has_fixed;
} nn_requant_t;

typedef struct nn_conv_context {
    const conv2d_data_i8_t *input;
    const conv2d_config_i8_t *config;
    const int8_t *weights;
    const nn_conv_shape_t *shape;
    int32_t correction;
} nn_conv_context_t;

static int32_t nn_quant_valid(const quant_param_t *quant)
{
    return nn_quant_metadata_is_valid(quant->scale, quant->zp);
}

static int32_t nn_conv_validate_params(const conv2d_data_i8_t *input,
                                       const conv2d_config_i8_t *config, nn_conv_shape_t *shape,
                                       int32_t float_params)
{
    uint32_t total, weight_size;

    if (input == NULL || config == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)input % _Alignof(conv2d_data_i8_t) != 0u
        || (uintptr_t)config % _Alignof(conv2d_config_i8_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    const conv2d_filter_i8_t *filter = config->filter;

    if (input->data == NULL || filter == NULL || config->out_act == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)filter % _Alignof(conv2d_filter_i8_t) != 0u
        || (uintptr_t)config->out_act % _Alignof(quant_param_t) != 0u) {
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

    if ((uintptr_t)filter->scale % _Alignof(float) != 0u
        || (uintptr_t)filter->bias % _Alignof(float) != 0u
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

static int32_t nn_weight_sum(const int8_t *weights, uint32_t size)
{
    int32_t sum = 0;

    for (uint32_t index = 0; index < size; index++) {
        sum += (int32_t)weights[index];
    }

    return sum;
}

static int32_t nn_conv_point(const nn_conv_context_t *context, int32_t row, int32_t col)
{
    const conv2d_data_i8_t *input = context->input;
    const conv2d_config_i8_t *config = context->config;
    const int8_t *weights = context->weights;
    const nn_conv_shape_t *shape = context->shape;
    const conv2d_filter_i8_t *filter = config->filter;

    /* 完整窗口先累加原始字节，最后统一减去 zp * sum(w)。
     * 边缘只累加有效位置的 (x - zp) * w，跳过补零项，因此不能再减整核的修正量。 */
    const int32_t inside = row >= 0 && col >= 0 && filter->row <= input->row
                           && filter->col <= input->col && (uint32_t)row <= input->row - filter->row
                           && (uint32_t)col <= input->col - filter->col;
    int32_t sum = 0;

    for (uint32_t channel = 0; channel < input->channel; channel++) {
        const uint8_t *plane = input->data + (size_t)channel * shape->input_plane;
        const int8_t *kernel = weights + (size_t)channel * shape->kernel_plane;

        for (uint32_t kernel_row = 0; kernel_row < filter->row; kernel_row++) {
            const int32_t source_row = row + (int32_t)kernel_row;
            const int8_t *kernel_values = kernel + (size_t)kernel_row * filter->col;

            if (inside) {
                sum += nn_dot_u8_s8(plane + (size_t)source_row * input->col + (uint32_t)col,
                                    kernel_values, filter->col);
            } else if (source_row >= 0 && (uint32_t)source_row < input->row) {
                for (uint32_t kernel_col = 0; kernel_col < filter->col; kernel_col++) {
                    const int32_t source_col = col + (int32_t)kernel_col;

                    if (source_col >= 0 && (uint32_t)source_col < input->col) {
                        sum += (int32_t)kernel_values[kernel_col]
                               * ((int32_t)
                                      plane[(size_t)source_row * input->col + (uint32_t)source_col]
                                  - config->in_act.zp);
                    }
                }
            }
        }
    }

    return inside ? sum - context->correction : sum;
}

static void nn_conv_tile(const nn_conv_context_t *context, int32_t row, int32_t col,
                         int32_t sums[8])
{
    const conv2d_data_i8_t *input = context->input;
    const conv2d_config_i8_t *config = context->config;
    const int8_t *weights = context->weights;
    const nn_conv_shape_t *shape = context->shape;
    const conv2d_filter_i8_t *filter = config->filter;

#if NN_HAS_AVX2
    __m256i accum = _mm256_setzero_si256();
#elif NN_HAS_NEON
    int32x4_t accum_first = vdupq_n_s32(0);
    int32x4_t accum_second = vdupq_n_s32(0);
#else
    for (uint32_t lane = 0; lane < 8; lane++) {
        sums[lane] = 0;
    }
#endif

    /* 一次计算相邻八列，lane 是块内列号。八个窗口共用同一组权重，各自累加。 */
    for (uint32_t channel = 0; channel < input->channel; channel++) {
        const uint8_t *plane = input->data + (size_t)channel * shape->input_plane
                               + (size_t)(uint32_t)row * input->col + (uint32_t)col;
        const int8_t *kernel = weights + (size_t)channel * shape->kernel_plane;

        for (uint32_t kr = 0; kr < filter->row; kr++) {
            const uint8_t *source = plane + (size_t)kr * input->col;

#if NN_HAS_ARM_DSP
            const int8_t *kernel_row = kernel + (size_t)kr * filter->col;
            uint32_t kc = 0;

            for (; filter->col - kc >= 4; kc += 4) {
                const uint32_t packed_weights = nn_read_u32(kernel_row + kc);
                const uint32_t even_weights = nn_arm_sxtb16(packed_weights);
                const uint32_t odd_weights = nn_arm_sxtb16(nn_arm_ror8(packed_weights));

                /* 四个权重按偶、奇位置扩展成两对半字。每个窗口用两次 SMLAD。 */
                for (uint32_t lane = 0; lane < 8; lane++) {
                    const uint32_t packed = nn_read_u32(source + kc + lane);
                    const uint32_t even = nn_arm_uxtb16(packed);
                    const uint32_t odd = nn_arm_uxtb16(nn_arm_ror8(packed));

                    sums[lane] = (int32_t)nn_arm_smlad(even, even_weights, sums[lane]);
                    sums[lane] = (int32_t)nn_arm_smlad(odd, odd_weights, sums[lane]);
                }
            }

            for (; kc < filter->col; kc++) {
                const int32_t weight = (int32_t)kernel_row[kc];

                for (uint32_t lane = 0; lane < 8; lane++) {
                    sums[lane] += weight * (int32_t)source[kc + lane];
                }
            }
#else
            for (uint32_t kc = 0; kc < filter->col; kc++) {
                const int32_t weight = (int32_t)kernel[(size_t)kr * filter->col + kc];

#if NN_HAS_AVX2
                const __m256i values = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(const void *)(source + kc)));

                accum =
                    _mm256_add_epi32(accum, _mm256_mullo_epi32(values, _mm256_set1_epi32(weight)));
#elif NN_HAS_NEON
                const int16x8_t values = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(source + kc)));
                const int16x4_t coefficient = vdup_n_s16((int16_t)weight);

                accum_first = vmlal_s16(accum_first, vget_low_s16(values), coefficient);
                accum_second = vmlal_s16(accum_second, vget_high_s16(values), coefficient);
#else
                for (uint32_t lane = 0; lane < 8; lane++) {
                    sums[lane] += weight * (int32_t)source[kc + lane];
                }
#endif
            }
#endif
        }
    }

#if NN_HAS_AVX2
    accum = _mm256_sub_epi32(accum, _mm256_set1_epi32(context->correction));
    _mm256_storeu_si256((__m256i *)(void *)sums, accum);
#elif NN_HAS_NEON
    const int32x4_t correction = vdupq_n_s32(context->correction);

    vst1q_s32(sums, vsubq_s32(accum_first, correction));
    vst1q_s32(sums + 4, vsubq_s32(accum_second, correction));
#else
    for (uint32_t lane = 0; lane < 8; lane++) {
        sums[lane] -= context->correction;
    }
#endif
}

static uint32_t nn_conv_sums(const nn_conv_context_t *context, uint32_t row, uint32_t col,
                             int32_t sums[8])
{
    const conv2d_data_i8_t *input = context->input;
    const conv2d_config_i8_t *config = context->config;
    const nn_conv_shape_t *shape = context->shape;
    const conv2d_filter_i8_t *filter = config->filter;
    const int32_t source_row = input->row == 1 && filter->row == 1
                                   ? 0
                                   : (int32_t)(row * config->stride) - (int32_t)config->pad;
    const int32_t source_col = (int32_t)(col * config->stride) - (int32_t)config->pad;

    /* 第八个窗口比第一个向右偏 7 列。整块都在输入内才能连续读取，否则只算当前点。 */
    if (config->stride == 1 && shape->output_col - col >= 8 && source_row >= 0 && source_col >= 0
        && (uint32_t)source_row + filter->row <= input->row
        && (uint64_t)(uint32_t)source_col + filter->col + 7 <= input->col) {
        nn_conv_tile(context, source_row, source_col, sums);
        return 8;
    }

    sums[0] = nn_conv_point(context, source_row, source_col);

    return 1;
}

static nn_requant_t nn_prepare_requant(float multiplier, float bias, float scale,
                                       uint32_t kernel_size)
{
    nn_requant_t quant = {0, 0, multiplier, bias, scale, 0};

    /* 目标是 (sum * multiplier + bias) / scale。先把乘数和偏置换算到输出尺度，
     * 再放大 2^28 倍保存为整数，这样每个通道只需做一次系数转换。 */
    const double unit = (double)(UINT64_C(1) << NN_QUANT_BITS);
    const double fixed_multiplier = (double)multiplier / (double)scale * unit;
    const double fixed_bias = (double)bias / (double)scale * unit;

    /* 每项绝对值至多为 255 * 128。再为两个系数取整预留余量。
     * 若乘加可能超出 int64_t 范围，保留浮点系数，交给 nn_requantize 处理。 */
    const double bound = fabs(fixed_multiplier) * (double)(kernel_size * 32640u) + fabs(fixed_bias)
                         + (double)(kernel_size * 32640u) + 1.0;

    if (isfinite(bound) && bound < 9.0e18) {
        quant.multiplier = (int64_t)llrint(fixed_multiplier);
        quant.bias = (int64_t)llrint(fixed_bias);
        quant.has_fixed = 1;
    }

    return quant;
}

static uint8_t nn_q28_to_u8(int64_t value)
{
    const uint64_t unit = UINT64_C(1) << NN_QUANT_BITS;

    if (value <= 0) {
        return 0;
    }

    if ((uint64_t)value >= 255u * unit) {
        return 255;
    }

    /* 按最近值舍入，中点取偶数。例如 2.5 舍入到 2，3.5 舍入到 4。 */
    const uint64_t remainder = (uint64_t)value & (unit - 1u);
    uint32_t result = (uint32_t)((uint64_t)value >> NN_QUANT_BITS);

    if (remainder > unit / 2u || (remainder == unit / 2u && (result & 1u))) {
        result++;
    }

    return (uint8_t)result;
}

static uint8_t nn_requantize(int32_t sum, const nn_requant_t *quant)
{
    if (quant->has_fixed) {
        return nn_q28_to_u8((int64_t)sum * quant->multiplier + quant->bias);
    }

    const float value = (float)sum * quant->real_multiplier + quant->real_bias;

    return nn_quantize_u8_scalar(value > 0.0f ? value : 0.0f, quant->scale, 0);
}

#ifndef NN_M4_PATCH_MAX
#define NN_M4_PATCH_MAX 160u
#endif
#if NN_M4_PATCH_MAX < 4u || NN_M4_PATCH_MAX > 256u || (NN_M4_PATCH_MAX % 4u) != 0u
#error "NN_M4_PATCH_MAX must be a multiple of 4 between 4 and 256"
#endif

/* 每四项按 0、2、1、3 排列，与 SXTB16 从权重中取出的偶数对和奇数对一一对应。 */
static inline uint32_t nn_patch_lane(uint32_t index)
{
    return (index & ~3u) | ((index & 1u) << 1) | ((index & 2u) >> 1);
}

#if NN_HAS_ARM_DSP
typedef struct nn_conv_patch_context {
    const conv2d_data_i8_t *input;
    const conv2d_config_i8_t *config;
    const nn_conv_shape_t *shape;
} nn_conv_patch_context_t;

static int32_t nn_conv_patch_eligible(const conv2d_data_i8_t *input,
                                      const conv2d_config_i8_t *config,
                                      const nn_conv_shape_t *shape)
{
    return input->row == 1 && config->filter->row == 1 && config->stride == 1 && config->pad == 0
           && shape->kernel_size >= 4 && shape->kernel_size <= NN_M4_PATCH_MAX
           && config->filter->filter_num >= 4 && config->filter->filter_num <= 32;
}

/* 两个调用点分别指定动态或静态输出。内联后编译器可以删去用不到的分支和局部数组。 */
#if defined(__GNUC__) || defined(__clang__)
#define NN_PATCH_INLINE inline __attribute__((always_inline))
#else
#define NN_PATCH_INLINE inline
#endif
/* 两个窗口的同一组输入相邻存放。点积循环每次从同一基址读取四对半字。 */
typedef struct nn_patch_group {
    int16_t values[2][4];
} nn_patch_group_t;

typedef struct nn_patch_windows {
    _Alignas(uint32_t) nn_patch_group_t groups[NN_M4_PATCH_MAX / 4u];
} nn_patch_windows_t;

typedef struct nn_patch_dot {
    int32_t first;
    int32_t second;
} nn_patch_dot_t;

typedef struct nn_patch_target {
    int32_t *scratch;
    const cnn_requant_q28_t *coefficients;
    uint8_t *quantized;
    int32_t is_pooled;
} nn_patch_target_t;

/* 所有输出通道共用两个窗口。展开输入占 4 * NN_M4_PATCH_MAX 字节，与序列长度无关。 */
static inline void nn_patch_fill(const nn_conv_patch_context_t *context, uint32_t first_col,
                                 uint32_t second_col, nn_patch_windows_t *patches)
{
    const conv2d_data_i8_t *input = context->input;
    const uint32_t width = context->config->filter->col;

    /* 跨通道连续编号，核宽不足四项也能成组。减零点后用有符号半字保存。 */
    for (uint32_t channel = 0; channel < input->channel; channel++) {
        const uint8_t *source = input->data + (size_t)channel * input->col;

        for (uint32_t tap = 0; tap < width; tap++) {
            const uint32_t index = channel * width + tap;
            const uint32_t lane = nn_patch_lane(index) & 3u;
            nn_patch_group_t *group = &patches->groups[index / 4u];

            group->values[0][lane] =
                (int16_t)((int32_t)source[first_col + tap] - context->config->in_act.zp);
            group->values[1][lane] =
                (int16_t)((int32_t)source[second_col + tap] - context->config->in_act.zp);
        }
    }
}

/* 四个累加器同时占用寄存器。单独编译点积，避免量化和池化的临时量挤占寄存器。 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void nn_patch_dot_two(const nn_patch_windows_t *patches, const int8_t *first_weights,
                             uint32_t kernel_size, nn_patch_dot_t result[2])
{
    const int8_t *second_weights = first_weights + kernel_size;
    const uint32_t packed_size = kernel_size & ~3u;
    int32_t sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;
    const nn_patch_group_t *group = patches->groups;
    const nn_patch_group_t *tail_group = group + kernel_size / 4u;

    /* 先处理末尾不足四项的部分，主循环随后可直接推进两个权重指针。
     * 入口将核大小限制在 256 以内，单个累加值的绝对值不超过 256 * 255 * 128。 */
    for (uint32_t tail = 0; tail < kernel_size - packed_size; tail++) {
        const uint32_t lane = nn_patch_lane(tail);
        const int32_t first_input = (int32_t)tail_group->values[0][lane];
        const int32_t second_input = (int32_t)tail_group->values[1][lane];

        sum00 += first_input * (int32_t)first_weights[packed_size + tail];
        sum01 += second_input * (int32_t)first_weights[packed_size + tail];
        sum10 += first_input * (int32_t)second_weights[packed_size + tail];
        sum11 += second_input * (int32_t)second_weights[packed_size + tail];
    }

    /* sum 后的两位依次表示通道和窗口。例如 sum01 是第一组权重与第二个窗口的点积。 */
    NN_ARM_UNROLL_4
    for (; group != tail_group; group++) {
        const uint32_t input00 = nn_read_u32(group->values[0]);
        const uint32_t input01 = nn_read_u32(group->values[0] + 2);
        const uint32_t input10 = nn_read_u32(group->values[1]);
        const uint32_t input11 = nn_read_u32(group->values[1] + 2);
        const uint32_t packed_first = nn_read_u32(first_weights);
        const uint32_t first_even = nn_arm_sxtb16(packed_first);
        const uint32_t first_odd = nn_arm_sxtb16_odd(packed_first);

        sum00 = nn_arm_smlad(input00, first_even, sum00);
        sum00 = nn_arm_smlad(input01, first_odd, sum00);
        sum01 = nn_arm_smlad(input10, first_even, sum01);
        sum01 = nn_arm_smlad(input11, first_odd, sum01);

        const uint32_t packed_second = nn_read_u32(second_weights);
        const uint32_t second_even = nn_arm_sxtb16(packed_second);
        const uint32_t second_odd = nn_arm_sxtb16_odd(packed_second);

        sum10 = nn_arm_smlad(input00, second_even, sum10);
        sum10 = nn_arm_smlad(input01, second_odd, sum10);
        sum11 = nn_arm_smlad(input10, second_even, sum11);
        sum11 = nn_arm_smlad(input11, second_odd, sum11);
        nn_arm_advance_weight_rows(&first_weights, &second_weights);
    }

    result[0] = (nn_patch_dot_t){sum00, sum01};
    result[1] = (nn_patch_dot_t){sum10, sum11};
}

/* 输出通道数为奇数时，最后一个通道仍计算两个窗口，但只读取自身权重。 */
static NN_PATCH_INLINE nn_patch_dot_t nn_patch_dot_one(const nn_patch_windows_t *patches,
                                                       const int8_t *weights, uint32_t kernel_size)
{
    const uint32_t packed_size = kernel_size & ~3u;
    int32_t sum0 = 0, sum1 = 0;
    uint32_t index = 0;

    for (; index < packed_size; index += 4) {
        const nn_patch_group_t *group = &patches->groups[index / 4u];
        const uint32_t packed = nn_read_u32(weights + index);
        const uint32_t even = nn_arm_sxtb16(packed);
        const uint32_t odd = nn_arm_sxtb16(nn_arm_ror8(packed));

        sum0 = nn_arm_smlad(nn_read_u32(group->values[0]), even, sum0);
        sum0 = nn_arm_smlad(nn_read_u32(group->values[0] + 2), odd, sum0);
        sum1 = nn_arm_smlad(nn_read_u32(group->values[1]), even, sum1);
        sum1 = nn_arm_smlad(nn_read_u32(group->values[1] + 2), odd, sum1);
    }

    /* 末组只读实际存在的项，仍按展开输入时的顺序查找对应半字。 */
    for (; index < kernel_size; index++) {
        const nn_patch_group_t *group = &patches->groups[index / 4u];
        const uint32_t lane = nn_patch_lane(index) & 3u;

        sum0 += (int32_t)group->values[0][lane] * (int32_t)weights[index];
        sum1 += (int32_t)group->values[1][lane] * (int32_t)weights[index];
    }

    return (nn_patch_dot_t){sum0, sum1};
}

typedef struct nn_patch_position {
    uint32_t column;
    uint32_t stored_width;
    int32_t has_second;
} nn_patch_position_t;

/* 同一通道的映射单调不减，最大池化可以先比较整数累加值，再对较大者做一次量化。 */
static NN_PATCH_INLINE void nn_patch_store(const nn_patch_target_t *target,
                                           const nn_patch_position_t *position, uint32_t channel,
                                           nn_patch_dot_t pair, int32_t *channel_maximum)
{
    const size_t offset = (size_t)channel * position->stored_width;
    const uint32_t col = position->column;
    const int32_t peak = pair.first > pair.second ? pair.first : pair.second;

    if (target->coefficients != NULL) {
        const cnn_requant_q28_t quant = target->coefficients[channel];

        target->quantized[offset + col / 2u] = nn_q28_to_u8(peak * quant.multiplier + quant.bias);
        return;
    }

    /* 动态尺度取自池化前的峰值。落单的末列也参与统计，但只在不池化时写入。 */
    if (peak > channel_maximum[channel]) {
        channel_maximum[channel] = peak;
    }

    if (target->is_pooled) {
        if (position->has_second) {
            target->scratch[offset + col / 2u] = peak;
        }
    } else {
        target->scratch[offset + col] = pair.first;
        if (position->has_second) {
            target->scratch[offset + col + 1u] = pair.second;
        }
    }
}

static NN_PATCH_INLINE int32_t nn_conv_patch_compute(const nn_conv_patch_context_t *context,
                                                     const nn_patch_target_t *target,
                                                     float *maximum)
{
    const conv2d_config_i8_t *config = context->config;
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t kernel_size = context->shape->kernel_size;
    const uint32_t width = context->shape->output_col;
    const uint32_t stored = target->is_pooled ? width / 2u : width;

    /* 静态池化已知尺度，只算完整窗口对。动态模式还要查看可能落单的末列。 */
    const uint32_t end = target->coefficients == NULL ? width : stored * 2u;
    nn_patch_windows_t patches;
    int32_t channel_maximum[32];

    if (target->coefficients == NULL) {
        for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
            channel_maximum[channel] = INT32_MIN;
        }
    }

    /* 每对窗口只展开一次，随后遍历所有输出通道。末列落单时复制自身，避免读过行尾。 */
    for (uint32_t col = 0; col < end; col += 2u) {
        const nn_patch_position_t position = {col, stored, col + 1u < width};

        nn_patch_fill(context, col, position.has_second ? col + 1u : col, &patches);

        uint32_t channel = 0;

        for (; filter->filter_num - channel >= 2u; channel += 2u) {
            const int8_t *weights = filter->data + (size_t)channel * kernel_size;
            nn_patch_dot_t result[2];

            nn_patch_dot_two(&patches, weights, kernel_size, result);
            nn_patch_store(target, &position, channel, result[0], channel_maximum);
            nn_patch_store(target, &position, channel + 1u, result[1], channel_maximum);
        }

        if (channel < filter->filter_num) {
            const int8_t *weights = filter->data + (size_t)channel * kernel_size;
            const nn_patch_dot_t result = nn_patch_dot_one(&patches, weights, kernel_size);

            nn_patch_store(target, &position, channel, result, channel_maximum);
        }
    }

    if (target->coefficients != NULL) {
        return CNN_NORMAL;
    }

    /* 各通道的尺度和偏置不同，先将各自峰值还原到实数域再比较。以零为下限对应 ReLU。 */
    *maximum = 0.0f;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const float value =
            (float)channel_maximum[channel] * (filter->scale[channel] * config->in_act.scale)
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

#undef NN_PATCH_INLINE

static int32_t nn_conv_patch_collect(const nn_conv_patch_context_t *context, int32_t *scratch,
                                     int32_t pooled, float *maximum)
{
    const nn_patch_target_t target = {scratch, NULL, NULL, pooled};

    return nn_conv_patch_compute(context, &target, maximum);
}

static void nn_conv_patch_q28(const nn_conv_patch_context_t *context,
                              const cnn_requant_q28_t *coefficients, uint8_t *output)
{
    /* 入口已校验 Q28 系数。静态路径直接写池化结果，不访问 maximum，因此可传 NULL。 */
    const nn_patch_target_t target = {NULL, coefficients, output, 1};

    (void)nn_conv_patch_compute(context, &target, NULL);
}
#endif

/* 输出尺度确定后，按通道连续读取暂存的点积，将结果映射到 0 至 255。 */
static void nn_requantize_buffer(const int32_t *sums, uint32_t size, const nn_requant_t *quant,
                                 uint8_t *output)
{
#if NN_HAS_ARM_DSP
    if (quant->has_fixed && quant->multiplier <= INT32_MAX && quant->multiplier >= INT32_MIN) {
        /* 系数能放进 32 位时，Cortex-M4 可用 SMULL 得到完整的 64 位乘积。 */
        const int32_t multiplier = (int32_t)quant->multiplier;
        const int64_t bias = quant->bias;
        const uint64_t unit = UINT64_C(1) << NN_QUANT_BITS;

        for (uint32_t index = 0; index < size; index++) {
            const int64_t value = (int64_t)sums[index] * multiplier + bias;
            uint32_t result;

            if (value <= 0) {
                result = 0;
            } else if ((uint64_t)value >= 255u * unit) {
                result = 255;
            } else {
                const uint32_t remainder = (uint32_t)value & (uint32_t)(unit - 1u);

                result = (uint32_t)((uint64_t)value >> NN_QUANT_BITS);

                /* 加半个单位减一，再加整数最低位。恰好一半时只有奇数进位，
                 * 与 nn_q28_to_u8 舍入一致，且无需单独判断中点。 */
                result += (remainder + (uint32_t)(unit / 2u - 1u) + (result & 1u)) >> NN_QUANT_BITS;
            }

            output[index] = (uint8_t)result;
        }

        return;
    }
#endif

    if (quant->has_fixed) {
        for (uint32_t index = 0; index < size; index++) {
            output[index] = nn_q28_to_u8((int64_t)sums[index] * quant->multiplier + quant->bias);
        }
    } else {
        for (uint32_t index = 0; index < size; index++) {
            output[index] = nn_requantize(sums[index], quant);
        }
    }
}

static int32_t nn_conv_collect(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                               const nn_conv_shape_t *shape, int32_t *scratch, float *maximum)
{
#if NN_HAS_ARM_DSP
    if (scratch != NULL && nn_conv_patch_eligible(input, config, shape)) {
        const nn_conv_patch_context_t context = {input, config, shape};

        return nn_conv_patch_collect(&context, scratch, 0, maximum);
    }
#endif

    const conv2d_filter_i8_t *filter = config->filter;

    /* 通道内尺度为正，只需将各通道的整数峰值还原到实数域，就能确定整层范围。 */
    *maximum = 0.0f;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_size;
        const int32_t correction =
            config->in_act.zp == 0 ? 0
                                   : config->in_act.zp * nn_weight_sum(weights, shape->kernel_size);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        int32_t channel_maximum = INT32_MIN;

        for (uint32_t row = 0; row < shape->output_row; row++) {
            for (uint32_t col = 0; col < shape->output_col;) {
                int32_t sums[8];
                const uint32_t count = nn_conv_sums(&context, row, col, sums);

                for (uint32_t lane = 0; lane < count; lane++) {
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

static void nn_conv_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                           const nn_conv_shape_t *shape, const int32_t *scratch, uint8_t *output)
{
    const conv2d_filter_i8_t *filter = config->filter;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_size;
        const float multiplier = filter->scale[channel] * config->in_act.scale;
        const float bias = filter->bias[channel];
        const nn_requant_t quant =
            config->dynamic
                ? nn_prepare_requant(multiplier, bias, config->out_act->scale, shape->kernel_size)
                : (nn_requant_t){0, 0, 0.0f, 0.0f, 0.0f, 0};

        /* 有暂存区就复用点积。否则动态模式重算，静态模式在这里完成唯一一次卷积。 */
        if (scratch != NULL) {
            const size_t offset = (size_t)channel * shape->output_plane;

            nn_requantize_buffer(scratch + offset, shape->output_plane, &quant, output + offset);
            continue;
        }

        const int32_t correction =
            config->in_act.zp == 0 ? 0
                                   : config->in_act.zp * nn_weight_sum(weights, shape->kernel_size);
        const nn_conv_context_t context = {input, config, weights, shape, correction};

        for (uint32_t row = 0; row < shape->output_row; row++) {
            for (uint32_t col = 0; col < shape->output_col;) {
                int32_t sums[8];
                const size_t offset =
                    (size_t)channel * shape->output_plane + (size_t)row * shape->output_col + col;
                const uint32_t count = nn_conv_sums(&context, row, col, sums);

                for (uint32_t lane = 0; lane < count; lane++) {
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

size_t conv2d_int8_get_scratch_size(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config)
{
    nn_conv_shape_t shape;

    if (nn_conv_validate(input, config, &shape) != CNN_NORMAL || !config->dynamic) {
        return 0;
    }

    return (size_t)shape.output_size * sizeof(int32_t);
}

typedef struct nn_conv_io {
    conv2d_data_i8_t *output;
    size_t output_size;
    int32_t *scratch;
    size_t scratch_size;
} nn_conv_io_t;

/* 按实际读写长度检查重叠，允许在同一块内存中紧邻放置多个缓冲区。 */
static int32_t nn_conv_check_buffers(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                                     const nn_conv_io_t *io)
{
    if (io->scratch == NULL && io->scratch_size != 0u) {
        return CNN_POINTER_NULL;
    }

    const size_t work_bytes = io->output_size * sizeof(*io->scratch);

    if (io->scratch != NULL
        && (io->scratch_size < work_bytes || (uintptr_t)io->scratch % _Alignof(int32_t) != 0u)) {
        return CNN_DATA_EXCEPTION;
    }

    const conv2d_filter_i8_t *filter = config->filter;
    const nn_memory_span_t sources[] = {
        {input, sizeof(*input)},
        {input->data, (size_t)shape->input_plane * input->channel},
        {filter, sizeof(*filter)},
        {filter->data, (size_t)shape->kernel_size * filter->filter_num},
        {filter->scale, (size_t)filter->filter_num * sizeof(*filter->scale)},
        {filter->bias, (size_t)filter->filter_num * sizeof(*filter->bias)}};
    const nn_memory_span_t quant = {config->out_act, sizeof(*config->out_act)};
    const nn_memory_span_t settings = {config, sizeof(*config)};
    const nn_memory_span_t writes[] = {{io->output, sizeof(*io->output)},
                                       {io->output->data, io->output_size},
                                       {io->scratch, work_bytes}};
    const size_t count = io->scratch != NULL ? 3u : 2u;

    /* 动态模式会写回量化参数。允许恰好复用 in_act，部分重叠则可能破坏其他配置。 */
    if (config->dynamic && config->out_act != &config->in_act
        && nn_memory_span_overlap(quant, settings)) {
        return CNN_DATA_EXCEPTION;
    }

    for (size_t first = 0; first < count; first++) {
        if (!nn_memory_span_valid(writes[first]) || nn_memory_span_overlap(writes[first], settings)
            || nn_memory_span_overlap(writes[first], quant)) {
            return CNN_DATA_EXCEPTION;
        }

        for (size_t other = 0; other < first; other++) {
            if (nn_memory_span_overlap(writes[first], writes[other])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    /* 只读区可以共享存储，但输出、暂存区及动态写回的量化参数都不能覆盖它们。 */
    for (size_t index = 0; index < sizeof(sources) / sizeof(sources[0]); index++) {
        if (!nn_memory_span_valid(sources[index])
            || (config->dynamic && nn_memory_span_overlap(quant, sources[index]))) {
            return CNN_DATA_EXCEPTION;
        }

        for (size_t writer = 0; writer < count; writer++) {
            if (nn_memory_span_overlap(writes[writer], sources[index])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    return CNN_NORMAL;
}

int32_t conv2d_int8_run_with_scratch(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                     int32_t *scratch, size_t scratch_size)
{
    nn_conv_shape_t shape;
    int32_t status;

    if ((uintptr_t)output % _Alignof(conv2d_data_i8_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (output == NULL || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    status = nn_conv_validate(input, config, &shape);
    if (status != CNN_NORMAL) {
        return status;
    }

    const nn_conv_io_t io = {output, shape.output_size, scratch, scratch_size};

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

        /* ReLU 输出从零开始。给尺度设正下限，整帧为零时下一层仍可正常量化。 */
        config->out_act->scale = fmaxf(maximum / 255.0f, 1e-9f);
        config->out_act->zp = 0;
        if (maximum <= 0.0f) {
            memset(output->data, 0, shape.output_size);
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

static int32_t nn_conv_pool2_validate(const conv2d_data_i8_t *input,
                                      const conv2d_config_i8_t *config, nn_conv_shape_t *shape)
{
    const int32_t status = nn_conv_validate(input, config, shape);

    if (status != CNN_NORMAL) {
        return status;
    }

    if (input->row != 1 || config->filter->row != 1 || config->stride != 1 || config->pad != 0
        || config->dynamic != 1 || shape->output_col < 2) {
        return CNN_DATA_EXCEPTION;
    }

    return CNN_NORMAL;
}

static int32_t nn_conv_pool2_collect(const conv2d_data_i8_t *input,
                                     const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                                     int32_t *scratch, float *maximum)
{
    /* 第一遍统计池化前的卷积峰值。有工作区时顺便保存每对位置的较大累加值。 */
#if NN_HAS_ARM_DSP
    if (scratch != NULL && nn_conv_patch_eligible(input, config, shape)) {
        const nn_conv_patch_context_t context = {input, config, shape};

        return nn_conv_patch_collect(&context, scratch, 1, maximum);
    }
#endif

    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled_col = shape->output_col / 2;

    *maximum = 0.0f;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_size;
        const int32_t correction =
            config->in_act.zp == 0 ? 0
                                   : config->in_act.zp * nn_weight_sum(weights, shape->kernel_size);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        int32_t channel_maximum = INT32_MIN;
        int32_t first = 0;

        for (uint32_t col = 0; col < shape->output_col;) {
            int32_t sums[8];
            const uint32_t count = nn_conv_sums(&context, 0, col, sums);

            for (uint32_t lane = 0; lane < count; lane++) {
                const uint32_t position = col + lane;
                const int32_t sum = sums[lane];

                if (sum > channel_maximum) {
                    channel_maximum = sum;
                }

                /* 单点路径可能分两次返回同一窗口的值，按全局列号配对。 */
                if ((position & 1u) == 0) {
                    first = sum;
                } else if (scratch != NULL) {
                    scratch[(size_t)channel * pooled_col + position / 2] =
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

static void nn_conv_pool2_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                 const nn_conv_shape_t *shape, const int32_t *scratch,
                                 uint8_t *output)
{
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled_col = shape->output_col / 2;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_size;
        const float multiplier = filter->scale[channel] * config->in_act.scale;
        const nn_requant_t quant = nn_prepare_requant(multiplier, filter->bias[channel],
                                                      config->out_act->scale, shape->kernel_size);
        uint8_t *destination = output + (size_t)channel * pooled_col;

        /* 输出量化步长已确定。缓存里的每个整数恰好对应一个池化输出。 */
        if (scratch != NULL) {
            const int32_t *source = scratch + (size_t)channel * pooled_col;

            nn_requantize_buffer(source, pooled_col, &quant, destination);
            continue;
        }

        /* 省 RAM 的路径重新计算完整窗口，直接量化较大值，无需保存整层卷积结果。 */
        const int32_t correction =
            config->in_act.zp == 0 ? 0
                                   : config->in_act.zp * nn_weight_sum(weights, shape->kernel_size);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        int32_t first = 0;

        for (uint32_t col = 0; col < pooled_col * 2;) {
            int32_t sums[8];
            const uint32_t count = nn_conv_sums(&context, 0, col, sums);

            for (uint32_t lane = 0; lane < count; lane++) {
                const uint32_t position = col + lane;

                if ((position & 1u) == 0) {
                    first = sums[lane];
                } else {
                    const int32_t maximum = sums[lane] > first ? sums[lane] : first;

                    destination[position / 2] = nn_requantize(maximum, &quant);
                }
            }

            col += count;
        }
    }
}

static int32_t nn_q28_rows_valid(const cnn_requant_q28_t *coefficients, uint32_t rows,
                                 uint32_t columns)
{
    /*
     * 单项乘积的绝对值最多为 255 × 128 = 32640。把 int64_t 的正范围平分给
     * 点积乘以 Q28 系数的结果和偏置，用除法先求系数上限，避免检查本身溢出。
     */
    const int64_t half = INT64_MAX / 2;
    const int64_t limit = half / ((int64_t)columns * 32640);

    for (uint32_t row = 0; row < rows; row++) {
        if (coefficients[row].multiplier < 0 || coefficients[row].multiplier > limit
            || coefficients[row].bias < -half || coefficients[row].bias > half) {
            return 0;
        }
    }

    return 1;
}

static void nn_q28_packed_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                 const nn_conv_shape_t *shape,
                                 const cnn_static_conv_params_t *params, uint8_t *output);

static void nn_q28_pool_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                               const nn_conv_shape_t *shape, const cnn_requant_q28_t *coefficients,
                               uint8_t *output)
{
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled = shape->output_col / 2u;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_size;
        const int32_t correction =
            config->in_act.zp == 0 ? 0
                                   : config->in_act.zp * nn_weight_sum(weights, shape->kernel_size);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        const cnn_requant_q28_t quant = coefficients[channel];
        uint8_t *destination = output + (size_t)channel * pooled;

        /*
         * 同一通道的乘数非负，舍入和限幅也保持单调。每对累加值只需量化较大者。
         * 静态量化步长已知，末尾落单的位置无需参与定标。
         */
        int32_t first = 0;

        for (uint32_t col = 0; col < pooled * 2;) {
            int32_t sums[8];
            const uint32_t count = nn_conv_sums(&context, 0, col, sums);

            for (uint32_t lane = 0; lane < count; lane++) {
                const uint32_t position = col + lane;

                if ((position & 1u) == 0) {
                    first = sums[lane];
                } else {
                    const int32_t maximum = sums[lane] > first ? sums[lane] : first;

                    destination[position / 2] =
                        nn_q28_to_u8(maximum * quant.multiplier + quant.bias);
                }
            }

            col += count;
        }
    }
}

static int32_t nn_static_weights_valid(const cnn_static_conv_params_t *params,
                                       const conv2d_filter_i8_t *filter,
                                       const nn_memory_span_t *writes)
{
    if (params->packed_weights == NULL) {
        return params->packed_bytes == 0u;
    }

    const size_t bytes = conv2d_int8_packed_weights_size(filter);
    const nn_memory_span_t packed = {params->packed_weights, bytes};

    if (params->packed_bytes < bytes || !nn_memory_span_valid(packed)
        || (uintptr_t)packed.data % _Alignof(int32_t) != 0u
        || nn_memory_span_overlap(writes[0], packed) || nn_memory_span_overlap(writes[1], packed)) {
        return 0;
    }

    /* 展开权重用 int16_t 存放，仍须满足上面推导累加上限时使用的 int8_t 范围。 */
    for (size_t index = 0; index < bytes / sizeof(*params->packed_weights); index++) {
        if (params->packed_weights[index] < INT8_MIN || params->packed_weights[index] > INT8_MAX) {
            return 0;
        }
    }

    return 1;
}

int32_t conv2d_int8_maxpool2_run_static(const conv2d_data_i8_t *input,
                                        const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                        size_t output_capacity,
                                        const cnn_static_conv_params_t *params)
{
    nn_conv_shape_t shape;

    if (output == NULL || input == NULL || params == NULL || config == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)input % _Alignof(conv2d_data_i8_t) != 0
        || (uintptr_t)output % _Alignof(conv2d_data_i8_t) != 0
        || (uintptr_t)params % _Alignof(cnn_static_conv_params_t) != 0
        || (uintptr_t)config % _Alignof(conv2d_config_i8_t) != 0
        || (uintptr_t)config->filter % _Alignof(conv2d_filter_i8_t) != 0
        || (uintptr_t)config->out_act % _Alignof(quant_param_t) != 0
        || (uintptr_t)params->coefficients % _Alignof(cnn_requant_q28_t) != 0) {
        return CNN_DATA_EXCEPTION;
    }

    if (output->data == NULL || params->coefficients == NULL) {
        return CNN_POINTER_NULL;
    }

    const int32_t status = nn_conv_validate_params(input, config, &shape, 0);

    if (status != CNN_NORMAL) {
        return status;
    }

    const conv2d_filter_i8_t *filter = config->filter;

    if (config->dynamic != 0 || config->out_act->zp != 0 || input->row != 1 || filter->row != 1
        || config->stride != 1 || config->pad != 0 || shape.output_col < 2
        || params->rows != filter->filter_num
        || params->rows > SIZE_MAX / sizeof(*params->coefficients)) {
        return CNN_DATA_EXCEPTION;
    }

    const uint32_t pooled = shape.output_col / 2;
    const size_t output_size = (size_t)pooled * filter->filter_num;

    /* 前两项是本次写入的区域。先排除重叠并检查所有通道的系数，再写第一个输出。 */
    const nn_memory_span_t spans[] = {
        {output->data, output_size},
        {output, sizeof(*output)},
        {input, sizeof(*input)},
        {input->data, (size_t)shape.input_plane * input->channel},
        {config, sizeof(*config)},
        {config->out_act, sizeof(*config->out_act)},
        {filter, sizeof(*filter)},
        {filter->data, (size_t)shape.kernel_size * filter->filter_num},
        {params, sizeof(*params)},
        {params->coefficients, params->rows * sizeof(*params->coefficients)}};

    if (output_capacity < output_size
        || !nn_output_spans_valid(spans, sizeof(spans) / sizeof(spans[0]))
        || !nn_q28_rows_valid(params->coefficients, filter->filter_num, shape.kernel_size)
        || !nn_static_weights_valid(params, filter, spans)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 静态路径可直接输出。优先复用预展开权重，其次尝试 DSP，通用路径接受原始权重。 */
    if (params->packed_weights != NULL) {
        nn_q28_packed_output(input, config, &shape, params, output->data);
#if NN_HAS_ARM_DSP
    } else if (nn_conv_patch_eligible(input, config, &shape)) {
        const nn_conv_patch_context_t context = {input, config, &shape};

        nn_conv_patch_q28(&context, params->coefficients, output->data);
#endif
    } else {
        nn_q28_pool_output(input, config, &shape, params->coefficients, output->data);
    }

    output->row = 1;
    output->col = pooled;
    output->channel = filter->filter_num;

    return CNN_NORMAL;
}

int32_t linear_int8_q28(const uint8_t *input, uint32_t columns, const int8_t *weights,
                        const cnn_requant_q28_t *coefficients, uint32_t rows, uint8_t *output)
{
    uint32_t total;

    if (input == NULL || weights == NULL || coefficients == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)coefficients % _Alignof(cnn_requant_q28_t) != 0
        || !nn_shape_product(columns, rows, &total) || columns > NN_MAX_MACS
        || rows > (uint32_t)INT32_MAX / sizeof(*coefficients)) {
        return CNN_DATA_EXCEPTION;
    }

    const nn_memory_span_t destination = {output, rows};
    const nn_memory_span_t sources[] = {
        {input, columns}, {weights, total}, {coefficients, rows * sizeof(*coefficients)}};

    if (!nn_memory_span_valid(destination)) {
        return CNN_DATA_EXCEPTION;
    }

    for (size_t index = 0; index < sizeof(sources) / sizeof(sources[0]); index++) {
        if (!nn_memory_span_valid(sources[index])
            || nn_memory_span_overlap(destination, sources[index])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    if (!nn_q28_rows_valid(coefficients, rows, columns)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 四个输出共用输入向量。输入零点为 0，输出零点已折入逐行 Q28 偏置。 */
    uint32_t row = 0;

    for (; rows - row >= 4; row += 4) {
        const int8_t *base = weights + (size_t)row * columns;
        const int8_t *const group[4] = {base, base + columns, base + (size_t)2 * columns,
                                        base + (size_t)3 * columns};
        int32_t sums[4] = {0};

        nn_dot4_u8_s8(input, group, columns, sums);

        for (uint32_t lane = 0; lane < 4; lane++) {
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

size_t conv2d_int8_maxpool2_get_scratch_size(const conv2d_data_i8_t *input,
                                             const conv2d_config_i8_t *config)
{
    nn_conv_shape_t shape;

    if (nn_conv_pool2_validate(input, config, &shape) != CNN_NORMAL) {
        return 0;
    }

    return (size_t)(shape.output_col / 2) * config->filter->filter_num * sizeof(int32_t);
}

int32_t conv2d_int8_maxpool2_run_with_scratch(const conv2d_data_i8_t *input,
                                              const conv2d_config_i8_t *config,
                                              conv2d_data_i8_t *output, int32_t *scratch,
                                              size_t scratch_size)
{
    nn_conv_shape_t shape;

    if ((uintptr_t)output % _Alignof(conv2d_data_i8_t) != 0u) {
        return CNN_DATA_EXCEPTION;
    }

    if (output == NULL || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    int32_t status = nn_conv_pool2_validate(input, config, &shape);

    if (status != CNN_NORMAL) {
        return status;
    }

    const uint32_t output_col = shape.output_col / 2;
    const size_t output_size = (size_t)output_col * config->filter->filter_num;
    const nn_conv_io_t io = {output, output_size, scratch, scratch_size};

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

    /* 按 ReLU 后的峰值定标，并限制最小量化步长。峰值为零时可直接写零，跳过第二遍。 */
    config->out_act->scale = fmaxf(maximum / 255.0f, 1e-9f);
    config->out_act->zp = 0;
    if (maximum <= 0.0f) {
        memset(output->data, 0, output_size);
    } else {
        nn_conv_pool2_output(input, config, &shape, scratch, output->data);
    }

    output->row = 1;
    output->col = output_col;
    output->channel = config->filter->filter_num;

    return CNN_NORMAL;
}

/* 在进入点积循环前选好权重格式，避免每次乘加都判断是否已展开。 */
typedef struct nn_packed_conv {
    const conv2d_data_i8_t *input;
    const conv2d_config_i8_t *config;
    const nn_conv_shape_t *shape;
    const conv2d_packed_context_t *context;
} nn_packed_conv_t;

size_t conv2d_int8_packed_weights_size(const conv2d_filter_i8_t *filter)
{
    if (filter == NULL || (uintptr_t)filter % _Alignof(conv2d_filter_i8_t) != 0) {
        return 0;
    }

    /* 这两个上限对应栈上的 64 项输入窗口和 32 项通道峰值数组。 */
    if (filter->data == NULL || filter->row != 1 || filter->col == 0 || filter->channel == 0
        || filter->col > 64 || filter->channel > 64 / filter->col || filter->filter_num == 0
        || filter->filter_num > 32) {
        return 0;
    }

    const uint32_t kernel_size = filter->col * filter->channel;

    return (size_t)((kernel_size + 3u) & ~3u) * filter->filter_num * sizeof(int16_t);
}

int32_t conv2d_int8_pack_weights(const conv2d_filter_i8_t *filter, int16_t *output,
                                 size_t output_size)
{
    if (filter == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)filter % _Alignof(conv2d_filter_i8_t) != 0) {
        return CNN_DATA_EXCEPTION;
    }

    if (filter->data == NULL) {
        return CNN_POINTER_NULL;
    }

    const size_t required = conv2d_int8_packed_weights_size(filter);

    if (required == 0 || output_size < required || (uintptr_t)output % _Alignof(int32_t) != 0) {
        return CNN_DATA_EXCEPTION;
    }

    const uint32_t kernel_size = filter->col * filter->channel;
    const uint32_t packed_size = (kernel_size + 3u) & ~3u;
    const nn_memory_span_t destination = {output, required};
    const nn_memory_span_t sources[] = {{filter, sizeof(*filter)},
                                        {filter->data, (size_t)kernel_size * filter->filter_num},
                                        {filter->scale, (size_t)filter->filter_num * sizeof(float)},
                                        {filter->bias, (size_t)filter->filter_num * sizeof(float)}};

    if (!nn_memory_span_valid(destination)) {
        return CNN_DATA_EXCEPTION;
    }

    for (size_t index = 0; index < sizeof(sources) / sizeof(sources[0]); index++) {
        if (sources[index].data != NULL
            && (!nn_memory_span_valid(sources[index])
                || nn_memory_span_overlap(destination, sources[index]))) {
            return CNN_DATA_EXCEPTION;
        }
    }

    /*
     * 每四个权重按原下标 [0, 2, 1, 3] 排列，方便 DSP 成对读取偶数项和奇数项。
     * 先清零整块空间，最后一组中因重排留下的空位也会补零。
     */
    memset(output, 0, required);

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        for (uint32_t index = 0; index < kernel_size; index++) {
            const uint32_t shuffled = nn_patch_lane(index);

            output[(size_t)channel * packed_size + shuffled] =
                (int16_t)filter->data[(size_t)channel * kernel_size + index];
        }
    }

    return CNN_NORMAL;
}

static void nn_packed_patch_fill(const nn_packed_conv_t *conv, uint32_t col, int16_t patches[2][64])
{
    const conv2d_data_i8_t *input = conv->input;
    const conv2d_config_i8_t *config = conv->config;

    /* 奇数宽度的末列只参与动态定标。复制该列供双窗口内核读取，峰值不变。 */
    const uint32_t second_col = col + 1 < conv->shape->output_col ? col + 1 : col;

    /* 输入按权重的顺序重排并减去零点一次，随后所有输出通道共享这两个窗口。 */
    for (uint32_t channel = 0; channel < input->channel; channel++) {
        const uint8_t *source = input->data + (size_t)channel * input->col;

        for (uint32_t kc = 0; kc < config->filter->col; kc++) {
            const uint32_t index = channel * config->filter->col + kc;
            const uint32_t shuffled = nn_patch_lane(index);

            patches[0][shuffled] = (int16_t)((int32_t)source[col + kc] - config->in_act.zp);
            patches[1][shuffled] = (int16_t)((int32_t)source[second_col + kc] - config->in_act.zp);
        }
    }
}

static void nn_packed_patch_pair(const int16_t patches[2][64], const int16_t *const weights[2],
                                 uint32_t packed_size, int32_t sums[4])
{
    /* 两个输出通道分别与两个相邻窗口做点积。sum 的首位下标选通道，次位选窗口。 */
    int32_t sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;

    for (uint32_t index = 0; index < packed_size; index += 4) {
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
        for (uint32_t lane = 0; lane < 4; lane++) {
            const int32_t first_input = (int32_t)patches[0][index + lane];
            const int32_t second_input = (int32_t)patches[1][index + lane];

            sum00 += first_input * (int32_t)weights[0][index + lane];
            sum01 += second_input * (int32_t)weights[0][index + lane];
            sum10 += first_input * (int32_t)weights[1][index + lane];
            sum11 += second_input * (int32_t)weights[1][index + lane];
        }
#endif
    }

    sums[0] = sum00;
    sums[1] = sum01;
    sums[2] = sum10;
    sums[3] = sum11;
}

static void nn_q28_packed_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                 const nn_conv_shape_t *shape,
                                 const cnn_static_conv_params_t *params, uint8_t *output)
{
    const nn_packed_conv_t conv = {input, config, shape, NULL};
    const uint32_t width = shape->output_col / 2;
    const uint32_t row_size = (shape->kernel_size + 3u) & ~3u;
    const uint32_t rows = config->filter->filter_num;

    /* 填窗只更新有效位置。补齐到四的倍数所需的空位在整个循环中保持为零。 */
    _Alignas(int32_t) int16_t patches[2][64] = {{0}};

    for (uint32_t col = 0; col < width; col++) {
        nn_packed_patch_fill(&conv, col * 2, patches);

        for (uint32_t row = 0; row < rows; row += 2) {
            const int16_t *first = params->packed_weights + (size_t)row * row_size;
            /* 通道数为奇数时，最后一组重复读取同一行权重，只写回一个通道。 */
            const int16_t *weights[2] = {first, row + 1 < rows ? first + row_size : first};
            int32_t sums[4];

            nn_packed_patch_pair((const int16_t (*)[64])patches, weights, row_size, sums);

            for (uint32_t lane = 0; lane < 2 && row + lane < rows; lane++) {
                const cnn_requant_q28_t quant = params->coefficients[row + lane];
                const int32_t a = sums[lane * 2], b = sums[lane * 2 + 1];
                const int32_t peak = a > b ? a : b;

                output[(size_t)(row + lane) * width + col] =
                    nn_q28_to_u8(peak * quant.multiplier + quant.bias);
            }
        }
    }
}

static int32_t nn_packed_patch_collect(const nn_packed_conv_t *conv, float *maximum)
{
    const conv2d_filter_i8_t *filter = conv->config->filter;
    const uint32_t packed_size = (conv->shape->kernel_size + 3u) & ~3u;
    const uint32_t pooled_col = conv->shape->output_col / 2;

    _Alignas(int32_t) int16_t patches[2][64] = {{0}};

    int32_t channel_maximum[32];

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        channel_maximum[channel] = INT32_MIN;
    }

    for (uint32_t col = 0; col < conv->shape->output_col; col += 2) {
        nn_packed_patch_fill(conv, col, patches);

        for (uint32_t channel = 0; channel < filter->filter_num; channel += 2) {
            const int32_t has_second = channel + 1 < filter->filter_num;
            const int16_t *first = conv->context->weights + (size_t)channel * packed_size;
            const int16_t *weights[2] = {first, has_second ? first + packed_size : first};
            int32_t sums[4];

            nn_packed_patch_pair((const int16_t (*)[64])patches, weights, packed_size, sums);

            const int32_t first_maximum = sums[0] > sums[1] ? sums[0] : sums[1];
            const int32_t second_maximum = sums[2] > sums[3] ? sums[2] : sums[3];

            if (first_maximum > channel_maximum[channel]) {
                channel_maximum[channel] = first_maximum;
            }

            if (has_second && second_maximum > channel_maximum[channel + 1]) {
                channel_maximum[channel + 1] = second_maximum;
            }

            /* 峰值统计覆盖全部位置，工作区只保留完整池化窗口的结果。 */
            if (col + 1 < conv->shape->output_col) {
                const size_t offset = (size_t)channel * pooled_col + col / 2;

                conv->context->scratch[offset] = first_maximum;
                if (has_second) {
                    conv->context->scratch[offset + pooled_col] = second_maximum;
                }
            }
        }
    }

    /* 循环外每通道只还原一次实数峰值。以零为下限，等价于对峰值应用 ReLU。 */
    *maximum = 0.0f;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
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

static int32_t nn_packed_metadata_valid(const conv2d_data_i8_t *input,
                                        const conv2d_config_i8_t *config,
                                        const conv2d_data_i8_t *output,
                                        const conv2d_packed_context_t *context)
{
    if (input == NULL || config == NULL || output == NULL || context == NULL) {
        return CNN_POINTER_NULL;
    }

    /* 逐级检查描述符的地址与对齐，再读取它所指向的下一层字段。 */
    if ((uintptr_t)input % _Alignof(conv2d_data_i8_t) != 0
        || (uintptr_t)config % _Alignof(conv2d_config_i8_t) != 0
        || (uintptr_t)output % _Alignof(conv2d_data_i8_t) != 0
        || (uintptr_t)context % _Alignof(conv2d_packed_context_t) != 0) {
        return CNN_DATA_EXCEPTION;
    }

    if (input->data == NULL || output->data == NULL || config->filter == NULL
        || config->out_act == NULL || context->weights == NULL || context->scratch == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)config->filter % _Alignof(conv2d_filter_i8_t) != 0
        || (uintptr_t)config->out_act % _Alignof(quant_param_t) != 0
        || (uintptr_t)context->weights % _Alignof(int32_t) != 0
        || (uintptr_t)context->scratch % _Alignof(int32_t) != 0) {
        return CNN_DATA_EXCEPTION;
    }

    if (config->filter->scale == NULL || config->filter->bias == NULL) {
        return CNN_POINTER_NULL;
    }

    if ((uintptr_t)config->filter->scale % _Alignof(float) != 0
        || (uintptr_t)config->filter->bias % _Alignof(float) != 0) {
        return CNN_DATA_EXCEPTION;
    }

    return CNN_NORMAL;
}

static int32_t nn_packed_buffers_valid(const nn_packed_conv_t *conv, const conv2d_data_i8_t *output)
{
    const conv2d_filter_i8_t *filter = conv->config->filter;
    const size_t output_size = (size_t)(conv->shape->output_col / 2) * filter->filter_num;
    const size_t weights_size = conv2d_int8_packed_weights_size(filter);

    if (weights_size == 0 || conv->context->weights_size < weights_size
        || conv->context->scratch_size < output_size * sizeof(int32_t)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 四块数据区必须彼此分离，也不能覆盖推理期间仍要读取的描述符和模型参数。 */
    const nn_memory_span_t buffers[] = {
        {conv->input->data, (size_t)conv->input->col * conv->input->channel},
        {output->data, output_size},
        {conv->context->weights, weights_size},
        {conv->context->scratch, output_size * sizeof(int32_t)}};
    const nn_memory_span_t metadata[] = {
        {conv->input, sizeof(*conv->input)},
        {conv->config, sizeof(*conv->config)},
        {output, sizeof(*output)},
        {conv->context, sizeof(*conv->context)},
        {filter, sizeof(*filter)},
        {filter->data, (size_t)conv->shape->kernel_size * filter->filter_num},
        {filter->scale, (size_t)filter->filter_num * sizeof(float)},
        {filter->bias, (size_t)filter->filter_num * sizeof(float)},
        {conv->config->out_act, sizeof(*conv->config->out_act)}};

    for (size_t index = 0; index < sizeof(buffers) / sizeof(buffers[0]); index++) {
        if (!nn_memory_span_valid(buffers[index])) {
            return CNN_DATA_EXCEPTION;
        }

        for (size_t other = 0; other < index; other++) {
            if (nn_memory_span_overlap(buffers[index], buffers[other])) {
                return CNN_DATA_EXCEPTION;
            }
        }

        for (size_t other = 0; other < sizeof(metadata) / sizeof(metadata[0]); other++) {
            if (!nn_memory_span_valid(metadata[other])
                || nn_memory_span_overlap(buffers[index], metadata[other])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    /* 写回输出量化参数时允许复用整个 in_act 字段，部分重叠会破坏相邻配置。 */
    const nn_memory_span_t quant = metadata[8];

    if (nn_memory_span_overlap(quant, metadata[0])
        || (nn_memory_span_overlap(quant, metadata[1])
            && conv->config->out_act != &conv->config->in_act)) {
        return CNN_DATA_EXCEPTION;
    }

    for (size_t index = 2; index < 8; index++) {
        if (nn_memory_span_overlap(quant, metadata[index])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

int32_t conv2d_int8_maxpool2_run_packed(const conv2d_data_i8_t *input,
                                        const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                        const conv2d_packed_context_t *context)
{
    int32_t status = nn_packed_metadata_valid(input, config, output, context);

    if (status != CNN_NORMAL) {
        return status;
    }

    nn_conv_shape_t shape;

    status = nn_conv_pool2_validate(input, config, &shape);
    if (status != CNN_NORMAL) {
        return status;
    }

    const nn_packed_conv_t validation = {input, config, &shape, context};

    status = nn_packed_buffers_valid(&validation, output);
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

    config->out_act->scale = fmaxf(maximum / 255.0f, 1e-9f);
    config->out_act->zp = 0;

    const size_t output_size = (size_t)(shape.output_col / 2) * config->filter->filter_num;

    if (maximum <= 0.0f) {
        memset(output->data, 0, output_size);
    } else {
        nn_conv_pool2_output(input, &config_snapshot, &shape, context_snapshot.scratch,
                             output->data);
    }

    output->row = 1;
    output->col = shape.output_col / 2;
    output->channel = config->filter->filter_num;

    return CNN_NORMAL;
}

int conv2d_int8_run(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                    conv2d_data_i8_t *output)
{
    return (int)conv2d_int8_run_with_scratch(input, config, output, NULL, 0);
}

void quantize_u8_run(const float *input, uint32_t size, const quant_param_t *quant, uint8_t *output)
{
    if (input == NULL || output == NULL || quant == NULL || !nn_quant_valid(quant)) {
        return;
    }

    for (uint32_t index = 0; index < size; index++) {
        output[index] = nn_quantize_u8_scalar(input[index], quant->scale, quant->zp);
    }
}

void quantize_u8(const float *input, uint32_t size, float scale, int zp, uint8_t *output)
{
    const quant_param_t quant = {scale, zp};

    quantize_u8_run(input, size, &quant, output);
}

int conv1d_int8(const uint8_t *input, uint32_t in_col, uint32_t in_chan, const int8_t *weights,
                uint32_t kernel, uint32_t stride, uint32_t pad, uint32_t out_chan,
                const float *weights_scale, const float *bias, float in_act_scale, int in_act_zp,
                float out_act_scale, int out_act_zp, uint8_t *output)
{
    /* 每个输入通道和卷积核都只有一行，可直接复用二维内核，无需复制或转置。 */
    conv2d_data_i8_t in_feat = {1, in_col, in_chan, (uint8_t *)input};
    conv2d_filter_i8_t filter = {1, kernel, in_chan, out_chan, weights, weights_scale, bias};
    quant_param_t out_quant = {out_act_scale, out_act_zp};
    conv2d_config_i8_t config = {stride, pad, &filter, {in_act_scale, in_act_zp}, 0, &out_quant};
    conv2d_data_i8_t out_feat = {1, 0, 0, output};

    return conv2d_int8_run(&in_feat, &config, &out_feat);
}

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
    conv2d_data_i8_t out_feat = {0, 0, 0, output};

    return conv2d_int8_run(&in_feat, &config, &out_feat);
}

int conv1d_int8_dynamic(const uint8_t *input, uint32_t in_col, uint32_t in_chan,
                        const int8_t *weights, uint32_t kernel, uint32_t stride, uint32_t pad,
                        uint32_t out_chan, const float *weights_scale, const float *bias,
                        float in_act_scale, int in_act_zp, float *out_act_scale, uint8_t *output)
{
    if (out_act_scale == NULL) {
        return CNN_POINTER_NULL;
    }

    conv2d_data_i8_t in_feat = {1, in_col, in_chan, (uint8_t *)input};
    conv2d_filter_i8_t filter = {1, kernel, in_chan, out_chan, weights, weights_scale, bias};
    quant_param_t quant = {0.0f, 0};
    conv2d_config_i8_t config = {stride, pad, &filter, {in_act_scale, in_act_zp}, 1, &quant};
    conv2d_data_i8_t out_feat = {1, 0, 0, output};
    const int ret = conv2d_int8_run(&in_feat, &config, &out_feat);

    if (ret == CNN_NORMAL) {
        *out_act_scale = quant.scale;
    }

    return ret;
}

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
    conv2d_data_i8_t out_feat = {0, 0, 0, output};
    const int ret = conv2d_int8_run(&in_feat, &config, &out_feat);

    if (ret == CNN_NORMAL) {
        *out_act_scale = quant.scale;
    }

    return ret;
}

typedef struct nn_pool_shape {
    uint32_t input_rows;
    uint32_t input_cols;
    uint32_t input_plane;
    uint32_t output_rows;
    uint32_t output_cols;
    uint32_t output_plane;
} nn_pool_shape_t;

static int32_t nn_pool_shape_valid(nn_pool_shape_t *shape, const max_pool_config_t *param,
                                   uint32_t channels, size_t element_size)
{
    if (param->row == 0u || param->col == 0u || param->stride == 0u || param->pad != 0u
        || param->row > shape->input_rows || param->col > shape->input_cols || channels == 0u
        || shape->input_rows > UINT32_MAX / shape->input_cols) {
        return 0;
    }

    shape->input_plane = shape->input_rows * shape->input_cols;
    if (shape->input_plane > (uint32_t)INT32_MAX / channels / element_size) {
        return 0;
    }

    /* 只计入完整窗口。无填充且池化步幅至少为 1，输出平面不会超过已核验的输入平面。 */
    shape->output_rows = (shape->input_rows - param->row) / param->stride + 1u;
    shape->output_cols = (shape->input_cols - param->col) / param->stride + 1u;
    shape->output_plane = shape->output_rows * shape->output_cols;

    return 1;
}

static void nn_maxpool_row_u8(const uint8_t *input, uint32_t count, const max_pool_config_t *param,
                              uint8_t *output)
{
    if (param->col == 2u && param->stride == 2u) {
        for (uint32_t col = 0; col < count; col++) {
            const uint8_t first = input[col * 2u];
            const uint8_t second = input[col * 2u + 1u];

            output[col] = second > first ? second : first;
        }

        return;
    }

    for (uint32_t col = 0; col < count; col++) {
        const uint8_t *window = input + col * param->stride;
        uint8_t maximum = window[0];

        for (uint32_t tap = 1; tap < param->col; tap++) {
            if (window[tap] > maximum) {
                maximum = window[tap];
            }
        }

        output[col] = maximum;
    }
}

static void nn_maxpool2x2_u8(const uint8_t *input, uint32_t input_cols, uint32_t rows,
                             uint32_t cols, uint8_t *output)
{
    for (uint32_t row = 0; row < rows; row++) {
        const uint8_t *top = input + (size_t)row * 2u * input_cols;
        const uint8_t *bottom = top + input_cols;

        for (uint32_t col = 0; col < cols; col++) {
            const uint32_t left = 2u * col;
            const uint8_t upper = top[left] > top[left + 1u] ? top[left] : top[left + 1u];
            const uint8_t lower =
                bottom[left] > bottom[left + 1u] ? bottom[left] : bottom[left + 1u];

            output[col] = upper > lower ? upper : lower;
        }

        output += cols;
    }
}

static void nn_maxpool_plane_u8(const uint8_t *input, const nn_pool_shape_t *shape,
                                const max_pool_config_t *param, uint8_t *output)
{
    /* 单行和不重叠的 2×2 窗口可省去通用路径中对窗口行、列的双重循环。 */
    if (shape->input_rows == 1u) {
        nn_maxpool_row_u8(input, shape->output_cols, param, output);
        return;
    }

    if (param->row == 2u && param->col == 2u && param->stride == 2u) {
        nn_maxpool2x2_u8(input, shape->input_cols, shape->output_rows, shape->output_cols, output);
        return;
    }

    for (uint32_t row = 0; row < shape->output_rows; row++) {
        const uint8_t *row_start = input + row * param->stride * shape->input_cols;

        for (uint32_t col = 0; col < shape->output_cols; col++) {
            const uint8_t *window = row_start + col * param->stride;
            uint8_t maximum = 0;

            for (uint32_t y = 0; y < param->row; y++) {
                const uint8_t *line = window + y * shape->input_cols;

                for (uint32_t x = 0; x < param->col; x++) {
                    if (line[x] > maximum) {
                        maximum = line[x];
                    }
                }
            }

            output[row * shape->output_cols + col] = maximum;
        }
    }
}

void maxpool1d_u8(const uint8_t *input, uint32_t size, uint8_t *output, uint32_t kernel,
                  uint32_t stride)
{
    if (input == NULL || output == NULL || kernel == 0u || stride == 0u || kernel > size) {
        return;
    }

    const max_pool_config_t param = {1u, kernel, stride, 0u};

    nn_maxpool_row_u8(input, (size - kernel) / stride + 1u, &param, output);
}

void maxpool2d_u8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint8_t *output,
                  uint32_t k_row, uint32_t k_col, uint32_t stride)
{
    if (input == NULL || output == NULL || k_row == 0u || k_col == 0u || stride == 0u
        || k_row > in_row || k_col > in_col || in_row > UINT32_MAX / in_col) {
        return;
    }

    const max_pool_config_t param = {k_row, k_col, stride, 0u};
    const nn_pool_shape_t shape = {.input_cols = in_col,
                                   .input_rows = in_row,
                                   .output_rows = (in_row - k_row) / stride + 1u,
                                   .output_cols = (in_col - k_col) / stride + 1u};

    nn_maxpool_plane_u8(input, &shape, &param, output);
}

void maxpool_u8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint8_t *output,
                uint32_t k_row, uint32_t k_col, uint32_t stride)
{
    maxpool2d_u8(input, in_row, in_col, output, k_row, k_col, stride);
}

int maxpool_u8_run(const conv2d_data_i8_t *input, const max_pool_config_t *param,
                   conv2d_data_i8_t *output)
{
    if (input == NULL || input->data == NULL || param == NULL || output == NULL
        || output->data == NULL) {
        return CNN_POINTER_NULL;
    }

    nn_pool_shape_t shape = {.input_rows = input->row, .input_cols = input->col};

    if (!nn_pool_shape_valid(&shape, param, input->channel, sizeof(*input->data))) {
        return CNN_DATA_EXCEPTION;
    }

    /*
     * 按通道、行、列顺序写回。输入输出同址时，写指针至多到达刚读完的窗口起点，
     * 不会覆盖后续窗口或通道。浮点池化也遵循这一顺序。
     */
    for (uint32_t channel = 0; channel < input->channel; channel++) {
        nn_maxpool_plane_u8(input->data + channel * shape.input_plane, &shape, param,
                            output->data + channel * shape.output_plane);
    }

    output->row = shape.output_rows;
    output->col = shape.output_cols;
    output->channel = input->channel;

    return CNN_NORMAL;
}

int linear_int8_run(const uint8_t *input, const linear_param_i8_t *config,
                    const quant_param_t *in_act, float *output)
{
    uint32_t total;

    if (input == NULL || config == NULL || config->weight == NULL || config->scale == NULL
        || config->bias == NULL || in_act == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if (!nn_quant_valid(in_act) || config->inp_size > NN_MAX_MACS
        || config->fea_size > (uint32_t)INT32_MAX / sizeof(float)
        || !nn_shape_product(config->inp_size, config->fea_size, &total)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 先检查所有行的量化参数。即使两个量化步长分别有限，乘积仍可能溢出。 */
    for (uint32_t row = 0; row < config->fea_size; row++) {
        if (!isfinite(config->scale[row]) || config->scale[row] <= 0.0f
            || !isfinite(config->scale[row] * in_act->scale) || !isfinite(config->bias[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    /* 同一输入同时供四行点积使用。较长向量可交给平台内核一起处理零点修正。 */
    uint32_t row = 0;

    for (; config->fea_size - row >= 4; row += 4) {
        const int8_t *weights = config->weight + (size_t)row * config->inp_size;
        const int8_t *const weight_rows[4] = {weights, weights + config->inp_size,
                                              weights + (size_t)2 * config->inp_size,
                                              weights + (size_t)3 * config->inp_size};
        int32_t sums[4];

#if NN_HAS_VECTOR_DOT
        if (config->inp_size >= 64) {
            nn_dot4_u8_s8_centered(input, weight_rows, config->inp_size, in_act->zp, sums);
        } else
#endif
        {
            sums[0] = 0;
            sums[1] = 0;
            sums[2] = 0;
            sums[3] = 0;
            if (in_act->zp == 0) {
                nn_dot4_u8_s8(input, weight_rows, config->inp_size, sums);
            } else {
                for (uint32_t index = 0; index < config->inp_size; index++) {
                    const int32_t value = (int32_t)input[index] - in_act->zp;

                    sums[0] += value * (int32_t)weights[index];
                    sums[1] += value * (int32_t)weights[config->inp_size + index];
                    sums[2] += value * (int32_t)weights[(size_t)2 * config->inp_size + index];
                    sums[3] += value * (int32_t)weights[(size_t)3 * config->inp_size + index];
                }
            }
        }

        /* 点积始终在整数域完成。每行只做一次浮点缩放，再加上实数偏置。 */
        for (uint32_t lane = 0; lane < 4; lane++) {
            output[row + lane] = (float)sums[lane] * (config->scale[row + lane] * in_act->scale)
                                 + config->bias[row + lane];
            if (!isfinite(output[row + lane])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    /* 剩余行单独计算。向量路径用 sum(x*w) - zp*sum(w) 实现与逐项减零点相同的结果。 */
    for (; row < config->fea_size; row++) {
        const int8_t *weights = config->weight + (size_t)row * config->inp_size;
        int32_t sum = 0;

#if NN_HAS_VECTOR_DOT
        if (config->inp_size >= 64) {
            sum = nn_dot_u8_s8(input, weights, config->inp_size);
            if (in_act->zp != 0) {
                sum -= in_act->zp * nn_weight_sum(weights, config->inp_size);
            }
        } else
#endif
        {
            for (uint32_t index = 0; index < config->inp_size; index++) {
                sum += (int32_t)weights[index] * ((int32_t)input[index] - in_act->zp);
            }
        }

        output[row] = (float)sum * (config->scale[row] * in_act->scale) + config->bias[row];
        if (!isfinite(output[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

int linear_int8(const uint8_t *input, uint32_t in_size, const int8_t *weights,
                const float *weights_scale, const float *bias, uint32_t out_size,
                float in_act_scale, int in_act_zp, float *output)
{
    const linear_param_i8_t config = {in_size, out_size, weights, weights_scale, bias};
    const quant_param_t ia = {in_act_scale, in_act_zp};

    return linear_int8_run(input, &config, &ia, output);
}

int linear_layer(float *inp, linear_param_t *linear_config, float *output)
{
    if (inp == NULL || linear_config == NULL || linear_config->weight == NULL
        || linear_config->bias == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    const uint32_t rows = linear_config->fea_size;
    const uint32_t columns = linear_config->inp_size;
    uint32_t weight_size;

    if (!nn_shape_product(columns, rows, &weight_size)
        || weight_size > (uint32_t)INT32_MAX / sizeof(float)) {
        return CNN_DATA_EXCEPTION;
    }

    const float *restrict weights = linear_config->weight;
    const float *restrict values = inp;
    float *restrict result = output;
    uint32_t row = 0;

    /* 每次读入一个特征，同时更新四行。各行仍从偏置开始按列累加，保留浮点求和顺序。 */
    for (; rows - row >= 4u; row += 4u) {
        float a0 = linear_config->bias[row];
        float a1 = linear_config->bias[row + 1];
        float a2 = linear_config->bias[row + 2];
        float a3 = linear_config->bias[row + 3];
        const float *w0 = weights + row * columns;
        const float *w1 = w0 + columns;
        const float *w2 = w1 + columns;
        const float *w3 = w2 + columns;

        for (uint32_t col = 0; col < columns; col++) {
            const float xv = values[col];

            a0 += w0[col] * xv;
            a1 += w1[col] * xv;
            a2 += w2[col] * xv;
            a3 += w3[col] * xv;
        }

        if (!isfinite(a0) || !isfinite(a1) || !isfinite(a2) || !isfinite(a3)) {
            return CNN_DATA_EXCEPTION;
        }

        result[row] = a0;
        result[row + 1] = a1;
        result[row + 2] = a2;
        result[row + 3] = a3;
    }

    for (; row < rows; row++) {
        float acc = linear_config->bias[row];
        const float *weight_row = weights + row * columns;

        for (uint32_t col = 0; col < columns; col++) {
            acc += values[col] * weight_row[col];
        }

        if (!isfinite(acc)) {
            return CNN_DATA_EXCEPTION;
        }

        result[row] = acc;
    }

    return CNN_NORMAL;
}

static void nn_maxpool2x2_f32(const float *input, uint32_t input_cols, uint32_t rows, uint32_t cols,
                              float *output)
{
    /*
     * 与通用路径一样按行用严格大于比较。并列时保留首值（包括正负零的符号）。
     * 首值为 NaN 时结果为 NaN，其他位置的 NaN 不更新峰值。读完整个窗口后才能原地写回。
     */
    for (uint32_t row = 0; row < rows; row++) {
        const float *top = input + (size_t)row * 2u * input_cols;
        const float *bottom = top + input_cols;

        for (uint32_t col = 0; col < cols; col++) {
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

static void nn_maxpool_plane_f32(const float *input, const nn_pool_shape_t *shape,
                                 const max_pool_config_t *param, float *output)
{
    if (param->row == 2u && param->col == 2u && param->stride == 2u) {
        nn_maxpool2x2_f32(input, shape->input_cols, shape->output_rows, shape->output_cols, output);
        return;
    }

    if (shape->input_rows == 1u) {
        for (uint32_t col = 0; col < shape->output_cols; col++) {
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

    for (uint32_t row = 0; row < shape->output_rows; row++) {
        const float *row_start = input + row * param->stride * shape->input_cols;

        for (uint32_t col = 0; col < shape->output_cols; col++) {
            const float *window = row_start + col * param->stride;
            /* 以首个样本初始化才能处理全负窗口。仅第一行从第二列开始比较。 */
            float maximum = window[0];

            for (uint32_t dy = 0; dy < param->row; dy++) {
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

int maxpool(conv2d_data_t *input_feat, max_pool_config_t *param, conv2d_data_t *output_feat)
{
    if (input_feat == NULL || input_feat->data == NULL || param == NULL || output_feat == NULL
        || output_feat->data == NULL) {
        return CNN_POINTER_NULL;
    }

    nn_pool_shape_t shape = {.input_rows = input_feat->row, .input_cols = input_feat->col};

    if (!nn_pool_shape_valid(&shape, param, input_feat->channel, sizeof(*input_feat->data))) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t channel = 0; channel < input_feat->channel; channel++) {
        nn_maxpool_plane_f32(input_feat->data + channel * shape.input_plane, &shape, param,
                             output_feat->data + channel * shape.output_plane);
    }

    output_feat->row = shape.output_rows;
    output_feat->col = shape.output_cols;
    output_feat->channel = input_feat->channel;

    return CNN_NORMAL;
}

int linear_layer_dsp(float *inp, linear_param_t *linear_config, float *output)
{
    return linear_layer(inp, linear_config, output);
}

void sigmoid(float *values, uint32_t size)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t index = 0; index < size; index++) {
        values[index] = nn_math_sigmoid(values[index]);
    }
}

void cnn_abs_f32(float *values, uint32_t size)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t i = 0; i < size; i++) {
        values[i] = fabsf(values[i]);
    }
}

void cnn_silu_f32(float *values, uint32_t size)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t i = 0; i < size; i++) {
        values[i] = nn_math_silu(values[i]);
    }
}

void cnn_hardsigmoid_f32(float *values, uint32_t size)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t i = 0; i < size; i++) {
        values[i] = nn_math_hardsigmoid(values[i]);
    }
}

void cnn_hardswish_f32(float *values, uint32_t size)
{
    if (values == NULL) {
        return;
    }

    for (uint32_t i = 0; i < size; i++) {
        values[i] = nn_math_hardswish(values[i]);
    }
}

int32_t cnn_leaky_relu_f32(float *values, uint32_t size, float negative_slope)
{
    if (values == NULL) {
        return CNN_POINTER_NULL;
    }

    if (!isfinite(negative_slope)) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t i = 0; i < size; i++) {
        values[i] = nn_math_leaky_relu(values[i], negative_slope);
    }

    return CNN_NORMAL;
}

int32_t cnn_gelu_f32(float *values, uint32_t size, cnn_gelu_mode_t mode)
{
    if (values == NULL) {
        return CNN_POINTER_NULL;
    }

    /* 在循环外选择公式，避免每个元素都检查模式。 */
    if (mode == CNN_GELU_ERF) {
        for (uint32_t i = 0; i < size; i++) {
            values[i] = nn_math_gelu(values[i]);
        }
    } else if (mode == CNN_GELU_TANH) {
        for (uint32_t i = 0; i < size; i++) {
            values[i] = nn_math_gelu_tanh(values[i]);
        }
    } else {
        return CNN_DATA_EXCEPTION;
    }

    return CNN_NORMAL;
}

int32_t cnn_softplus_f32(float *values, uint32_t size, float beta, float threshold)
{
    if (values == NULL) {
        return CNN_POINTER_NULL;
    }

    if (!isfinite(beta) || beta <= 0.0f || !isfinite(threshold)) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t i = 0; i < size; i++) {
        values[i] = nn_math_softplus(values[i], beta, threshold);
    }

    return CNN_NORMAL;
}

void cnn_abs_s8(int8_t *codes, uint32_t size)
{
    if (codes == NULL) {
        return;
    }

    for (uint32_t i = 0; i < size; i++) {
        codes[i] = nn_abs_s8_code(codes[i]);
    }
}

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

int32_t cnn_silu_s8(int8_t *codes, uint32_t size, const cnn_silu_s8_table_t *table)
{
    if (codes == NULL || table == NULL) {
        return CNN_POINTER_NULL;
    }

    const nn_memory_span_t spans[] = {{codes, size}, {table, sizeof(*table)}};

    if (size != 0u && !nn_output_spans_valid(spans, 2u)) {
        return CNN_DATA_EXCEPTION;
    }

    /* 有符号输入映射到连续下标，推理循环只读一个输出编码。 */
    for (uint32_t i = 0; i < size; i++) {
        codes[i] = table->codes[(int32_t)codes[i] + 128];
    }

    return CNN_NORMAL;
}

static float nn_finite_row_mean(const float *row, uint32_t width)
{
    double sum = 0.0;

#if DBL_MAX_EXP - FLT_MAX_EXP >= 31
    /* 指数范围足以累加最多 INT32_MAX 个有限的 float，最后一次除法后再转回 float。 */
    for (uint32_t index = 0; index < width; index++) {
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
#endif
}

int32_t cnn_global_avgpool1d_f32(float *values, uint32_t channels, uint32_t width, size_t capacity)
{
    uint32_t count;

    if (!nn_shape_product(channels, width, &count) || count > capacity
        || count > (uint32_t)INT32_MAX / sizeof(float) || (uintptr_t)values % _Alignof(float) != 0
        || !nn_memory_span_valid((nn_memory_span_t){values, count * sizeof(float)})) {
        return CNN_DATA_EXCEPTION;
    }

    /* 均值会从数组头部原地写回。先扫描全部输入，避免遇到非有限值时已覆盖部分数据。 */
    for (uint32_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    if (width == 1u) {
        return CNN_NORMAL;
    }

    for (uint32_t channel = 0; channel < channels; channel++) {
        const float *row = values + (size_t)channel * width;

        values[channel] = nn_finite_row_mean(row, width);
    }

    return CNN_NORMAL;
}

int32_t cnn_global_avgpool1d_u8(uint8_t *values, uint32_t channels, uint32_t width, size_t capacity)
{
    uint32_t count;

    if (!nn_shape_product(channels, width, &count) || count > capacity
        || !nn_memory_span_valid((nn_memory_span_t){values, count})) {
        return CNN_DATA_EXCEPTION;
    }

    if (width == 1u) {
        return CNN_NORMAL;
    }

    for (uint32_t channel = 0; channel < channels; channel++) {
        const uint8_t *row = values + (size_t)channel * width;
        uint32_t whole;
        uint32_t remainder;

        /* 输入输出量化参数相同，可直接求编码均值。仅当 255 × width 可能溢出才用 64 位。 */
        if (width <= UINT32_MAX / UINT8_MAX) {
            uint32_t sum = 0;

            for (uint32_t index = 0; index < width; index++) {
                sum += row[index];
            }

            whole = sum / width;
            remainder = sum - whole * width;
        } else {
            uint64_t sum = 0;

            for (uint32_t index = 0; index < width; index++) {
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

/* ECA 在通道轴上做一维卷积。核宽限制决定了原地更新时最多要暂存多少个通道增益。 */
enum { NN_ECA_MAX_TAPS = 9u, NN_ECA_PENDING_SIZE = 8u, NN_ECA_SHORT_ROW = 256u };

static int32_t nn_eca_validate(const void *data, size_t capacity, size_t element_size,
                               const cnn_eca1d_params_t *params, cnn_eca1d_workspace_t workspace)
{
    if (data == NULL || params == NULL || workspace.data == NULL) {
        return CNN_POINTER_NULL;
    }

    const nn_memory_span_t descriptor = {params, sizeof(*params)};

    if ((uintptr_t)params % _Alignof(cnn_eca1d_params_t) != 0
        || !nn_memory_span_valid(descriptor)) {
        return CNN_DATA_EXCEPTION;
    }

    if (params->kernel == NULL) {
        return CNN_POINTER_NULL;
    }

    uint32_t count;

    if (!nn_shape_product(params->channels, params->width, &count)
        || count > (size_t)INT32_MAX / element_size || count > capacity
        || params->channels > (uint32_t)INT32_MAX / sizeof(float)
        || params->channels > workspace.capacity || params->kernel_size > NN_ECA_MAX_TAPS
        || (params->kernel_size & 1u) == 0u
        || (element_size == sizeof(float) && (uintptr_t)data % _Alignof(float) != 0)
        || (uintptr_t)workspace.data % _Alignof(float) != 0
        || (uintptr_t)params->kernel % _Alignof(float) != 0) {
        return CNN_DATA_EXCEPTION;
    }

    /* 特征和工作区都会被改写。工作区每通道只需一个 float，先存均值，后存增益。 */
    const nn_memory_span_t spans[] = {{data, count * element_size},
                                      {workspace.data, params->channels * sizeof(float)},
                                      {params->kernel, params->kernel_size * sizeof(float)},
                                      descriptor};

    if (!nn_output_spans_valid(spans, sizeof(spans) / sizeof(spans[0]))) {
        return CNN_DATA_EXCEPTION;
    }

    for (uint32_t tap = 0; tap < params->kernel_size; tap++) {
        if (!isfinite(params->kernel[tap])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

static int32_t nn_eca_prepare_gates(float *means, const cnn_eca1d_params_t *params)
{
    const uint32_t radius = params->kernel_size / 2u;

    /*
     * 计算通道 c 时仍会读到 c - radius 的均值，故增益延迟 radius 个通道再写回。
     * 最大半径为 4，连同当前增益最多暂存 5 项。环形数组取 8 项，便于按位与回绕。
     */
    float pending[NN_ECA_PENDING_SIZE];
    const uint32_t mask = NN_ECA_PENDING_SIZE - 1u;

    for (uint32_t channel = 0; channel < params->channels; channel++) {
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

int32_t cnn_eca1d_f32(float *data, size_t capacity, const cnn_eca1d_params_t *params,
                      cnn_eca1d_workspace_t workspace)
{
    int32_t status = nn_eca_validate(data, capacity, sizeof(*data), params, workspace);

    if (status != CNN_NORMAL) {
        return status;
    }

    for (uint32_t channel = 0; channel < params->channels; channel++) {
        const float *row = data + (size_t)channel * params->width;

        /* 短行优先使用单精度累加，减少只有单精度 FPU 的 MCU 上的软件浮点开销。 */
        if (params->width <= NN_ECA_SHORT_ROW) {
            float sum = 0.0f;

            for (uint32_t index = 0; index < params->width; index++) {
                sum += row[index];
            }

            if (isfinite(sum)) {
                workspace.data[channel] = sum / (float)params->width;
                continue;
            }
        }

        /* 长行或单精度累加异常时，先排除非法输入，再用更宽的累加器或归一化求均值。 */
        for (uint32_t index = 0; index < params->width; index++) {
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

    for (uint32_t channel = 0; channel < params->channels; channel++) {
        float *row = data + (size_t)channel * params->width;
        const float gain = workspace.data[channel];

        for (uint32_t index = 0; index < params->width; index++) {
            row[index] *= gain;
        }
    }

    return CNN_NORMAL;
}

static float nn_eca_centered_sum(const uint8_t *row, uint32_t width, int32_t zero_point)
{
    /* 将逐项减零点合并为一次减法。按最坏情况 255 × width 选择有符号累加宽度。 */
    if (width <= (uint32_t)INT32_MAX / UINT8_MAX) {
        int32_t sum = 0;

        for (uint32_t index = 0; index < width; index++) {
            sum += row[index];
        }

        return (float)(sum - zero_point * (int32_t)width);
    }

    int64_t sum = 0;

    for (uint32_t index = 0; index < width; index++) {
        sum += row[index];
    }

    return (float)(sum - (int64_t)zero_point * width);
}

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
    for (uint32_t channel = 0; channel < params->channels; channel++) {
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
    for (uint32_t channel = 0; channel < params->channels; channel++) {
        uint8_t *row = data + (size_t)channel * params->width;
        const float gain = workspace.data[channel];

        for (uint32_t index = 0; index < params->width; index++) {
            const float centered = (float)((int32_t)row[index] - activation.zp);

            row[index] = (uint8_t)(activation.zp + nn_round_bounded_i32(centered * gain));
        }
    }

    return CNN_NORMAL;
}
