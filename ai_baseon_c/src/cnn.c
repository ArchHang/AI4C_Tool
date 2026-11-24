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
 * 文件组织：
 *   1. fp32 算子：卷积+BN、LeakyReLU、Softmax、argmax、全连接、池化、Sigmoid
 *   2. int8/uint8 量化算子：
 *      - 统一入口（结构体 API）：conv2d_int8_run / linear_int8_run /
 *        maxpool_u8_run / quantize_u8_run，与 fp32 的
 *        conv2d_bn_no_bias(in, cfg, out) 同构，量化参数（scale/zp）、
 *        量化模式（静态/动态）、权重指针全部封装在结构体中；
 *      - 共用整数内核：stride=1 界内窗口按 8 个输出位置分块，
 *        边界和其它步长逐点计算；动态模式可保存 acc 避免重复 MAC；
 *      - 独立参数入口：conv1d_int8 / conv2d_int8 /
 *        conv1d_int8_dynamic / conv2d_int8_dynamic / linear_int8 /
 *        quantize_u8，内部构造结构体转调统一入口，行为逐位一致。
 *
 * 零点分派（统一入口自动完成，静态/动态同规则，零额外内存）：
 *   - 输入为对称量化或零点为 0（in_act.zp == 0）：走免减法快路径，
 *     内积不做“减零点”，每个 MAC 少一次减法；
 *   - 输入为非对称量化（零点非 0）：界内窗口把零点折进权重行和
 *     （acc = sum(w*x) - zp*rowsum，整数恒等变换，rowsum 运行时一次
 *     累加，不占额外内存），边界窗口逐 tap 减零点。
 *
 * 数值约定：
 *   - int8 量化链在整数域（int32）完成累加，最后才反量化为 float，
 *     保证与 Python 端 int32 精确复现一致；
 *   - 量化舍入保持 lrintf 的语义；M4/M7 DSP hard-float 可用有界硬件转换；
 *   - 卷积累加顺序固定为 channel -> kernel_row -> kernel_col，
 *     浮点路径与朴素参考实现保持逐位一致。
 *   - 动态量化（无需校准）的激活重量化在整数域完成：逐点只有
 *     int32 累加 + int64 乘加 + 移位，不产生逐点浮点转换；
 *     每通道计算量化系数（见 NN_QUANT_BITS）；极端系数采用安全浮点回退。
 */

#include "../include/ai_baseon_c/cnn.h"

#include <float.h>
#include <limits.h>
#include <stddef.h>

#include "kernels/nn_dot.h"
#include "quantization.h"

#define BN_EPS (1e-5f)

static int32_t nn_shape_product(uint32_t a, uint32_t b, uint32_t *result);

typedef struct nn_memory_span {
    const void *data;
    size_t size;
} nn_memory_span_t;

static int32_t nn_memory_span_valid(nn_memory_span_t memory)
{
    return memory.data != NULL && memory.size != 0
        && memory.size - 1 <= UINTPTR_MAX - (uintptr_t)memory.data;
}

static int32_t nn_memory_span_overlap(nn_memory_span_t first,
                                      nn_memory_span_t second)
{
    const uintptr_t first_address = (uintptr_t)first.data;
    const uintptr_t second_address = (uintptr_t)second.data;
    return first_address <= second_address
        ? second_address - first_address < first.size
        : first_address - second_address < second.size;
}

/* The first two spans are the output samples and descriptor. Both must be disjoint
 * from each other and all later read-only spans; read-only spans may share storage. */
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

// Isolate the contiguous FIR loop from validation so GCC preserves loop vectorization.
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
    for (uint32_t index = 0; index < param->output_size; index++) {
        output[index] = output[index] * param->scale + param->shift;
    }
}

/* Bound the working row even for very long input spectra. Reuse the contiguous FIR
 * kernel for both full and short tiles to preserve its native backend vectorization. */
enum { NN_FP32_POOL_TILE = 64 };

static float nn_pool_relu_pair(float first, float second)
{
    /* Match leaky_relu(0) and maxpool, including negative zero and ties. */
    first = first < 0.0f ? first * 0.0f : first;
    second = second < 0.0f ? second * 0.0f : second;
    return second > first ? second : first;
}

static void nn_folded_pool_channel(const float *restrict input, const float *restrict weights,
                                   float *restrict output, const nn_fir_param_t *param)
{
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

int32_t conv1d_fp32_relu_maxpool2(const conv2d_data_t *input,
                                 const conv1d_folded_filter_t *filter,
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
    if (input->row != 1 || input->channel != filter->input_channels
        || filter->kernel == 0 || filter->kernel >= input->col
        || (uintptr_t)input->data % _Alignof(float) != 0
        || (uintptr_t)filter->weights % _Alignof(float) != 0
        || (uintptr_t)filter->bias % _Alignof(float) != 0
        || (uintptr_t)output->data % _Alignof(float) != 0) {
        return CNN_DATA_EXCEPTION;
    }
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
    /* Both writable regions must be disjoint from each other and every read-only region. */
    const nn_memory_span_t regions[] = {
        {output->data, output_size * sizeof(float)}, {output, sizeof(*output)},
        {input->data, input_size * sizeof(float)}, {filter->weights, weight_size * sizeof(float)},
        {filter->bias, filter->output_channels * sizeof(float)}, {input, sizeof(*input)},
        {filter, sizeof(*filter)}
    };
    if (!nn_output_spans_valid(regions, sizeof(regions) / sizeof(regions[0]))) {
        return CNN_DATA_EXCEPTION;
    }
    for (uint32_t channel = 0; channel < filter->output_channels; channel++) {
        if (!isfinite(filter->bias[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }
    for (uint32_t channel = 0; channel < filter->output_channels; channel++) {
        const nn_fir_param_t fir = {input->col, pooled * 2u, input->channel, filter->kernel,
                                    1.0f, filter->bias[channel]};
        nn_folded_pool_channel(input->data, filter->weights + (size_t)channel * kernel_size,
                               output->data + (size_t)channel * pooled, &fir);
    }
    output->row = 1;
    output->col = pooled;
    output->channel = filter->output_channels;
    return CNN_NORMAL;
}

/**
 * @brief 计算卷积/池化输出长度（valid 输出）。
 *
 * 非法几何、零步长或输出长度溢出时返回 0。
 */
uint32_t cal_conv_out_len(uint32_t raw_len, uint32_t pad_len, uint32_t filter_len,
                          uint32_t stride)
{
    if (raw_len == 0 || filter_len == 0 || stride == 0
        || pad_len > (UINT32_MAX - raw_len) / 2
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
    if (filter->data == NULL || bn->mean == NULL || bn->var == NULL
        || bn->gamma == NULL || bn->beta == NULL) {
        return CNN_POINTER_NULL;
    }
    if (config->stride == 0 || config->stride > (uint32_t)INT32_MAX
        || input->row > (uint32_t)INT32_MAX || input->col > (uint32_t)INT32_MAX
        || config->pad > ((uint32_t)INT32_MAX - input->row) / 2u
        || config->pad > ((uint32_t)INT32_MAX - input->col) / 2u
        || filter->channel != input->channel || filter->filter_num != bn->size) {
        return CNN_DATA_EXCEPTION;
    }

    geometry->rows = input->row == 1u && filter->row == 1u ? 1u
        : cal_conv_out_len(input->row, config->pad, filter->row, config->stride);
    geometry->columns = cal_conv_out_len(input->col, config->pad, filter->col, config->stride);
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
    const nn_memory_span_t spans[] = {
        {output->data, output_count * sizeof(float)}, {output, sizeof(*output)},
        {input->data, input_count * sizeof(float)}, {filter->data, weight_count * sizeof(float)},
        {bn->mean, bn_bytes}, {bn->var, bn_bytes}, {bn->gamma, bn_bytes}, {bn->beta, bn_bytes},
        {input, sizeof(*input)}, {config, sizeof(*config)}, {filter, sizeof(*filter)},
        {bn, sizeof(*bn)}
    };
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

/* For one kernel tap, intersect its shifted input row with the output lattice.
 * Keep padding checks outside the contiguous multiply-add loop. */
static inline void nn_conv_f32_add_tap(const float *restrict input, float weight,
                                       uint32_t tap, const nn_conv_f32_scan_t *scan,
                                       float *restrict output)
{
    const int32_t origin = (int32_t)tap - (int32_t)scan->padding;
    if (origin >= (int32_t)scan->input_width) {
        return;
    }
    const uint32_t skipped = origin < 0 ? (uint32_t)-origin : 0u;
    const uint32_t past_last = (uint32_t)((int32_t)scan->input_width - origin);
    if (scan->stride == 1u) {
        const uint32_t end = past_last < scan->output_width ? past_last : scan->output_width;
        /* No pointer is formed outside the input, even for an entirely padded row. */
        for (uint32_t col = skipped; col < end; col++) {
            output[col] += weight * input[(uint32_t)((int32_t)col + origin)];
        }
    } else {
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
    /* A single-row signal is padded along its time axis only. */
    const int32_t pad_rows = is_1d ? 0 : (int32_t)config->pad;
    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const float scale = bn->gamma[channel] / sqrtf(bn->var[channel] + BN_EPS);
        const float shift = bn->beta[channel] - bn->mean[channel] * scale;
        if (!isfinite(scale) || !isfinite(shift)) {
            return CNN_DATA_EXCEPTION;
        }
        const float *weights = filter->data + channel * geometry.weights_per_filter;
        float *plane = output->data + (size_t)channel * geometry.rows * geometry.columns;
        if (is_1d && config->pad == 0 && config->stride == 1u) {
            const nn_fir_param_t fir = {input->col, geometry.columns, input->channel,
                                        filter->col, scale, shift};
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

/**
 * @brief LeakyReLU 激活。
 *
 * y = x >= 0 ? x : x * neg_slope。
 * 支持 in-place（out == inp）与非 in-place 两种形式。
 *
 * @param neg_slope 负半轴斜率；传 0 即 ReLU
 * @param inp       [in]  输入数据
 * @param inp_size  [in]  输入长度
 * @param out       [out] 输出数据
 * @return CNN_NORMAL / CNN_POINTER_NULL
 */
int leaky_relu(float neg_slope, float *inp, uint32_t inp_size, float *out)
{
    uint32_t i = 0;

    if (!inp || !out) {
        return CNN_POINTER_NULL;
    }

    if (inp == out) {
        // 原地版本：直接读写同一 buffer。
        for (; i < inp_size; i++) {
            const float v = inp[i];
            out[i] = (v < 0.0f) ? v * neg_slope : v;
        }
    } else {
        // 非原地版本：用 restrict 指针帮助编译器向量化。
        const float *restrict x = inp;
        float *restrict o = out;
        for (; i < inp_size; i++) {
            const float v = x[i];
            o[i] = (v < 0.0f) ? v * neg_slope : v;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief Softmax 激活（数值稳定）。
 *
 * 先减最大值再 exp，避免 exp 溢出为 inf/nan，最后归一化使和为 1。
 * 支持 in-place（out == inp）。
 *
 * @param inp  [in]  输入数据
 * @param size [in]  输入长度（>0）
 * @param out  [out] 输出概率
 * @return CNN_NORMAL / CNN_POINTER_NULL
 */
int softmax(const float *inp, uint32_t size, float *out)
{
    float maxv, sum;
    uint32_t i;

    if (!inp || !out || size == 0) {
        return CNN_POINTER_NULL;
    }

    // 第一遍找最大值，用于数值稳定。
    maxv = inp[0];
    if (!isfinite(maxv)) {
        return CNN_DATA_EXCEPTION;
    }
    for (i = 1; i < size; i++) {
        if (!isfinite(inp[i])) {
            return CNN_DATA_EXCEPTION;
        }
        if (inp[i] > maxv) {
            maxv = inp[i];
        }
    }

    // 第二遍计算 exp(x - max) 并求和。
    sum = 0.0f;
    for (i = 0; i < size; i++) {
        out[i] = expf(inp[i] - maxv);
        sum += out[i];
    }

    // 归一化。
    for (i = 0; i < size; i++) {
        out[i] /= sum;
    }

    return CNN_NORMAL;
}

/**
 * @brief argmax：返回最大值下标（并列时返回第一个）。
 *
 * @param inp     [in]  输入数据
 * @param size    [in]  输入长度
 * @param max_val [out] 可选；返回最大值，传 NULL 忽略
 * @return 最大值下标；参数非法时返回 0
 */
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

/* Integer convolution implementation. Public buffers never allocate on the heap. */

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

static int32_t nn_shape_product(uint32_t a, uint32_t b, uint32_t *result)
{
    if (a == 0 || b == 0 || a > (uint32_t)INT32_MAX / b) {
        return 0;
    }
    *result = a * b;
    return 1;
}

static int32_t nn_quant_valid(const quant_param_t *quant)
{
    return nn_quant_metadata_is_valid(quant->scale, quant->zp);
}

static int32_t nn_conv_validate_params(const conv2d_data_i8_t *input,
                                       const conv2d_config_i8_t *config,
                                       nn_conv_shape_t *shape, int32_t float_params)
{
    uint32_t total, weight_size;
    const conv2d_filter_i8_t *filter;
    if (input == NULL || input->data == NULL || config == NULL || config->filter == NULL
        || config->out_act == NULL) {
        return CNN_POINTER_NULL;
    }
    filter = config->filter;
    if (filter->data == NULL || (float_params && (filter->scale == NULL || filter->bias == NULL))) {
        return CNN_POINTER_NULL;
    }
    if (!nn_quant_valid(&config->in_act)
        || (config->dynamic != 0 && config->dynamic != 1)
        || (!config->dynamic && !nn_quant_valid(config->out_act))
        || input->row == 0 || input->col == 0 || input->channel == 0
        || filter->row == 0 || filter->col == 0 || filter->filter_num == 0
        || filter->channel != input->channel || config->stride == 0
        || config->stride > (uint32_t)INT32_MAX
        || input->row > (uint32_t)INT32_MAX || input->col > (uint32_t)INT32_MAX
        || config->pad > ((uint32_t)INT32_MAX - input->row) / 2
        || config->pad > ((uint32_t)INT32_MAX - input->col) / 2
        || filter->row > input->row + 2 * config->pad
        || filter->col > input->col + 2 * config->pad) {
        return CNN_DATA_EXCEPTION;
    }
    shape->output_row = input->row == 1 && filter->row == 1 ? 1
        : cal_conv_out_len(input->row, config->pad, filter->row, config->stride);
    shape->output_col = cal_conv_out_len(input->col, config->pad,
                                        filter->col, config->stride);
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
    for (uint32_t channel = 0; float_params && channel < filter->filter_num; channel++) {
        const float multiplier = filter->scale[channel] * config->in_act.scale;
        if (!isfinite(filter->scale[channel]) || filter->scale[channel] <= 0.0f
            || !isfinite(multiplier) || multiplier <= 0.0f
            || !isfinite(filter->bias[channel])) {
            return CNN_DATA_EXCEPTION;
        }
    }
    return CNN_NORMAL;
}

static int32_t nn_conv_validate(const conv2d_data_i8_t *input,
                                const conv2d_config_i8_t *config, nn_conv_shape_t *shape)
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
    const int32_t inside = row >= 0 && col >= 0
        && filter->row <= input->row && filter->col <= input->col
        && (uint32_t)row <= input->row - filter->row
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
                            * ((int32_t)plane[(size_t)source_row * input->col
                                              + (uint32_t)source_col] - config->in_act.zp);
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
                /* Share expanded weights across spatial windows; each SMLAD is exact. */
                for (uint32_t lane = 0; lane < 8; lane++) {
                    const uint32_t packed = nn_read_u32(source + kc + lane);
                    const uint32_t even = nn_arm_uxtb16(packed);
                    const uint32_t odd = nn_arm_uxtb16(nn_arm_ror8(packed));
                    sums[lane] = (int32_t)nn_arm_smlad(even, even_weights,
                                                 sums[lane]);
                    sums[lane] = (int32_t)nn_arm_smlad(odd, odd_weights,
                                                 sums[lane]);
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
                accum = _mm256_add_epi32(accum,
                    _mm256_mullo_epi32(values, _mm256_set1_epi32(weight)));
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
    const int32_t source_row = input->row == 1 && filter->row == 1 ? 0
        : (int32_t)(row * config->stride) - (int32_t)config->pad;
    const int32_t source_col = (int32_t)(col * config->stride) - (int32_t)config->pad;
    if (config->stride == 1 && shape->output_col - col >= 8
        && source_row >= 0 && source_col >= 0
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
    const double unit = (double)(UINT64_C(1) << NN_QUANT_BITS);
    const double fixed_multiplier = (double)multiplier / (double)scale * unit;
    const double fixed_bias = (double)bias / (double)scale * unit;
    // Check a conservative bound before conversion AND multiplication, not after overflow.
    const double bound = fabs(fixed_multiplier) * (double)(kernel_size * 32640u)
        + fabs(fixed_bias) + (double)(kernel_size * 32640u) + 1.0;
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
    return input->row == 1 && config->filter->row == 1
        && config->stride == 1 && config->pad == 0 && shape->kernel_size >= 4
        && shape->kernel_size <= NN_M4_PATCH_MAX && config->filter->filter_num >= 4
        && config->filter->filter_num <= 32;
}

/* A small pair of lowered windows reuses input expansion across output channels.
 * Four-byte groups are stored as x0,x2,x1,x3 to match SXTB16 on int8 weights.
 * Patch arrays use 4*NN_M4_PATCH_MAX bytes plus a 128-byte channel maximum array.
 * This is stack storage, independent of feature-map length; packed weights keep
 * their separate 64-element API limit. The cap must cover whole shuffled groups. */
/* The two constant output policies let DSP compilers remove the unused
 * pass, quantization branch and temporary array in each specialization. */
#if defined(__GNUC__) || defined(__clang__)
#define NN_PATCH_INLINE inline __attribute__((always_inline))
#else
#define NN_PATCH_INLINE inline
#endif
static NN_PATCH_INLINE int32_t nn_conv_patch_compute(const nn_conv_patch_context_t *context,
                                     int32_t *scratch, int32_t pooled, float *maximum,
                                     const cnn_requant_q28_t *coefficients, uint8_t *quantized)
{
    const conv2d_data_i8_t *input = context->input;
    const conv2d_config_i8_t *config = context->config;
    const nn_conv_shape_t *shape = context->shape;
    int16_t patches[2][NN_M4_PATCH_MAX];
    int32_t channel_maximum[32];
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t output_col = shape->output_col;
    const uint32_t stored_col = pooled ? output_col / 2 : output_col;
    const uint32_t packed_size = shape->kernel_size & ~3u;
    /* Dynamic scaling includes the odd unpooled tail. Static pooling discards it. */
    const uint32_t end = coefficients == NULL ? output_col : stored_col * 2u;
    if (coefficients == NULL) {
        for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
            channel_maximum[channel] = INT32_MIN;
        }
    }
    for (uint32_t col = 0; col < end; col += 2) {
        const uint32_t second_col = col + 1 < output_col ? col + 1 : col;
        for (uint32_t channel = 0; channel < input->channel; channel++) {
            const uint8_t *source = input->data + (size_t)channel * input->col;
            for (uint32_t kc = 0; kc < filter->col; kc++) {
                const uint32_t index = channel * filter->col + kc;
                const uint32_t shuffled = (index & ~3u)
                    | ((index & 1u) << 1) | ((index & 2u) >> 1);
                patches[0][shuffled] = (int16_t)((int32_t)source[col + kc]
                                               - config->in_act.zp);
                patches[1][shuffled] = (int16_t)((int32_t)source[second_col + kc]
                                               - config->in_act.zp);
            }
        }
        uint32_t channel = 0;
        /* Two output rows share all four expanded patch loads in each MAC group. */
        for (; filter->filter_num - channel >= 2; channel += 2) {
            const int8_t *first_weights = filter->data + (size_t)channel * shape->kernel_size;
            const int8_t *second_weights = first_weights + shape->kernel_size;
            int32_t sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;
            uint32_t index = 0;
            for (; index < packed_size; index += 4) {
                const uint32_t input00 = nn_read_u32(patches[0] + index);
                const uint32_t input01 = nn_read_u32(patches[0] + index + 2);
                const uint32_t input10 = nn_read_u32(patches[1] + index);
                const uint32_t input11 = nn_read_u32(patches[1] + index + 2);
                const uint32_t packed_first = nn_read_u32(first_weights + index);
                const uint32_t first_even = nn_arm_sxtb16(packed_first);
                const uint32_t first_odd = nn_arm_sxtb16(nn_arm_ror8(packed_first));
                const uint32_t packed_second = nn_read_u32(second_weights + index);
                const uint32_t second_even = nn_arm_sxtb16(packed_second);
                const uint32_t second_odd = nn_arm_sxtb16(nn_arm_ror8(packed_second));
                sum00 = nn_arm_smlad(input00, first_even, sum00);
                sum00 = nn_arm_smlad(input01, first_odd, sum00);
                sum01 = nn_arm_smlad(input10, first_even, sum01);
                sum01 = nn_arm_smlad(input11, first_odd, sum01);
                sum10 = nn_arm_smlad(input00, second_even, sum10);
                sum10 = nn_arm_smlad(input01, second_odd, sum10);
                sum11 = nn_arm_smlad(input10, second_even, sum11);
                sum11 = nn_arm_smlad(input11, second_odd, sum11);
            }
            for (; index < shape->kernel_size; index++) {
                const uint32_t shuffled = (index & ~3u)
                    | ((index & 1u) << 1) | ((index & 2u) >> 1);
                const int32_t first_input = (int32_t)patches[0][shuffled];
                const int32_t second_input = (int32_t)patches[1][shuffled];
                sum00 += first_input * (int32_t)first_weights[index];
                sum01 += second_input * (int32_t)first_weights[index];
                sum10 += first_input * (int32_t)second_weights[index];
                sum11 += second_input * (int32_t)second_weights[index];
            }
            const int32_t first_maximum = sum00 > sum01 ? sum00 : sum01;
            const int32_t second_maximum = sum10 > sum11 ? sum10 : sum11;
            if (coefficients != NULL) {
                const size_t position = (size_t)channel * stored_col + col / 2u;
                const cnn_requant_q28_t a = coefficients[channel];
                const cnn_requant_q28_t b = coefficients[channel + 1u];
                quantized[position] = nn_q28_to_u8(first_maximum * a.multiplier + a.bias);
                quantized[position + stored_col] =
                    nn_q28_to_u8(second_maximum * b.multiplier + b.bias);
                continue;
            }
            if (first_maximum > channel_maximum[channel]) {
                channel_maximum[channel] = first_maximum;
            }
            if (second_maximum > channel_maximum[channel + 1]) {
                channel_maximum[channel + 1] = second_maximum;
            }
            const size_t offset = (size_t)channel * stored_col;
            if (pooled) {
                if (col + 1 < output_col) {
                    scratch[offset + col / 2] = first_maximum;
                    scratch[offset + stored_col + col / 2] = second_maximum;
                }
            } else {
                scratch[offset + col] = sum00;
                scratch[offset + stored_col + col] = sum10;
                if (col + 1 < output_col) {
                    scratch[offset + col + 1] = sum01;
                    scratch[offset + stored_col + col + 1] = sum11;
                }
            }
        }
        for (; channel < filter->filter_num; channel++) {
            const int8_t *weights = filter->data + (size_t)channel * shape->kernel_size;
            int32_t sum0 = 0, sum1 = 0;
            uint32_t index = 0;
            for (; index < packed_size; index += 4) {
                const uint32_t packed = nn_read_u32(weights + index);
                const uint32_t even = nn_arm_sxtb16(packed);
                const uint32_t odd = nn_arm_sxtb16(nn_arm_ror8(packed));
                sum0 = (int32_t)nn_arm_smlad(nn_read_u32(patches[0] + index), even,
                                        sum0);
                sum0 = (int32_t)nn_arm_smlad(nn_read_u32(patches[0] + index + 2), odd,
                                        sum0);
                sum1 = (int32_t)nn_arm_smlad(nn_read_u32(patches[1] + index), even,
                                        sum1);
                sum1 = (int32_t)nn_arm_smlad(nn_read_u32(patches[1] + index + 2), odd,
                                        sum1);
            }
            for (; index < shape->kernel_size; index++) {
                const uint32_t shuffled = (index & ~3u)
                    | ((index & 1u) << 1) | ((index & 2u) >> 1);
                sum0 += (int32_t)patches[0][shuffled] * (int32_t)weights[index];
                sum1 += (int32_t)patches[1][shuffled] * (int32_t)weights[index];
            }
            const int32_t pair_maximum = sum0 > sum1 ? sum0 : sum1;
            if (coefficients != NULL) {
                const cnn_requant_q28_t quant = coefficients[channel];
                quantized[(size_t)channel * stored_col + col / 2u] =
                    nn_q28_to_u8(pair_maximum * quant.multiplier + quant.bias);
                continue;
            }
            if (pair_maximum > channel_maximum[channel]) {
                channel_maximum[channel] = pair_maximum;
            }
            const size_t offset = (size_t)channel * stored_col;
            if (pooled) {
                if (col + 1 < output_col) {
                    scratch[offset + col / 2] = pair_maximum;
                }
            } else {
                scratch[offset + col] = sum0;
                if (col + 1 < output_col) {
                    scratch[offset + col + 1] = sum1;
                }
            }
        }
    }
    if (coefficients != NULL) {
        return CNN_NORMAL;
    }
    *maximum = 0.0f;
    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const float value = (float)channel_maximum[channel]
            * (filter->scale[channel] * config->in_act.scale) + filter->bias[channel];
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

static int32_t nn_conv_patch_collect(const nn_conv_patch_context_t *context,
                                     int32_t *scratch, int32_t pooled, float *maximum)
{
    return nn_conv_patch_compute(context, scratch, pooled, maximum, NULL, NULL);
}

static void nn_conv_patch_q28(const nn_conv_patch_context_t *context,
                              const cnn_requant_q28_t *coefficients, uint8_t *output)
{
    (void)nn_conv_patch_compute(context, NULL, 1, NULL, coefficients, output);
}

static void nn_requantize_buffer(const int32_t *sums, uint32_t size,
                                 const nn_requant_t *quant, uint8_t *output)
{
    if (quant->has_fixed && quant->multiplier <= INT32_MAX
        && quant->multiplier >= INT32_MIN) {
        /* Narrow the checked coefficient once: Cortex-M4 emits a single SMULL. */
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
                /* RNE increment without a data-dependent half-way branch.
                 * remainder < 2^28, so this addition fits uint32_t exactly. */
                result += (remainder + (uint32_t)(unit / 2u - 1u) + (result & 1u))
                    >> NN_QUANT_BITS;
            }
            output[index] = (uint8_t)result;
        }
    } else {
        for (uint32_t index = 0; index < size; index++) {
            output[index] = nn_requantize(sums[index], quant);
        }
    }
}
#endif

static int32_t nn_conv_collect(const conv2d_data_i8_t *input,
                               const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                               int32_t *scratch, float *maximum)
{
#if NN_HAS_ARM_DSP
    if (scratch != NULL && nn_conv_patch_eligible(input, config, shape)) {
        const nn_conv_patch_context_t context = {input, config, shape};
        return nn_conv_patch_collect(&context, scratch, 0, maximum);
    }
#endif
    const conv2d_filter_i8_t *filter = config->filter;
    *maximum = 0.0f;
    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_size;
        const int32_t correction = config->in_act.zp == 0 ? 0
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
        const float value = (float)channel_maximum
            * (filter->scale[channel] * config->in_act.scale) + filter->bias[channel];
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
        const nn_requant_t quant = config->dynamic
            ? nn_prepare_requant(multiplier, bias, config->out_act->scale, shape->kernel_size)
            : (nn_requant_t){0, 0, 0.0f, 0.0f, 0.0f, 0};
#if NN_HAS_ARM_DSP
        if (config->dynamic && scratch != NULL) {
            const size_t offset = (size_t)channel * shape->output_plane;
            nn_requantize_buffer(scratch + offset, shape->output_plane, &quant, output + offset);
            continue;
        }
#endif
        const int32_t correction = config->in_act.zp == 0 || scratch != NULL ? 0
            : config->in_act.zp * nn_weight_sum(weights, shape->kernel_size);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        for (uint32_t row = 0; row < shape->output_row; row++) {
            for (uint32_t col = 0; col < shape->output_col;) {
                int32_t sums[8];
                const size_t offset = (size_t)channel * shape->output_plane
                    + (size_t)row * shape->output_col + col;
                const uint32_t count = scratch != NULL
                    ? (shape->output_col - col >= 8 ? 8 : 1)
                    : nn_conv_sums(&context, row, col, sums);
                for (uint32_t lane = 0; lane < count; lane++) {
                    const int32_t sum = scratch != NULL ? scratch[offset + lane] : sums[lane];
                    if (config->dynamic) {
                        output[offset + lane] = nn_requantize(sum, &quant);
                    } else {
                        const float value = (float)sum * multiplier + bias;
                        output[offset + lane] = nn_quantize_u8_scalar(value > 0.0f ? value : 0.0f,
                            config->out_act->scale, config->out_act->zp);
                    }
                }
                col += count;
            }
        }
    }
}

/** @brief Return dynamic-convolution scratch bytes, or zero for invalid/static geometry. */
size_t conv2d_int8_get_scratch_size(const conv2d_data_i8_t *input,
                                  const conv2d_config_i8_t *config)
{
    nn_conv_shape_t shape;
    if (nn_conv_validate(input, config, &shape) != CNN_NORMAL || !config->dynamic) {
        return 0;
    }
    return (size_t)shape.output_size * sizeof(int32_t);
}

/* Both convolution entry points use one scratch accumulator per output byte.
 * Check only the live portion so adjacent slices of a shared arena remain valid. */
static int32_t nn_conv_check_buffers(nn_memory_span_t input, nn_memory_span_t output,
                                     int32_t *scratch, size_t scratch_size)
{
    if (!nn_memory_span_valid(input) || !nn_memory_span_valid(output)
        || nn_memory_span_overlap(input, output)) {
        return CNN_DATA_EXCEPTION;
    }
    if (scratch == NULL) {
        return scratch_size == 0u ? CNN_NORMAL : CNN_POINTER_NULL;
    }
    /* Geometry validation bounds output.size before this multiplication. */
    const nn_memory_span_t work = {scratch, output.size * sizeof(*scratch)};
    if (scratch_size < work.size || (uintptr_t)scratch % _Alignof(int32_t) != 0u
        || !nn_memory_span_valid(work) || nn_memory_span_overlap(work, input)
        || nn_memory_span_overlap(work, output)) {
        return CNN_DATA_EXCEPTION;
    }
    return CNN_NORMAL;
}

/** @brief Run convolution with an optional caller-owned int32 accumulator buffer. */
int32_t conv2d_int8_run_with_scratch(const conv2d_data_i8_t *input,
                                    const conv2d_config_i8_t *config, conv2d_data_i8_t *output,
                                    int32_t *scratch, size_t scratch_size)
{
    nn_conv_shape_t shape;
    int32_t status;
    if (output == NULL || output->data == NULL) {
        return CNN_POINTER_NULL;
    }
    status = nn_conv_validate(input, config, &shape);
    if (status != CNN_NORMAL) {
        return status;
    }
    // out_act may refer to the caller's in_act; preserve the input quantization by value.
    const conv2d_config_i8_t config_snapshot = *config;
    config = &config_snapshot;
    const nn_memory_span_t source = {input->data, (size_t)shape.input_plane * input->channel};
    const nn_memory_span_t destination = {output->data, shape.output_size};
    status = nn_conv_check_buffers(source, destination, scratch, scratch_size);
    if (status != CNN_NORMAL) {
        return status;
    }
    if (config->dynamic) {
        float maximum;
        status = nn_conv_collect(input, config, &shape, scratch, &maximum);
        if (status != CNN_NORMAL) {
            return status;
        }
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
    if (input->row != 1 || config->filter->row != 1 || config->stride != 1
        || config->pad != 0 || config->dynamic != 1 || shape->output_col < 2) {
        return CNN_DATA_EXCEPTION;
    }
    return CNN_NORMAL;
}

static int32_t nn_conv_pool2_collect(const conv2d_data_i8_t *input,
                                    const conv2d_config_i8_t *config,
                                    const nn_conv_shape_t *shape, int32_t *scratch,
                                    float *maximum)
{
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
        const int32_t correction = config->in_act.zp == 0 ? 0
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
                if ((position & 1u) == 0) {
                    first = sum;
                } else if (scratch != NULL) {
                    scratch[(size_t)channel * pooled_col + position / 2]
                        = sum > first ? sum : first;
                }
            }
            col += count;
        }
        // An odd discarded tail still determines the unfused convolution's dynamic scale.
        const float value = (float)channel_maximum
            * (filter->scale[channel] * config->in_act.scale) + filter->bias[channel];
        if (!isfinite(value)) {
            return CNN_DATA_EXCEPTION;
        }
        if (value > *maximum) {
            *maximum = value;
        }
    }
    return CNN_NORMAL;
}

static void nn_conv_pool2_output(const conv2d_data_i8_t *input,
                                const conv2d_config_i8_t *config,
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
        if (scratch != NULL) {
            const int32_t *source = scratch + (size_t)channel * pooled_col;
#if NN_HAS_ARM_DSP
            nn_requantize_buffer(source, pooled_col, &quant, destination);
#else
            for (uint32_t col = 0; col < pooled_col; col++) {
                destination[col] = nn_requantize(source[col], &quant);
            }
#endif
            continue;
        }
        const int32_t correction = config->in_act.zp == 0 ? 0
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

/* Half of the signed accumulator is reserved for each term. Test unsigned-safe
 * bounds before processing any row, including externally supplied coefficients. */
static int32_t nn_q28_rows_valid(const cnn_requant_q28_t *coefficients,
                                 uint32_t rows, uint32_t columns)
{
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

static void nn_q28_packed_output(const conv2d_data_i8_t *input,
                                 const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                                 const cnn_static_conv_params_t *params, uint8_t *output);

/* Unsigned codes preserve the ordering of a positive affine transformation, so pool
 * each accumulator pair before its single requantization. Discard an odd final position. */
static void nn_q28_pool_output(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                               const nn_conv_shape_t *shape, const cnn_requant_q28_t *coefficients,
                               uint8_t *output)
{
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t pooled = shape->output_col / 2u;
    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const int8_t *weights = filter->data + (size_t)channel * shape->kernel_size;
        const int32_t correction = config->in_act.zp == 0 ? 0
            : config->in_act.zp * nn_weight_sum(weights, shape->kernel_size);
        const nn_conv_context_t context = {input, config, weights, shape, correction};
        const cnn_requant_q28_t quant = coefficients[channel];
        uint8_t *destination = output + (size_t)channel * pooled;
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
                    destination[position / 2] = nn_q28_to_u8(maximum * quant.multiplier
                                                             + quant.bias);
                }
            }
            col += count;
        }
    }
}

int32_t conv2d_int8_maxpool2_run_static(const conv2d_data_i8_t *input,
                                       const conv2d_config_i8_t *config,
                                       conv2d_data_i8_t *output, size_t output_capacity,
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
    if (config->dynamic != 0 || config->out_act->zp != 0 || input->row != 1
        || filter->row != 1 || config->stride != 1 || config->pad != 0
        || shape.output_col < 2 || params->rows != filter->filter_num
        || params->rows > SIZE_MAX / sizeof(*params->coefficients)) {
        return CNN_DATA_EXCEPTION;
    }
    const uint32_t pooled = shape.output_col / 2;
    const size_t output_size = (size_t)pooled * filter->filter_num;
    const nn_memory_span_t sources[] = {
        {input, sizeof(*input)}, {input->data, (size_t)shape.input_plane * input->channel},
        {config, sizeof(*config)}, {config->out_act, sizeof(*config->out_act)},
        {filter, sizeof(*filter)}, {filter->data, (size_t)shape.kernel_size * filter->filter_num},
        {params, sizeof(*params)},
        {params->coefficients, params->rows * sizeof(*params->coefficients)}
    };
    const nn_memory_span_t destination = {output->data, output_size};
    const nn_memory_span_t descriptor = {output, sizeof(*output)};
    if (output_capacity < output_size || !nn_memory_span_valid(destination)
        || nn_memory_span_overlap(destination, descriptor)) {
        return CNN_DATA_EXCEPTION;
    }
    for (size_t item = 0; item < sizeof(sources) / sizeof(sources[0]); item++) {
        if (!nn_memory_span_valid(sources[item])
            || nn_memory_span_overlap(destination, sources[item])
            || nn_memory_span_overlap(descriptor, sources[item])) {
            return CNN_DATA_EXCEPTION;
        }
    }
    if (!nn_q28_rows_valid(params->coefficients, filter->filter_num, shape.kernel_size)) {
        return CNN_DATA_EXCEPTION;
    }
    if (params->packed_weights != NULL) {
        const size_t size = conv2d_int8_packed_weights_size(filter);
        const nn_memory_span_t packed = {params->packed_weights, size};
        if (!nn_memory_span_valid(packed) || params->packed_bytes < size
            || (uintptr_t)packed.data % _Alignof(int32_t) != 0
            || nn_memory_span_overlap(destination, packed)
            || nn_memory_span_overlap(descriptor, packed)) {
            return CNN_DATA_EXCEPTION;
        }
        for (size_t index = 0; index < size / sizeof(int16_t); index++) {
            if (params->packed_weights[index] < INT8_MIN
                || params->packed_weights[index] > INT8_MAX) {
                return CNN_DATA_EXCEPTION;
            }
        }
        nn_q28_packed_output(input, config, &shape, params, output->data);
    } else if (params->packed_bytes != 0) {
        return CNN_DATA_EXCEPTION;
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
        {input, columns}, {weights, total}, {coefficients, rows * sizeof(*coefficients)}
    };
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
    if (output == NULL || output->data == NULL) {
        return CNN_POINTER_NULL;
    }
    int32_t status = nn_conv_pool2_validate(input, config, &shape);
    if (status != CNN_NORMAL) {
        return status;
    }
    // Preserve in_act when the caller uses the same quantization object for both layers.
    const conv2d_config_i8_t config_snapshot = *config;
    config = &config_snapshot;
    const uint32_t output_col = shape.output_col / 2;
    const size_t output_size = (size_t)output_col * config->filter->filter_num;
    const nn_memory_span_t source = {input->data, (size_t)shape.input_plane * input->channel};
    const nn_memory_span_t destination = {output->data, output_size};
    status = nn_conv_check_buffers(source, destination, scratch, scratch_size);
    if (status != CNN_NORMAL) {
        return status;
    }
    float maximum;
    status = nn_conv_pool2_collect(input, config, &shape, scratch, &maximum);
    if (status != CNN_NORMAL) {
        return status;
    }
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

/* Keep RAM-packed weights out of the per-tap loop used for weights read directly from Flash. */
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
    if (filter->data == NULL || filter->row != 1 || filter->col == 0
        || filter->channel == 0 || filter->col > 64 || filter->channel > 64 / filter->col
        || filter->filter_num == 0 || filter->filter_num > 32) {
        return 0;
    }
    const uint32_t kernel_size = filter->col * filter->channel;
    return (size_t)((kernel_size + 3u) & ~3u) * filter->filter_num * sizeof(int16_t);
}

int32_t conv2d_int8_pack_weights(const conv2d_filter_i8_t *filter,
                                int16_t *output, size_t output_size)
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
    if (required == 0 || output_size < required
        || (uintptr_t)output % _Alignof(int32_t) != 0) {
        return CNN_DATA_EXCEPTION;
    }
    const uint32_t kernel_size = filter->col * filter->channel;
    const uint32_t packed_size = (kernel_size + 3u) & ~3u;
    const nn_memory_span_t destination = {output, required};
    const nn_memory_span_t sources[] = {
        {filter, sizeof(*filter)},
        {filter->data, (size_t)kernel_size * filter->filter_num},
        {filter->scale, (size_t)filter->filter_num * sizeof(float)},
        {filter->bias, (size_t)filter->filter_num * sizeof(float)}
    };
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
    memset(output, 0, required);
    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        for (uint32_t index = 0; index < kernel_size; index++) {
            const uint32_t shuffled = (index & ~3u)
                | ((index & 1u) << 1) | ((index & 2u) >> 1);
            output[(size_t)channel * packed_size + shuffled]
                = (int16_t)filter->data[(size_t)channel * kernel_size + index];
        }
    }
    return CNN_NORMAL;
}

static void nn_packed_patch_fill(const nn_packed_conv_t *conv, uint32_t col,
                                  int16_t patches[2][64])
{
    const conv2d_data_i8_t *input = conv->input;
    const conv2d_config_i8_t *config = conv->config;
    const uint32_t second_col = col + 1 < conv->shape->output_col ? col + 1 : col;
    for (uint32_t channel = 0; channel < input->channel; channel++) {
        const uint8_t *source = input->data + (size_t)channel * input->col;
        for (uint32_t kc = 0; kc < config->filter->col; kc++) {
            const uint32_t index = channel * config->filter->col + kc;
            const uint32_t shuffled = (index & ~3u)
                | ((index & 1u) << 1) | ((index & 2u) >> 1);
            patches[0][shuffled] = (int16_t)((int32_t)source[col + kc] - config->in_act.zp);
            patches[1][shuffled] = (int16_t)((int32_t)source[second_col + kc]
                - config->in_act.zp);
        }
    }
}

static void nn_packed_patch_pair(const int16_t patches[2][64],
                                  const int16_t *const weights[2], uint32_t packed_size,
                                  int32_t sums[4])
{
    int32_t sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;
    for (uint32_t index = 0; index < packed_size; index += 4) {
#if NN_HAS_ARM_DSP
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
        /* Same exact centered integer dot; shuffled inputs and weights cancel. */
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

static void nn_q28_packed_output(const conv2d_data_i8_t *input,
                                 const conv2d_config_i8_t *config, const nn_conv_shape_t *shape,
                                 const cnn_static_conv_params_t *params, uint8_t *output)
{
    const nn_packed_conv_t conv = {input, config, shape, NULL};
    const uint32_t width = shape->output_col / 2;
    const uint32_t row_size = (shape->kernel_size + 3u) & ~3u;
    const uint32_t rows = config->filter->filter_num;
    _Alignas(int32_t) int16_t patches[2][64] = {{0}};
    for (uint32_t col = 0; col < width; col++) {
        nn_packed_patch_fill(&conv, col * 2, patches);
        for (uint32_t row = 0; row < rows; row += 2) {
            const int16_t *first = params->packed_weights + (size_t)row * row_size;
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
            if (col + 1 < conv->shape->output_col) {
                const size_t offset = (size_t)channel * pooled_col + col / 2;
                conv->context->scratch[offset] = first_maximum;
                if (has_second) {
                    conv->context->scratch[offset + pooled_col] = second_maximum;
                }
            }
        }
    }
    *maximum = 0.0f;
    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const float value = (float)channel_maximum[channel]
            * (filter->scale[channel] * conv->config->in_act.scale) + filter->bias[channel];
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

static int32_t nn_packed_buffers_valid(const nn_packed_conv_t *conv,
                                       const conv2d_data_i8_t *output)
{
    const conv2d_filter_i8_t *filter = conv->config->filter;
    const size_t output_size = (size_t)(conv->shape->output_col / 2) * filter->filter_num;
    const size_t weights_size = conv2d_int8_packed_weights_size(filter);
    if (weights_size == 0 || conv->context->weights_size < weights_size
        || conv->context->scratch_size < output_size * sizeof(int32_t)) {
        return CNN_DATA_EXCEPTION;
    }
    const nn_memory_span_t buffers[] = {
        {conv->input->data, (size_t)conv->input->col * conv->input->channel},
        {output->data, output_size},
        {conv->context->weights, weights_size},
        {conv->context->scratch, output_size * sizeof(int32_t)}
    };
    const nn_memory_span_t metadata[] = {
        {conv->input, sizeof(*conv->input)},
        {conv->config, sizeof(*conv->config)},
        {output, sizeof(*output)},
        {conv->context, sizeof(*conv->context)},
        {filter, sizeof(*filter)},
        {filter->data, (size_t)conv->shape->kernel_size * filter->filter_num},
        {filter->scale, (size_t)filter->filter_num * sizeof(float)},
        {filter->bias, (size_t)filter->filter_num * sizeof(float)},
        {conv->config->out_act, sizeof(*conv->config->out_act)}
    };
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
                                      const conv2d_config_i8_t *config,
                                      conv2d_data_i8_t *output,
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
    /* Retain the native AVX2/NEON/scalar backend outside Cortex-M DSP targets.
     * Cache storage remains validated, so the contract is identical on all platforms. */
    if (!NN_HAS_ARM_DSP) {
        return conv2d_int8_maxpool2_run_with_scratch(input, config, output,
            context->scratch, context->scratch_size);
    }
    /* Capture before out_act is written, including the supported in_act alias. */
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

void quantize_u8_run(const float *input, uint32_t size, const quant_param_t *quant,
                     uint8_t *output)
{
    if (input == NULL || output == NULL || quant == NULL || !nn_quant_valid(quant)) {
        return;
    }
    for (uint32_t index = 0; index < size; index++) {
        output[index] = nn_quantize_u8_scalar(input[index], quant->scale, quant->zp);
    }
}

void quantize_u8(const float *input, uint32_t size, float scale, int zero_point, uint8_t *output)
{
    const quant_param_t quant = {scale, zero_point};
    quantize_u8_run(input, size, &quant, output);
}


int conv1d_int8(const uint8_t *input, uint32_t in_col, uint32_t in_chan, const int8_t *weights,
                uint32_t kernel, uint32_t stride, uint32_t pad, uint32_t out_chan,
                const float *weights_scale, const float *bias, float in_act_scale, int in_act_zp,
                float out_act_scale, int out_act_zp, uint8_t *output)
{
    conv2d_data_i8_t in_feat = {1, in_col, in_chan, (uint8_t*)input};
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
    conv2d_data_i8_t in_feat = {in_row, in_col, in_chan, (uint8_t*)input};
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

    conv2d_data_i8_t in_feat = {1, in_col, in_chan, (uint8_t*)input};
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

    conv2d_data_i8_t in_feat = {in_row, in_col, in_chan, (uint8_t*)input};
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

/**
 * @brief uint8 1D 最大池化（量化域直接取 max）。
 *
 * 输出长度 = (n - k) / stride + 1（valid 池化，与 fp32 maxpool 一致）。
 * 量化函数单调，uint8 直接取 max 与浮点池化等价。
 *
 * @param in     [in]  输入 uint8
 * @param n      [in]  输入长度
 * @param out    [out] 输出 uint8
 * @param k      [in]  核宽
 * @param stride [in]  步长
 */
void maxpool1d_u8(const uint8_t *input, uint32_t size, uint8_t *output, uint32_t kernel,
                  uint32_t stride)
{
    uint32_t out_n;
    uint32_t in_feat, j;
    if (!input || !output || kernel == 0 || stride == 0 || kernel > size) {
        return;
    }
    out_n = (size - kernel) / stride + 1;
    for (in_feat = 0; in_feat < out_n; in_feat++) {
        uint8_t m = input[in_feat * stride];
        for (j = 1; j < kernel; j++) {
            if (input[in_feat * stride + j] > m) {
                m = input[in_feat * stride + j];
            }
        }
        output[in_feat] = m;
    }
}

/**
 * @brief uint8 2D 最大池化（量化域直接取 max）。
 *
 * @param in     [in]  输入 uint8，布局 [in_row][in_col]
 * @param in_row [in]  输入行数
 * @param in_col [in]  输入列数
 * @param out    [out] 输出 uint8
 * @param k_row  [in]  核高
 * @param k_col  [in]  核宽
 * @param stride [in]  步长
 */
void maxpool2d_u8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint8_t *output,
                  uint32_t k_row, uint32_t k_col, uint32_t stride)
{
    if (input == NULL || output == NULL || k_row == 0u || k_col == 0u || stride == 0u
        || k_row > in_row || k_col > in_col || in_row > UINT32_MAX / in_col) {
        return;
    }
    const uint32_t out_rows = (in_row - k_row) / stride + 1u;
    const uint32_t out_cols = (in_col - k_col) / stride + 1u;
    for (uint32_t row = 0; row < out_rows; row++) {
        const uint8_t *row_start = input + row * stride * in_col;
        if (k_row == 2u && k_col == 2u && stride == 2u) {
            /* The full 2x2 window is consumed before its compacted in-place store. */
            const uint8_t *next_row = row_start + in_col;
            for (uint32_t col = 0; col < out_cols; col++) {
                const uint32_t left = col * 2u;
                const uint8_t top = row_start[left] > row_start[left + 1u]
                    ? row_start[left] : row_start[left + 1u];
                const uint8_t bottom = next_row[left] > next_row[left + 1u]
                    ? next_row[left] : next_row[left + 1u];
                output[row * out_cols + col] = top > bottom ? top : bottom;
            }
            continue;
        }
        for (uint32_t col = 0; col < out_cols; col++) {
            const uint8_t *window = row_start + col * stride;
            uint8_t maximum = 0;
            for (uint32_t y = 0; y < k_row; y++) {
                const uint8_t *line = window + y * in_col;
                for (uint32_t x = 0; x < k_col; x++) {
                    if (line[x] > maximum) {
                        maximum = line[x];
                    }
                }
            }
            output[row * out_cols + col] = maximum;
        }
    }
}

/**
 * @brief uint8 最大池化统一入口（1D/2D 自动分派）。
 *
 * @param in     [in]  输入 uint8，单通道平面
 * @param in_row [in]  输入行数（1D 时为 1）
 * @param in_col [in]  输入列数
 * @param out    [out] 输出 uint8，单通道平面
 * @param k_row  [in]  核高（1D 时为 1）
 * @param k_col  [in]  核宽
 * @param stride [in]  步长
 */
void maxpool_u8(const uint8_t *input, uint32_t in_row, uint32_t in_col, uint8_t *output,
                uint32_t k_row, uint32_t k_col, uint32_t stride)
{
    // 统一入口：纯 1D（单行输入 + 单行核）走 1D 优化算法，否则 2D。
    if (in_row == 1 && k_row == 1) {
        maxpool1d_u8(input, in_col, output, k_col, stride);
    } else {
        maxpool2d_u8(input, in_row, in_col, output, k_row, k_col, stride);
    }
}

/**
 * @brief uint8 最大池化统一入口（1D/2D 自动分派，带校验与维度写回）。
 *
 * 与 fp32 的 maxpool 同构：输入/配置/输出三个结构体。量化函数单调，
 * uint8 直接取 max 与浮点池化等价；支持 in-place（输出升序写入安全）。
 * 输出几何形状写回 out 的 row/col/channel 字段。
 */
int maxpool_u8_run(const conv2d_data_i8_t *input, const max_pool_config_t *param,
                   conv2d_data_i8_t *output)
{
    uint32_t in_r, in_c, n_ch, out_row, out_col, in_plane, out_plane;
    uint32_t config;

    if (!input || !input->data || !param || !output || !output->data) {
        return CNN_POINTER_NULL;
    }
    if (param->row == 0 || param->col == 0 || param->stride == 0 || param->pad != 0 ||
        param->row > input->row || param->col > input->col) {
        return CNN_DATA_EXCEPTION;
    }
    uint32_t input_size;
    if (!nn_shape_product(input->row, input->col, &input_size)
        || !nn_shape_product(input_size, input->channel, &input_size)) {
        return CNN_DATA_EXCEPTION;
    }

    // 快照输入维度（input-place 时写回输出维度前必须先取原值）。
    in_r = input->row;
    in_c = input->col;
    n_ch = input->channel;
    out_row = (in_r == 1) ? 1 : (in_r - param->row) / param->stride + 1;
    out_col = (in_c - param->col) / param->stride + 1;
    in_plane = in_r * in_c;
    out_plane = out_row * out_col;

    // 写回输出几何形状。
    output->row = out_row;
    output->col = out_col;
    output->channel = n_ch;

    // 逐通道平面分派到 1D/2D 池化（升序写入，input-place 安全）。
    for (config = 0; config < n_ch; config++) {
        const uint8_t *src = input->data + config * in_plane;
        uint8_t *dst = output->data + config * out_plane;
        if (in_r == 1 && param->row == 1) {
            maxpool1d_u8(src, in_c, dst, param->col, param->stride);
        } else {
            maxpool2d_u8(src, in_r, in_c, dst, param->row, param->col, param->stride);
        }
    }
    return CNN_NORMAL;
}

/**
 * @brief int8 全连接统一入口：uint8 输入 -> fp32 输出（不做输出量化）。
 *
 * 整数域累加（int32）-> 反量化。最长 4032 项时上界约 1.31e8 < INT32_MAX，安全。
 * 输出行做 4 行分块（4 个独立累加器，打破乘加依赖链、便于向量化）；
 * 每行内的累加顺序仍为 j 从小到大，与 Python int32 复现一致。
 * 零点分派：in_act->zp == 0 时走免减法快路径；非 0 时零点折进权重
 * 行和（整数恒等）。
 */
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
    for (uint32_t row = 0; row < config->fea_size; row++) {
        if (!isfinite(config->scale[row]) || config->scale[row] <= 0.0f
            || !isfinite(config->scale[row] * in_act->scale)
            || !isfinite(config->bias[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }
    uint32_t row = 0;
    for (; config->fea_size - row >= 4; row += 4) {
        const int8_t *weights = config->weight + (size_t)row * config->inp_size;
        const int8_t *const weight_rows[4] = {weights, weights + config->inp_size,
            weights + (size_t)2 * config->inp_size, weights + (size_t)3 * config->inp_size};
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
        for (uint32_t lane = 0; lane < 4; lane++) {
            output[row + lane] = (float)sums[lane] * (config->scale[row + lane] * in_act->scale)
                + config->bias[row + lane];
            if (!isfinite(output[row + lane])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }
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


/**
 * @brief int8 全连接层，接受独立的权重与量化参数并调用 linear_int8_run。
 *
 * 构造结构体后转调 linear_int8_run，行为与结果与直接调用统一入口
 * 逐位一致。
 */
int linear_int8(const uint8_t *input, uint32_t in_size, const int8_t *weights,
                const float *weights_scale, const float *bias, uint32_t out_size,
                float in_act_scale, int in_act_zp, float *output)
{
    const linear_param_i8_t config = {in_size, out_size, weights, weights_scale, bias};
    const quant_param_t ia = {in_act_scale, in_act_zp};
    return linear_int8_run(input, &config, &ia, output);
}

/**
 * @brief fp32 全连接层（线性层）。
 *
 * 对输出行做 4 行分块：输入向量 x 一次加载被 4 行权重复用（缓存友好），
 * 4 个独立累加器消除乘加链相关性，编译器可向量化为 FMA。
 * 累加顺序（每行内 j 从小到大）与朴素实现一致。
 *
 * @param inp           [in]  输入 float，长度 inp_size
 * @param linear_config [in]  全连接配置
 * @param out           [out] 输出 float，长度 fea_size
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION。
 *         非有限计算结果被拒绝；失败时输出缓冲可能已经部分更新。
 */
int linear_layer(float *inp, linear_param_t *linear_config, float *out)
{
    uint32_t i, j, fea_size, inp_size;
    const float *restrict w;
    const float *restrict x;
    float *restrict o;

    if (!inp || !linear_config || !linear_config->weight || !linear_config->bias || !out) {
        return CNN_POINTER_NULL;
    }

    fea_size = linear_config->fea_size;
    inp_size = linear_config->inp_size;
    uint32_t weight_size;
    if (!nn_shape_product(inp_size, fea_size, &weight_size)
        || weight_size > (uint32_t)INT32_MAX / sizeof(float)) {
        return CNN_DATA_EXCEPTION;
    }
    w = linear_config->weight;
    x = inp;
    o = out;

    // 4 行同时累加：a0..a3 为 4 个独立累加器。
    for (i = 0; i + 4 <= fea_size; i += 4) {
        float a0 = linear_config->bias[i];
        float a1 = linear_config->bias[i + 1];
        float a2 = linear_config->bias[i + 2];
        float a3 = linear_config->bias[i + 3];
        const float *w0 = w + i * inp_size;
        const float *w1 = w0 + inp_size;
        const float *w2 = w1 + inp_size;
        const float *w3 = w2 + inp_size;

        for (j = 0; j < inp_size; j++) {
            const float xv = x[j];
            a0 += w0[j] * xv;
            a1 += w1[j] * xv;
            a2 += w2[j] * xv;
            a3 += w3[j] * xv;
        }

        if (!isfinite(a0) || !isfinite(a1) || !isfinite(a2) || !isfinite(a3)) {
            return CNN_DATA_EXCEPTION;
        }
        o[i] = a0;
        o[i + 1] = a1;
        o[i + 2] = a2;
        o[i + 3] = a3;
    }

    // 尾部（fea_size 不是 4 的倍数时）。
    for (; i < fea_size; i++) {
        float acc = linear_config->bias[i];
        const float *w_i = w + i * inp_size;
        for (j = 0; j < inp_size; j++) {
            acc += x[j] * w_i[j];
        }
        if (!isfinite(acc)) {
            return CNN_DATA_EXCEPTION;
        }
        o[i] = acc;
    }

    return CNN_NORMAL;
}

/**
 * @brief fp32 最大池化（通用 1D/2D，任意核大小与步长）。
 *
 * 当前仅支持 pad=0。支持 in-place（input_feat->data == output_feat->data）：
 * 输出按升序写入，且每个输出窗口先完全读入再写，任意 stride>=1 均安全。
 *
 * @param input_feat  [in]  输入特征图
 * @param param       [in]  池化配置
 * @param output_feat [out] 输出特征图
 * @return CNN_NORMAL / CNN_POINTER_NULL / CNN_DATA_EXCEPTION
 */
int maxpool(conv2d_data_t *input_feat, max_pool_config_t *param, conv2d_data_t *output_feat)
{
    uint32_t out_row = 0, out_col = 0, out_chan = 0;
    uint32_t in_row = 0, in_col = 0, in_chan = 0;
    uint32_t i = 0, j = 0, k = 0, jj = 0, kk = 0;

    if (!input_feat || !input_feat->data || !param || !output_feat || !output_feat->data) {
        return CNN_POINTER_NULL;
    }
    if (param->row == 0 || param->col == 0 || param->stride == 0 || param->pad != 0) {
        return CNN_DATA_EXCEPTION;
    }

    in_row = input_feat->row;
    in_col = input_feat->col;
    in_chan = input_feat->channel;

    uint32_t input_size;
    if (param->row > in_row || param->col > in_col
        || !nn_shape_product(in_row, in_col, &input_size)
        || !nn_shape_product(input_size, in_chan, &input_size)
        || input_size > (uint32_t)INT32_MAX / sizeof(float)) {
        return CNN_DATA_EXCEPTION;
    }

    out_row = (in_row == 1) ? 1 : cal_conv_out_len(in_row, param->pad, param->row, param->stride);
    out_col = cal_conv_out_len(input_feat->col, param->pad, param->col, param->stride);
    out_chan = in_chan;

    // 通用 1D 路径：input row=1、核 row=1，任意核宽与步长（如 stride=2/3）。
    if (in_row == 1 && param->row == 1) {
        for (i = 0; i < out_chan; i++) {
            const float *s = input_feat->data + i * in_col;
            float *d = output_feat->data + i * out_col;
            for (k = 0; k < out_col; k++) {
                const float *w = s + k * param->stride;
                float max_num = w[0];
                for (kk = 1; kk < param->col; kk++) {
                    if (w[kk] > max_num) {
                        max_num = w[kk];
                    }
                }
                d[k] = max_num;
            }
        }
    } else {
        // 通用 2D 路径：任意核大小与步长。
        for (i = 0; i < out_chan; i++) {
            const float *in_c = input_feat->data + i * (in_row * in_col);
            float *out_c = output_feat->data + i * (out_row * out_col);

            for (j = 0; j < out_row; j++) {
                const float *row_base = in_c + j * param->stride * in_col;
                for (k = 0; k < out_col; k++) {
                    const float *col_base = row_base + k * param->stride;
                    float max_num = col_base[0];

                    // 第一行从列 1 开始（max_num 已初始化为列 0），其余行从列 0 开始。
                    for (jj = 0; jj < param->row; jj++) {
                        const float *prow = col_base + jj * in_col;
                        for (kk = (jj == 0) ? 1 : 0; kk < param->col; kk++) {
                            if (prow[kk] > max_num) {
                                max_num = prow[kk];
                            }
                        }
                    }

                    *out_c++ = max_num;
                }
            }
        }
    }

    output_feat->row = out_row;
    output_feat->col = out_col;
    output_feat->channel = out_chan;

    return CNN_NORMAL;
}

/**
 * @brief 线性层 DSP 加速入口。
 *
 * PC 版不再依赖 RISC-V DSP 库，统一走优化后的普通线性层实现。
 */
int linear_layer_dsp(float *inp, linear_param_t *linear_config, float *out)
{
    return linear_layer(inp, linear_config, out);
}

/**
 * @brief Sigmoid 激活（原地计算）。
 *
 * y = 1 / (1 + exp(-x))
 *
 * @param[in,out] values 原地更新的浮点元素数组；NULL 时直接返回。
 * @param size [in]     长度
 */
void sigmoid(float *values, uint32_t size)
{
    if (values == NULL) {
        return;
    }
    for (uint32_t index = 0; index < size; index++) {
        values[index] = 1.0f / (1.0f + expf(-values[index]));
    }
}

static float nn_finite_row_mean(const float *row, uint32_t width)
{
    double sum = 0.0;
#if DBL_MAX_EXP - FLT_MAX_EXP >= 31
    /* At most INT32_MAX finite FP32 terms fit in this exponent range. */
    for (uint32_t index = 0; index < width; index++) {
        sum += (double)row[index];
    }
    return (float)(sum / width);
#else
    /* Some C targets implement double with the same range as float. */
    float magnitude = 0.0f;
    for (uint32_t index = 0; index < width; index++) {
        magnitude = fmaxf(magnitude, fabsf(row[index]));
    }
    if (magnitude != 0.0f) {
        for (uint32_t index = 0; index < width; index++) {
            sum += (double)row[index] / magnitude;
        }
    }
    return (float)(fmax(-1.0, fmin(1.0, sum / width)) * magnitude);
#endif
}

int32_t cnn_global_avgpool1d_f32(float *values, uint32_t channels, uint32_t width,
                                 size_t capacity)
{
    uint32_t count;
    if (!nn_shape_product(channels, width, &count) || count > capacity
        || count > (uint32_t)INT32_MAX / sizeof(float)
        || (uintptr_t)values % _Alignof(float) != 0
        || !nn_memory_span_valid((nn_memory_span_t){values, count * sizeof(float)})) {
        return CNN_DATA_EXCEPTION;
    }
    /* Reject a late NaN before writing earlier channel means over the input. */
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

int32_t cnn_global_avgpool1d_u8(uint8_t *values, uint32_t channels, uint32_t width,
                                size_t capacity)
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
        if (remainder > width - remainder
            || (remainder == width - remainder && (whole & 1u) != 0u)) {
            whole++;
        }
        values[channel] = (uint8_t)whole;
    }
    return CNN_NORMAL;
}

/* Bound accumulated FP32 rounding error on ordinary short MCU feature maps. */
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
        || params->channels > workspace.capacity
        || params->kernel_size > NN_ECA_MAX_TAPS || (params->kernel_size & 1u) == 0u
        || (element_size == sizeof(float) && (uintptr_t)data % _Alignof(float) != 0)
        || (uintptr_t)workspace.data % _Alignof(float) != 0
        || (uintptr_t)params->kernel % _Alignof(float) != 0) {
        return CNN_DATA_EXCEPTION;
    }
    const nn_memory_span_t spans[] = {
        {data, count * element_size}, {workspace.data, params->channels * sizeof(float)},
        {params->kernel, params->kernel_size * sizeof(float)}, descriptor
    };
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
    /* Delay writes until a mean's last tap has been read. No second C-float buffer. */
    float pending[NN_ECA_PENDING_SIZE];
    const uint32_t mask = NN_ECA_PENDING_SIZE - 1u;
    for (uint32_t channel = 0; channel < params->channels; channel++) {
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
        const float exponential = expf(-fabsf(logit));
        pending[channel & mask] = (logit < 0.0f ? exponential : 1.0f) / (1.0f + exponential);
        if (channel >= radius) {
            means[channel - radius] = pending[(channel - radius) & mask];
        }
    }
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
        /* Long rows or an overflowing finite sum need the wider mean. */
        for (uint32_t index = 0; index < params->width; index++) {
            if (!isfinite(row[index])) {
                return CNN_DATA_EXCEPTION;
            }
        }
        workspace.data[channel] = nn_finite_row_mean(row, params->width);
    }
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
