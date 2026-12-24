/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file nn_fir_f32.h
 * @brief 连续一维输入的浮点卷积内核。调用方验证形状、容量和读写区域。
 */

#ifndef AI_BASEON_C_NN_FIR_F32_H_
#define AI_BASEON_C_NN_FIR_F32_H_

#include <stdint.h>

/** @brief 单个输出通道沿一维输入滑动时复用的参数。 */
typedef struct nn_fir_param {
    uint32_t input_count;  /*!< 完整输入行跨度，按元素计。 */
    uint32_t output_count; /*!< 本段池化前的输出个数。 */
    uint32_t channels;     /*!< 输入通道数。 */
    uint32_t kernel;       /*!< 每个输入通道的核宽。 */
    float scale;           /*!< 点积后的归一化倍率。 */
    float shift;           /*!< 归一化平移量或折叠偏置。 */
} nn_fir_param_t;

/* 只约束下方的热点函数。其他编译器保留相同的 C99 实现。 */
#if defined(__GNUC__) || defined(__clang__)
#define NN_FIR_NOINLINE __attribute__((noinline))
#else
#define NN_FIR_NOINLINE
#endif /* __GNUC__ */

/**
 * @brief 固定核系数沿行累加，保持每个输出的浮点运算顺序。
 *
 * 单独编译连续的一维卷积循环，便于 GCC 在不受外层检查干扰的情况下向量化。
 * @param[in] input 各输入通道连续排列的样本。
 * @param[in] weights 按输入通道排列的核系数。
 * @param[out] output 池化前的完整点积行。
 * @param[in] param 输入跨度、输出长度及核宽。
 * @return 无。
 */
static NN_FIR_NOINLINE void nn_fir_sums(const float *restrict input, const float *restrict weights,
                                        float *restrict output, const nn_fir_param_t *param)
{
    const uint32_t output_count = param->output_count;

    for (uint32_t index = 0u; index < output_count; index++) {
        output[index] = 0.0f;
    }

    /* 固定一个核系数，沿输出行连续读写。相邻输出可以并行，每个点的累加顺序不变。 */
    for (uint32_t channel = 0u; channel < param->channels; channel++) {
        const float *values = input + (size_t)channel * param->input_count;
        const float *kernel = weights + (size_t)channel * param->kernel;

        for (uint32_t tap = 0u; tap < param->kernel; tap++) {
            const float weight = kernel[tap];
            const float *source = values + tap;

            for (uint32_t index = 0u; index < output_count; index++) {
                output[index] += weight * source[index];
            }
        }
    }
}

#undef NN_FIR_NOINLINE

/**
 * @brief 将连续卷积点积按当前通道的归一化参数缩放和平移。
 * @param[in] input 输入样本。
 * @param[in] weights 当前滤波器权重。
 * @param[out] output 归一化后的输出行。
 * @param[in] param 一维卷积与归一化参数。
 * @return 无。
 */
static void nn_fir_accumulate(const float *restrict input, const float *restrict weights,
                              float *restrict output, const nn_fir_param_t *param)
{
#if !defined(__OPTIMIZE_SIZE__)
    /* 单通道短核不必把中间和写回整行。沿核列顺序累加，完成一个位置后
     * 立即缩放并写入最终结果。保留从正零开始的加法，避免改变负零语义。 */
    if (param->channels == 1u && (param->kernel == 3u || param->kernel == 5u)) {
        for (uint32_t index = 0u; index < param->output_count; index++) {
            const float *window = input + index;
            float sum = 0.0f;

            sum += weights[0] * window[0];
            sum += weights[1] * window[1];
            sum += weights[2] * window[2];

            if (param->kernel == 5u) {
                sum += weights[3] * window[3];
                sum += weights[4] * window[4];
            }

            output[index] = sum * param->scale + param->shift;
        }

        return;
    }

#endif /* __OPTIMIZE_SIZE__ */
    nn_fir_sums(input, weights, output, param);

    /* 等所有输入通道累加完，再对每个输出值做一次批归一化（BN）的缩放和平移。 */
    for (uint32_t index = 0u; index < param->output_count; index++) {
        output[index] = output[index] * param->scale + param->shift;
    }
}

/* 每块暂存 64 个浮点累加值，占 256 字节。块长取偶数，池化窗口不会跨块。 */
enum { NN_FP32_POOL_TILE = 64 };

/**
 * @brief 按浮点比较顺序选取相邻两项经过 ReLU 后的较大值。
 * @param[in] first 首个带偏置的卷积值。
 * @param[in] second 次个带偏置的卷积值。
 * @return 两点池化结果。
 */
static float nn_pool_relu_pair(float first, float second)
{
    /* 与分开执行 leaky_relu(0) 和最大池化保持一致，包括负零和相等时取第一个值。 */
    first = first < 0.0f ? first * 0.0f : first;
    second = second < 0.0f ? second * 0.0f : second;

    return second > first ? second : first;
}

/**
 * @brief 分块执行已折叠归一化的一维卷积，立即完成激活和池化。
 * @param[in] input 各通道的输入样本。
 * @param[in] weights 已折叠的当前滤波器。
 * @param[out] output 长度为池化前一半的输出行。
 * @param[in] param 给出偶数输出长度及折叠偏置的配置。
 * @return 无。
 */
static void nn_folded_pool_channel(const float *restrict input, const float *restrict weights,
                                   float *restrict output, const nn_fir_param_t *param)
{
    /* 单通道、长度为 5 的卷积核直接算相邻两点，随即加偏置、激活并池化。 */
    if (param->channels == 1u && param->kernel == 5u) {
        for (uint32_t position = 0u; position < param->output_count; position += 2u) {
            float first = 0.0f;
            float second = 0.0f;

            for (uint32_t tap = 0u; tap < 5u; tap++) {
                first += weights[tap] * input[position + tap];
                second += weights[tap] * input[position + tap + 1u];
            }

            output[position / 2u] = nn_pool_relu_pair(first + param->shift, second + param->shift);
        }

        return;
    }

    /* 其他核分块复用同一数组。只移动首列，跨通道的间距仍是整行输入长度。 */
    float sums[NN_FP32_POOL_TILE];
    nn_fir_param_t tile = *param;

    for (uint32_t start = 0u; start < param->output_count; start += tile.output_count) {
        const uint32_t remaining = param->output_count - start;

        tile.output_count = remaining < NN_FP32_POOL_TILE ? remaining : NN_FP32_POOL_TILE;
        nn_fir_sums(input + start, weights, sums, &tile);

        for (uint32_t lane = 0u; lane < tile.output_count; lane += 2u) {
            output[(start + lane) / 2u] =
                nn_pool_relu_pair(sums[lane] + tile.shift, sums[lane + 1u] + tile.shift);
        }
    }
}

#endif /* AI_BASEON_C_NN_FIR_F32_H_ */
