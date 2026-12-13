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
 * @file nn_fir_f32.h
 * @brief 连续一维输入的浮点卷积内核。调用方验证形状、容量和读写区域。
 */

#ifndef AI_BASEON_C_NN_FIR_F32_H_
#define AI_BASEON_C_NN_FIR_F32_H_

#include <stdint.h>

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

#endif
