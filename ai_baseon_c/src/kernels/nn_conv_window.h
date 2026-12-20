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
 * @file nn_conv_window.h
 * @brief 量化卷积的通用滑窗点积。
 *
 * 从 nn_conv_sums 读起。调用方已验证尺寸，传入输出坐标和当前输出通道的权重。
 * 返回值是实际写入的点积个数，调用方用它推进列坐标，边缘与尾列都走单点分支。
 * 本层只处理零点，尺度、偏置、激活和池化由调用方负责。
 */

#ifndef AI_BASEON_C_NN_CONV_WINDOW_H_
#define AI_BASEON_C_NN_CONV_WINDOW_H_

#include <stddef.h>
#include <stdint.h>

#include "../cnn_validation.h"
#include "nn_dot.h"

typedef struct nn_conv_context {
    const conv2d_data_i8_t *input;
    const conv2d_config_i8_t *config;
    const int8_t *weights;
    const nn_conv_shape_t *shape;
    int32_t correction;
} nn_conv_context_t;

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

/* 只处理步长为 1 的八个完整窗口。同一核权重可连续更新八个相邻输出。 */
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

#endif /* AI_BASEON_C_NN_CONV_WINDOW_H_ */
