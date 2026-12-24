/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file nn_conv_window.h
 * @brief 量化卷积的通用滑窗点积。
 *
 * 从 nn_conv_sums 读起。调用方已验证尺寸，传入输出坐标和当前输出通道的权重。
 * 调用方按返回的有效列数推进。短核的边缘可按块计算，末块只读取有效的点积。
 * 本层只处理零点，尺度、偏置、激活和池化由调用方负责。
 */

#ifndef AI_BASEON_C_NN_CONV_WINDOW_H_
#define AI_BASEON_C_NN_CONV_WINDOW_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../cnn_validation.h"
#include "nn_dot.h"

/** @brief 同一个输出通道的窗口共享权重和全核零点修正项。 */
typedef struct nn_conv_context {
    const conv2d_data_i8_t *input;    /*!< 输入特征图。 */
    const conv2d_config_i8_t *config; /*!< 卷积配置。 */
    const int8_t *weights;            /*!< 当前滤波器的权重起点。 */
    const nn_conv_shape_t *shape;     /*!< 输入、卷积核和输出几何。 */
    int32_t correction;               /*!< 完整窗口需减去的输入零点与权重和之积。 */
} nn_conv_context_t;

/**
 * @brief 在单个输出坐标处理边界补零和输入零点修正。
 * @param[in] context 当前滤波器和张量几何。
 * @param[in] row 输出行号。
 * @param[in] col 输出列号。
 * @return 已扣除零点贡献的点积。
 */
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

    for (uint32_t channel = 0u; channel < input->channel; channel++) {
        const uint8_t *plane = input->data + (size_t)channel * shape->input_plane;
        const int8_t *kernel = weights + (size_t)channel * shape->kernel_plane;

        for (uint32_t kernel_row = 0u; kernel_row < filter->row; kernel_row++) {
            const int32_t source_row = row + (int32_t)kernel_row;
            const int8_t *kernel_values = kernel + (size_t)kernel_row * filter->col;

            if (inside) {
                sum += nn_dot_u8_s8(plane + (size_t)source_row * input->col + (uint32_t)col,
                                    kernel_values, filter->col);
            } else if (source_row >= 0 && (uint32_t)source_row < input->row) {
                for (uint32_t kernel_col = 0u; kernel_col < filter->col; kernel_col++) {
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

/**
 * @brief 在完整窗口内并行累加八列，共用每个核系数。
 *
 * 只处理步长为 1 的八个完整窗口。同一核权重可连续更新八个相邻输出。
 * @param[in] context 当前滤波器和张量几何。
 * @param[in] row 输出行号。
 * @param[in] col 首个输出列号。
 * @param[out] sums 八列经零点修正的点积。
 * @return 无。
 */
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
    for (uint32_t lane = 0u; lane < 8u; lane++) {
        sums[lane] = 0;
    }
#endif /* NN_HAS_AVX2 */

    /* 一次计算相邻八列，lane 是块内列号。八个窗口共用同一组权重，各自累加。 */
    for (uint32_t channel = 0u; channel < input->channel; channel++) {
        const uint8_t *plane = input->data + (size_t)channel * shape->input_plane
                               + (size_t)(uint32_t)row * input->col + (uint32_t)col;
        const int8_t *kernel = weights + (size_t)channel * shape->kernel_plane;

        for (uint32_t kr = 0u; kr < filter->row; kr++) {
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
            for (uint32_t kc = 0u; kc < filter->col; kc++) {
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
                for (uint32_t lane = 0u; lane < 8u; lane++) {
                    sums[lane] += weight * (int32_t)source[kc + lane];
                }
#endif /* NN_HAS_AVX2 */
            }
#endif /* NN_HAS_ARM_DSP */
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
    for (uint32_t lane = 0u; lane < 8u; lane++) {
        sums[lane] -= context->correction;
    }
#endif /* NN_HAS_AVX2 */
}

#if !defined(__OPTIMIZE_SIZE__)
/* 八个相邻窗口需要核宽再加七个输入。预留一个半字，奇数核宽可安全成对读取。 */
enum { NN_CONV_EDGE_TAPS = 8u, NN_CONV_EDGE_SAMPLES = NN_CONV_EDGE_TAPS + 8u };

/**
 * @brief 计算靠近边界的八个滑窗，只读取落在输入平面内的样本。
 *
 * 输入先减零点再扩展到有符号半字，范围为 [-255, 255]。行外半字始终为零，
 * 因此跳过整行补零或复用行内左右补零都无需再减完整卷积核的修正项。
 * @param[in] context 已验证的步长为一的卷积，核宽不超过 NN_CONV_EDGE_TAPS。
 * @param[in] row 输入窗口起始行，允许为负数。
 * @param[in] col 输入窗口起始列，允许为负数。
 * @param[out] sums 八个点积，调用方只取剩余的有效列。
 * @return 无。
 */
static void nn_conv_edge_tile(const nn_conv_context_t *context, int32_t row, int32_t col,
                              int32_t sums[8])
{
    const conv2d_data_i8_t *input = context->input;
    const conv2d_filter_i8_t *filter = context->config->filter;
    const int32_t zero_point = context->config->in_act.zp;
    const uint32_t first = row < 0 ? (uint32_t)-row : 0u;
    const uint32_t left = col < 0 ? (uint32_t)-col : 0u;
    const uint32_t start = col > 0 ? (uint32_t)col : 0u;
    const uint32_t span = filter->col + 7u;

    /* 较大填充可能使整块与输入无交集。此时不构造行或列指针。 */
    if (row >= (int32_t)input->row || first >= filter->row || left >= span
        || start >= input->col) {
        (void)memset(sums, 0, 8u * sizeof(*sums));
        return;
    }

    const uint32_t height = (uint32_t)((int32_t)input->row - row);
    const uint32_t end = height < filter->row ? height : filter->row;
    const uint32_t available = input->col - start;
    const uint32_t count = available < span - left ? available : span - left;
    int16_t strip[NN_CONV_EDGE_SAMPLES] = {0};

#if NN_HAS_AVX2
    __m256i packed = _mm256_setzero_si256();
#elif NN_HAS_NEON
    int32x4_t low = vdupq_n_s32(0);
    int32x4_t high = vdupq_n_s32(0);
#else
    /* 将部分和保留到最后一行再写回，避免每次乘加都更新调用方数组。 */
    int32_t accum[8] = {0};
#endif /* NN_HAS_AVX2 */

    /* 同一块内各行的有效列范围相同，左右补零只初始化一次。 */
    for (uint32_t channel = 0u; channel < input->channel; channel++) {
        const uint8_t *plane = input->data + (size_t)channel * context->shape->input_plane;
        const int8_t *kernel = context->weights + (size_t)channel * context->shape->kernel_plane;

        for (uint32_t kr = first; kr < end; kr++) {
            const uint32_t y = (uint32_t)(row + (int32_t)kr);
            const uint8_t *source = plane + (size_t)y * input->col + start;
            const int8_t *weights = kernel + (size_t)kr * filter->col;

            for (uint32_t i = 0u; i < count; i++) {
                strip[left + i] = (int16_t)((int32_t)source[i] - zero_point);
            }

#if NN_HAS_ARM_DSP
            /* 奇数核宽最后一对的高半字权重为零，样本仍从行内预留位置读取。 */
            for (uint32_t tap = 0u; tap < filter->col; tap += 2u) {
                uint32_t pair = (uint32_t)(uint16_t)weights[tap];

                if (tap + 1u < filter->col) {
                    pair |= (uint32_t)(uint16_t)weights[tap + 1u] << 16u;
                }

                for (uint32_t lane = 0u; lane < 8u; lane++) {
                    const uint32_t samples = nn_read_u32(strip + tap + lane);

                    accum[lane] = nn_arm_smlad(samples, pair, accum[lane]);
                }
            }
#else
            for (uint32_t tap = 0u; tap < filter->col; tap++) {
                const int32_t weight = (int32_t)weights[tap];

#if NN_HAS_AVX2
                __m128i samples;

                (void)memcpy(&samples, strip + tap, sizeof(samples));
                packed = _mm256_add_epi32(packed, _mm256_mullo_epi32(
                    _mm256_cvtepi16_epi32(samples), _mm256_set1_epi32(weight)));
#elif NN_HAS_NEON
                const int16x8_t samples = vld1q_s16(strip + tap);

                low = vmlal_n_s16(low, vget_low_s16(samples), (int16_t)weight);
                high = vmlal_n_s16(high, vget_high_s16(samples), (int16_t)weight);
#else
                for (uint32_t lane = 0u; lane < 8u; lane++) {
                    accum[lane] += (int32_t)strip[tap + lane] * weight;
                }
#endif /* NN_HAS_AVX2 */
            }
#endif /* NN_HAS_ARM_DSP */
        }
    }

#if NN_HAS_AVX2
    (void)memcpy(sums, &packed, sizeof(packed));
#elif NN_HAS_NEON
    vst1q_s32(sums, low);
    vst1q_s32(sums + 4, high);
#else
    (void)memcpy(sums, accum, sizeof(accum));
#endif /* NN_HAS_AVX2 */
}

/* 同时供普通卷积和池化融合路径使用，避免在每个调度分支复制整段乘加。 */
#if defined(__GNUC__) || defined(__clang__)
#define NN_CONV_PIXEL_NOINLINE __attribute__((noinline))
#else
#define NN_CONV_PIXEL_NOINLINE
#endif /* __GNUC__ */

/**
 * @brief 计算逐点卷积中至多八个相邻像素，通道间隔为整幅特征图。
 * @param[in] context 已验证的逐点卷积。
 * @param[in] offset 当前像素在通道内的偏移。
 * @param[in] count 连续有效像素数。
 * @param[out] sums 一组滑窗的整数累加值。
 * @return 无。
 */
static NN_CONV_PIXEL_NOINLINE void nn_conv_pixels(const nn_conv_context_t *context,
                                                  uint32_t offset, uint32_t count,
                                                  int32_t sums[8])
{
    const conv2d_data_i8_t *input = context->input;
    const uint32_t step = context->shape->input_plane;

    /* 每个像素使用相同的通道权重，先扣一次零点贡献，再逐通道累加原始输入码。 */
    for (uint32_t lane = 0u; lane < count; lane++) {
        sums[lane] = -context->correction;
    }

    for (uint32_t channel = 0u; channel < input->channel; channel++) {
        const int32_t weight = (int32_t)context->weights[channel];
        const uint8_t *pixels = input->data + (size_t)channel * step + offset;

        for (uint32_t lane = 0u; lane < count; lane++) {
            sums[lane] += (int32_t)pixels[lane] * weight;
        }
    }
}

#undef NN_CONV_PIXEL_NOINLINE
#endif /* !defined(__OPTIMIZE_SIZE__) */

/**
 * @brief 按剩余列数和边界条件选择成块计算或单点计算。
 * @param[in] context 当前滤波器和张量几何。
 * @param[in] row 输出行号。
 * @param[in] col 首个输出列号。
 * @param[out] sums 至少容纳八个点积的数组。
 * @return 实际写入的点积数，供调用方推进列号。
 */
static uint32_t nn_conv_sums(const nn_conv_context_t *context, uint32_t row, uint32_t col,
                             int32_t sums[8])
{
    const conv2d_data_i8_t *input = context->input;
    const conv2d_config_i8_t *config = context->config;
    const nn_conv_shape_t *shape = context->shape;
    const conv2d_filter_i8_t *filter = config->filter;
    const int32_t source_row = input->row == 1u && filter->row == 1u
                                   ? 0
                                   : (int32_t)(row * config->stride) - (int32_t)config->pad;
    const int32_t source_col = (int32_t)(col * config->stride) - (int32_t)config->pad;

    const uint32_t remaining = shape->output_col - col;

    if (config->stride == 1u) {
#if !defined(__OPTIMIZE_SIZE__)
        /* 逐点卷积可直接沿通道累加。向量后端的整块路径已能一次处理八个像素。 */
        if (shape->kernel_plane == 1u && config->pad == 0u
            && (!(NN_HAS_NEON || NN_HAS_AVX2) || remaining < 8u)) {
            const uint32_t count = remaining < 8u ? remaining : 8u;

            nn_conv_pixels(context, row * input->col + col, count, sums);

            return count;
        }
#endif /* !defined(__OPTIMIZE_SIZE__) */

        /* 检查最后一个窗口的右界，保证每次向量加载都在同一行内。 */
        if (remaining >= 8u && source_row >= 0 && source_col >= 0
            && (uint32_t)source_row + filter->row <= input->row
            && (uint32_t)source_col + filter->col + 7u <= input->col) {
            nn_conv_tile(context, source_row, source_col, sums);

            return 8u;
        }

#if !defined(__OPTIMIZE_SIZE__)
        /* 无填充时三列短尾在 Arm DSP 上按点读取更省，避免为五个无效列打包。 */
        const uint32_t minimum = NN_HAS_ARM_DSP && config->pad == 0u ? 4u : 3u;

        if (remaining >= minimum && filter->col <= NN_CONV_EDGE_TAPS) {
            nn_conv_edge_tile(context, source_row, source_col, sums);

            return remaining < 8u ? remaining : 8u;
        }
#endif /* !defined(__OPTIMIZE_SIZE__) */
    }

    sums[0] = nn_conv_point(context, source_row, source_col);

    return 1u;
}

#endif /* AI_BASEON_C_NN_CONV_WINDOW_H_ */
