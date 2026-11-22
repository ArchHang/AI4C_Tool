/**
 * @file nn_recurrent_projection.h
 * @brief Project two consecutive input frames with a single pass over each weight row.
 */
#ifndef AI_BASEON_C_NN_RECURRENT_PROJECTION_H_
#define AI_BASEON_C_NN_RECURRENT_PROJECTION_H_

#include <stddef.h>
#include "nn_dot.h"

#if NN_HAS_ARM_DSP && defined(NN_RECURRENT_DSP_FOLD) && NN_RECURRENT_DSP_FOLD
#define NN_PROJECT_ODD_INPUT(x) nn_arm_uxtb16_odd(x)
#define NN_PROJECT_ODD_WEIGHT(w) nn_arm_sxtb16_odd(w)
#else
#define NN_PROJECT_ODD_INPUT(x) nn_arm_uxtb16(nn_arm_ror8(x))
#define NN_PROJECT_ODD_WEIGHT(w) nn_arm_sxtb16(nn_arm_ror8(w))
#endif

/* The caller validates dimensions against NN_MAX_MACS.  Accumulation stays in
 * int32 even for the extreme pair 255 * -128.  No row padding is required. */
static inline void nn_project_input_pair(const uint8_t *input, const int8_t *weights,
                                        uint32_t width, uint32_t rows, int32_t *scratch)
{
    const uint8_t *next = input + width;
    uint32_t row = 0;
#if NN_HAS_ARM_DSP && defined(NN_RECURRENT_DSP_PAIR) && NN_RECURRENT_DSP_PAIR
    /* Each four-byte input load and unpack feeds both output rows, and each
     * four-byte weight load feeds both frames. Keep four sums live. */
    for (; rows - row >= 2; row += 2) {
        const int8_t *weight0 = weights + (size_t)row * width;
        const int8_t *weight1 = weight0 + width;
        int32_t sum00 = 0;
        int32_t sum01 = 0;
        int32_t sum10 = 0;
        int32_t sum11 = 0;
        uint32_t index = 0;
        for (; width - index >= 4; index += 4) {
            const uint32_t x0 = nn_read_u32(input + index);
            const uint32_t x1 = nn_read_u32(next + index);
            const uint32_t w0 = nn_read_u32(weight0 + index);
            const uint32_t w1 = nn_read_u32(weight1 + index);
            uint32_t a = nn_arm_uxtb16(x0);
            uint32_t b = nn_arm_uxtb16(x1);
            uint32_t c = nn_arm_sxtb16(w0);
            uint32_t d = nn_arm_sxtb16(w1);
            sum00 = nn_arm_smlad(a, c, sum00);
            sum01 = nn_arm_smlad(a, d, sum01);
            sum10 = nn_arm_smlad(b, c, sum10);
            sum11 = nn_arm_smlad(b, d, sum11);
            a = NN_PROJECT_ODD_INPUT(x0);
            b = NN_PROJECT_ODD_INPUT(x1);
            c = NN_PROJECT_ODD_WEIGHT(w0);
            d = NN_PROJECT_ODD_WEIGHT(w1);
            sum00 = nn_arm_smlad(a, c, sum00);
            sum01 = nn_arm_smlad(a, d, sum01);
            sum10 = nn_arm_smlad(b, c, sum10);
            sum11 = nn_arm_smlad(b, d, sum11);
        }
        for (; index < width; index++) {
            const int32_t a = input[index];
            const int32_t b = next[index];
            const int32_t c = weight0[index];
            const int32_t d = weight1[index];
            sum00 += a * c;
            sum01 += a * d;
            sum10 += b * c;
            sum11 += b * d;
        }
        scratch[row] = sum00;
        scratch[row + 1] = sum01;
        scratch[rows + row] = sum10;
        scratch[rows + row + 1] = sum11;
    }
#endif
    for (; row < rows; row++) {
        const int8_t *weight = weights + (size_t)row * width;
        uint32_t index = 0;
        int32_t first = 0;
        int32_t second = 0;
#if NN_HAS_NEON
        int32x4_t a = vdupq_n_s32(0);
        int32x4_t b = a;
        for (; width - index >= 8; index += 8) {
            const int16x8_t w = vmovl_s8(vld1_s8(weight + index));
            const int16x8_t x0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(input + index)));
            const int16x8_t x1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(next + index)));
            a = vmlal_s16(a, vget_low_s16(x0), vget_low_s16(w));
            a = vmlal_s16(a, vget_high_s16(x0), vget_high_s16(w));
            b = vmlal_s16(b, vget_low_s16(x1), vget_low_s16(w));
            b = vmlal_s16(b, vget_high_s16(x1), vget_high_s16(w));
        }
        first = nn_neon_sum_i32x4(a);
        second = nn_neon_sum_i32x4(b);
#elif NN_HAS_ARM_DSP
        for (; width - index >= 4; index += 4) {
            const uint32_t w = nn_read_u32(weight + index);
            const uint32_t even = nn_arm_sxtb16(w);
            const uint32_t odd = NN_PROJECT_ODD_WEIGHT(w);
            const uint32_t x0 = nn_read_u32(input + index);
            const uint32_t x1 = nn_read_u32(next + index);
            first = nn_arm_smlad(nn_arm_uxtb16(x0), even, first);
            first = nn_arm_smlad(NN_PROJECT_ODD_INPUT(x0), odd, first);
            second = nn_arm_smlad(nn_arm_uxtb16(x1), even, second);
            second = nn_arm_smlad(NN_PROJECT_ODD_INPUT(x1), odd, second);
        }
#elif NN_HAS_AVX2
        __m256i a = _mm256_setzero_si256();
        __m256i b = a;
        for (; width - index >= 16; index += 16) {
            const __m256i w = _mm256_cvtepi8_epi16(
                _mm_loadu_si128((const __m128i *)(const void *)(weight + index)));
            const __m256i x0 = _mm256_cvtepu8_epi16(
                _mm_loadu_si128((const __m128i *)(const void *)(input + index)));
            const __m256i x1 = _mm256_cvtepu8_epi16(
                _mm_loadu_si128((const __m128i *)(const void *)(next + index)));
            a = _mm256_add_epi32(a, _mm256_madd_epi16(x0, w));
            b = _mm256_add_epi32(b, _mm256_madd_epi16(x1, w));
        }
        first = nn_sum_i32x8(a);
        second = nn_sum_i32x8(b);
#endif
        for (; index < width; index++) {
            const int32_t w = weight[index];
            first += w * (int32_t)input[index];
            second += w * (int32_t)next[index];
        }
        scratch[row] = first;
        scratch[rows + row] = second;
    }
}

/* A trailing single frame uses the ordinary row kernel. */
static inline const int32_t *nn_frame_projection(const uint8_t *input, const int8_t *weights,
                                                uint32_t width, uint32_t rows, uint32_t frame,
                                                uint32_t frames, int32_t *scratch)
{
    if (!scratch) {
        return NULL;
    }
    if ((frame & 1u) != 0u) {
        return scratch + rows;
    }
    if (frames - frame < 2u) {
        return NULL;
    }
    nn_project_input_pair(input, weights, width, rows, scratch);
    return scratch;
}

#endif
