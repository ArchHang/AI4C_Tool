/**
 * @file nn_recurrent_projection.h
 * @brief Project two consecutive input frames with a single pass over each weight row.
 */
#ifndef AI_BASEON_C_NN_RECURRENT_PROJECTION_H_
#define AI_BASEON_C_NN_RECURRENT_PROJECTION_H_

#include <stddef.h>
#include "nn_dot.h"

typedef struct nn_input_projection {
    const int8_t *weights;
    int32_t *scratch;
    uint32_t width;
    uint32_t rows;
} nn_input_projection_t;

#if NN_HAS_ARM_DSP
/* Select odd byte lanes with one rotate-and-extend where the DSP backend supports it. */
static inline uint32_t nn_projection_odd_input(uint32_t input)
{
#if defined(NN_RECURRENT_DSP_FOLD) && NN_RECURRENT_DSP_FOLD
    return nn_arm_uxtb16_odd(input);
#else
    return nn_arm_uxtb16(nn_arm_ror8(input));
#endif
}

static inline uint32_t nn_projection_odd_weight(uint32_t weight)
{
#if defined(NN_RECURRENT_DSP_FOLD) && NN_RECURRENT_DSP_FOLD
    return nn_arm_sxtb16_odd(weight);
#else
    return nn_arm_sxtb16(nn_arm_ror8(weight));
#endif
}
#endif

#if NN_HAS_ARM_DSP && defined(NN_RECURRENT_DSP_PAIR) && NN_RECURRENT_DSP_PAIR
static inline uint32_t nn_project_dsp_row_pairs(const uint8_t *input,
                                                const nn_input_projection_t *plan)
{
    const uint32_t width = plan->width;
    const uint32_t rows = plan->rows;
    const int8_t *weights = plan->weights;
    int32_t *scratch = plan->scratch;
    const uint8_t *next = input + width;
    const uint32_t packed_width = width & ~UINT32_C(3);
    const uint8_t *packed_end = input + packed_width;
    uint32_t row = 0;
    /* Each four-byte input load and unpack feeds both output rows, and each
     * four-byte weight load feeds both frames. Keep four sums live. */
    for (; rows - row >= 2; row += 2) {
        const int8_t *weight0 = weights + (size_t)row * width;
        const int8_t *weight1 = weight0 + width;
        int32_t sum00 = 0;
        int32_t sum01 = 0;
        int32_t sum10 = 0;
        int32_t sum11 = 0;
        const uint8_t *first = input;
        const uint8_t *second = next;
        const int8_t *row0 = weight0;
        const int8_t *row1 = weight1;
        /* Consume each unpacked weight in both frames before loading the next
         * row. Only the two activation pairs stay live across the row change. */
        while (first != packed_end) {
            const uint32_t x0 = nn_read_u32(first);
            const uint32_t x1 = nn_read_u32(second);
            const uint32_t even0 = nn_arm_uxtb16(x0);
            const uint32_t odd0 = nn_projection_odd_input(x0);
            const uint32_t even1 = nn_arm_uxtb16(x1);
            const uint32_t odd1 = nn_projection_odd_input(x1);
            const uint32_t w0 = nn_read_u32(row0);
            const uint32_t even_w0 = nn_arm_sxtb16(w0);
            const uint32_t odd_w0 = nn_projection_odd_weight(w0);
            sum00 = nn_arm_smlad(even0, even_w0, sum00);
            sum10 = nn_arm_smlad(even1, even_w0, sum10);
            sum00 = nn_arm_smlad(odd0, odd_w0, sum00);
            sum10 = nn_arm_smlad(odd1, odd_w0, sum10);
            const uint32_t w1 = nn_read_u32(row1);
            const uint32_t even_w1 = nn_arm_sxtb16(w1);
            const uint32_t odd_w1 = nn_projection_odd_weight(w1);
            sum01 = nn_arm_smlad(even0, even_w1, sum01);
            sum11 = nn_arm_smlad(even1, even_w1, sum11);
            sum01 = nn_arm_smlad(odd0, odd_w1, sum01);
            sum11 = nn_arm_smlad(odd1, odd_w1, sum11);
            first += 4;
            second += 4;
            row0 += 4;
            row1 += 4;
        }
        for (uint32_t index = packed_width; index < width; index++) {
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
    return row;
}
#endif

/* Both output frames share each load from the validated matrix. The high-level
 * shape bound covers -128 * 255 and its zero-point correction in int32_t. */
static inline void nn_project_input_pair(const uint8_t *input, const nn_input_projection_t *plan)
{
    const uint8_t *next = input + plan->width;
    const uint32_t width = plan->width;
    const uint32_t rows = plan->rows;
    const int8_t *weights = plan->weights;
    int32_t *scratch = plan->scratch;
#if NN_HAS_ARM_DSP && defined(NN_RECURRENT_DSP_PAIR) && NN_RECURRENT_DSP_PAIR
    uint32_t row = nn_project_dsp_row_pairs(input, plan);
#else
    uint32_t row = 0;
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
            const uint32_t odd = nn_projection_odd_weight(w);
            const uint32_t x0 = nn_read_u32(input + index);
            const uint32_t x1 = nn_read_u32(next + index);
            first = nn_arm_smlad(nn_arm_uxtb16(x0), even, first);
            first = nn_arm_smlad(nn_projection_odd_input(x0), odd, first);
            second = nn_arm_smlad(nn_arm_uxtb16(x1), even, second);
            second = nn_arm_smlad(nn_projection_odd_input(x1), odd, second);
        }
#elif NN_HAS_AVX2
        __m256i a = _mm256_setzero_si256();
        __m256i b = a;
        for (; width - index >= 16; index += 16) {
            const __m256i w = nn_avx2_load_s8x16(weight + index);
            const __m256i x0 = nn_avx2_load_u8x16(input + index);
            const __m256i x1 = nn_avx2_load_u8x16(next + index);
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

/* An even step fills both scratch rows. The next odd step consumes row two.
 * The unpaired final step falls back to the ordinary per-neuron kernel. */
static inline const int32_t *nn_frame_projection(const uint8_t *input,
                                                 const nn_input_projection_t *plan, uint32_t frame,
                                                 uint32_t frames)
{
    if (plan->scratch == NULL) {
        return NULL;
    }
    if ((frame & 1u) != 0u) {
        return plan->scratch + plan->rows;
    }
    if (frames - frame < 2u) {
        return NULL;
    }
    nn_project_input_pair(input, plan);
    return plan->scratch;
}

#endif
