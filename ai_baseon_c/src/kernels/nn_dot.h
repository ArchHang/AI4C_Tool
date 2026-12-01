/**
 * @file nn_dot.h
 * @brief Internal exact uint8 x int8 dots selected by compiler target features.
 *
 * A raw dot sums input[i] * weight[i]. The four-row centered operation uses
 * (input[i] - zero_point) for all four rows, with zero_point in [0, 255].
 * Each input and weight row provides exactly size readable bytes; padding and
 * alignment beyond the natural byte boundary are unnecessary.
 *
 * Kernels neither saturate nor check for overflow in the loop. The caller must
 * bound the sum of absolute products to INT32_MAX for each row; this also bounds
 * SIMD lane sums under any accumulation order. size <= INT32_MAX / (255 * 128)
 * suffices for all supported byte values. Public operators may enforce smaller
 * bounds to allow a subsequent zero-point correction.
 */
#ifndef AI_BASEON_C_NN_DOT_H_
#define AI_BASEON_C_NN_DOT_H_

#include "../../include/ai_baseon_c/nn_platform.h"

/**
 * @brief Accumulate the products of unsigned input bytes and a single signed weight row.
 * @param[in] input Readable activation bytes; may be null for an empty row.
 * @param[in] weights Readable signed weights; may be null for an empty row.
 * @param[in] size Number of input-weight pairs satisfying the accumulator bound above.
 * @return The exact int32 dot product, or zero for an empty row.
 */
static inline int32_t nn_dot_u8_s8(const uint8_t *input, const int8_t *weights, uint32_t size);

/**
 * @brief Subtract one activation zero point and accumulate against four signed weight rows.
 * @param[in] input Readable activation bytes; may be null for an empty row.
 * @param[in] weights Four row pointers, each to size bytes or null for an empty row.
 * @param[in] size Number of elements shared by the input and each weight row.
 * @param[in] zero_point Activation code for real zero, in [0, 255].
 * @param[out] sums Four exact int32 results in row order, all zero for empty rows.
 */
static inline void nn_dot4_u8_s8_centered(const uint8_t *input, const int8_t *const weights[4],
                                          uint32_t size, int32_t zero_point, int32_t sums[4]);

#if NN_HAS_NEON
#include "backends/neon.h"
#elif NN_HAS_ARM_DSP
#include "backends/arm_dsp.h"
#elif NN_HAS_AVX2
#include "backends/avx2.h"
#else
#include "backends/portable.h"
#endif

/**
 * @brief Compute four raw dots while sharing the input loads across four weight rows.
 * @param[in] input Readable activation bytes; may be null when size is zero.
 * @param[in] weights Table of four row pointers; each row may be null when size is zero.
 * @param[in] size Number of elements in each row.
 * @param[out] sums Four int32 results in row order, all zero for an empty input.
 */
static inline void nn_dot4_u8_s8(const uint8_t *input, const int8_t *const weights[4],
                                 uint32_t size, int32_t sums[4])
{
    nn_dot4_u8_s8_centered(input, weights, size, 0, sums);
}

#endif
