/**
 * @file avx2.h
 * @brief 用 AVX2 将字节扩展到 16 位后计算精确点积。
 *
 * VPMADDWD 将相邻两个乘积相加，结果保存在 32 位整数中。
 * 若直接使用 VPMADDUBSW，部分和会被限制到有符号 16 位范围。
 * 例如 2 * 255 * 127 的正确结果是 64770，而饱和后只有 32767。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_BACKENDS_AVX2_H_
#define AI_BASEON_C_SRC_KERNELS_BACKENDS_AVX2_H_

#include "avx2_ops.h"

/**
 * @brief 将十六个激活编码零扩展为可参与乘加的半字。
 * @param[in] source 至少十六个可读字节。
 * @return 十六个非负半字。
 */
static inline __m256i nn_avx2_load_u8x16(const uint8_t *source)
{
    return _mm256_cvtepu8_epi16(nn_avx2_load_bytes(source));
}

/**
 * @brief 计算输入与单行权重的原始点积。
 * @param[in] input 含 count 个无符号激活值的数组，空行可传 NULL。
 * @param[in] weights 含 count 个有符号权重的数组，空行可传 NULL。
 * @param[in] count 每行的元素个数，须满足 nn_dot.h 中的累加范围限制。
 * @return 精确的 int32_t 点积，空行返回 0。
 */
static inline int32_t nn_dot_u8_s8(const uint8_t *input, const int8_t *weights, uint32_t count)
{
    uint32_t index = 0u;
    __m256i accum = _mm256_setzero_si256();

    for (; count - index >= 16u; index += 16u) {
        const __m256i inputs = nn_avx2_load_u8x16(input + index);

        accum = nn_avx2_mac16(accum, inputs, weights + index);
    }

    int32_t sum = nn_sum_i32x8(accum);

    for (; index < count; index++) {
        sum += (int32_t)input[index] * (int32_t)weights[index];
    }

    return sum;
}

/**
 * @brief 将输入减去零点，再分别与四行权重做点积。
 * @param[in] input 含 count 个激活值的数组，空行可传 NULL。
 * @param[in] weights 四个行指针组成的数组，每行含 count 个权重。空行的行指针可为 NULL。
 * @param[in] count 每行的元素个数，须满足 nn_dot.h 中的累加范围限制。
 * @param[in] zero_point 实数零对应的激活量化值，范围为 [0, 255]。
 * @param[out] sums 按权重行顺序写入四个 int32_t 点积，空行时全部写 0。
 * @return 无。
 */
static inline void nn_dot4_u8_s8_centered(const uint8_t *input, const int8_t *const weights[4],
                                          uint32_t count, int32_t zero_point, int32_t sums[4])
{
    const __m256i offset = _mm256_set1_epi16((int16_t)zero_point);
    uint32_t index = 0u;
    __m256i accum0 = _mm256_setzero_si256();
    __m256i accum1 = accum0;
    __m256i accum2 = accum0;
    __m256i accum3 = accum0;

    for (; count - index >= 16u; index += 16u) {
        const __m256i inputs = _mm256_sub_epi16(nn_avx2_load_u8x16(input + index), offset);

        accum0 = nn_avx2_mac16(accum0, inputs, weights[0] + index);
        accum1 = nn_avx2_mac16(accum1, inputs, weights[1] + index);
        accum2 = nn_avx2_mac16(accum2, inputs, weights[2] + index);
        accum3 = nn_avx2_mac16(accum3, inputs, weights[3] + index);
    }

    int32_t sum0 = nn_sum_i32x8(accum0);
    int32_t sum1 = nn_sum_i32x8(accum1);
    int32_t sum2 = nn_sum_i32x8(accum2);
    int32_t sum3 = nn_sum_i32x8(accum3);

    for (; index < count; index++) {
        const int32_t value = (int32_t)input[index] - zero_point;

        sum0 += value * (int32_t)weights[0][index];
        sum1 += value * (int32_t)weights[1][index];
        sum2 += value * (int32_t)weights[2][index];
        sum3 += value * (int32_t)weights[3][index];
    }

    sums[0] = sum0;
    sums[1] = sum1;
    sums[2] = sum2;
    sums[3] = sum3;
}

#endif /* AI_BASEON_C_SRC_KERNELS_BACKENDS_AVX2_H_ */
