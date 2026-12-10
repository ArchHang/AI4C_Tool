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

#include <stdint.h>
#include <string.h>

#include <immintrin.h>

/* 固定复制 16 字节，允许任意字节对齐，也符合严格别名规则。
 * 编译器优化时可以把这次读取合入后续的扩展指令。 */
static inline __m128i nn_avx2_load_bytes(const void *source)
{
    __m128i bytes;

    (void)memcpy(&bytes, source, sizeof(bytes));

    return bytes;
}

static inline __m256i nn_avx2_load_u8x16(const uint8_t *source)
{
    return _mm256_cvtepu8_epi16(nn_avx2_load_bytes(source));
}

static inline __m256i nn_avx2_load_s8x16(const int8_t *source)
{
    return _mm256_cvtepi8_epi16(nn_avx2_load_bytes(source));
}

static inline __m256i nn_avx2_mac16(__m256i sum, __m256i input, const int8_t *weights)
{
    return _mm256_add_epi32(sum, _mm256_madd_epi16(input, nn_avx2_load_s8x16(weights)));
}

static inline int32_t nn_sum_i32x8(__m256i value)
{
    /* 先把高低两半的对应项相加，再用两次相邻配对求和，将总和放入最低 32 位。 */
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));

    sum = _mm_hadd_epi32(sum, sum);
    sum = _mm_hadd_epi32(sum, sum);

    return _mm_cvtsi128_si32(sum);
}

static inline int32_t nn_dot_u8_s8(const uint8_t *input, const int8_t *weights, uint32_t size)
{
    uint32_t index = 0;
    __m256i accum = _mm256_setzero_si256();

    for (; size - index >= 16; index += 16) {
        const __m256i inputs = nn_avx2_load_u8x16(input + index);

        accum = nn_avx2_mac16(accum, inputs, weights + index);
    }

    int32_t sum = nn_sum_i32x8(accum);

    for (; index < size; index++) {
        sum += (int32_t)input[index] * (int32_t)weights[index];
    }

    return sum;
}

static inline void nn_dot4_u8_s8_centered(const uint8_t *input, const int8_t *const weights[4],
                                          uint32_t size, int32_t zero_point, int32_t sums[4])
{
    const __m256i offset = _mm256_set1_epi16((int16_t)zero_point);
    uint32_t index = 0;
    __m256i accum0 = _mm256_setzero_si256();
    __m256i accum1 = accum0;
    __m256i accum2 = accum0;
    __m256i accum3 = accum0;

    for (; size - index >= 16; index += 16) {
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

    for (; index < size; index++) {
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

#endif
