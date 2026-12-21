/**
 * @file avx2_ops.h
 * @brief 独立算子与导出图共用的 AVX2 点积原语。调用方负责检查编译目标和行长。
 */

#ifndef AI_BASEON_C_AVX2_OPS_H_
#define AI_BASEON_C_AVX2_OPS_H_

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

static inline __m256i nn_avx2_load_s8x16(const int8_t *source)
{
    return _mm256_cvtepi8_epi16(nn_avx2_load_bytes(source));
}

static inline __m256i nn_avx2_mac16(__m256i sum, __m256i input, const int8_t *weights)
{
    return _mm256_add_epi32(sum, _mm256_madd_epi16(input, nn_avx2_load_s8x16(weights)));
}

/* 不足 16 个字节时只读取实际存在的八项。其余字节由调用方标量收尾。 */
static inline __m256i nn_avx2_load_s8x8(const int8_t *source)
{
#if defined(__x86_64__) || defined(_M_X64)
    int64_t bytes;

    (void)memcpy(&bytes, source, sizeof(bytes));

    return _mm256_cvtepi8_epi16(_mm_cvtsi64_si128(bytes));
#else
    __m128i bytes = _mm_setzero_si128();

    (void)memcpy(&bytes, source, 8u);

    return _mm256_cvtepi8_epi16(bytes);
#endif
}

static inline __m256i nn_avx2_mac8(__m256i sum, __m256i input, const int8_t *weights)
{
    return _mm256_add_epi32(sum, _mm256_madd_epi16(input, nn_avx2_load_s8x8(weights)));
}

static inline int32_t nn_sum_i32x8(__m256i value)
{
    /* 只需要最低 32 位的结果。每一步都将上半部分移入低位再相加。 */
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));

    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));

    return _mm_cvtsi128_si32(sum);
}

#endif
