/**
 * @file nn_dot.h
 * @brief 根据编译目标选择 uint8_t 输入与 int8_t 权重的整数点积实现。
 *
 * 原始点积累加 input[i] * weights[i]。需要校正零点时，四行权重共用
 * input[i] - zero_point 作为输入。每行只读取 size 字节，无需补齐或额外对齐。
 *
 * 内层循环不做饱和处理或溢出检查。调用方须保证每行各项乘积的绝对值之和
 * 不超过 INT32_MAX。这样即使 SIMD 改变累加顺序，各个部分和也不会溢出。
 * 对所有合法输入，限制 size <= INT32_MAX / (255 * 128) 即可满足该条件。
 * 需要在点积之后校正零点的算子可能进一步限制行长，为修正项预留范围。
 */

#ifndef AI_BASEON_C_NN_DOT_H_
#define AI_BASEON_C_NN_DOT_H_

#include "../../include/ai_baseon_c/nn_platform.h"

/**
 * @brief 计算输入与单行权重的原始点积。
 * @param[in] input 含 size 个无符号激活值的数组，空行可传 NULL。
 * @param[in] weights 含 size 个有符号权重的数组，空行可传 NULL。
 * @param[in] size 每行的元素个数，须满足文件开头的累加范围限制。
 * @return 精确的 int32_t 点积，空行返回 0。
 */
static inline int32_t nn_dot_u8_s8(const uint8_t *input, const int8_t *weights, uint32_t size);

/**
 * @brief 将输入减去零点，再分别与四行权重做点积。
 * @param[in] input 含 size 个激活值的数组，空行可传 NULL。
 * @param[in] weights 四个行指针组成的数组，每行含 size 个权重。空行的行指针可为 NULL。
 * @param[in] size 每行的元素个数，须满足文件开头的累加范围限制。
 * @param[in] zero_point 实数零对应的激活量化值，范围为 [0, 255]。
 * @param[out] sums 按权重行顺序写入四个 int32_t 点积，空行时全部写 0。
 */
static inline void nn_dot4_u8_s8_centered(const uint8_t *input, const int8_t *const weights[4],
                                          uint32_t size, int32_t zero_point, int32_t sums[4]);

/**
 * @brief 计算点积中需减去的输入零点修正量，零点为 0 时跳过整行读取。
 * @param[in] weights 单行有符号权重。
 * @param[in] size 权重数，按文件开头的点积上限约束。
 * @param[in] zero_point 输入零点，范围为 [0, 255]。
 * @return 输入零点乘以权重之和。
 */
static inline int32_t nn_dot_correction(const int8_t *weights, uint32_t size, int32_t zero_point)
{
    int32_t sum = 0;

    if (zero_point == 0) {
        return 0;
    }

    for (uint32_t index = 0; index < size; index++) {
        sum += (int32_t)weights[index];
    }

    return zero_point * sum;
}

#if NN_HAS_NEON
#include "backends/neon.h"
#elif NN_HAS_ARM_DSP
#include "backends/arm_dsp.h"
#elif NN_HAS_AVX2
#include "backends/avx2.h"
#elif NN_HAS_RVV || NN_HAS_NUCLEI_DSP
#include "backends/riscv.h"
#else
#include "backends/portable.h"
#endif

/**
 * @brief 四行权重共用一次输入读取，分别计算原始点积。
 * @param[in] input 含 size 个激活值的数组，空行可传 NULL。
 * @param[in] weights 四个行指针组成的数组，每行含 size 个权重。空行的行指针可为 NULL。
 * @param[in] size 每行的元素个数，须满足文件开头的累加范围限制。
 * @param[out] sums 按权重行顺序写入四个 int32_t 点积，空行时全部写 0。
 */
static inline void nn_dot4_u8_s8(const uint8_t *input, const int8_t *const weights[4],
                                 uint32_t size, int32_t sums[4])
{
    nn_dot4_u8_s8_centered(input, weights, size, 0, sums);
}

#endif
