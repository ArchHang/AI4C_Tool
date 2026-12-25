/**
 * @file portable.h
 * @brief 标量点积。向量后端也可调用四行标量内核处理短输入。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_BACKENDS_PORTABLE_H_
#define AI_BASEON_C_SRC_KERNELS_BACKENDS_PORTABLE_H_

#include <stdint.h>

#include "../../../include/ai_baseon_c/nn_platform.h"

#if !NN_HAS_VECTOR_DOT
/**
 * @brief 计算输入与单行权重的原始点积。
 * @param[in] input 含 count 个无符号激活值的数组，空行可传 NULL。
 * @param[in] weights 含 count 个有符号权重的数组，空行可传 NULL。
 * @param[in] count 每行的元素个数，须满足 nn_dot.h 中的累加范围限制。
 * @return 精确的 int32_t 点积，空行返回 0。
 */
static inline int32_t nn_dot_u8_s8(const uint8_t *input, const int8_t *weights, uint32_t count)
{
    int32_t sum = 0;

    for (uint32_t index = 0u; index < count; index++) {
        sum += (int32_t)input[index] * (int32_t)weights[index];
    }

    return sum;
}
#endif /* !NN_HAS_VECTOR_DOT */

/**
 * @brief 将输入减去零点，再分别与四行权重做点积。
 * @param[in] input 含 count 个激活值的数组，空行可传 NULL。
 * @param[in] weights 四个行指针组成的数组，每行含 count 个权重。空行的行指针可为 NULL。
 * @param[in] count 每行的元素个数，须满足 nn_dot.h 中的累加范围限制。
 * @param[in] zero_point 实数零对应的激活量化值，范围为 [0, 255]。
 * @param[out] sums 按权重行顺序写入四个 int32_t 点积，空行时全部写 0。
 * @return 无。
 */
static inline void nn_scalar_dot4_u8_s8(const uint8_t *input, const int8_t *const weights[4],
                                        uint32_t count, int32_t zero_point, int32_t sums[4])
{
    int32_t sum0 = 0;
    int32_t sum1 = 0;
    int32_t sum2 = 0;
    int32_t sum3 = 0;

    /* 每行权重连续存储。四行共用一次减零点的结果，无需暂存整行校正后的输入。 */
    for (uint32_t index = 0u; index < count; index++) {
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

#endif /* AI_BASEON_C_SRC_KERNELS_BACKENDS_PORTABLE_H_ */
