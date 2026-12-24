/**
 * @file neon.h
 * @brief 在 Armv7-A 和 Armv8-A 上用基础 NEON 指令计算精确点积。
 *
 * 基础 NEON 在配对前扩宽乘积。支持点积扩展时可直接处理字节，
 * 两条路径都使用 32 位累加，输入和权重无需补齐或额外对齐。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_BACKENDS_NEON_H_
#define AI_BASEON_C_SRC_KERNELS_BACKENDS_NEON_H_

#include <stdint.h>

#include <arm_neon.h>

#if defined(__ARM_FEATURE_DOTPROD) && __ARM_FEATURE_DOTPROD && !defined(__OPTIMIZE_SIZE__)         \
    && (!defined(NN_USE_DOTPROD) || NN_USE_DOTPROD)
#define NN_NEON_DOTPROD 1

/** @brief 将无符号输入拆成低七位和符号位贡献，以便复用有符号点积。 */
typedef struct nn_neon_u8_dot {
    int32x4_t low;  /*!< 低位部分的分组点积。 */
    int32x4_t sign; /*!< 最高位对应的修正项。 */
} nn_neon_u8_dot_t;

/**
 * @brief 用两组有符号点积表示无符号激活与有符号权重的乘积。
 *
 * 将 UINT8 拆成两个有符号字节的差，最高位单独解释为 0 或 -128。
 * 两部分绝对值之和等于原输入，沿用原始点积的累加上界，无需权重行和。
 * @param[in] input 连续十六个激活码。
 * @param[in] weights 对应的十六个权重。
 * @param[in,out] acc 低七位和最高位各自的部分和。
 * @return 无。
 */
static inline void nn_neon_dot16(const uint8_t *input, int8x16_t weights, nn_neon_u8_dot_t *acc)
{
    const uint8x16_t bytes = vld1q_u8(input);
    const uint8x16_t mask = vdupq_n_u8(128);
    const int8x16_t low = vreinterpretq_s8_u8(vbicq_u8(bytes, mask));
    const int8x16_t sign = vreinterpretq_s8_u8(vandq_u8(bytes, mask));

    acc->low = vdotq_s32(acc->low, low, weights);
    acc->sign = vdotq_s32(acc->sign, sign, weights);
}
#else
#define NN_NEON_DOTPROD 0
#endif /* __ARM_FEATURE_DOTPROD */

/**
 * @brief 按目标指令集归约四个点积通道。
 * @param[in] value 四个可安全相加的部分和。
 * @return 标量点积。
 */
static inline int32_t nn_neon_sum_i32x4(int32x4_t value)
{
#if defined(__aarch64__)
    /* AArch64 可用一条 ADDV 对四个 32 位整数求和。 */
    return vaddvq_s32(value);
#else
    int32x2_t sum = vadd_s32(vget_low_s32(value), vget_high_s32(value));

    sum = vpadd_s32(sum, sum);

    return vget_lane_s32(sum, 0);
#endif /* __aarch64__ */
}

/**
 * @brief 在半字内计算八项乘积，扩宽后成对相加。
 *
 * 输入为 UINT8 减去 UINT8 零点，单项绝对值不超过 255 × 128 = 32640。
 * 半字只存单个乘积，配对求和前扩展到 32 位，每八项只依赖一次旧累加值。
 * @param[in] sum 四个部分和。
 * @param[in] input 八个已扣零点的输入，绝对值不超过 255。
 * @param[in] weights 八个扩宽的字节权重。
 * @return 四个更新后的部分和。
 */
static inline int32x4_t nn_neon_mac8_centered(int32x4_t sum, int16x8_t input, int16x8_t weights)
{
    const int16x8_t products = vmulq_s16(input, weights);

    return vpadalq_s16(sum, products);
}

/**
 * @brief 将字节权重扩宽后与已扩展的输入向量乘加。
 * @param[in] sum 四个部分和。
 * @param[in] input 八个输入半字，绝对值不超过 255。
 * @param[in] weights 八个连续的有符号字节。
 * @return 四个更新后的部分和。
 */
static inline int32x4_t nn_neon_mac8_i16(int32x4_t sum, int16x8_t input, const int8_t *weights)
{
    return nn_neon_mac8_centered(sum, input, vmovl_s8(vld1_s8(weights)));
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
    int32x4_t accum = vdupq_n_s32(0);

#if NN_NEON_DOTPROD
    nn_neon_u8_dot_t parts = {accum, accum};

    for (; count - index >= 16u; index += 16u) {
        nn_neon_dot16(input + index, vld1q_s8(weights + index), &parts);
    }

    accum = vsubq_s32(parts.low, parts.sign);
#endif /* NN_NEON_DOTPROD */
    for (; count - index >= 8u; index += 8u) {
        const int16x8_t values = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(input + index)));

        accum = nn_neon_mac8_i16(accum, values, weights + index);
    }

    int32_t sum = nn_neon_sum_i32x4(accum);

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
    const int16x8_t offset = vdupq_n_s16((int16_t)zero_point);
    uint32_t index = 0u;
    int32x4_t accum0 = vdupq_n_s32(0);
    int32x4_t accum1 = accum0;
    int32x4_t accum2 = accum0;
    int32x4_t accum3 = accum0;

    for (; count - index >= 8u; index += 8u) {
        const int16x8_t values =
            vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(input + index))), offset);

        accum0 = nn_neon_mac8_i16(accum0, values, weights[0] + index);
        accum1 = nn_neon_mac8_i16(accum1, values, weights[1] + index);
        accum2 = nn_neon_mac8_i16(accum2, values, weights[2] + index);
        accum3 = nn_neon_mac8_i16(accum3, values, weights[3] + index);
    }

    int32_t sum0 = nn_neon_sum_i32x4(accum0);
    int32_t sum1 = nn_neon_sum_i32x4(accum1);
    int32_t sum2 = nn_neon_sum_i32x4(accum2);
    int32_t sum3 = nn_neon_sum_i32x4(accum3);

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

/**
 * @brief 在相邻八列上复用同一个核系数，保留各列独立的点积。
 *
 * 八个相邻位置共用同一个卷积核系数。只读八个输入字节，分别累加到对应位置。
 * @param[in] input 八个连续的激活码。
 * @param[in] weight 本列核系数。
 * @param[in,out] sums 八个输出列的部分和。
 * @return 无。
 */
static inline void nn_neon_mac8_u8_s8(const uint8_t *input, int8_t weight, int32_t sums[8])
{
    const int16x8_t values = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(input)));
    const int16x4_t coefficient = vdup_n_s16((int16_t)weight);
    int32x4_t first = vld1q_s32(sums);
    int32x4_t second = vld1q_s32(sums + 4);

    first = vmlal_s16(first, vget_low_s16(values), coefficient);
    second = vmlal_s16(second, vget_high_s16(values), coefficient);
    vst1q_s32(sums, first);
    vst1q_s32(sums + 4, second);
}

#endif /* AI_BASEON_C_SRC_KERNELS_BACKENDS_NEON_H_ */
