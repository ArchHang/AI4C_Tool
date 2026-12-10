/**
 * @file neon.h
 * @brief 在 Armv7-A 和 Armv8-A 上用基础 NEON 指令计算精确点积。
 *
 * 操作数扩展到 16 位后相乘，以 32 位整数累加，避免相邻乘积相加时发生饱和。
 * 无需 Armv8.2-A 点积扩展，输入和权重也无需补齐或额外对齐。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_BACKENDS_NEON_H_
#define AI_BASEON_C_SRC_KERNELS_BACKENDS_NEON_H_

#include <stdint.h>

#include <arm_neon.h>

static inline int32_t nn_neon_sum_i32x4(int32x4_t value)
{
#if defined(__aarch64__)
    /* AArch64 可用一条 ADDV 对四个 32 位整数求和。 */
    return vaddvq_s32(value);
#else
    int32x2_t sum = vadd_s32(vget_low_s32(value), vget_high_s32(value));

    sum = vpadd_s32(sum, sum);

    return vget_lane_s32(sum, 0);
#endif
}

static inline int32x4_t nn_neon_mac8_i16(int32x4_t sum, int16x8_t input, const int8_t *weights)
{
    const int16x8_t values = vmovl_s8(vld1_s8(weights));

    sum = vmlal_s16(sum, vget_low_s16(input), vget_low_s16(values));

    return vmlal_s16(sum, vget_high_s16(input), vget_high_s16(values));
}

static inline int32_t nn_dot_u8_s8(const uint8_t *input, const int8_t *weights, uint32_t size)
{
    uint32_t index = 0;
    int32x4_t accum = vdupq_n_s32(0);

    for (; size - index >= 8; index += 8) {
        const int16x8_t values = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(input + index)));

        accum = nn_neon_mac8_i16(accum, values, weights + index);
    }

    int32_t sum = nn_neon_sum_i32x4(accum);

    for (; index < size; index++) {
        sum += (int32_t)input[index] * (int32_t)weights[index];
    }

    return sum;
}

static inline void nn_dot4_u8_s8_centered(const uint8_t *input, const int8_t *const weights[4],
                                          uint32_t size, int32_t zero_point, int32_t sums[4])
{
    const int16x8_t offset = vdupq_n_s16((int16_t)zero_point);
    uint32_t index = 0;
    int32x4_t accum0 = vdupq_n_s32(0);
    int32x4_t accum1 = accum0;
    int32x4_t accum2 = accum0;
    int32x4_t accum3 = accum0;

    for (; size - index >= 8; index += 8) {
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

/* 八个相邻位置共用同一个卷积核系数。只读八个输入字节，分别累加到对应位置。 */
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

#endif
