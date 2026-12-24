/**
 * @file arm_dsp.h
 * @brief 在小端 Arm 平台上，将字节扩展成半字，再用 DSP 指令计算点积。
 *
 * 每四个字节分两次处理。先将下标 0、2 的字节扩展为两个 16 位整数，
 * 再将原数据循环右移 8 位，以同样方式提取下标 1、3 的字节。
 * 每组用一条 SMLAD 完成两次乘法并累加。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_BACKENDS_ARM_DSP_H_
#define AI_BASEON_C_SRC_KERNELS_BACKENDS_ARM_DSP_H_

#include <stdint.h>
#include <string.h>

#include <arm_acle.h>

/* 循环展开会增加代码体积。仅在 GCC 针对支持非对齐字访问的 Armv7E-M
 * 启用优化且未要求优先缩小体积时，显式指定展开次数。 */
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 8) && defined(__ARM_ARCH_7EM__)       \
    && defined(__ARM_FEATURE_UNALIGNED) && (__ARM_FEATURE_UNALIGNED != 0) && defined(__OPTIMIZE__) \
    && !defined(__OPTIMIZE_SIZE__)
#define NN_ARM_DSP_SPEED_LOOPS 1
#else
#define NN_ARM_DSP_SPEED_LOOPS 0
#endif /* __GNUC__ */

#if NN_ARM_DSP_SPEED_LOOPS
#define NN_ARM_UNROLL_2 _Pragma("GCC unroll 2")
#define NN_ARM_UNROLL_4 _Pragma("GCC unroll 4")
#else
#define NN_ARM_UNROLL_2
#define NN_ARM_UNROLL_4
#endif /* NN_ARM_DSP_SPEED_LOOPS */

/**
 * @brief 并行推进两行权重，给下一组加载保留独立地址。
 *
 * 两行权重各前进四项。让编译器将更新后的指针分别保存在寄存器中，
 * 减少展开后的循环体需要同时保留的中间地址。
 * @param[in,out] first_row 第一行的当前位置。
 * @param[in,out] second_row 第二行的当前位置。
 * @return 无。
 */
static inline void nn_arm_advance_weight_rows(const int8_t **first_row, const int8_t **second_row)
{
    const int8_t *first = *first_row + 4;
    const int8_t *second = *second_row + 4;

#if NN_ARM_DSP_SPEED_LOOPS
    /* 空模板不生成指令。+r 将两个指针标为读写操作数，寄存器值、标志位和内存均不变。 */
    __asm__ __volatile__("" : [first] "+r"(first), [second] "+r"(second));
#endif /* NN_ARM_DSP_SPEED_LOOPS */
    *first_row = first;
    *second_row = second;
}

/**
 * @brief 在不违反对齐或别名规则的前提下读取四个连续字节。
 * @param[in] address 至少四个可读字节的首地址。
 * @return 按小端顺序组合的字。
 */
static inline uint32_t nn_read_u32(const void *address)
{
#if defined(__ARM_FEATURE_UNALIGNED) && (__ARM_FEATURE_UNALIGNED != 0)
    uint32_t value;

    /* memcpy 符合严格别名规则，编译器可将其优化成一条非对齐的字读取指令。 */
    (void)memcpy(&value, address, sizeof(value));

    return value;
#else
    /* 严格要求对齐的平台可能在每次读取四个字节时调用 memcpy。
     * 这里直接按小端顺序拼成一个字。编译时已检查目标平台的字节序。 */
    const unsigned char *bytes = (const unsigned char *)address;

    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16)
           | ((uint32_t)bytes[3] << 24);
#endif /* __ARM_FEATURE_UNALIGNED */
}

/**
 * @brief 将奇数位置的字节移入半字扩展指令可选取的位置。
 * @param[in] value 四个已打包字节。
 * @return 循环右移八位后的字。
 */
static inline uint32_t nn_arm_ror8(uint32_t value)
{
    return (value >> 8) | (value << 24);
}

/**
 * @brief 将第零和第二个有符号字节扩展到两个半字。
 * @param[in] value 四个权重字节。
 * @return 两个带符号扩展的半字。
 */
static inline uint32_t nn_arm_sxtb16(uint32_t value)
{
    return (uint32_t)__sxtb16((int8x4_t)value);
}

/**
 * @brief 将第零和第二个无符号字节扩展到两个半字。
 * @param[in] value 四个激活字节。
 * @return 两个零扩展的半字。
 */
static inline uint32_t nn_arm_uxtb16(uint32_t value)
{
    return (uint32_t)__uxtb16((uint8x4_t)value);
}

/**
 * @brief 旋转并符号扩展第一和第三个权重字节。
 *
 * 将循环右移和扩展合成一条指令。两种扩展都只读写操作数寄存器，不修改标志位。
 * 不支持 GNU 风格内嵌汇编的工具链使用等价的 ACLE 实现。
 * @param[in] packed 四个连续权重。
 * @return 供双半字乘加的两个有符号值。
 */
static inline uint32_t nn_arm_sxtb16_odd(uint32_t packed)
{
#if defined(__GNUC__) || defined(__clang__)
    uint32_t result;

    /* bytes 右旋 8 位，取原下标 1、3 的权重字节，分别符号扩展到 lanes 的两个半字。 */
    __asm__ __volatile__("sxtb16 %[lanes], %[bytes], ror #8"
                         : [lanes] "=r"(result)
                         : [bytes] "r"(packed));

    return result;
#else
    return nn_arm_sxtb16(nn_arm_ror8(packed));
#endif /* __GNUC__ */
}

/**
 * @brief 旋转并零扩展第一和第三个激活字节。
 * @param[in] packed 四个连续输入码。
 * @return 供双半字乘加的两个非负值。
 */
static inline uint32_t nn_arm_uxtb16_odd(uint32_t packed)
{
#if defined(__GNUC__) || defined(__clang__)
    uint32_t result;

    /* bytes 右旋 8 位，取原下标 1、3 的激活字节，分别零扩展到 lanes 的两个半字。 */
    __asm__ __volatile__("uxtb16 %[lanes], %[bytes], ror #8"
                         : [lanes] "=r"(result)
                         : [bytes] "r"(packed));

    return result;
#else
    return nn_arm_uxtb16(nn_arm_ror8(packed));
#endif /* __GNUC__ */
}

/**
 * @brief 为单行点积选取目标处理器适用的奇数位输入扩展顺序。
 * @param[in] packed 四个连续输入码。
 * @return 第一和第三个输入的半字表示。
 */
static inline uint32_t nn_arm_dot_odd_input(uint32_t packed)
{
#if defined(NN_RECURRENT_DSP_ROTATE) && NN_RECURRENT_DSP_ROTATE
    return nn_arm_uxtb16_odd(packed);
#else
    return nn_arm_uxtb16(nn_arm_ror8(packed));
#endif /* NN_RECURRENT_DSP_ROTATE */
}

/**
 * @brief 为单行点积选取与输入相同位置的奇数位权重。
 * @param[in] packed 四个连续权重。
 * @return 第一和第三个权重的半字表示。
 */
static inline uint32_t nn_arm_dot_odd_weight(uint32_t packed)
{
#if defined(NN_RECURRENT_DSP_ROTATE) && NN_RECURRENT_DSP_ROTATE
    return nn_arm_sxtb16_odd(packed);
#else
    return nn_arm_sxtb16(nn_arm_ror8(packed));
#endif /* NN_RECURRENT_DSP_ROTATE */
}

/**
 * @brief 并行减去两个半字的零点，避免通道间借位。
 * @param[in] first 两个输入半字。
 * @param[in] second 对应位置的修正值。
 * @return 两个独立的半字差。
 */
static inline uint32_t nn_arm_ssub16(uint32_t first, uint32_t second)
{
    return (uint32_t)__ssub16((int16x2_t)first, (int16x2_t)second);
}

/**
 * @brief 一次累加两对有符号半字乘积。
 * @param[in] first 两个输入半字。
 * @param[in] second 两个权重半字。
 * @param[in] sum 已有的部分和。
 * @return 追加两项乘积后的点积。
 */
static inline int32_t nn_arm_smlad(uint32_t first, uint32_t second, int32_t sum)
{
    return __smlad((int16x2_t)first, (int16x2_t)second, sum);
}

/**
 * @brief 对四个权重分别选取偶数和奇数半字完成点积。
 * @param[in] input_even 两个偶数位输入。
 * @param[in] input_odd 两个奇数位输入。
 * @param[in] weights 四个连续权重字节。
 * @param[in] sum 已有的部分和。
 * @return 追加四项乘积后的点积。
 */
static inline int32_t nn_arm_mac4(uint32_t input_even, uint32_t input_odd, const int8_t *weights,
                                  int32_t sum)
{
    const uint32_t packed = nn_read_u32(weights);
    const uint32_t even = nn_arm_sxtb16(packed);
    const uint32_t odd = nn_arm_dot_odd_weight(packed);

    sum = nn_arm_smlad(input_even, even, sum);

    return nn_arm_smlad(input_odd, odd, sum);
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
    int32_t sum = 0;

    for (; count - index >= 4u; index += 4u) {
        const uint32_t packed = nn_read_u32(input + index);

        sum =
            nn_arm_mac4(nn_arm_uxtb16(packed), nn_arm_dot_odd_input(packed), weights + index, sum);
    }

    for (; index < count; index++) {
        sum += (int32_t)input[index] * (int32_t)weights[index];
    }

    return sum;
}

/**
 * @brief 在读取输入的同时扣除零点，计算一行权重的点积。
 *
 * 用于四行投影后剩下的一至三行。每个输入减去零点后落在 [-255, 255]，
 * 两个半字可独立做减法。这样无需再读一遍权重来计算零点修正项。
 * @param[in] input 连续的无符号激活码。
 * @param[in] weights 当前行的有符号权重。
 * @param[in] count 元素数，调用方已按 nn_dot.h 的累加上限校验。
 * @param[in] zero_point 实数零对应的激活码，范围为 [0, 255]。
 * @return 扣除输入零点后的整数点积。空行返回 0。
 */
static inline int32_t nn_arm_dot_centered(const uint8_t *input, const int8_t *weights,
                                           uint32_t count, int32_t zero_point)
{
    const uint32_t offset = (uint32_t)zero_point * UINT32_C(0x00010001);
    uint32_t index = 0u;
    int32_t sum = 0;

    /* 每次加载四个输入，依次处理第 0、2 项与第 1、3 项。 */
    for (; count - index >= 4u; index += 4u) {
        const uint32_t packed = nn_read_u32(input + index);
        const uint32_t even = nn_arm_ssub16(nn_arm_uxtb16(packed), offset);
        const uint32_t odd = nn_arm_ssub16(nn_arm_dot_odd_input(packed), offset);

        sum = nn_arm_mac4(even, odd, weights + index, sum);
    }

    /* 行末不足一字时按字节读取，无需调用方补齐。 */
    for (; index < count; index++) {
        const int32_t value = (int32_t)input[index] - zero_point;

        sum += value * (int32_t)weights[index];
    }

    return sum;
}

/* 只约束下方的热点函数。其他编译器保留相同的 C99 实现。 */
#if defined(__GNUC__) || defined(__clang__)
#define NN_ARM_DOT_NOINLINE __attribute__((noinline))
#else
#define NN_ARM_DOT_NOINLINE
#endif /* __GNUC__ */

/**
 * @brief 在无需扣除输入零点时合并四行权重的点积。
 *
 * 将点积与调用方的门控和激活计算分开编译，便于寄存器同时容纳四个累加值、
 * 一个输入指针和四个权重指针。
 * @param[in] input 连续的激活码。
 * @param[in] weights 四个等长权重行的起点。
 * @param[in] count 每行字节数，满足 nn_dot.h 的累加上限。
 * @param[out] sums 按行排列的四个点积。
 * @return 无。
 */
static NN_ARM_DOT_NOINLINE void nn_arm_dot4_raw(const uint8_t *input,
                                                const int8_t *const weights[4], uint32_t count,
                                                int32_t sums[4])
{
    /* 主循环只读完整的四字节组。末尾不足四项时逐字节处理，避免读过行尾。 */
    const uint32_t word_end = count & ~UINT32_C(3);

    const int8_t *row0 = weights[0];
    const int8_t *row1 = weights[1];
    const int8_t *row2 = weights[2];
    const int8_t *row3 = weights[3];

    int32_t sum0 = 0;
    int32_t sum1 = 0;
    int32_t sum2 = 0;
    int32_t sum3 = 0;
    uint32_t index = 0u;

    NN_ARM_UNROLL_2
    for (; index < word_end; index += 4u) {
        const uint32_t packed = nn_read_u32(input + index);
        const uint32_t even = nn_arm_uxtb16(packed);
        const uint32_t odd = nn_arm_dot_odd_input(packed);

        sum0 = nn_arm_mac4(even, odd, row0 + index, sum0);
        sum1 = nn_arm_mac4(even, odd, row1 + index, sum1);
        sum2 = nn_arm_mac4(even, odd, row2 + index, sum2);
        sum3 = nn_arm_mac4(even, odd, row3 + index, sum3);
    }

    for (; index < count; index++) {
        const int32_t value = (int32_t)input[index];

        sum0 += value * (int32_t)row0[index];
        sum1 += value * (int32_t)row1[index];
        sum2 += value * (int32_t)row2[index];
        sum3 += value * (int32_t)row3[index];
    }

    sums[0] = sum0;
    sums[1] = sum1;
    sums[2] = sum2;
    sums[3] = sum3;
}

#undef NN_ARM_DOT_NOINLINE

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
    uint32_t index = 0u;
    int32_t sum0 = 0;
    int32_t sum1 = 0;
    int32_t sum2 = 0;
    int32_t sum3 = 0;

    /* 零点为 0 时直接使用原始点积，每四个输入可省去两条半字减法指令。 */
    if (zero_point == 0) {
        nn_arm_dot4_raw(input, weights, count, sums);
        return;
    }

    /* 将同一个零点放入高低两个半字，SSUB16 就能同时校正两个激活值。 */
    const uint32_t offset = (uint32_t)zero_point * UINT32_C(0x00010001);

    for (; count - index >= 4u; index += 4u) {
        const uint32_t packed = nn_read_u32(input + index);
        const uint32_t even = nn_arm_ssub16(nn_arm_uxtb16(packed), offset);
        const uint32_t odd = nn_arm_ssub16(nn_arm_dot_odd_input(packed), offset);

        sum0 = nn_arm_mac4(even, odd, weights[0] + index, sum0);
        sum1 = nn_arm_mac4(even, odd, weights[1] + index, sum1);
        sum2 = nn_arm_mac4(even, odd, weights[2] + index, sum2);
        sum3 = nn_arm_mac4(even, odd, weights[3] + index, sum3);
    }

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

#endif /* AI_BASEON_C_SRC_KERNELS_BACKENDS_ARM_DSP_H_ */
