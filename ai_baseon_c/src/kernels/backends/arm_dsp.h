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
#endif

#if NN_ARM_DSP_SPEED_LOOPS
#define NN_ARM_UNROLL_2 _Pragma("GCC unroll 2")
#define NN_ARM_UNROLL_4 _Pragma("GCC unroll 4")
#else
#define NN_ARM_UNROLL_2
#define NN_ARM_UNROLL_4
#endif

/* 两行权重各前进四项。让编译器将更新后的指针分别保存在寄存器中，
 * 减少展开后的循环体需要同时保留的中间地址。 */
static inline void nn_arm_advance_weight_rows(const int8_t **first_row, const int8_t **second_row)
{
    const int8_t *first = *first_row + 4;
    const int8_t *second = *second_row + 4;

#if NN_ARM_DSP_SPEED_LOOPS
    /* 空模板不生成指令。+r 将两个指针标为读写操作数，寄存器值、标志位和内存均不变。 */
    __asm__ __volatile__("" : [first] "+r"(first), [second] "+r"(second));
#endif
    *first_row = first;
    *second_row = second;
}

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
#endif
}

static inline uint32_t nn_arm_ror8(uint32_t value)
{
    return (value >> 8) | (value << 24);
}

static inline uint32_t nn_arm_sxtb16(uint32_t value)
{
    return (uint32_t)__sxtb16((int8x4_t)value);
}

static inline uint32_t nn_arm_uxtb16(uint32_t value)
{
    return (uint32_t)__uxtb16((uint8x4_t)value);
}

/* 将循环右移和扩展合成一条指令。两种扩展都只读写操作数寄存器，不修改标志位。
 * 不支持 GNU 风格内嵌汇编的工具链使用等价的 ACLE 实现。 */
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
#endif
}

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
#endif
}

static inline uint32_t nn_arm_dot_odd_input(uint32_t packed)
{
#if defined(NN_RECURRENT_DSP_ROTATE) && NN_RECURRENT_DSP_ROTATE
    return nn_arm_uxtb16_odd(packed);
#else
    return nn_arm_uxtb16(nn_arm_ror8(packed));
#endif
}

static inline uint32_t nn_arm_dot_odd_weight(uint32_t packed)
{
#if defined(NN_RECURRENT_DSP_ROTATE) && NN_RECURRENT_DSP_ROTATE
    return nn_arm_sxtb16_odd(packed);
#else
    return nn_arm_sxtb16(nn_arm_ror8(packed));
#endif
}

static inline uint32_t nn_arm_ssub16(uint32_t first, uint32_t second)
{
    return (uint32_t)__ssub16((int16x2_t)first, (int16x2_t)second);
}

static inline int32_t nn_arm_smlad(uint32_t first, uint32_t second, int32_t sum)
{
    return __smlad((int16x2_t)first, (int16x2_t)second, sum);
}

static inline int32_t nn_arm_mac4(uint32_t input_even, uint32_t input_odd, const int8_t *weights,
                                  int32_t sum)
{
    const uint32_t packed = nn_read_u32(weights);
    const uint32_t even = nn_arm_sxtb16(packed);
    const uint32_t odd = nn_arm_dot_odd_weight(packed);

    sum = nn_arm_smlad(input_even, even, sum);

    return nn_arm_smlad(input_odd, odd, sum);
}

static inline int32_t nn_dot_u8_s8(const uint8_t *input, const int8_t *weights, uint32_t size)
{
    uint32_t index = 0;
    int32_t sum = 0;

    for (; size - index >= 4; index += 4) {
        const uint32_t packed = nn_read_u32(input + index);

        sum =
            nn_arm_mac4(nn_arm_uxtb16(packed), nn_arm_dot_odd_input(packed), weights + index, sum);
    }

    for (; index < size; index++) {
        sum += (int32_t)input[index] * (int32_t)weights[index];
    }

    return sum;
}

/* 将点积与调用方的门控和激活计算分开编译，便于寄存器同时容纳四个累加值、
 * 一个输入指针和四个权重指针。 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void nn_arm_dot4_raw(const uint8_t *input, const int8_t *const weights[4], uint32_t size,
                            int32_t sums[4])
{
    /* 主循环只读完整的四字节组。末尾不足四项时逐字节处理，避免读过行尾。 */
    const uint32_t word_end = size & ~UINT32_C(3);

    const int8_t *row0 = weights[0];
    const int8_t *row1 = weights[1];
    const int8_t *row2 = weights[2];
    const int8_t *row3 = weights[3];

    int32_t sum0 = 0;
    int32_t sum1 = 0;
    int32_t sum2 = 0;
    int32_t sum3 = 0;
    uint32_t index = 0;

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

    for (; index < size; index++) {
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

static inline void nn_dot4_u8_s8_centered(const uint8_t *input, const int8_t *const weights[4],
                                          uint32_t size, int32_t zero_point, int32_t sums[4])
{
    uint32_t index = 0;
    int32_t sum0 = 0;
    int32_t sum1 = 0;
    int32_t sum2 = 0;
    int32_t sum3 = 0;

    /* 零点为 0 时直接使用原始点积，每四个输入可省去两条半字减法指令。 */
    if (zero_point == 0) {
        nn_arm_dot4_raw(input, weights, size, sums);
        return;
    }

    /* 将同一个零点放入高低两个半字，SSUB16 就能同时校正两个激活值。 */
    const uint32_t offset = (uint32_t)zero_point * UINT32_C(0x00010001);

    for (; size - index >= 4; index += 4) {
        const uint32_t packed = nn_read_u32(input + index);
        const uint32_t even = nn_arm_ssub16(nn_arm_uxtb16(packed), offset);
        const uint32_t odd = nn_arm_ssub16(nn_arm_dot_odd_input(packed), offset);

        sum0 = nn_arm_mac4(even, odd, weights[0] + index, sum0);
        sum1 = nn_arm_mac4(even, odd, weights[1] + index, sum1);
        sum2 = nn_arm_mac4(even, odd, weights[2] + index, sum2);
        sum3 = nn_arm_mac4(even, odd, weights[3] + index, sum3);
    }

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
