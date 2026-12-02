/**
 * @file arm_dsp.h
 * @brief Arm DSP halfword dot products on little-endian byte vectors.
 *
 * Bytes 0 and 2 expand to one pair of halfwords. Rotating by eight bits
 * places bytes 1 and 3 in those same lanes for the second dual MAC.
 */
#ifndef AI_BASEON_C_SRC_KERNELS_BACKENDS_ARM_DSP_H_
#define AI_BASEON_C_SRC_KERNELS_BACKENDS_ARM_DSP_H_

#include <stdint.h>
#include <string.h>

#include <arm_acle.h>

/* Limit code growth to speed-oriented GNU Armv7E-M DSP builds with word loads. */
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

/* Advance both filter rows past four consumed taps. In an unrolled DSP
 * loop, keeping the next cursors as separate register operands shortens
 * the lifetime of address expressions across copies of the loop body. */
static inline void nn_arm_advance_weight_rows(const int8_t **first_row, const int8_t **second_row)
{
    const int8_t *first = *first_row + 4;
    const int8_t *second = *second_row + 4;
#if NN_ARM_DSP_SPEED_LOOPS
    /* Empty template: each input register retains its value. No flag or memory side effects. */
    __asm__ __volatile__("" : [first] "+r"(first), [second] "+r"(second));
#endif
    *first_row = first;
    *second_row = second;
}

static inline uint32_t nn_read_u32(const void *address)
{
#if defined(__ARM_FEATURE_UNALIGNED) && (__ARM_FEATURE_UNALIGNED != 0)
    uint32_t value;
    /* The compiler can lower this alias-safe copy to a single unaligned word load. */
    (void)memcpy(&value, address, sizeof(value));
    return value;
#else
    /* Strict-alignment targets can otherwise emit an out-of-line memcpy per
     * activation and per weight row on every four-element iteration. Pack bytes
     * explicitly; backend selection guarantees little-endian lane order. */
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

/* Optimized recurrent kernels fuse the rotate with the extend. The equivalent
 * ACLE expressions below apply on toolchains without GNU-style inline assembly.
 * Both instructions touch only their input and output registers, leaving flags intact. */
static inline uint32_t nn_arm_sxtb16_odd(uint32_t packed)
{
#if defined(__GNUC__) || defined(__clang__)
    uint32_t result;
    /* Sign-extend signed weight bytes 1 and 3 into two halfwords. */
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
    /* Zero-extend unsigned activation bytes 1 and 3 into two halfwords. */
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

/* Leave the four sums and five byte streams in registers independently of the
 * calling gate or activation function. The compiler can use one loop bound
 * for complete words even when the original row has a one-to-three-byte tail. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void nn_arm_dot4_raw(const uint8_t *input, const int8_t *const weights[4], uint32_t size,
                            int32_t sums[4])
{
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
    /* Most recurrent rows and ReLU outputs need no zero-point subtraction. */
    if (zero_point == 0) {
        nn_arm_dot4_raw(input, weights, size, sums);
        return;
    }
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
