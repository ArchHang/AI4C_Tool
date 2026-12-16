/**
 * @file riscv.h
 * @brief 无符号激活与有符号权重的点积，累加范围由 nn_dot.h 的调用约定保证。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_BACKENDS_RISCV_H_
#define AI_BASEON_C_SRC_KERNELS_BACKENDS_RISCV_H_

#include <stddef.h>
#include <stdint.h>

#if NN_HAS_RVV
#include <riscv_vector.h>

/* 每项乘积可放入 INT16。跨项求和前扩大到 INT32，避免满幅输入相加溢出。 */
static inline int32_t nn_rvv_sum(vint16m2_t products, size_t lanes)
{
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t sum = __riscv_vwredsum_vs_i16m2_i32m1(products, zero, lanes);

    return __riscv_vmv_x_s_i32m1_i32(sum);
}
#else
#include <rvp_intrinsic.h>
#include <string.h>

/* 不假定输入已按字对齐。严格对齐的处理器由编译器分解为安全的字节读取。 */
static inline uint32_t nn_nuclei_word(const void *data)
{
    uint32_t word;

    memcpy(&word, data, sizeof(word));

    return word;
}
#endif

/* 空输入不访问指针。SMAQA.SU 的第一个乘数为有符号权重，第二个为无符号输入。 */
static inline int32_t nn_dot_u8_s8(const uint8_t *input, const int8_t *weights, uint32_t size)
{
    int32_t sum = 0;
    size_t i = 0;

#if NN_HAS_RVV
    while (i < size) {
        const size_t lanes = __riscv_vsetvl_e8m1(size - i);
        const vuint8m1_t x = __riscv_vle8_v_u8m1(input + i, lanes);
        const vint8m1_t w = __riscv_vle8_v_i8m1(weights + i, lanes);

        sum += nn_rvv_sum(__riscv_vwmulsu_vv_i16m2(w, x, lanes), lanes);
        i += lanes;
    }
#else
    for (; size - i >= 4u; i += 4u) {
        const uint32_t w = nn_nuclei_word(weights + i);
        const uint32_t x = nn_nuclei_word(input + i);

        sum = __rv__smaqa_su(sum, w, x);
    }

    for (; i < size; i++) {
        sum += (int32_t)input[i] * weights[i];
    }
#endif

    return sum;
}

/* 四行共享输入。零点校正在当前分块完成，不需要暂存整行，也无需行尾补齐。 */
static inline void nn_dot4_u8_s8_centered(const uint8_t *input, const int8_t *const weights[4],
                                          uint32_t size, int32_t zero_point, int32_t sums[4])
{
    int32_t acc[4] = {0};
    size_t i = 0;

#if NN_HAS_RVV
    while (i < size) {
        const size_t lanes = __riscv_vsetvl_e8m1(size - i);
        const vuint8m1_t x = __riscv_vle8_v_u8m1(input + i, lanes);
        const vuint16m2_t diff = __riscv_vwsubu_vx_u16m2(x, (uint8_t)zero_point, lanes);
        const vint16m2_t centered = __riscv_vreinterpret_v_u16m2_i16m2(diff);

        /* 减零点后的范围为 [-255,255]，乘以有符号字节后仍在 INT16 范围内。 */
        for (unsigned row = 0; row < 4u; row++) {
            const vint8m1_t w = __riscv_vle8_v_i8m1(weights[row] + i, lanes);
            const vint16m2_t wide = __riscv_vsext_vf2_i16m2(w, lanes);

            acc[row] += nn_rvv_sum(__riscv_vmul_vv_i16m2(centered, wide, lanes), lanes);
        }

        i += lanes;
    }
#else
    const uint32_t bias = (uint32_t)zero_point * UINT32_C(0x01010101);

    for (; size - i >= 4u; i += 4u) {
        const uint32_t x = nn_nuclei_word(input + i);

        for (unsigned row = 0; row < 4u; row++) {
            const uint32_t w = nn_nuclei_word(weights[row] + i);
            const int32_t raw = __rv__smaqa_su(0, w, x);
            const int32_t correction = bias == 0u ? 0 : (int32_t)__rv__smaqa_su(0, w, bias);

            acc[row] += raw - correction;
        }
    }

    for (; i < size; i++) {
        const int32_t centered = (int32_t)input[i] - zero_point;

        for (unsigned row = 0; row < 4u; row++) {
            acc[row] += centered * weights[row][i];
        }
    }
#endif

    for (unsigned row = 0; row < 4u; row++) {
        sums[row] = acc[row];
    }
}

#endif
