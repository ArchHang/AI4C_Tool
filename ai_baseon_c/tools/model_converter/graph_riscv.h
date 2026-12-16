/**
 * @file graph_riscv.h
 * @brief 通用图的 RISC-V 定点内核。只有编译目标和导出策略都允许时才使用扩展。
 */
#ifndef AI4C_GRAPH_RISCV_H_
#define AI4C_GRAPH_RISCV_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__riscv) && (!defined(NN_FORCE_PORTABLE) || !NN_FORCE_PORTABLE) \
    && (!defined(NN_FORCE_SCALAR) || !NN_FORCE_SCALAR)
#if GRAPH_ALLOW_RVV && NN_TARGET_HAS_RVV \
    && (!defined(NN_BACKEND) || (defined(NN_BACKEND_AUTO) && NN_BACKEND == NN_BACKEND_AUTO) \
        || NN_BACKEND == 5)
#include <riscv_vector.h>
#define GRAPH_USE_RVV 1
#elif GRAPH_ALLOW_NUCLEI && NN_TARGET_HAS_NUCLEI_DSP \
    && (!defined(NN_BACKEND) || (defined(NN_BACKEND_AUTO) && NN_BACKEND == NN_BACKEND_AUTO) \
        || NN_BACKEND == 6)
#include <rvp_intrinsic.h>
#define GRAPH_USE_NUCLEI 1
#endif
#endif

#if defined(GRAPH_USE_RVV) && !GRAPH_INT16
/* 逐块扩大乘积并归约，最后一次加载由实际向量长度限制，不读取行尾之外的字节。 */
static inline int32_t graph_rvv_dot(vint8m1_t input, const int8_t *weights, size_t vl)
{
    const vint8m1_t row = __riscv_vle8_v_i8m1(weights, vl);
    const vint16m2_t product = __riscv_vwmul_vv_i16m2(input, row, vl);
    const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t sum = __riscv_vwredsum_vs_i16m2_i32m1(product, zero, vl);

    return __riscv_vmv_x_s_i32m1_i32(sum);
}

#if GRAPH_CONV
/* 向量中的每项对应一个连续空间位置。通道循环复用标量权重并累加到 INT32。 */
static inline void graph_rvv_pointwise(const int8_t *input, const int8_t *weights,
                                        size_t plane, int32_t channels, int32_t *sums,
                                        size_t count)
{
    size_t pos = 0;

    while (pos < count) {
        const size_t vl = __riscv_vsetvl_e8m1(count - pos);
        vint32m4_t sum = __riscv_vmv_v_x_i32m4(0, vl);

        for (int32_t ic = 0; ic < channels; ic++) {
            const int8_t *src = input + (size_t)ic * plane + pos;
            const vint8m1_t x = __riscv_vle8_v_i8m1(src, vl);
            const vint16m2_t wide = __riscv_vsext_vf2_i16m2(x, vl);

            sum = __riscv_vwmacc_vx_i32m4(sum, weights[ic], wide, vl);
        }

        __riscv_vse32_v_i32m4(sums + pos, sum, vl);
        pos += vl;
    }
}
#endif
#elif defined(GRAPH_USE_NUCLEI) && !GRAPH_INT16
/* 只在当前行还有四项时读取一个字，保持字节对齐的输入契约。 */
static inline uint32_t graph_nuclei_word(const int8_t *src)
{
    uint32_t word;

    memcpy(&word, src, sizeof(word));

    return word;
}
#endif

#endif
