/**
 * @file nn_riscv_caps.h
 * @brief 仅检查编译目标和编译器提供的内建函数，不在设备上探测指令集。
 */

#ifndef AI_BASEON_C_INCLUDE_NN_RISCV_CAPS_H_
#define AI_BASEON_C_INCLUDE_NN_RISCV_CAPS_H_

/* 需要标准向量内建函数和至少 32 位的整数归约。排除旧版非标准 RVV 指令。 */
#if defined(__riscv) && defined(__riscv_zve32x) && defined(__riscv_vector)                         \
    && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000 && defined(__riscv_v_min_vlen) \
    && defined(__riscv_v_elen) && __riscv_v_elen >= 32
#define NN_TARGET_HAS_RVV 1
#else
#define NN_TARGET_HAS_RVV 0
#endif /* __riscv */

/* SMAQA 在 RV64 上有两个独立的累加通道。这里只接受单累加通道的芯来 RV32。 */
#if defined(__riscv) && __riscv_xlen == 32 && defined(__riscv_xxldsp) && defined(__has_include)
#if __has_include(<rvp_intrinsic.h>)
#define NN_TARGET_HAS_NUCLEI_DSP 1
#endif /* __has_include */
#endif /* __riscv */

#ifndef NN_TARGET_HAS_NUCLEI_DSP
#define NN_TARGET_HAS_NUCLEI_DSP 0
#endif /* NN_TARGET_HAS_NUCLEI_DSP */

#endif /* AI_BASEON_C_INCLUDE_NN_RISCV_CAPS_H_ */
