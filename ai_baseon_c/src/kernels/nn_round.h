/**
 * @file nn_round.h
 * @brief 运行库和独立模型共用的有界舍入操作，按浮点环境设置处理半码。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_
#define AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_

#include <math.h>
#include <stdint.h>

/* 仅在以下 Arm 硬浮点配置中启用 VFP 舍入指令，其他配置使用 lrintf。 */
#if defined(__ARM_ARCH_7EM__) && defined(__ARM_FP) && ((__ARM_FP & 4) != 0)                        \
    && defined(__ARM_PCS_VFP) && (defined(__GNUC__) || defined(__clang__))                         \
    && (!defined(NN_HAS_ARM_DSP) || NN_HAS_ARM_DSP)
#define NN_ARM_HW_RNE_AVAILABLE 1
#else
#define NN_ARM_HW_RNE_AVAILABLE 0
#endif

#ifndef NN_USE_ARM_HW_RNE
#define NN_USE_ARM_HW_RNE NN_ARM_HW_RNE_AVAILABLE
#endif
#if NN_USE_ARM_HW_RNE != 0 && NN_USE_ARM_HW_RNE != 1
#error "NN_USE_ARM_HW_RNE must be 0 or 1"
#endif

/* 调用方已处理 NaN 和饱和值。传入的数在 [-255, 255] 内，可以直接舍入为整数。 */
static inline int32_t nn_round_bounded_i32(float value)
{
#if NN_USE_ARM_HW_RNE && NN_ARM_HW_RNE_AVAILABLE
    int32_t result;

    /* VCVTR 按 FPSCR 设置舍入，部署时应选择就近舍入、中点取偶。
     * 输出约束 =t 指定浮点寄存器，编译器直接读取其中的整数位模式，无需再次转换。 */
    __asm__ __volatile__("vcvtr.s32.f32 %0, %1" : "=t"(result) : "t"(value));

    return result;
#else
    return (int32_t)lrintf(value);
#endif
}

#endif
