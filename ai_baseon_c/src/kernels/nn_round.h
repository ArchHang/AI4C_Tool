/**
 * @file nn_round.h
 * @brief 运行库和独立模型共用的有界舍入操作，按浮点环境设置处理半码。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_
#define AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_

#include <math.h>
#include <stdint.h>

/* VCVTR 只要求单精度 FPU。softfp 与 hard 的传参方式不同，函数内均可使用浮点寄存器。
 * 整数点积是否启用 DSP 不参与选择，纯软件浮点回退到 lrintf。 */
#if defined(__ARM_ARCH_PROFILE) && __ARM_ARCH_PROFILE == 'M' && defined(__ARM_FP)                  \
    && (__ARM_FP & 4) && (defined(__GNUC__) || defined(__clang__))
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

/* 调用方保证输入有限且舍入后可用 int32_t 表示，适用于字节编码和定点系数。 */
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
