/**
 * @file nn_round.h
 * @brief 运行库和独立模型共用的有界舍入操作，按浮点环境设置处理半码。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_
#define AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_

#include <math.h>
#include <stdint.h>

/* AArch32 与 M 系列共用标量 VCVTR。只检查编译目标的单精度能力，无需 NEON 或 DSP。 */
#if defined(__ARM_FP) && (__ARM_FP & 4) && (defined(__GNUC__) || defined(__clang__))               \
    && (defined(__aarch64__) || (defined(__ARM_ARCH_PROFILE) && __ARM_ARCH_PROFILE == 'M')         \
        || (defined(__arm__) && defined(__ARM_ARCH_PROFILE) && __ARM_ARCH_PROFILE == 'A'           \
            && defined(__ARM_ARCH) && __ARM_ARCH >= 7 && !defined(__SOFTFP__)))
#define NN_ARM_HW_RNE_AVAILABLE 1
#else
#define NN_ARM_HW_RNE_AVAILABLE 0
#endif /* __ARM_FP */

/* 置零可强制使用 C99 的 lrintf，便于核对硬件舍入的边界行为。 */
#ifndef NN_USE_ARM_HW_RNE
#define NN_USE_ARM_HW_RNE NN_ARM_HW_RNE_AVAILABLE
#endif /* NN_USE_ARM_HW_RNE */

#if NN_USE_ARM_HW_RNE != 0 && NN_USE_ARM_HW_RNE != 1
#error "NN_USE_ARM_HW_RNE must be 0 or 1"
#endif /* NN_USE_ARM_HW_RNE */

/**
 * @brief 按当前浮点环境将有界浮点值舍入到整数。
 *
 * 调用方保证输入有限且舍入后可用 int32_t 表示，适用于字节编码和定点系数。
 * @param[in] value 有限值，舍入后须在 INT32 范围内。
 * @return 按目标舍入模式生成的整数。
 */
static inline int32_t nn_round_bounded_i32(float value)
{
#if NN_USE_ARM_HW_RNE && NN_ARM_HW_RNE_AVAILABLE && defined(__aarch64__)
    /* FRINTX 遵循 FPCR 舍入模式，FCVTZS 直接生成有界整数，省去逐元素库调用。 */
    return (int32_t)rintf(value);
#elif NN_USE_ARM_HW_RNE && NN_ARM_HW_RNE_AVAILABLE
    int32_t result;

    /* VCVTR 按 FPSCR 设置舍入，部署时应选择就近舍入、中点取偶。
     * 输出约束 =t 指定浮点寄存器，编译器直接读取其中的整数位模式，无需再次转换。 */
    __asm__ __volatile__("vcvtr.s32.f32 %[result], %[value]"
                         : [result] "=t"(result)
                         : [value] "t"(value));

    return result;
#else
    return (int32_t)lrintf(value);
#endif /* NN_USE_ARM_HW_RNE */
}

#endif /* AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_ */
