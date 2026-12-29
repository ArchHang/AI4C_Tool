/**
 * @file graph_arm.h
 * @brief 统一判断编译目标的 Arm 指令能力。浮点和整数算子分别决定如何使用这些能力。
 */
#ifndef AI4C_GRAPH_ARM_H_
#define AI4C_GRAPH_ARM_H_

/* 外部开关只能关闭已具备的能力，不能让便携包或不匹配的编译目标使用扩展。 */
#if defined(GRAPH_ALLOW_SIMD) && GRAPH_ALLOW_SIMD                                                  \
    && (!defined(NN_FORCE_PORTABLE) || !NN_FORCE_PORTABLE)                                         \
    && (!defined(NN_FORCE_SCALAR) || !NN_FORCE_SCALAR)                                             \
    && (!defined(NN_BACKEND) || NN_BACKEND == 0                                                    \
        || NN_BACKEND == 2 || NN_BACKEND == 3)                                                     \
    && (defined(__GNUC__) || defined(__clang__))
#define GRAPH_ARM_ALLOWED 1
#else
#define GRAPH_ARM_ALLOWED 0
#endif

/* 工具链可能声明了指令集，却没有随附对应的内建函数头文件。
 * 支持头文件探测时独立检查两套扩展，缺失的那一套回到通用 C。 */
#if defined(__has_include)
#if !__has_include(<arm_neon.h>)
#define GRAPH_ARM_NO_NEON_HEADER 1
#endif
#if !__has_include(<arm_acle.h>)
#define GRAPH_ARM_NO_ACLE_HEADER 1
#endif
#endif

#if GRAPH_ARM_ALLOWED && !defined(GRAPH_ARM_NO_NEON_HEADER) && !defined(__ARMEB__)                 \
    && !defined(__AARCH64EB__) && (!defined(__ARM_BIG_ENDIAN) || !__ARM_BIG_ENDIAN)                \
    && defined(__ARM_NEON) && __ARM_NEON                                                           \
    && (!defined(NN_BACKEND) || NN_BACKEND != 2) && (!defined(NN_HAS_NEON) || NN_HAS_NEON)         \
    && (!defined(NN_USE_NEON) || NN_USE_NEON)                                                      \
    && (!defined(NN_GRAPH_USE_NEON) || NN_GRAPH_USE_NEON)
#include <arm_neon.h>

#define GRAPH_ARM_NEON 1

/* AArch64 直接寻址高半寄存器，避免为了使用低半指令插入提取和搬移。
 * AArch32 使用同一向量的高 D 寄存器。保持 lane 参数为编译期常量。 */
#if defined(__aarch64__)
#define graph_addw_hi_s16 vaddw_high_s16
#define graph_addw_hi_s32 vaddw_high_s32
#define graph_mull_hi_s16 vmull_high_s16
#define graph_mull_hi_n_s16 vmull_high_n_s16
#define graph_mlal_hi_n_s16 vmlal_high_n_s16
#define graph_mlal_hi_lane_s16 vmlal_high_lane_s16
#else
#define graph_addw_hi_s16(a, b) vaddw_s16((a), vget_high_s16(b))
#define graph_addw_hi_s32(a, b) vaddw_s32((a), vget_high_s32(b))
#define graph_mull_hi_s16(a, b) vmull_s16(vget_high_s16(a), vget_high_s16(b))
#define graph_mull_hi_n_s16(a, b) vmull_n_s16(vget_high_s16(a), (b))
#define graph_mlal_hi_n_s16(a, b, c) vmlal_n_s16((a), vget_high_s16(b), (c))
#define graph_mlal_hi_lane_s16(a, b, c, i) vmlal_lane_s16((a), vget_high_s16(b), (c), (i))
#endif
#else
#define GRAPH_ARM_NEON 0
#endif

/* 不从核心名称推断指令集。允许用同一导出包比较基础和优化调度。 */
#if defined(NN_GRAPH_NEON_TUNE) && NN_GRAPH_NEON_TUNE != 0 && NN_GRAPH_NEON_TUNE != 1
#error "NN_GRAPH_NEON_TUNE must be 0 or 1"
#endif

#if GRAPH_ARM_ALLOWED && !defined(GRAPH_ARM_NO_ACLE_HEADER)                                        \
    && defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')                                  \
    && defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP && defined(__ARM_FEATURE_SIMD32)            \
    && __ARM_FEATURE_SIMD32 && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)         \
    && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && (!defined(NN_BACKEND) || NN_BACKEND != 3)      \
    && (!defined(NN_HAS_ARM_DSP) || NN_HAS_ARM_DSP)                                                \
    && (!defined(NN_USE_ARM_DSP) || NN_USE_ARM_DSP)                                                \
    && (!defined(NN_GRAPH_USE_ARM_DSP) || NN_GRAPH_USE_ARM_DSP)
#include <arm_acle.h>

#define GRAPH_ARM_DSP 1
#else
#define GRAPH_ARM_DSP 0
#endif

#if GRAPH_ARM_NEON && !defined(__OPTIMIZE_SIZE__)                                                  \
    && (!defined(NN_GRAPH_NEON_TUNE) || NN_GRAPH_NEON_TUNE)
#define GRAPH_ARM_WIDE 1
#if defined(__aarch64__)
#define GRAPH_FP32_NEON 1
#endif
#endif

#endif
