/**
 * @file nn_platform.h
 * @brief 在编译时选择计算后端，并提供只读的平台信息。
 *
 * 自动选择依据编译器为目标处理器启用的指令集。交叉编译时，构建主机的指令集不影响选择。
 * 如需指定后端，在包含任何库头文件之前定义 NN_BACKEND 或 NN_FORCE_PORTABLE。
 * 编译库中各源文件时，目标架构和后端选项必须一致。
 */

#ifndef AI_BASEON_C_INCLUDE_NN_PLATFORM_H_
#define AI_BASEON_C_INCLUDE_NN_PLATFORM_H_

#include <stdint.h>

#include "nn_riscv_caps.h"

#define NN_BACKEND_AUTO 0       /*!< 按目标指令集自动选择。 */
#define NN_BACKEND_PORTABLE 1   /*!< 仅使用标准 C 标量点积。 */
#define NN_BACKEND_ARM_DSP 2    /*!< Arm 双半字乘加。 */
#define NN_BACKEND_NEON 3       /*!< Arm NEON 向量点积。 */
#define NN_BACKEND_AVX2 4       /*!< x86 AVX2 向量点积。 */
#define NN_BACKEND_RVV 5        /*!< RISC-V 标准向量扩展。 */
#define NN_BACKEND_NUCLEI_DSP 6 /*!< 芯来 RV32 DSP 打包乘加。 */

/* 手动选择时需与编译器目标特性一致，不支持的组合在编译期报错。 */
#ifndef NN_BACKEND
#define NN_BACKEND NN_BACKEND_AUTO
#endif /* NN_BACKEND */

/* 置 1 时排除所有向量与打包指令，保留标量实现。 */
#ifndef NN_FORCE_PORTABLE
#define NN_FORCE_PORTABLE 0
#endif /* NN_FORCE_PORTABLE */

#if (NN_BACKEND < NN_BACKEND_AUTO) || (NN_BACKEND > NN_BACKEND_NUCLEI_DSP)
#error "Unsupported integer dot backend"
#endif /* NN_BACKEND */

#if (NN_FORCE_PORTABLE != 0) && (NN_FORCE_PORTABLE != 1)
#error "NN_FORCE_PORTABLE must be 0 or 1"
#endif /* NN_FORCE_PORTABLE */

/* 将 NN_USE_* 设为非零值可指定对应后端，设为零则将该后端排除在自动选择范围外。 */
#if defined(NN_USE_ARM_DSP) && (NN_USE_ARM_DSP != 0)
#define NN_REQUEST_ARM_DSP 1
#else
#define NN_REQUEST_ARM_DSP 0
#endif /* NN_USE_ARM_DSP */

#if defined(NN_USE_NEON) && (NN_USE_NEON != 0)
#define NN_REQUEST_NEON 1
#else
#define NN_REQUEST_NEON 0
#endif /* NN_USE_NEON */

#if defined(NN_USE_AVX2) && (NN_USE_AVX2 != 0)
#define NN_REQUEST_AVX2 1
#else
#define NN_REQUEST_AVX2 0
#endif /* NN_USE_AVX2 */

#if (NN_REQUEST_ARM_DSP + NN_REQUEST_NEON + NN_REQUEST_AVX2) > 1
#error "Select only one integer dot backend"
#endif /* NN_REQUEST_ARM_DSP */

#if NN_FORCE_PORTABLE && (NN_REQUEST_ARM_DSP || NN_REQUEST_NEON || NN_REQUEST_AVX2)
#error "NN_FORCE_PORTABLE conflicts with an enabled NN_USE_* backend switch"
#endif /* NN_FORCE_PORTABLE */

#if NN_FORCE_PORTABLE && (NN_BACKEND != NN_BACKEND_AUTO) && (NN_BACKEND != NN_BACKEND_PORTABLE)
#error "NN_FORCE_PORTABLE conflicts with NN_BACKEND"
#endif /* NN_FORCE_PORTABLE */

#if NN_REQUEST_ARM_DSP && (NN_BACKEND != NN_BACKEND_AUTO) && (NN_BACKEND != NN_BACKEND_ARM_DSP)
#error "NN_USE_ARM_DSP conflicts with NN_BACKEND"
#endif /* NN_REQUEST_ARM_DSP */

#if NN_REQUEST_NEON && (NN_BACKEND != NN_BACKEND_AUTO) && (NN_BACKEND != NN_BACKEND_NEON)
#error "NN_USE_NEON conflicts with NN_BACKEND"
#endif /* NN_REQUEST_NEON */

#if NN_REQUEST_AVX2 && (NN_BACKEND != NN_BACKEND_AUTO) && (NN_BACKEND != NN_BACKEND_AVX2)
#error "NN_USE_AVX2 conflicts with NN_BACKEND"
#endif /* NN_REQUEST_AVX2 */

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define NN_PLATFORM_LITTLE_ENDIAN 1
#else
#define NN_PLATFORM_LITTLE_ENDIAN 0
#endif /* __BYTE_ORDER__ */
#elif defined(__arm__) || defined(__aarch64__)
#if defined(__ARM_BIG_ENDIAN) && (__ARM_BIG_ENDIAN != 0)
#define NN_PLATFORM_LITTLE_ENDIAN 0
#else
#define NN_PLATFORM_LITTLE_ENDIAN 1
#endif /* __ARM_BIG_ENDIAN */
#elif defined(_WIN32)
#define NN_PLATFORM_LITTLE_ENDIAN 1
#else
#define NN_PLATFORM_LITTLE_ENDIAN 0
#endif /* __BYTE_ORDER__ */

/* 工具链可能声明了指令集，却没有随附对应的内建函数头文件。
 * 支持头文件探测时独立检查两套扩展，缺失的那一套回到通用 C。 */
#if defined(__has_include)
#if !__has_include(<arm_neon.h>)
#define NN_ARM_NO_NEON_HEADER 1
#endif
#if !__has_include(<arm_acle.h>)
#define NN_ARM_NO_ACLE_HEADER 1
#endif
#endif

#if !defined(NN_ARM_NO_NEON_HEADER) && NN_PLATFORM_LITTLE_ENDIAN                                   \
    && defined(__ARM_NEON) && (__ARM_NEON != 0)
#define NN_TARGET_HAS_NEON 1
#else
#define NN_TARGET_HAS_NEON 0
#endif /* __ARM_NEON */

/* 部分 Clang 目标会声明 SIMD32 指令集，却没有对应的 ACLE 内建函数。
 * 自动选择时只在编译器也能生成双半字乘加时使用此后端。 */
#if defined(__clang__) && defined(__has_builtin) && defined(__ARM_FEATURE_SIMD32)
#define NN_COMPILER_HAS_SIMD32                                                                     \
    (__has_builtin(__builtin_arm_smlad) && __has_builtin(__builtin_arm_sxtb16))
#else
#define NN_COMPILER_HAS_SIMD32 1
#endif /* __clang__ */

#if !defined(NN_ARM_NO_ACLE_HEADER) && defined(__ARM_FEATURE_DSP) && (__ARM_FEATURE_DSP != 0)      \
    && defined(__ARM_FEATURE_SIMD32)                                                               \
    && (__ARM_FEATURE_SIMD32 != 0) && NN_PLATFORM_LITTLE_ENDIAN && NN_COMPILER_HAS_SIMD32
#define NN_TARGET_HAS_ARM_DSP 1
#else
#define NN_TARGET_HAS_ARM_DSP 0
#endif /* __ARM_FEATURE_DSP */

#if defined(__AVX2__) && (__AVX2__ != 0)
#define NN_TARGET_HAS_AVX2 1
#else
#define NN_TARGET_HAS_AVX2 0
#endif /* __AVX2__ */

#if NN_FORCE_PORTABLE
#define NN_SELECTED_BACKEND NN_BACKEND_PORTABLE
#elif NN_REQUEST_ARM_DSP
#define NN_SELECTED_BACKEND NN_BACKEND_ARM_DSP
#elif NN_REQUEST_NEON
#define NN_SELECTED_BACKEND NN_BACKEND_NEON
#elif NN_REQUEST_AVX2
#define NN_SELECTED_BACKEND NN_BACKEND_AVX2
#elif NN_BACKEND != NN_BACKEND_AUTO
#define NN_SELECTED_BACKEND NN_BACKEND
#elif NN_TARGET_HAS_RVV
#define NN_SELECTED_BACKEND NN_BACKEND_RVV
#elif NN_TARGET_HAS_NUCLEI_DSP
#define NN_SELECTED_BACKEND NN_BACKEND_NUCLEI_DSP
#elif NN_TARGET_HAS_NEON && (!defined(NN_USE_NEON) || (NN_USE_NEON != 0))
#define NN_SELECTED_BACKEND NN_BACKEND_NEON
#elif NN_TARGET_HAS_ARM_DSP && defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')          \
    && (!defined(NN_USE_ARM_DSP) || (NN_USE_ARM_DSP != 0))
#define NN_SELECTED_BACKEND NN_BACKEND_ARM_DSP
#elif NN_TARGET_HAS_AVX2 && (!defined(NN_USE_AVX2) || (NN_USE_AVX2 != 0))
#define NN_SELECTED_BACKEND NN_BACKEND_AVX2
#else
#define NN_SELECTED_BACKEND NN_BACKEND_PORTABLE
#endif /* NN_FORCE_PORTABLE */

#if (NN_SELECTED_BACKEND == NN_BACKEND_ARM_DSP) && !NN_TARGET_HAS_ARM_DSP
#error "ARM_DSP requires little-endian ARM DSP, SIMD32 instructions and ACLE intrinsics"
#endif /* NN_SELECTED_BACKEND */

#if (NN_SELECTED_BACKEND == NN_BACKEND_NEON) && !NN_TARGET_HAS_NEON
#error "NEON requires compiling with ARM Advanced SIMD enabled"
#endif /* NN_SELECTED_BACKEND */

#if (NN_SELECTED_BACKEND == NN_BACKEND_AVX2) && !NN_TARGET_HAS_AVX2
#error "AVX2 requires compiling with AVX2 enabled"
#endif /* NN_SELECTED_BACKEND */

#if (NN_SELECTED_BACKEND == NN_BACKEND_RVV) && !NN_TARGET_HAS_RVV
#error "RVV requires Zve32x or V and the RISC-V vector intrinsic API 0.12 or newer"
#endif /* NN_SELECTED_BACKEND */

#if (NN_SELECTED_BACKEND == NN_BACKEND_NUCLEI_DSP) && !NN_TARGET_HAS_NUCLEI_DSP
#error "NUCLEI_DSP requires RV32 Xxldsp and rvp_intrinsic.h"
#endif /* NN_SELECTED_BACKEND */

#if (NN_SELECTED_BACKEND == NN_BACKEND_ARM_DSP) && defined(NN_USE_ARM_DSP) && (NN_USE_ARM_DSP == 0)
#error "NN_USE_ARM_DSP=0 conflicts with NN_BACKEND=ARM_DSP"
#endif /* NN_SELECTED_BACKEND */

#if (NN_SELECTED_BACKEND == NN_BACKEND_NEON) && defined(NN_USE_NEON) && (NN_USE_NEON == 0)
#error "NN_USE_NEON=0 conflicts with NN_BACKEND=NEON"
#endif /* NN_SELECTED_BACKEND */

#if (NN_SELECTED_BACKEND == NN_BACKEND_AVX2) && defined(NN_USE_AVX2) && (NN_USE_AVX2 == 0)
#error "NN_USE_AVX2=0 conflicts with NN_BACKEND=AVX2"
#endif /* NN_SELECTED_BACKEND */

/* 以下能力宏均由最终选中的后端推导，供各内核裁剪无关实现。 */
#define NN_HAS_ARM_DSP (NN_SELECTED_BACKEND == NN_BACKEND_ARM_DSP)
#define NN_HAS_NEON (NN_SELECTED_BACKEND == NN_BACKEND_NEON)
#define NN_HAS_AVX2 (NN_SELECTED_BACKEND == NN_BACKEND_AVX2)
#define NN_HAS_RVV (NN_SELECTED_BACKEND == NN_BACKEND_RVV)
#define NN_HAS_NUCLEI_DSP (NN_SELECTED_BACKEND == NN_BACKEND_NUCLEI_DSP)
#define NN_HAS_VECTOR_DOT                                                                          \
    (NN_HAS_ARM_DSP || NN_HAS_NEON || NN_HAS_AVX2 || NN_HAS_RVV || NN_HAS_NUCLEI_DSP)

/** @brief 整数点积实现的稳定标识，对应编译时选择的后端。 */
typedef enum nn_backend {
    NN_BACKEND_ID_PORTABLE = NN_BACKEND_PORTABLE,    /*!< 通用标量实现。 */
    NN_BACKEND_ID_ARM_DSP = NN_BACKEND_ARM_DSP,      /*!< Arm 双半字 DSP 指令。 */
    NN_BACKEND_ID_NEON = NN_BACKEND_NEON,            /*!< Arm NEON 向量指令。 */
    NN_BACKEND_ID_AVX2 = NN_BACKEND_AVX2,            /*!< x86 AVX2 向量指令。 */
    NN_BACKEND_ID_RVV = NN_BACKEND_RVV,              /*!< RISC-V 向量扩展。 */
    NN_BACKEND_ID_NUCLEI_DSP = NN_BACKEND_NUCLEI_DSP /*!< 芯来 RISC-V DSP 扩展。 */
} nn_backend_t;

/** @brief 本次编译的只读目标信息，字符串与库的生命周期相同。 */
typedef struct nn_platform_info {
    const char *backend_name;           /*!< 整数点积后端名称，字符串具有静态存储期。 */
    const char *architecture_name;      /*!< 目标架构名称，字符串具有静态存储期。 */
    nn_backend_t backend;               /*!< 实际选中的整数点积后端。 */
    uint32_t integer_vector_bits;       /*!< 位宽。RVV 为编译目标最小位宽，标量为 0。 */
    uint32_t required_buffer_alignment; /*!< INT8 操作数数组的对齐要求，单位为字节。 */
} nn_platform_info_t;

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/* 查询编译目标及整数点积后端 */
nn_backend_t nn_get_backend(void);
const char *nn_get_backend_name(void);
const nn_platform_info_t *nn_get_platform_info(void);

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* AI_BASEON_C_INCLUDE_NN_PLATFORM_H_ */
