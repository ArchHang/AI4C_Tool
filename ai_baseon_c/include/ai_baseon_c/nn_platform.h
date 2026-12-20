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

#define NN_BACKEND_AUTO 0
#define NN_BACKEND_PORTABLE 1
#define NN_BACKEND_ARM_DSP 2
#define NN_BACKEND_NEON 3
#define NN_BACKEND_AVX2 4
#define NN_BACKEND_RVV 5
#define NN_BACKEND_NUCLEI_DSP 6

#ifndef NN_BACKEND
#define NN_BACKEND NN_BACKEND_AUTO
#endif

#ifndef NN_FORCE_PORTABLE
#define NN_FORCE_PORTABLE 0
#endif

#if (NN_BACKEND < NN_BACKEND_AUTO) || (NN_BACKEND > NN_BACKEND_NUCLEI_DSP)
#error "Unsupported integer dot backend"
#endif
#if (NN_FORCE_PORTABLE != 0) && (NN_FORCE_PORTABLE != 1)
#error "NN_FORCE_PORTABLE must be 0 or 1"
#endif

/* 将 NN_USE_* 设为非零值可指定对应后端，设为零则将该后端排除在自动选择范围外。 */
#if defined(NN_USE_ARM_DSP) && (NN_USE_ARM_DSP != 0)
#define NN_REQUEST_ARM_DSP 1
#else
#define NN_REQUEST_ARM_DSP 0
#endif
#if defined(NN_USE_NEON) && (NN_USE_NEON != 0)
#define NN_REQUEST_NEON 1
#else
#define NN_REQUEST_NEON 0
#endif
#if defined(NN_USE_AVX2) && (NN_USE_AVX2 != 0)
#define NN_REQUEST_AVX2 1
#else
#define NN_REQUEST_AVX2 0
#endif

#if (NN_REQUEST_ARM_DSP + NN_REQUEST_NEON + NN_REQUEST_AVX2) > 1
#error "Select only one integer dot backend"
#endif
#if NN_FORCE_PORTABLE && (NN_REQUEST_ARM_DSP || NN_REQUEST_NEON || NN_REQUEST_AVX2)
#error "NN_FORCE_PORTABLE conflicts with an enabled NN_USE_* backend switch"
#endif
#if NN_FORCE_PORTABLE && (NN_BACKEND != NN_BACKEND_AUTO) && (NN_BACKEND != NN_BACKEND_PORTABLE)
#error "NN_FORCE_PORTABLE conflicts with NN_BACKEND"
#endif
#if NN_REQUEST_ARM_DSP && (NN_BACKEND != NN_BACKEND_AUTO) && (NN_BACKEND != NN_BACKEND_ARM_DSP)
#error "NN_USE_ARM_DSP conflicts with NN_BACKEND"
#endif
#if NN_REQUEST_NEON && (NN_BACKEND != NN_BACKEND_AUTO) && (NN_BACKEND != NN_BACKEND_NEON)
#error "NN_USE_NEON conflicts with NN_BACKEND"
#endif
#if NN_REQUEST_AVX2 && (NN_BACKEND != NN_BACKEND_AUTO) && (NN_BACKEND != NN_BACKEND_AVX2)
#error "NN_USE_AVX2 conflicts with NN_BACKEND"
#endif

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define NN_PLATFORM_LITTLE_ENDIAN 1
#else
#define NN_PLATFORM_LITTLE_ENDIAN 0
#endif
#elif defined(__arm__) || defined(__aarch64__)
#if defined(__ARM_BIG_ENDIAN) && (__ARM_BIG_ENDIAN != 0)
#define NN_PLATFORM_LITTLE_ENDIAN 0
#else
#define NN_PLATFORM_LITTLE_ENDIAN 1
#endif
#elif defined(_WIN32)
#define NN_PLATFORM_LITTLE_ENDIAN 1
#else
#define NN_PLATFORM_LITTLE_ENDIAN 0
#endif

#if defined(__ARM_NEON) && (__ARM_NEON != 0)
#define NN_TARGET_HAS_NEON 1
#else
#define NN_TARGET_HAS_NEON 0
#endif
#if defined(__ARM_FEATURE_DSP) && (__ARM_FEATURE_DSP != 0) && defined(__ARM_FEATURE_SIMD32)        \
    && (__ARM_FEATURE_SIMD32 != 0) && NN_PLATFORM_LITTLE_ENDIAN
#define NN_TARGET_HAS_ARM_DSP 1
#else
#define NN_TARGET_HAS_ARM_DSP 0
#endif
#if defined(__AVX2__) && (__AVX2__ != 0)
#define NN_TARGET_HAS_AVX2 1
#else
#define NN_TARGET_HAS_AVX2 0
#endif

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
#endif

#if (NN_SELECTED_BACKEND == NN_BACKEND_ARM_DSP) && !NN_TARGET_HAS_ARM_DSP
#error "ARM_DSP requires little-endian ARM DSP and SIMD32 target instructions"
#endif
#if (NN_SELECTED_BACKEND == NN_BACKEND_NEON) && !NN_TARGET_HAS_NEON
#error "NEON requires compiling with ARM Advanced SIMD enabled"
#endif
#if (NN_SELECTED_BACKEND == NN_BACKEND_AVX2) && !NN_TARGET_HAS_AVX2
#error "AVX2 requires compiling with AVX2 enabled"
#endif
#if (NN_SELECTED_BACKEND == NN_BACKEND_RVV) && !NN_TARGET_HAS_RVV
#error "RVV requires Zve32x or V and the RISC-V vector intrinsic API 0.12 or newer"
#endif
#if (NN_SELECTED_BACKEND == NN_BACKEND_NUCLEI_DSP) && !NN_TARGET_HAS_NUCLEI_DSP
#error "NUCLEI_DSP requires RV32 Xxldsp and rvp_intrinsic.h"
#endif
#if (NN_SELECTED_BACKEND == NN_BACKEND_ARM_DSP) && defined(NN_USE_ARM_DSP) && (NN_USE_ARM_DSP == 0)
#error "NN_USE_ARM_DSP=0 conflicts with NN_BACKEND=ARM_DSP"
#endif
#if (NN_SELECTED_BACKEND == NN_BACKEND_NEON) && defined(NN_USE_NEON) && (NN_USE_NEON == 0)
#error "NN_USE_NEON=0 conflicts with NN_BACKEND=NEON"
#endif
#if (NN_SELECTED_BACKEND == NN_BACKEND_AVX2) && defined(NN_USE_AVX2) && (NN_USE_AVX2 == 0)
#error "NN_USE_AVX2=0 conflicts with NN_BACKEND=AVX2"
#endif

#define NN_HAS_ARM_DSP (NN_SELECTED_BACKEND == NN_BACKEND_ARM_DSP)
#define NN_HAS_NEON (NN_SELECTED_BACKEND == NN_BACKEND_NEON)
#define NN_HAS_AVX2 (NN_SELECTED_BACKEND == NN_BACKEND_AVX2)
#define NN_HAS_RVV (NN_SELECTED_BACKEND == NN_BACKEND_RVV)
#define NN_HAS_NUCLEI_DSP (NN_SELECTED_BACKEND == NN_BACKEND_NUCLEI_DSP)
#define NN_HAS_VECTOR_DOT                                                                          \
    (NN_HAS_ARM_DSP || NN_HAS_NEON || NN_HAS_AVX2 || NN_HAS_RVV || NN_HAS_NUCLEI_DSP)

typedef enum nn_backend {
    NN_BACKEND_ID_PORTABLE = NN_BACKEND_PORTABLE,
    NN_BACKEND_ID_ARM_DSP = NN_BACKEND_ARM_DSP,
    NN_BACKEND_ID_NEON = NN_BACKEND_NEON,
    NN_BACKEND_ID_AVX2 = NN_BACKEND_AVX2,
    NN_BACKEND_ID_RVV = NN_BACKEND_RVV,
    NN_BACKEND_ID_NUCLEI_DSP = NN_BACKEND_NUCLEI_DSP
} nn_backend_t;

typedef struct nn_platform_info {
    const char *backend_name;      /**< 整数点积后端名称，字符串具有静态存储期。 */
    const char *architecture_name; /**< 目标架构名称，字符串具有静态存储期。 */
    nn_backend_t backend;
    uint32_t integer_vector_bits;       /**< 位宽。RVV 为编译目标最小位宽，标量为 0。 */
    uint32_t required_buffer_alignment; /**< INT8 操作数数组的对齐要求，单位为字节。 */
} nn_platform_info_t;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 查询本次编译实际选用的整数点积后端。
 * @return 具体的后端编号。即使编译时启用自动选择，也会返回实际后端。
 */
nn_backend_t nn_get_backend(void);

/**
 * @brief 查询 nn_get_backend() 所对应的后端名称。
 * @return 以空字符结尾的只读字符串，由库持有，程序运行期间始终有效。
 */
const char *nn_get_backend_name(void);

/**
 * @brief 查询编译目标、计算后端和 INT8 数组的对齐要求。
 * @return 指向共享只读描述符的非空指针，程序运行期间始终有效。
 */
const nn_platform_info_t *nn_get_platform_info(void);

#ifdef __cplusplus
}
#endif

#endif
