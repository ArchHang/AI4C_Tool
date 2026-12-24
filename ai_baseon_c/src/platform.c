/**
 * @file platform.c
 * @brief 查询本次编译选用的计算后端和目标架构。
 */

#include "ai_baseon_c/nn_platform.h"

/* 架构和后端分别记录。同一颗 Cortex-M4 既可以启用 DSP，也可以编译为通用 C。 */
#if NN_HAS_ARM_DSP
#define NN_PLATFORM_BACKEND_NAME "arm_dsp"
#define NN_PLATFORM_VECTOR_BITS 32u
#elif NN_HAS_NEON
#define NN_PLATFORM_BACKEND_NAME "neon"
#define NN_PLATFORM_VECTOR_BITS 128u
#elif NN_HAS_AVX2
#define NN_PLATFORM_BACKEND_NAME "avx2"
#define NN_PLATFORM_VECTOR_BITS 256u
#elif NN_HAS_RVV
#define NN_PLATFORM_BACKEND_NAME "rvv"
#define NN_PLATFORM_VECTOR_BITS __riscv_v_min_vlen
#elif NN_HAS_NUCLEI_DSP
#define NN_PLATFORM_BACKEND_NAME "nuclei_dsp"
#define NN_PLATFORM_VECTOR_BITS 32u
#else
#define NN_PLATFORM_BACKEND_NAME "portable"
#define NN_PLATFORM_VECTOR_BITS 0u
#endif /* NN_HAS_ARM_DSP */

#if defined(__riscv) && __riscv_xlen == 32
#define NN_PLATFORM_ARCHITECTURE_NAME "riscv32"
#elif defined(__riscv) && __riscv_xlen == 64
#define NN_PLATFORM_ARCHITECTURE_NAME "riscv64"
#elif defined(__aarch64__) || defined(_M_ARM64)
#define NN_PLATFORM_ARCHITECTURE_NAME "aarch64"
#elif defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')
#if defined(__ARM_ARCH_7EM__)
#define NN_PLATFORM_ARCHITECTURE_NAME "armv7e-m"
#else
#define NN_PLATFORM_ARCHITECTURE_NAME "arm-m-profile"
#endif /* __ARM_ARCH_7EM__ */
#elif defined(__arm__) || defined(_M_ARM)
#define NN_PLATFORM_ARCHITECTURE_NAME "aarch32"
#elif defined(__x86_64__) || defined(_M_X64)
#define NN_PLATFORM_ARCHITECTURE_NAME "x86_64"
#elif defined(__i386__) || defined(_M_IX86)
#define NN_PLATFORM_ARCHITECTURE_NAME "x86"
#else
#define NN_PLATFORM_ARCHITECTURE_NAME "generic"
#endif /* __riscv */

/* 编译时生成，所有调用共享同一份只读描述符。 */
static const nn_platform_info_t nn_platform_info = {
    .backend_name = NN_PLATFORM_BACKEND_NAME,
    .architecture_name = NN_PLATFORM_ARCHITECTURE_NAME,
    .backend = (nn_backend_t)NN_SELECTED_BACKEND,
    .integer_vector_bits = NN_PLATFORM_VECTOR_BITS,
    /* 这里只描述 INT8 操作数。浮点数组和工作区仍须满足各自接口的对齐要求。 */
    .required_buffer_alignment = 1u,
};

/* 公开接口 · 查询编译目标及整数点积后端 */

/**
 * @brief 查询本次编译实际选用的整数点积后端。
 * @return 具体的后端编号。即使编译时启用自动选择，也会返回实际后端。
 */
nn_backend_t nn_get_backend(void)
{
    return nn_platform_info.backend;
}

/**
 * @brief 查询 nn_get_backend() 所对应的后端名称。
 * @return 以空字符结尾的只读字符串，由库持有，程序运行期间始终有效。
 */
const char *nn_get_backend_name(void)
{
    return nn_platform_info.backend_name;
}

/**
 * @brief 查询编译目标、计算后端和 INT8 数组的对齐要求。
 * @return 指向共享只读描述符的非空指针，程序运行期间始终有效。
 */
const nn_platform_info_t *nn_get_platform_info(void)
{
    return &nn_platform_info;
}
