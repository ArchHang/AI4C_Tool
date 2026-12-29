/**
 * @file graph_dot.h
 * @brief 量化点积。按目标能力选择指令，尾部无需补零或额外对齐。
 * 规划阶段按最大项数检查累加器。导出时再按最终权重核验部分和及双乘积边界。
 */

#ifndef AI4C_GRAPH_DOT_H_
#define AI4C_GRAPH_DOT_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef GRAPH_USE_RVV
#define GRAPH_USE_RVV 0
#endif
#ifndef GRAPH_USE_NUCLEI
#define GRAPH_USE_NUCLEI 0
#endif

/* 只有自动目标的 INT8 包会携带 AVX2 实现。编译器未开启扩展时仍为普通 C。 */
#if defined(GRAPH_AVX2_AVAILABLE) && defined(__AVX2__) && __AVX2__                                 \
    && (!defined(NN_FORCE_PORTABLE) || !NN_FORCE_PORTABLE)                                         \
    && (!defined(NN_FORCE_SCALAR) || !NN_FORCE_SCALAR)                                             \
    && (!defined(NN_BACKEND) || NN_BACKEND == 0 || NN_BACKEND == 4)                                \
    && (!defined(NN_HAS_AVX2) || NN_HAS_AVX2) && (!defined(NN_USE_AVX2) || NN_USE_AVX2)            \
    && (!defined(NN_GRAPH_USE_AVX2) || NN_GRAPH_USE_AVX2)
#define GRAPH_USE_AVX2 1
#else
#define GRAPH_USE_AVX2 0
#endif

#include "graph_arm.h"

/* 整数图按编码位宽确定窗口大小，纯浮点图不引入这些分块开关。 */
#if GRAPH_ARM_NEON
#define GRAPH_USE_NEON 1
#else
#define GRAPH_USE_NEON 0
#endif
#if GRAPH_ARM_DSP
#define GRAPH_USE_ARM_DSP 1
#else
#define GRAPH_USE_ARM_DSP 0
#endif

#if GRAPH_USE_NEON && defined(GRAPH_NEON_CANDIDATE) && !GRAPH_INT16 && !defined(__OPTIMIZE_SIZE__) \
    && (!defined(NN_GRAPH_NEON_TUNE) || NN_GRAPH_NEON_TUNE)
#define GRAPH_NEON_FAST 1
#endif

/* 按字节拼接的窗口仅限小端。AArch32 和 AArch64 共用基础 NEON 指令。 */
#if defined(GRAPH_NEON_FAST) && defined(__BYTE_ORDER__)                                           \
    && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define GRAPH_NEON_WINDOWS 1
#if defined(__aarch64__)
#define GRAPH_NEON_A64 1
#endif
#endif

/* 让 Arm Compiler 在短图上同时看到卷积参数和窗口边界。只在已启用 DSP 的
 * 速度优化构建中使用。其他工具链、尺寸优化和手动关闭窗口时保留原有调度。 */
#if defined(GRAPH_COMPACT_Q28) && GRAPH_USE_ARM_DSP && defined(__ARM_ARCH_7EM__)                   \
    && defined(__ARMCOMPILER_VERSION) && defined(__clang__) && defined(__OPTIMIZE__)               \
    && !defined(__OPTIMIZE_SIZE__) && (!defined(NN_GRAPH_USE_WINDOW) || NN_GRAPH_USE_WINDOW)       \
    && (!defined(NN_GRAPH_INLINE_Q28) || NN_GRAPH_INLINE_Q28)
#define GRAPH_INLINE_Q28 1
#define GRAPH_Q28_INLINE inline __attribute__((always_inline))
#else
#define GRAPH_INLINE_Q28 0
#define GRAPH_Q28_INLINE inline
#endif

/* 目标自身声明点积扩展后才允许生成 SDOT。普通 NEON 内核不依赖此指令。 */
#if GRAPH_USE_NEON && defined(__ARM_FEATURE_DOTPROD) && __ARM_FEATURE_DOTPROD                      \
    && (!defined(NN_USE_DOTPROD) || NN_USE_DOTPROD)                                                \
    && (!defined(NN_GRAPH_USE_DOTPROD) || NN_GRAPH_USE_DOTPROD)
#define GRAPH_USE_DOTPROD 1
#else
#define GRAPH_USE_DOTPROD 0
#endif

/* 主机对照仍使用标量，验证与板上相同的分块、尾部和地址。 */
#if GRAPH_ARM_ALLOWED && defined(NN_GRAPH_PACKED_REFERENCE) && NN_GRAPH_PACKED_REFERENCE
#define GRAPH_PACK_REFERENCE 1
#else
#define GRAPH_PACK_REFERENCE 0
#endif

#define GRAPH_PACK_WINDOW (GRAPH_USE_ARM_DSP || GRAPH_PACK_REFERENCE)

/* 只替换标量 INT8 窗口。向量、打包对照和虚拟上采样各有自己的读数边界。 */
#if !GRAPH_INT16 && !GRAPH_PACK_WINDOW && !GRAPH_USE_NEON && !GRAPH_USE_RVV \
    && !GRAPH_USE_NUCLEI && !GRAPH_USE_AVX2 && !GRAPH_RESIZE_WINDOW
#define GRAPH_SCALAR_INT8 1
#if defined(GRAPH_SCALAR_EDGES) && !defined(__OPTIMIZE_SIZE__) \
    && (!defined(NN_GRAPH_USE_WINDOW) || NN_GRAPH_USE_WINDOW) \
    && (!defined(NN_GRAPH_USE_Q28_TILES) || NN_GRAPH_USE_Q28_TILES)
#define GRAPH_SCALAR_WINDOW 1
#endif
#endif

/* 每层的配置都是常量。限制大内核被复制到每个调用点，保留内层点积的内联机会。 */
#if defined(GRAPH_ARM_SITES) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#define GRAPH_SHARED_CONV __attribute__((noinline, noclone))
#elif defined(GRAPH_ARM_SITES) && defined(__clang__)
#define GRAPH_SHARED_CONV __attribute__((noinline))
#else
#define GRAPH_SHARED_CONV
#endif

/* 调度提示不授予指令能力。工程显式值（含 0）优先，其次为 CMSIS。
 * 在未提供型号的 Armv7E-M 速度构建中，用双精度配置选择 M7 的访存和展开策略。
 * 单精度无法区分 M4 与 M7，其他架构和关闭 DSP 的工程也保留通用调度。 */
#ifndef NN_GRAPH_M_CORE
#if defined(__CORTEX_M)
#if __CORTEX_M == 4 || __CORTEX_M == 7
#define NN_GRAPH_M_CORE __CORTEX_M
#else
#define NN_GRAPH_M_CORE 0
#endif
#elif GRAPH_USE_ARM_DSP && defined(__ARM_ARCH_7EM__) && defined(__ARM_FP) && (__ARM_FP & 8)        \
    && !defined(__OPTIMIZE_SIZE__)
#define NN_GRAPH_M_CORE 7
#else
#define NN_GRAPH_M_CORE 0
#endif
#endif

#if NN_GRAPH_M_CORE != 0 && NN_GRAPH_M_CORE != 4 && NN_GRAPH_M_CORE != 7
#error "NN_GRAPH_M_CORE must be 0, 4 or 7"
#endif

#if defined(GRAPH_ARM_SITES) || defined(GRAPH_CHANNEL_GATES) || defined(GRAPH_DYNAMIC_NEON)       \
    || defined(GRAPH_DYNAMIC_DSP) || defined(GRAPH_M7_GATE) || defined(GRAPH_DYNAMIC_ROWS)         \
    || defined(GRAPH_M7_TRANSPOSE) || defined(GRAPH_M7_STEM)                                      \
    || (defined(GRAPH_RECURRENT_PAIR) && GRAPH_RECURRENT_PAIR)
#ifndef NN_GRAPH_SPECIALIZE
#define NN_GRAPH_SPECIALIZE 1
#endif
#if NN_GRAPH_SPECIALIZE != 0 && NN_GRAPH_SPECIALIZE != 1
#error "NN_GRAPH_SPECIALIZE must be 0 or 1"
#endif
#if NN_GRAPH_SPECIALIZE && !defined(__OPTIMIZE_SIZE__)
#if defined(GRAPH_NEON_A64)
#define GRAPH_SPECIAL_A64 1
#endif
#if GRAPH_USE_ARM_DSP && defined(__ARM_ARCH_7EM__)
#define GRAPH_SPECIAL_M7 (NN_GRAPH_M_CORE == 7)
#endif
#endif
#endif

/* 严格预处理器也必须能编译未启用特化的图。 */
#ifndef GRAPH_SPECIAL_A64
#define GRAPH_SPECIAL_A64 0
#endif
#ifndef GRAPH_SPECIAL_M7
#define GRAPH_SPECIAL_M7 0
#endif

/* 小型堆叠循环层的输入宽度在调用点已知。只在 GCC 速度构建中展开调用，
 * 让两行权重共用一次输入扩展，避免在每个门内重新判断点积尾部。 */
#if defined(GRAPH_COMPACT_DIRECTIONS) && NN_GRAPH_M_CORE != 0                                      \
    && (GRAPH_USE_ARM_DSP || GRAPH_ARM_M_FPU) && defined(__GNUC__) && !defined(__clang__)          \
    && defined(__OPTIMIZE__) && !defined(__OPTIMIZE_SIZE__)                                        \
    && (!defined(NN_GRAPH_INLINE_RECURRENT) || NN_GRAPH_INLINE_RECURRENT)
#define GRAPH_INLINE_DIRECTIONS 1
#else
#define GRAPH_INLINE_DIRECTIONS 0
#endif

/* M7 的短向量优先展开单行。显式启用双行时仍保留最小宽度要求。 */
#if !defined(NN_GRAPH_DUAL_ROW) && NN_GRAPH_M_CORE == 7
#define GRAPH_S16_PAIR_MIN 96
#else
#define GRAPH_S16_PAIR_MIN 32
#endif

/* M7 的混合图在导出时为每层选用单行或双行。显式指定双行开关时，
 * 省略逐层提示，让同一模型能对照测试固定策略和自动策略。 */
#ifndef NN_GRAPH_DUAL_ROW
#if (defined(GRAPH_M7_DENSE_PAIR) || defined(GRAPH_M7_MIXED_PAIR)) && NN_GRAPH_M_CORE == 7         \
    && GRAPH_USE_ARM_DSP && defined(__GNUC__) && !defined(__clang__) && defined(__OPTIMIZE__)      \
    && !defined(__OPTIMIZE_SIZE__)
#if defined(GRAPH_M7_MIXED_PAIR)
#define GRAPH_DENSE_DISPATCH 1
#endif
#define NN_GRAPH_DUAL_ROW 1
#else
#define NN_GRAPH_DUAL_ROW                                                                          \
    (GRAPH_USE_NEON || GRAPH_PACK_REFERENCE || NN_GRAPH_M_CORE == 4 || GRAPH_USE_NUCLEI            \
     || GRAPH_USE_RVV || GRAPH_USE_AVX2 || GRAPH_INLINE_DIRECTIONS                                 \
     || (GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 0) || (GRAPH_INT16 && NN_GRAPH_M_CORE == 7))
#endif
#endif
#if NN_GRAPH_DUAL_ROW != 0 && NN_GRAPH_DUAL_ROW != 1
#error "NN_GRAPH_DUAL_ROW must be 0 or 1"
#endif

#define GRAPH_USE_DUAL_ROW                                                                         \
    ((GRAPH_PACK_WINDOW || GRAPH_USE_NEON || GRAPH_USE_RVV || GRAPH_USE_NUCLEI || GRAPH_USE_AVX2)  \
     && NN_GRAPH_DUAL_ROW)

#ifndef NN_GRAPH_DSP_POINTWISE
#define NN_GRAPH_DSP_POINTWISE 1
#endif
#if NN_GRAPH_DSP_POINTWISE != 0 && NN_GRAPH_DSP_POINTWISE != 1
#error "NN_GRAPH_DSP_POINTWISE must be 0 or 1"
#endif
#define GRAPH_DSP_POINTWISE                                                                        \
    (GRAPH_USE_ARM_DSP && !GRAPH_INT16 && NN_GRAPH_DSP_POINTWISE && GRAPH_HAS_POINTWISE)

#if GRAPH_INT16
#if GRAPH_USE_ARM_DSP
/* 两个半字组成一个寄存器。严格对齐的目标只对半字做直接访问。 */
static inline int16x2_t graph_load_pair(const int16_t *source)
{
#if defined(__ARM_FEATURE_UNALIGNED) && __ARM_FEATURE_UNALIGNED
    int16x2_t pair;

    memcpy(&pair, source, sizeof(pair));

    return pair;
#else
    const uint32_t low = (uint16_t)source[0];
    const uint32_t high = (uint32_t)(uint16_t)source[1] << 16;

    return (int16x2_t)(low | high);
#endif
}
#endif

/* 满幅输入只需三项就可能超出 int32_t，先扩展再做跨项累加。 */
static inline int64_t graph_dot_s16(const int16_t *input, const int16_t *weights, size_t count)
{
    int64_t sum = 0;
    size_t i = 0;

#if GRAPH_USE_RVV && defined(__riscv_v_elen) && __riscv_v_elen >= 64
    const vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);

    while (i < count) {
        const size_t vl = __riscv_vsetvl_e16m1(count - i);
        const vint16m1_t x = __riscv_vle16_v_i16m1(input + i, vl);
        const vint16m1_t w = __riscv_vle16_v_i16m1(weights + i, vl);
        const vint32m2_t product = __riscv_vwmul_vv_i32m2(x, w, vl);
        const vint64m1_t part = __riscv_vwredsum_vs_i32m2_i64m1(product, zero, vl);

        sum += __riscv_vmv_x_s_i64m1_i64(part);
        i += vl;
    }
#elif GRAPH_USE_NEON
    int64x2_t lanes = vdupq_n_s64(0);
    /* 以完整向量的结束位置为界，避免优化器对无符号剩余长度作回绕推断。 */
    const size_t end4 = count - count % 4u;

#if !defined(__OPTIMIZE_SIZE__)
    /* 高低半向量各自累加，INT16 的两个满幅乘积不能先在 INT32 中相加。 */
    int64x2_t high = lanes;
    const size_t end8 = count - count % 8u;

    for (; i < end8; i += 8u) {
        const int16x8_t x = vld1q_s16(input + i);
        const int16x8_t w = vld1q_s16(weights + i);

        lanes = vpadalq_s32(lanes, vmull_s16(vget_low_s16(x), vget_low_s16(w)));
        high = vpadalq_s32(high, vmull_s16(vget_high_s16(x), vget_high_s16(w)));
    }

    lanes = vaddq_s64(lanes, high);
#endif
    for (; i < end4; i += 4u) {
        const int32x4_t product = vmull_s16(vld1_s16(input + i), vld1_s16(weights + i));

        lanes = vpadalq_s32(lanes, product);
    }

    sum = vgetq_lane_s64(lanes, 0) + vgetq_lane_s64(lanes, 1);
#elif GRAPH_USE_ARM_DSP
#if !defined(__OPTIMIZE_SIZE__)
    /* 一次读取八个半字，四条双乘加共用一个 64 位累加器。 */
    for (; count - i >= 8u; i += 8u) {
        sum = __smlald(graph_load_pair(input + i), graph_load_pair(weights + i), sum);
        sum = __smlald(graph_load_pair(input + i + 2), graph_load_pair(weights + i + 2), sum);
        sum = __smlald(graph_load_pair(input + i + 4), graph_load_pair(weights + i + 4), sum);
        sum = __smlald(graph_load_pair(input + i + 6), graph_load_pair(weights + i + 6), sum);
    }

#endif
    for (; count - i >= 2u; i += 2u) {
        sum = __smlald(graph_load_pair(input + i), graph_load_pair(weights + i), sum);
    }

#endif
    for (; i < count; i++) {
        sum += (int32_t)input[i] * weights[i];
    }

    return sum;
}

#define graph_dot_codes graph_dot_s16

#if GRAPH_USE_NEON && GRAPH_LINEAR && !defined(__OPTIMIZE_SIZE__)                                  \
    && NN_GRAPH_DUAL_ROW && GRAPH_S16_PAIR_WIDTH >= GRAPH_S16_PAIR_MIN
#define GRAPH_S16_PAIR 1

/* 两行权重共用连续八个输入。分别宽化低半与高半，避免满幅乘积相加溢出。 */
static inline void graph_dense_pair(const int16_t *input, const int16_t *weights, int32_t size,
                                    int64_t sums[2])
{
    const int16_t *next = weights + size;
    int64x2_t a = vdupq_n_s64(0);
    int64x2_t b = vdupq_n_s64(0);
    int64x2_t c = vdupq_n_s64(0);
    int64x2_t d = vdupq_n_s64(0);
    const int32_t end8 = size - size % 8;
    int32_t i = 0;

    for (; i < end8; i += 8) {
        const int16x8_t x = vld1q_s16(input + i);
        const int16x8_t u = vld1q_s16(weights + i);
        const int16x8_t v = vld1q_s16(next + i);

        a = vpadalq_s32(a, vmull_s16(vget_low_s16(x), vget_low_s16(u)));
        b = vpadalq_s32(b, graph_mull_hi_s16(x, u));
        c = vpadalq_s32(c, vmull_s16(vget_low_s16(x), vget_low_s16(v)));
        d = vpadalq_s32(d, graph_mull_hi_s16(x, v));
    }

    /* 导出器允许四的倍数。剩下的四项也先宽乘，再成对累加到 64 位。 */
    if (size - i >= 4) {
        const int16x4_t x = vld1_s16(input + i);

        a = vpadalq_s32(a, vmull_s16(x, vld1_s16(weights + i)));
        c = vpadalq_s32(c, vmull_s16(x, vld1_s16(next + i)));
        i += 4;
    }

    a = vaddq_s64(a, b);
    c = vaddq_s64(c, d);
    sums[0] = vgetq_lane_s64(a, 0) + vgetq_lane_s64(a, 1);
    sums[1] = vgetq_lane_s64(c, 0) + vgetq_lane_s64(c, 1);

    for (; i < size; i++) {
        sums[0] += (int32_t)input[i] * weights[i];
        sums[1] += (int32_t)input[i] * next[i];
    }
}
#elif GRAPH_USE_ARM_DSP && GRAPH_LINEAR && !defined(__OPTIMIZE_SIZE__) && NN_GRAPH_DUAL_ROW       \
    && GRAPH_S16_PAIR_WIDTH >= GRAPH_S16_PAIR_MIN
#define GRAPH_S16_PAIR 1

/* 同一输入半字对依次参与两个输出，保持两个独立的 64 位累加值。 */
static inline void graph_dense_pair(const int16_t *input, const int16_t *weights, int32_t size,
                                    int64_t sums[2])
{
    const int16_t *next = weights + size;
    int64_t a = 0;
    int64_t b = 0;
    int32_t i = 0;

    for (; size - i >= 4; i += 4) {
        const int16x2_t first = graph_load_pair(input + i);
        const int16x2_t second = graph_load_pair(input + i + 2);

        a = __smlald(first, graph_load_pair(weights + i), a);
        b = __smlald(first, graph_load_pair(next + i), b);
        a = __smlald(second, graph_load_pair(weights + i + 2), a);
        b = __smlald(second, graph_load_pair(next + i + 2), b);
    }

    for (; i < size; i++) {
        a += (int32_t)input[i] * weights[i];
        b += (int32_t)input[i] * next[i];
    }

    sums[0] = a;
    sums[1] = b;
}
#endif
#else
#define graph_dot_codes graph_dot_s8

#if GRAPH_USE_ARM_DSP
/* 保持严格别名安全。严格对齐配置直接拼接四个字节，避免在内层调用 memcpy。 */
static inline uint32_t graph_load_four(const int8_t *source)
{
#if defined(__ARM_FEATURE_UNALIGNED) && __ARM_FEATURE_UNALIGNED
    uint32_t word;

    (void)memcpy(&word, source, sizeof(word));

    return word;
#else
    const unsigned char *p = (const unsigned char *)source;

    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
#endif
}

/* 旋转和奇数字节符号扩展合为一条指令。只读写寄存器，不修改标志位。
 * M7 仅对 GCC 的 INT8 循环网络约束指令生成。卷积和混合精度保留 ACLE 调度自由度。 */
static inline int16x2_t graph_extend_odd(uint32_t word)
{
#if defined(__ARM_ARCH_7EM__) && !defined(__OPTIMIZE_SIZE__)                                       \
    && (NN_GRAPH_M_CORE == 4                                                                       \
        || (NN_GRAPH_M_CORE == 7 && GRAPH_RECURRENT_S8 && !GRAPH_CONV && !defined(GRAPH_MIXED)     \
            && defined(__GNUC__) && !defined(__clang__) && defined(__OPTIMIZE__)))
    int16x2_t pair;

    __asm__ __volatile__("sxtb16 %[pair], %[word], ror #8" : [pair] "=r"(pair) : [word] "r"(word));

    return pair;
#else
    return __sxtb16((int8x4_t)(word >> 8));
#endif
}
#endif

#if defined(GRAPH_DOT_PAIR_SAFE) && defined(GRAPH_NEON_A64) && !GRAPH_USE_DOTPROD
#define GRAPH_USE_DOT_PAIR 1
/**
 * @brief 合并低八列和高八列的对应乘积，然后扩宽到四个 INT32 累加器。
 * @param[in] sum 既有的部分和。
 * @param[in] x 十六个原始有符号输入编码，允许 -128。
 * @param[in] weights 已通过离线双乘积范围检查的一行权重片段。
 * @return 加入十六项的部分和。第三项不在 INT16 内累加。
 */
static inline int32x4_t graph_neon_dot_pair(int32x4_t sum, int8x16_t x, int8x16_t weights)
{
    const int16x8_t low = vmull_s8(vget_low_s8(x), vget_low_s8(weights));

    return vpadalq_s16(sum, vmlal_high_s8(low, x, weights));
}
#endif

/* 全连接、循环层以及单空间位置的 1×1 卷积都可以逐行读取连续字节。 */
static inline int32_t graph_dot_s8(const int8_t *input, const int8_t *weights, size_t count)
{
    size_t i = 0u;
    int32_t sum = 0;

#if GRAPH_USE_AVX2
    /* 短分类行留给编译器展开，避免向量归约与长尾同时出现。 */
    if (count >= 32u || GRAPH_RECURRENT_S8) {
        __m256i lanes = _mm256_setzero_si256();

        for (; count - i >= 16u; i += 16u) {
            lanes = nn_avx2_mac16(lanes, nn_avx2_load_s8x16(input + i), weights + i);
        }

#if GRAPH_RECURRENT_S8
        if (count - i >= 8u) {
            lanes = nn_avx2_mac8(lanes, nn_avx2_load_s8x8(input + i), weights + i);
            i += 8u;
        }

#endif
        sum = nn_sum_i32x8(lanes);
    }

#elif GRAPH_USE_RVV
#if !defined(__OPTIMIZE_SIZE__)
    const size_t width = __riscv_vsetvlmax_e8m1();

    if (count > width) {
        return graph_rvv_long_rows(input, weights, count, width, NULL);
    }

#endif
    while (i < count) {
        const size_t vl = __riscv_vsetvl_e8m1(count - i);
        const vint8m1_t x = __riscv_vle8_v_i8m1(input + i, vl);

        sum += graph_rvv_dot(x, weights + i, vl);
        i += vl;
    }
#elif GRAPH_USE_NUCLEI
#if !defined(__OPTIMIZE_SIZE__)
    /* SMAQA 每次合并四项。相邻字拆成两条独立的累加链。 */
    int32_t odd = 0;

    for (; count - i >= 8u; i += 8u) {
        sum = __rv__smaqa(sum, graph_nuclei_word(input + i), graph_nuclei_word(weights + i));
        odd = __rv__smaqa(odd, graph_nuclei_word(input + i + 4u),
                          graph_nuclei_word(weights + i + 4u));
    }

    sum += odd;
#endif
    for (; count - i >= 4u; i += 4u) {
        const uint32_t x = graph_nuclei_word(input + i);
        const uint32_t w = graph_nuclei_word(weights + i);

        sum = __rv__smaqa(sum, x, w);
    }
#elif GRAPH_USE_NEON
    /* 支持点积指令时优先使用。其余目标按导出器的范围证明选择累加方式。 */
    int32x4_t partial = vdupq_n_s32(0);

#if !defined(__OPTIMIZE_SIZE__)
    int32x4_t high = partial;

#if GRAPH_USE_DOTPROD
    for (; count - i >= 32u; i += 32u) {
        partial = vdotq_s32(partial, vld1q_s8(input + i), vld1q_s8(weights + i));
        high = vdotq_s32(high, vld1q_s8(input + i + 16u), vld1q_s8(weights + i + 16u));
    }

#else
    for (; count - i >= 16u; i += 16u) {
        const int8x16_t x = vld1q_s8(input + i);
        const int8x16_t w = vld1q_s8(weights + i);

#if defined(GRAPH_USE_DOT_PAIR)
        partial = graph_neon_dot_pair(partial, x, w);
#else
        partial = vpadalq_s16(partial, vmull_s8(vget_low_s8(x), vget_low_s8(w)));
#if defined(__aarch64__) && defined(GRAPH_NEON_FAST)
        high = vpadalq_s16(high, vmull_high_s8(x, w));
#else
        high = vpadalq_s16(high, vmull_s8(vget_high_s8(x), vget_high_s8(w)));
#endif
#endif
    }

#endif
    partial = vaddq_s32(partial, high);
#endif
#if GRAPH_USE_DOTPROD
    for (; count - i >= 16u; i += 16u) {
        partial = vdotq_s32(partial, vld1q_s8(input + i), vld1q_s8(weights + i));
    }

#endif
    for (; count - i >= 8u; i += 8u) {
        const int16x8_t products = vmull_s8(vld1_s8(input + i), vld1_s8(weights + i));

        partial = vpadalq_s16(partial, products);
    }

#if defined(__aarch64__)
    sum = vaddvq_s32(partial);
#else
    const int32x2_t pair = vadd_s32(vget_low_s32(partial), vget_high_s32(partial));

    sum = vget_lane_s32(vpadd_s32(pair, pair), 0);
#endif
#elif GRAPH_USE_ARM_DSP
    /* SXTB16 提取第 0、2 字节。右移一字节后再提取第 1、3 字节。 */
#if GRAPH_INLINE_Q28
/* 点积长度在内联后成为常数，限制展开倍数以控制指令和栈占用。 */
#pragma clang loop unroll_count(4)
#endif
    for (; count - i >= 4u; i += 4u) {
        const uint32_t x = graph_load_four(input + i);
        const uint32_t w = graph_load_four(weights + i);

        sum = __smlad(__sxtb16((int8x4_t)x), __sxtb16((int8x4_t)w), sum);
        sum = __smlad(graph_extend_odd(x), graph_extend_odd(w), sum);
    }

#endif
    /* 同一标量循环覆盖无扩展的目标和向量末尾不足一组的元素。 */
    for (; i < count; i++) {
        sum += (int32_t)input[i] * (int32_t)weights[i];
    }

    return sum;
}

#if (GRAPH_USE_DUAL_ROW && (GRAPH_LINEAR || GRAPH_RECURRENT_S8)) || GRAPH_RECURRENT_PAIR
/* 两条权重流各自连续。NEON 直接复用寄存器中的字节向量，无须展开到内存。 */
static inline void graph_dense_pair(const int8_t *input, const int8_t *weights, int32_t size,
                                    int32_t sums[2])
{
    const int8_t *next = weights + size;
    int32_t i = 0;
    int32_t a = 0, b = 0;

#if GRAPH_USE_AVX2
    __m256i first = _mm256_setzero_si256();
    __m256i second = first;

    /* 输入只扩展一次，两个输出行的累加链相互独立。 */
    for (; size - i >= 16; i += 16) {
        const __m256i values = nn_avx2_load_s8x16(input + i);

        first = nn_avx2_mac16(first, values, weights + i);
        second = nn_avx2_mac16(second, values, next + i);
    }

    if (size - i >= 8) {
        const __m256i values = nn_avx2_load_s8x8(input + i);

        first = nn_avx2_mac8(first, values, weights + i);
        second = nn_avx2_mac8(second, values, next + i);
        i += 8;
    }

    a = nn_sum_i32x8(first);
    b = nn_sum_i32x8(second);
#elif GRAPH_USE_RVV
#if !defined(__OPTIMIZE_SIZE__)
    const size_t width = __riscv_vsetvlmax_e8m1();

    if ((size_t)size > width) {
        sums[0] = graph_rvv_long_rows(input, weights, (size_t)size, width, sums + 1);

        return;
    }

#endif
    while (i < size) {
        const size_t vl = __riscv_vsetvl_e8m1((size_t)(size - i));
        const vint8m1_t x = __riscv_vle8_v_i8m1(input + i, vl);

        a += graph_rvv_dot(x, weights + i, vl);
        b += graph_rvv_dot(x, next + i, vl);
        i += (int32_t)vl;
    }
#elif GRAPH_USE_NUCLEI
    for (; size - i >= 4; i += 4) {
        const uint32_t x = graph_nuclei_word(input + i);

        a = __rv__smaqa(a, x, graph_nuclei_word(weights + i));
        b = __rv__smaqa(b, x, graph_nuclei_word(next + i));
    }
#elif GRAPH_USE_NEON
    int32x4_t first = vdupq_n_s32(0);
    int32x4_t second = vdupq_n_s32(0);

#if GRAPH_USE_DOTPROD
    for (; size - i >= 16; i += 16) {
        const int8x16_t x = vld1q_s8(input + i);

        first = vdotq_s32(first, x, vld1q_s8(weights + i));
        second = vdotq_s32(second, x, vld1q_s8(next + i));
    }

#elif defined(GRAPH_NEON_FAST) && NN_GRAPH_DUAL_ROW && defined(GRAPH_NEON_SHORT_ROWS)
    /* 短投影直接用第一组乘积初始化，省去四条累加链的清零与合并。
     * AArch64 复用下方的八项循环，AArch32 从一个 Q 寄存器取两半。 */
#if defined(__aarch64__)
    if (size >= 8) {
        const int8x8_t x = vld1_s8(input);

        first = vpaddlq_s16(vmull_s8(x, vld1_s8(weights)));
        second = vpaddlq_s16(vmull_s8(x, vld1_s8(next)));
        i = 8;
    }

#else
    if (size >= 16) {
        const int8x16_t x = vld1q_s8(input);
        const int8x16_t u = vld1q_s8(weights);
        const int8x16_t v = vld1q_s8(next);

        first = vpaddlq_s16(vmull_s8(vget_low_s8(x), vget_low_s8(u)));
        second = vpaddlq_s16(vmull_s8(vget_low_s8(x), vget_low_s8(v)));
        first = vpadalq_s16(first, vmull_s8(vget_high_s8(x), vget_high_s8(u)));
        second = vpadalq_s16(second, vmull_s8(vget_high_s8(x), vget_high_s8(v)));
        i = 16;
    }

#endif
#elif defined(GRAPH_NEON_FAST) && NN_GRAPH_DUAL_ROW
    /* 两行共享输入。缺少范围证明时，高低半向量分别扩宽后累加。 */
    int32x4_t high_first = first;
    int32x4_t high_second = second;

    /* 长全连接层避免整行复制循环体。循环网络的固定宽投影保留自动展开。 */
#if !GRAPH_RECURRENT_S8 && defined(__GNUC__) && __GNUC__ >= 8 && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (; size - i >= 16; i += 16) {
        const int8x16_t x = vld1q_s8(input + i);
        const int8x16_t u = vld1q_s8(weights + i);
        const int8x16_t v = vld1q_s8(next + i);

#if defined(GRAPH_USE_DOT_PAIR)
        first = graph_neon_dot_pair(first, x, u);
        second = graph_neon_dot_pair(second, x, v);
#else
        first = vpadalq_s16(first, vmull_s8(vget_low_s8(x), vget_low_s8(u)));
        second = vpadalq_s16(second, vmull_s8(vget_low_s8(x), vget_low_s8(v)));
#if defined(__aarch64__)
        high_first = vpadalq_s16(high_first, vmull_high_s8(x, u));
        high_second = vpadalq_s16(high_second, vmull_high_s8(x, v));
#else
        high_first = vpadalq_s16(high_first, vmull_s8(vget_high_s8(x), vget_high_s8(u)));
        high_second = vpadalq_s16(high_second, vmull_s8(vget_high_s8(x), vget_high_s8(v)));
#endif
#endif
    }

    first = vaddq_s32(first, high_first);
    second = vaddq_s32(second, high_second);

#endif
    for (; size - i >= 8; i += 8) {
        const int8x8_t x = vld1_s8(input + i);

        first = vpadalq_s16(first, vmull_s8(x, vld1_s8(weights + i)));
        second = vpadalq_s16(second, vmull_s8(x, vld1_s8(next + i)));
    }

#if defined(__aarch64__) && defined(GRAPH_NEON_FAST)
    const int32x4_t partial = vpaddq_s32(first, second);
    const int32x2_t reduced = vpadd_s32(vget_low_s32(partial), vget_high_s32(partial));
#else
    const int32x2_t left = vadd_s32(vget_low_s32(first), vget_high_s32(first));
    const int32x2_t right = vadd_s32(vget_low_s32(second), vget_high_s32(second));
    const int32x2_t reduced = vpadd_s32(left, right);
#endif

    a = vget_lane_s32(reduced, 0);
    b = vget_lane_s32(reduced, 1);
#elif GRAPH_USE_ARM_DSP
    for (; size - i >= 4; i += 4) {
        const uint32_t x = graph_load_four(input + i);
        const uint32_t w = graph_load_four(weights + i);
        const uint32_t v = graph_load_four(next + i);
        const int16x2_t even = __sxtb16((int8x4_t)x);
        const int16x2_t odd = graph_extend_odd(x);

        a = __smlad(even, __sxtb16((int8x4_t)w), a);
        a = __smlad(odd, graph_extend_odd(w), a);
        b = __smlad(even, __sxtb16((int8x4_t)v), b);
        b = __smlad(odd, graph_extend_odd(v), b);
    }
#else
    for (; size - i >= 4; i += 4) {
        for (int32_t j = 0; j < 4; j++) {
            a += input[i + j] * weights[i + j];
            b += input[i + j] * next[i + j];
        }
    }
#endif

    for (; i < size; i++) {
        a += input[i] * weights[i];
        b += input[i] * next[i];
    }

    sums[0] = a;
    sums[1] = b;
}
#endif
#if GRAPH_RECURRENT_PAIR && GRAPH_USE_ARM_DSP && !defined(__OPTIMIZE_SIZE__)
/* 两行输入对应两行权重。每组四字节只做一次符号扩展，四个累加器共享操作数。
 * 仅处理两条完整的输出行，零到三个剩余输入仍按标量计算。 */
static inline void graph_dot_tile_s8(const int8_t *x, const int8_t *w, size_t count,
                                     int32_t sums[4])
{
    int32_t a = 0, b = 0, c = 0, d = 0;
    size_t i = 0u;

    for (; count - i >= 4u; i += 4u) {
        const uint32_t u = graph_load_four(x + i);
        const uint32_t v = graph_load_four(x + count + i);
        const uint32_t p = graph_load_four(w + i);
        const uint32_t q = graph_load_four(w + count + i);
        const int16x2_t ue = __sxtb16((int8x4_t)u);
        const int16x2_t ve = __sxtb16((int8x4_t)v);
        const int16x2_t pe = __sxtb16((int8x4_t)p);
        const int16x2_t qe = __sxtb16((int8x4_t)q);

        a = __smlad(ue, pe, a);
        b = __smlad(ue, qe, b);
        c = __smlad(ve, pe, c);
        d = __smlad(ve, qe, d);

        const int16x2_t uo = graph_extend_odd(u);
        const int16x2_t vo = graph_extend_odd(v);
        const int16x2_t po = graph_extend_odd(p);
        const int16x2_t qo = graph_extend_odd(q);

        a = __smlad(uo, po, a);
        b = __smlad(uo, qo, b);
        c = __smlad(vo, po, c);
        d = __smlad(vo, qo, d);
    }

    for (; i < count; ++i) {
        a += (int32_t)x[i] * w[i];
        b += (int32_t)x[i] * w[count + i];
        c += (int32_t)x[count + i] * w[i];
        d += (int32_t)x[count + i] * w[count + i];
    }

    sums[0] = a;
    sums[1] = b;
    sums[2] = c;
    sums[3] = d;
}
#endif
#endif
#endif
