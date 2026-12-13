/**
 * @file graph_dot.h
 * @brief 量化点积。按目标能力选择指令，尾部无需补零或额外对齐。
 * 转换器以项数乘最大单项绝对值校验累加范围，任意部分和均可表示。
 */

#ifndef AI4C_GRAPH_DOT_H_
#define AI4C_GRAPH_DOT_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* 外部开关只能关闭已具备的能力，不能让便携包或不匹配的编译目标使用扩展。 */
#if defined(GRAPH_ALLOW_SIMD) && GRAPH_ALLOW_SIMD                                                  \
    && (!defined(NN_FORCE_PORTABLE) || !NN_FORCE_PORTABLE)                                         \
    && (!defined(NN_FORCE_SCALAR) || !NN_FORCE_SCALAR)                                             \
    && (!defined(NN_BACKEND) || (defined(NN_BACKEND_AUTO) && NN_BACKEND == NN_BACKEND_AUTO)        \
        || NN_BACKEND == 2 || NN_BACKEND == 3)                                                     \
    && (defined(__GNUC__) || defined(__clang__))
#define GRAPH_ARM_ALLOWED 1
#else
#define GRAPH_ARM_ALLOWED 0
#endif

#if GRAPH_ARM_ALLOWED && defined(__ARM_NEON) && __ARM_NEON                                         \
    && (defined(__aarch64__) || defined(__ARM_PCS_VFP))                                            \
    && (!defined(NN_BACKEND) || NN_BACKEND != 2) && (!defined(NN_HAS_NEON) || NN_HAS_NEON)         \
    && (!defined(NN_USE_NEON) || NN_USE_NEON)                                                      \
    && (!defined(NN_GRAPH_USE_NEON) || NN_GRAPH_USE_NEON)
#include <arm_neon.h>

#define GRAPH_USE_NEON 1
#else
#define GRAPH_USE_NEON 0
#endif

#if GRAPH_ARM_ALLOWED && defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')                \
    && defined(__ARM_PCS_VFP) && defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP                   \
    && defined(__ARM_FEATURE_SIMD32) && __ARM_FEATURE_SIMD32 && defined(__BYTE_ORDER__)            \
    && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && (!defined(NN_BACKEND) || NN_BACKEND != 3)      \
    && (!defined(NN_HAS_ARM_DSP) || NN_HAS_ARM_DSP)                                                \
    && (!defined(NN_USE_ARM_DSP) || NN_USE_ARM_DSP)                                                \
    && (!defined(NN_GRAPH_USE_ARM_DSP) || NN_GRAPH_USE_ARM_DSP)
#include <arm_acle.h>

#define GRAPH_USE_ARM_DSP 1
#else
#define GRAPH_USE_ARM_DSP 0
#endif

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

#if GRAPH_USE_NEON
    int64x2_t lanes = vdupq_n_s64(0);

    for (; count - i >= 4u; i += 4u) {
        const int32x4_t product = vmull_s16(vld1_s16(input + i), vld1_s16(weights + i));

        lanes = vpadalq_s32(lanes, product);
    }

    sum = vgetq_lane_s64(lanes, 0) + vgetq_lane_s64(lanes, 1);
#elif GRAPH_USE_ARM_DSP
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
#endif

/* 全连接、循环层以及单空间位置的 1×1 卷积都可以逐行读取连续字节。 */
static inline int32_t graph_dot_s8(const int8_t *input, const int8_t *weights, size_t count)
{
    size_t i = 0u;
    int32_t sum = 0;

#if GRAPH_USE_NEON
    /* 每次读八项，先将乘积扩展为半字，再配对累加到四个独立的 32 位和。 */
    int32x4_t partial = vdupq_n_s32(0);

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
    for (; count - i >= 4u; i += 4u) {
        const uint32_t x = graph_load_four(input + i);
        const uint32_t w = graph_load_four(weights + i);

        sum = __smlad(__sxtb16((int8x4_t)x), __sxtb16((int8x4_t)w), sum);
        sum = __smlad(__sxtb16((int8x4_t)(x >> 8)), __sxtb16((int8x4_t)(w >> 8)), sum);
    }

#endif
    /* 同一标量循环覆盖无扩展的目标和向量末尾不足一组的元素。 */
    for (; i < count; i++) {
        sum += (int32_t)input[i] * (int32_t)weights[i];
    }

    return sum;
}

#endif
#endif
