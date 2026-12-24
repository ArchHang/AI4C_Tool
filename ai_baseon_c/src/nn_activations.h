/**
 * @file nn_activations.h
 * @brief 循环网络的单精度激活函数，默认使用 deterministic_float32_v1。
 *
 * 使用固定多项式近似指数和双曲正切函数。为使不同平台的舍入结果一致，
 * 要求采用 IEEE binary32、中点取偶的就近舍入和渐进下溢，保留次正规数。
 * 编译时使用 -ffp-contract=off，禁用 fast-math 和额外的中间计算精度。
 *
 * NaN 统一转换为固定编码的静默 NaN。tanh 保留零的符号，sigmoid 对正负零均返回 0.5。
 * 输入为正负无穷时，各函数返回对应的极限值。
 * 定义 NN_FAST_ACTIVATIONS=1 后，tanh 和 sigmoid 改用 nn_math.h 中的近似，需重新验证模型。
 */

#ifndef AI_BASEON_C_SRC_NN_ACTIVATIONS_H_
#define AI_BASEON_C_SRC_NN_ACTIVATIONS_H_

#include <float.h>
#include <stdint.h>

#include "nn_math.h"

#if defined(__FAST_MATH__)
#error "Deterministic activations require strict floating-point evaluation"
#endif /* __FAST_MATH__ */

#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || FLT_EVAL_METHOD != 0
#error "Deterministic activations require binary32 without excess precision"
#endif /* FLT_RADIX */

/* 浮点位编码要求两个成员等宽。类型不匹配时数组长度为负，编译立即失败。 */
/** @brief 在 C99 编译期确认位模式与单精度数的宽度相同。 */
typedef char nn_require_float32_t[sizeof(float) == sizeof(uint32_t) ? 1 : -1];

#define NN_F32_ABS_MASK UINT32_C(0x7fffffff) /*!< 保留指数和尾数，清除符号位。 */
#define NN_F32_INF_BITS UINT32_C(0x7f800000) /*!< 正无穷的位模式。 */
#define NN_F32_NAN_BITS UINT32_C(0x7fc00000) /*!< 统一的静默 NaN 位模式。 */
#define NN_F32_SIGN_BIT UINT32_C(0x80000000) /*!< 用于恢复符号的单精度符号位。 */

/** @brief 同一个单精度数及其二进制位表示。 */
typedef union nn_float_bits {
    float value;   /*!< 单精度值。 */
    uint32_t bits; /*!< 浮点位模式。 */
} nn_float_bits_t;

/**
 * @brief 按原位模式构造单精度数，避免数值转换。
 * @param[in] bits 单精度的 32 位表示。
 * @return 具有指定位模式的浮点值。
 */
static inline float nn_from_bits(uint32_t bits)
{
    nn_float_bits_t item;

    item.bits = bits;

    return item.value;
}

/**
 * @brief 提取单精度位模式用于指数和特殊值判断。
 * @param[in] value 单精度数。
 * @return 对应的无符号位模式。
 */
static inline uint32_t nn_to_bits(float value)
{
    nn_float_bits_t item;

    item.value = value;

    return item.bits;
}

/**
 * @brief 按浮点范围分段处理指数，供循环网络激活复用。
 * @param[in] value 单精度自变量。
 * @return 单精度自然指数。
 */
static inline float nn_exp_f32(float value)
{
    /* 先处理特殊值和必然溢出或舍入到零的输入，避免后续转整数时越界。 */
    const uint32_t bits = nn_to_bits(value);
    const uint32_t magnitude = bits & NN_F32_ABS_MASK;

    if (magnitude > NN_F32_INF_BITS) {
        return nn_from_bits(NN_F32_NAN_BITS);
    }

    if (value >= 88.72283935546875f) {
        return nn_from_bits(NN_F32_INF_BITS);
    }

    if (value <= -104.0f) {
        return 0.0f;
    }

    /* 将 x / ln(2) 取整为 n，使余量 r = x - n * ln(2) 落在零附近。
     * 将 ln(2) 拆成高、低两部分，使 n 乘高位部分的结果可精确表示。 */
    const float scaled = value * 1.4426950408889634f;
    const int32_t exponent = (int32_t)(scaled + (scaled < 0.0f ? -0.5f : 0.5f));
    const float reduced_hi = value - (float)exponent * 0.693145751953125f;
    const float reduced = reduced_hi - (float)exponent * 0.000001428606765330187f;

    /* 用七阶泰勒多项式近似 exp(r)，逐层乘加，避免单独计算各次幂。 */
    float polynomial = 0.0001984126984126984f;

    polynomial = 0.001388888888888889f + reduced * polynomial;
    polynomial = 0.008333333333333333f + reduced * polynomial;
    polynomial = 0.041666666666666664f + reduced * polynomial;
    polynomial = 0.16666666666666666f + reduced * polynomial;
    polynomial = 0.5f + reduced * polynomial;
    polynomial = 1.0f + reduced * polynomial;
    polynomial = 1.0f + reduced * polynomial;

    /* 最后乘以 2^n。超出正规指数范围时分两次缩放，避免先构造无穷或丢失次正规数。 */
    if (exponent > 127) {
        return (polynomial * nn_from_bits(UINT32_C(0x7f000000))) * 2.0f;
    }

    if (exponent < -126) {
        const uint32_t power = (uint32_t)(exponent + 24 + 127) << 23;

        return (polynomial * nn_from_bits(power)) * 0x1p-24f;
    }

    const uint32_t power = (uint32_t)(exponent + 127) << 23;

    return polynomial * nn_from_bits(power);
}

/**
 * @brief 计算候选值和隐藏输出所需的双曲正切。
 * @param[in] value 单精度预激活值。
 * @return 双曲正切值。
 */
static inline float nn_tanh_f32(float value)
{
#if NN_FAST_ACTIVATIONS
    return nn_math_tanh(value);
#else
    const uint32_t bits = nn_to_bits(value);
    const uint32_t magnitude = bits & NN_F32_ABS_MASK;

    if (magnitude > NN_F32_INF_BITS) {
        return nn_from_bits(NN_F32_NAN_BITS);
    }

    if (magnitude == 0u) {
        return value;
    }

    const float absolute = nn_from_bits(magnitude);
    float result;

    if (absolute <= 0.5f) {
        /* 零附近直接用十三阶奇次多项式，避免 1 - exp(-2x) 中两个接近的数相减。 */
        const float square = absolute * absolute;
        float polynomial = 0.003592128036572481f;

        polynomial = -0.008863235529902197f + square * polynomial;
        polynomial = 0.021869488536155203f + square * polynomial;
        polynomial = -0.05396825396825397f + square * polynomial;
        polynomial = 0.13333333333333333f + square * polynomial;
        polynomial = -0.33333333333333333f + square * polynomial;
        result = absolute + (absolute * square) * polynomial;
    } else if (absolute >= 10.0f) {
        result = 1.0f;
    } else {
        const float exponential = nn_exp_f32(-2.0f * absolute);
        const float numerator = 1.0f - exponential;
        const float denominator = 1.0f + exponential;

        result = numerator / denominator;
    }

    return (bits & NN_F32_SIGN_BIT) != 0u ? -result : result;
#endif /* NN_FAST_ACTIVATIONS */
}

/**
 * @brief 计算循环网络门值并处理大幅值输入。
 * @param[in] value 门的预激活值。
 * @return 单精度 Sigmoid 值。
 */
static inline float nn_sigmoid_f32(float value)
{
#if NN_FAST_ACTIVATIONS
    return nn_math_sigmoid_stable(value);
#else
    const uint32_t bits = nn_to_bits(value);
    const uint32_t magnitude = bits & NN_F32_ABS_MASK;

    if (magnitude > NN_F32_INF_BITS) {
        return nn_from_bits(NN_F32_NAN_BITS);
    }

    /* 指数和加法结果分别按单精度舍入，再取倒数。指数溢出为正无穷时，结果为零。 */
    const float exponential = nn_exp_f32(-value);
    const float denominator = 1.0f + exponential;

    return 1.0f / denominator;
#endif /* NN_FAST_ACTIVATIONS */
}

#endif /* AI_BASEON_C_SRC_NN_ACTIVATIONS_H_ */
