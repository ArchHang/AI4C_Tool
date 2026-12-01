/**
 * @file nn_activations.h
 * @brief Deterministic binary32 activation math (deterministic_float32_v1).
 *
 * Mathematical construction: exp(x) = 2^n exp(r), |r| <= log(2)/2;
 * exp(r) uses a degree-7 Taylor polynomial. Small tanh uses its degree-13
 * odd Taylor polynomial, avoiding cancellation in (1-exp(-2*x))/(1+exp(-2*x)).
 *
 * Contract: IEEE binary32, round-to-nearest-even, gradual underflow, no FMA,
 * no fast-math. Compile with -ffp-contract=off. Extended evaluation is rejected.
 * NaNs become canonical quiet NaN, tanh preserves signed zero, sigmoid(+-0)=.5.
 * Infinities saturate. The polynomial results are deterministic approximations.
 */
#ifndef AI_BASEON_C_SRC_NN_ACTIVATIONS_H_
#define AI_BASEON_C_SRC_NN_ACTIVATIONS_H_

#include <float.h>
#include <stdint.h>

#if defined(__FAST_MATH__)
#error "Deterministic activations require strict floating-point evaluation"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || FLT_EVAL_METHOD != 0
#error "Deterministic activations require binary32 without excess precision"
#endif

/* Binary32 storage and the corresponding integer word must have identical size.
 * Reading the alternate union member interprets the stored representation in C11. */
_Static_assert(sizeof(float) == sizeof(uint32_t), "Activations require a 32-bit float object");

#define NN_F32_ABS_MASK UINT32_C(0x7fffffff)
#define NN_F32_INF_BITS UINT32_C(0x7f800000)
#define NN_F32_NAN_BITS UINT32_C(0x7fc00000)
#define NN_F32_SIGN_BIT UINT32_C(0x80000000)

typedef union nn_float_bits {
    float value;
    uint32_t bits;
} nn_float_bits_t;

static inline float nn_from_bits(uint32_t bits)
{
    nn_float_bits_t item;
    item.bits = bits;
    return item.value;
}

static inline uint32_t nn_to_bits(float value)
{
    nn_float_bits_t item;
    item.value = value;
    return item.bits;
}

/* Split x into an exponent and a small residual. Branch before the integer
 * conversion for values that round to infinity or zero in binary32. */
static inline float nn_exp_f32(float value)
{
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

    /* Split log(2): the leading part has few enough significant bits that
     * n*hi is exact for every n in the supported exponent range. */
    const float scaled = value * 1.4426950408889634f;
    const int32_t exponent = (int32_t)(scaled + (scaled < 0.0f ? -0.5f : 0.5f));
    const float reduced_hi = value - (float)exponent * 0.693145751953125f;
    const float reduced = reduced_hi - (float)exponent * 0.000001428606765330187f;
    float polynomial = 0.0001984126984126984f;
    polynomial = 0.001388888888888889f + reduced * polynomial;
    polynomial = 0.008333333333333333f + reduced * polynomial;
    polynomial = 0.041666666666666664f + reduced * polynomial;
    polynomial = 0.16666666666666666f + reduced * polynomial;
    polynomial = 0.5f + reduced * polynomial;
    polynomial = 1.0f + reduced * polynomial;
    polynomial = 1.0f + reduced * polynomial;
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

/* Small magnitudes use the odd polynomial directly to preserve precision near zero. */
static inline float nn_tanh_f32(float value)
{
    const uint32_t bits = nn_to_bits(value);
    const uint32_t magnitude = bits & NN_F32_ABS_MASK;
    if (magnitude > NN_F32_INF_BITS) {
        return nn_from_bits(NN_F32_NAN_BITS);
    }
    if (magnitude == 0) {
        return value;
    }
    const float absolute = nn_from_bits(magnitude);
    float result;
    if (absolute <= 0.5f) {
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
    return (bits & NN_F32_SIGN_BIT) != 0 ? -result : result;
}

static inline float nn_sigmoid_f32(float value)
{
    const uint32_t bits = nn_to_bits(value);
    const uint32_t magnitude = bits & NN_F32_ABS_MASK;
    if (magnitude > NN_F32_INF_BITS) {
        return nn_from_bits(NN_F32_NAN_BITS);
    }
    /* Round the exponential and sum to binary32 before taking the reciprocal.
     * nn_exp_f32 handles overflow, so large negative inputs yield zero. */
    const float exponential = nn_exp_f32(-value);
    const float denominator = 1.0f + exponential;
    return 1.0f / denominator;
}

#endif
