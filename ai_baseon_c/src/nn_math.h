/**
 * @file nn_math.h
 * @brief CNN 与生成的算子图共用的单精度激活函数。NN_FAST_ACTIVATIONS=1 启用近似。
 */

#ifndef AI_BASEON_C_SRC_NN_MATH_H_
#define AI_BASEON_C_SRC_NN_MATH_H_

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef NN_FAST_ACTIVATIONS
#define NN_FAST_ACTIVATIONS 0
#endif

#if NN_FAST_ACTIVATIONS != 0 && NN_FAST_ACTIVATIONS != 1
#error "NN_FAST_ACTIVATIONS must be 0 or 1"
#endif

/* Softmax 减去最大值后、门函数取负绝对值后，指数的输入均非正。 */
static inline float nn_math_exp_nonpositive(float value)
{
#if NN_FAST_ACTIVATIONS && FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128
    /* 表项是 2^(-i/16) 的 binary32 编码。减去整数指数可直接生成所需缩放因子。 */
    static const uint32_t power_bits[16] = {
        0x3f800000u, 0x3f75257du, 0x3f6ac0c7u, 0x3f60ccdfu, 0x3f5744fdu, 0x3f4e248cu,
        0x3f45672au, 0x3f3d08a4u, 0x3f3504f3u, 0x3f2d583fu, 0x3f25fed7u, 0x3f1ef532u,
        0x3f1837f0u, 0x3f11c3d3u, 0x3f0b95c2u, 0x3f05aac3u,
    };

    /* 极负输入交给数学库处理渐进下溢。范围判断也避免 NaN 参与整数转换。 */
    if (sizeof(float) == sizeof(uint32_t) && value >= -80.0f && value <= 0.0f) {
        const uint32_t index = (uint32_t)(value * -23.083120654223414f + 0.5f);
        const float n = (float)index;
        const float residual = (value + n * 0.0433197021484375f) + n * 0.00000199663655908184f;
        const float polynomial =
            1.0f + residual * (1.0f + residual * (0.5f + residual * (1.0f / 6.0f)));
        const uint32_t bits = power_bits[index & 15u] - ((index >> 4) << 23);
        float scale;

        /* 余量绝对值约在 ln(2)/32 以内，三次多项式即可。memcpy 避免类型别名冲突。 */
        memcpy(&scale, &bits, sizeof(scale));

        return scale * polynomial;
    }

#endif
    return expf(value);
}

/* 只对非正数求指数，两端的极限值和很小的负侧概率均可正常表示。 */
static inline float nn_math_sigmoid_stable(float value)
{
    const float term = nn_math_exp_nonpositive(-fabsf(value));

    return (value < 0.0f ? term : 1.0f) / (1.0f + term);
}

static inline float nn_math_sigmoid(float value)
{
#if NN_FAST_ACTIVATIONS
    return nn_math_sigmoid_stable(value);
#else
    return 1.0f / (1.0f + expf(-value));
#endif
}

/* PyTorch 的 FP32 SiLU 直接除以分母，保留负零。快速模式复用已验证的稳定 Sigmoid。 */
static inline float nn_math_silu(float value)
{
#if NN_FAST_ACTIVATIONS
    return value * nn_math_sigmoid_stable(value);
#else
    return value / (1.0f + expf(-value));
#endif
}

/* -128 的绝对值超出有符号字节，量化结果饱和到 127。 */
static inline int8_t nn_abs_s8_code(int8_t code)
{
    if (code == INT8_MIN) {
        return INT8_MAX;
    }

    return (int8_t)(code < 0 ? -code : code);
}

static inline float nn_math_tanh(float value)
{
#if NN_FAST_ACTIVATIONS
    const float magnitude = fabsf(value);

    /* 零附近用奇有理式，避免相减消去有效位，并保留负零。 */
    if (magnitude < 1.0f) {
        const float square = value * value;
        const float numerator = 945.0f + square * (105.0f + square);
        const float denominator = 945.0f + square * (420.0f + 15.0f * square);

        return value * (numerator / denominator);
    }

    if (magnitude >= 9.125f) {
        return copysignf(1.0f, value);
    }

    const float term = nn_math_exp_nonpositive(-2.0f * magnitude);

    return copysignf((1.0f - term) / (1.0f + term), value);
#else
    return tanhf(value);
#endif
}

#endif
