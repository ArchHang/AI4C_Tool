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
#endif /* NN_FAST_ACTIVATIONS */

#if NN_FAST_ACTIVATIONS != 0 && NN_FAST_ACTIVATIONS != 1
#error "NN_FAST_ACTIVATIONS must be 0 or 1"
#endif /* NN_FAST_ACTIVATIONS */

/**
 * @brief 对指数作范围缩减，在小区间上计算多项式。
 *
 * 量化门的峰值和快速激活共用同一套范围缩减，避免不同数学库在半码附近分歧。
 * @param[in] value 指数自变量。
 * @return 单精度指数近似值。
 */
static inline float nn_math_exp_approx(float value)
{
#if FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128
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

#endif /* FLT_RADIX */
    return expf(value);
}

/**
 * @brief 统一非正指数的实现，供稳定形式的激活函数复用。
 *
 * 普通浮点算子只在显式开启快速激活后使用近似。
 * @param[in] value 非正的指数自变量。
 * @return 自然指数值。
 */
static inline float nn_math_exp_nonpositive(float value)
{
#if NN_FAST_ACTIVATIONS
    return nn_math_exp_approx(value);
#else
    return expf(value);
#endif /* NN_FAST_ACTIVATIONS */
}

/**
 * @brief 仅计算非正指数，避免负输入使中间指数溢出。
 *
 * 只对非正数求指数，两端的极限值和很小的负侧概率均可正常表示。
 * @param[in] value 激活前的标量。
 * @return 单精度 Sigmoid 值。
 */
static inline float nn_math_sigmoid_stable(float value)
{
    const float term = nn_math_exp_nonpositive(-fabsf(value));

    return (value < 0.0f ? term : 1.0f) / (1.0f + term);
}

/**
 * @brief 根据编译配置选取 Sigmoid 的求值路径。
 * @param[in] value 激活前的标量。
 * @return 单精度 Sigmoid 值。
 */
static inline float nn_math_sigmoid(float value)
{
#if NN_FAST_ACTIVATIONS
    return nn_math_sigmoid_stable(value);
#else
    return 1.0f / (1.0f + expf(-value));
#endif /* NN_FAST_ACTIVATIONS */
}

/**
 * @brief 复用 Sigmoid 的指数计算规则求 SiLU。
 *
 * PyTorch 的 FP32 SiLU 直接除以分母，保留负零。快速模式复用已验证的稳定 Sigmoid。
 * @param[in] value 激活前的标量。
 * @return 输入与其 Sigmoid 的乘积。
 */
static inline float nn_math_silu(float value)
{
#if NN_FAST_ACTIVATIONS
    return value * nn_math_sigmoid_stable(value);
#else
    return value / (1.0f + expf(-value));
#endif /* NN_FAST_ACTIVATIONS */
}

/**
 * @brief 对最小负编码单独饱和，避免绝对值无法用有符号字节表示。
 *
 * -128 的绝对值超出有符号字节，量化结果饱和到 127。
 * @param[in] code 输入的有符号字节。
 * @return 范围为 0 到 127 的绝对值。
 */
static inline int8_t nn_abs_s8_code(int8_t code)
{
    if (code == INT8_MIN) {
        return INT8_MAX;
    }

    return (int8_t)(code < 0 ? -code : code);
}

/**
 * @brief 按输入区间选择双曲正切的求值方法。
 * @param[in] value 激活前的标量。
 * @return 单精度双曲正切值。
 */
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
#endif /* NN_FAST_ACTIVATIONS */
}

/**
 * @brief 计算在负三和正三处截断的线性门值。
 *
 * 分段线性门控。先判断饱和区，避免大正数在乘以 6 时溢出。
 * @param[in] value 激活前的标量。
 * @return 限制到零和一之间的门值。
 */
static inline float nn_math_hardsigmoid(float value)
{
    if (value <= -3.0f) {
        return 0.0f;
    }

    return value >= 3.0f ? 1.0f : (value + 3.0f) / 6.0f;
}

/**
 * @brief 在饱和区直接返回常量或输入值，区间内计算二次项。
 * @param[in] value 激活前的标量。
 * @return 输入与硬 Sigmoid 的乘积。
 */
static inline float nn_math_hardswish(float value)
{
    if (value <= -3.0f) {
        return -0.0f;
    }

    return value >= 3.0f ? value : value * (value + 3.0f) / 6.0f;
}

/**
 * @brief 按指定斜率保留负半轴的响应。
 * @param[in] value 激活前的标量。
 * @param[in] negative_slope 负半轴斜率。
 * @return 分段线性激活值。
 */
static inline float nn_math_leaky_relu(float value, float negative_slope)
{
    return value > 0.0f ? value : value * negative_slope;
}

#if NN_FAST_ACTIVATIONS
/**
 * @brief 对非负输入计算标准正态分布的右尾概率。
 *
 * 近似标准正态右尾概率 P(Z > x)，输入为非负数。每个单位区间取八个
 * 切比雪夫节点 t_j = cos((2j+1)π/16)/2，在中心 k+0.5 处展开。
 * 表中各行按升幂排列，目标值为 erfc((k+0.5+t_j)/sqrt(2))/2。
 * @param[in] magnitude 输入的绝对值。
 * @return 右尾概率。
 */
static inline float nn_math_normal_tail(float magnitude)
{
    static const float coefficients[6][8] = {
        {3.085375428e-01f, -3.520653248e-01f, 8.801502734e-02f, 4.400811717e-02f, -2.014419250e-02f,
         -4.583208356e-03f, 2.901991596e-03f, 3.201253421e-04f},
        {6.680719554e-02f, -1.295175999e-01f, 9.713884443e-02f, -2.698273398e-02f,
         -6.084149238e-03f, 5.866790656e-03f, -5.734359147e-04f, -5.451102043e-04f},
        {6.209665909e-03f, -1.752829924e-02f, 2.191028185e-02f, -1.533733308e-02f, 5.935939029e-03f,
         -6.650305004e-04f, -5.259045283e-04f, 2.537181135e-04f},
        {2.326294052e-04f, -8.726828964e-04f, 1.527153538e-03f, -1.636256929e-03f, 1.178033417e-03f,
         -5.790686700e-04f, 1.753668912e-04f, -1.843570863e-05f},
        {3.397580031e-06f, -1.598372364e-05f, 3.597533214e-05f, -5.128336852e-05f, 5.145903560e-05f,
         -3.879134965e-05f, 2.376003613e-05f, -9.955082533e-06f},
        {1.898401258e-08f, -1.076953140e-07f, 2.968779995e-07f, -5.253183417e-07f, 6.584392622e-07f,
         -6.552200489e-07f, 6.052718504e-07f, -3.639357544e-07f},
    };

    /* 超过 6 时，舍去尾部对 GELU 的绝对影响小于 6e-9。先拦截 NaN 再转整数。 */
    if (!(magnitude < 6.0f)) {
        return 0.0f;
    }

    const uint32_t segment = (uint32_t)magnitude;
    const float t = magnitude - ((float)segment + 0.5f);
    const float *row = coefficients[segment];
    float probability = row[7];

    /* 用局部坐标做霍纳求值，避免在负半轴用两个接近 1 的数相减。 */
    for (int i = 6; i >= 0; i--) {
        probability = row[i] + t * probability;
    }

    return probability;
}
#endif /* NN_FAST_ACTIVATIONS */

/**
 * @brief 按标准正态分布的累积分布函数计算 GELU。
 * @param[in] value 激活前的标量。
 * @return 输入与标准正态累积概率的乘积。
 */
static inline float nn_math_gelu(float value)
{
#if NN_FAST_ACTIVATIONS
    const float tail = nn_math_normal_tail(fabsf(value));

    return value * (value < 0.0f ? tail : 1.0f - tail);
#else
    /* 先缩小输入，有限输入乘以误差函数的饱和值时也不会溢出。 */
    return (0.5f * value) * (1.0f + erff(0.7071067811865475f * value));
#endif /* NN_FAST_ACTIVATIONS */
}

/**
 * @brief 按双曲正切近似求 GELU，单独处理饱和区。
 * @param[in] value 激活前的标量。
 * @return 近似 GELU 值。
 */
static inline float nn_math_gelu_tanh(float value)
{
    /* 此区间外 tanh 已舍入到正负 1，直接返回极限，省去三次项。 */
    if (fabsf(value) >= 10.0f) {
        return value < 0.0f ? -0.0f : value;
    }

    const float cube = value * value * value;
    const float argument = 0.7978845608028654f * (value + 0.044715f * cube);

    return (0.5f * value) * (1.0f + nn_math_tanh(argument));
}

/**
 * @brief 在单位区间计算自然对数，减少小量与一相加时的精度损失。
 *
 * 仅用于 0 <= term <= 1。令 u = term/(2+term)，则 ln(1+term) = 2 atanh(u)。
 * |u| <= 1/3，保留到 13 次项后实数截断误差小于 1.1e-8。
 * @param[in] term 零到一之间的非负项。
 * @return 一加输入后的自然对数。
 */
static inline float nn_math_log1p_unit(float term)
{
#if NN_FAST_ACTIVATIONS
    /* 极小量的高阶项低于半个有效位，先返回以免除以 2 损失次正规数。 */
    if (term < 0x1p-24f) {
        return term;
    }

    const float ratio = term / (2.0f + term);
    const float square = ratio * ratio;
    float series = 1.0f / 13.0f;

    series = 1.0f / 11.0f + square * series;
    series = 1.0f / 9.0f + square * series;
    series = 1.0f / 7.0f + square * series;
    series = 1.0f / 5.0f + square * series;
    series = 1.0f / 3.0f + square * series;

    return (2.0f * ratio) * (1.0f + square * series);
#else
    return log1pf(term);
#endif /* NN_FAST_ACTIVATIONS */
}

/**
 * @brief 在阈值以上进入线性区，避免大正输入引起指数溢出。
 * @param[in] value 激活前的标量。
 * @param[in] beta 正的缩放因子。
 * @param[in] threshold 按缩放后自变量判断的线性阈值。
 * @return 单精度 Softplus 值。
 */
static inline float nn_math_softplus(float value, float beta, float threshold)
{
    const float scaled = beta * value;

    if (scaled > threshold) {
        return value;
    }

    /* 正半轴提取线性项，避免 exp(beta*x) 溢出。负半轴保留接近零的输出。 */
    const float term = nn_math_exp_nonpositive(-fabsf(scaled));
    const float correction = nn_math_log1p_unit(term) / beta;

    return scaled > 0.0f ? value + correction : correction;
}

/**
 * @brief 负半轴使用 expm1f 避免指数接近 1 时相减丢失小信号。
 * @param[in] value 有限输入。
 * @param[in] alpha 负半轴缩放系数。
 * @return 正半轴原值或缩放后的指数差。
 */
static inline float nn_math_elu(float value, float alpha)
{
    return value > 0.0f ? value : alpha * expm1f(value);
}

#endif /* AI_BASEON_C_SRC_NN_MATH_H_ */
