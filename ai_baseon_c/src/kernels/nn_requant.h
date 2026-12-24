/**
 * @file nn_requant.h
 * @brief 逐通道整数重定标。按倍率的二进制指数选择移位，偏置沿用同一单位。
 */

#ifndef NN_REQUANT_H_
#define NN_REQUANT_H_

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_
#include "nn_round.h"
#endif /* AI_BASEON_C_SRC_KERNELS_NN_ROUND_H_ */

enum {
    NN_AFFINE_INVALID = -512, /*!< 无法表示的通道参数，禁止送入重定标。 */
    NN_AFFINE_BASE = 28,      /*!< 常用路径的二进制小数位数。 */
    /* Q28 乘数达到 4096 时，单次舍入的相对误差至多为 1/8192。 */
    NN_AFFINE_FAST_MIN = 4096,
    NN_AFFINE_MAX = 48 /*!< 自适应定点参数的小数位上限。 */
};

/** @brief 将整数点积映射到输出码的定点参数。 */
typedef struct nn_affine {
    int64_t multiplier;  /*!< 点积倍率的整数尾数。 */
    int64_t offset;      /*!< 与倍率共用二进制尺度的偏置。 */
    int32_t bits;        /*!< 二进制移位位数，特殊值见上方枚举。 */
    int32_t center_code; /*!< 极端倍率下中心位置的输出码。 */
} nn_affine_t;

#if FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && defined(__SIZEOF_FLOAT__)        \
    && __SIZEOF_FLOAT__ == 4 && defined(__FLOAT_WORD_ORDER__) && defined(__BYTE_ORDER__)           \
    && __FLOAT_WORD_ORDER__ == __BYTE_ORDER__
#define NN_AFFINE_BINARY32 1
#else
#define NN_AFFINE_BINARY32 0
#endif /* FLT_RADIX */

/**
 * @brief 构造可精确表示的二进制缩放因子。
 *
 * 输入范围为 -97 至 100，只需要生成正规数。
 * @param[in] shift 正规数范围内的二进制指数。
 * @return 二的给定次幂。
 */
static inline float nn_affine_power(int32_t shift)
{
#if NN_AFFINE_BINARY32
    const uint32_t word = (uint32_t)(shift + 127) << 23;
    float power;

    memcpy(&power, &word, sizeof(power));

    return power;
#else
    return ldexpf(1.0f, shift);
#endif /* NN_AFFINE_BINARY32 */
}

/**
 * @brief 求定点倍率在有符号尾数中可用的移位空间。
 *
 * 返回 frexp 对应的指数。极小值不需要超过 48 位小数。
 * @param[in] value 待分解的浮点倍率。
 * @return 用于选择移位的二进制指数。
 */
static inline int32_t nn_affine_exponent(float value)
{
#if NN_AFFINE_BINARY32
    uint32_t word;

    memcpy(&word, &value, sizeof(word));

    return (int32_t)((word >> 23) & 255u) - 126;
#else
    int exponent = 0;

    if (value == 0.0f) {
        return -126;
    }

    (void)frexpf(value, &exponent);

    return (int32_t)exponent;
#endif /* NN_AFFINE_BINARY32 */
}

/**
 * @brief 在浮点数有小数时舍入，在大幅值区间保留有效整数位。
 *
 * 当输入量级超过 2^31 时，binary32 已没有小数。转换前拆成两个无符号字，
 * 避免部分 32 位编译器为 float 到 int64_t 转换链接双精度软件运算。
 * @param[in] value 可转换为有符号 64 位整数的有限系数。
 * @return 按当前浮点舍入方式得到的整数。
 */
static inline int64_t nn_affine_round(float value)
{
    const float magnitude = fabsf(value);

    if (magnitude < 2147483648.0f) {
        return nn_round_bounded_i32(value);
    }

    const float radix = 4294967296.0f;
    const uint32_t high = (uint32_t)(magnitude * (1.0f / radix));
    const uint32_t low = (uint32_t)(magnitude - (float)high * radix);
    const int64_t result = (int64_t)(((uint64_t)high << 32) | low);

    return value < 0.0f ? -result : result;
}

/**
 * @brief 联合调整倍率与偏置的指数，使整数乘加保留有效位。
 *
 * 输入为按 2^base 放大的倍率与偏置。保留有符号乘数的 31 个幅度位，
 * 其与任意 INT32 的乘积小于 2^62。偏置再占用不足 2^62，求和不会越界。
 * @param[in] gain 已放大的倍率。
 * @param[in] bias 与倍率同尺度的偏置。
 * @param[in] base 已有的二进制小数位数。
 * @return 具有共同移位的整数倍率和偏置。
 */
static inline nn_affine_t nn_affine_normalize(float gain, float bias, int32_t base)
{
    const int32_t gain_shift = 31 - nn_affine_exponent(gain);
    const int32_t bias_shift = 62 - nn_affine_exponent(bias);
    const int32_t headroom = gain_shift < bias_shift ? gain_shift : bias_shift;
    const int32_t shift = headroom < NN_AFFINE_MAX - base ? headroom : NN_AFFINE_MAX - base;
    const int32_t bits = base + shift;

    /* 位移只在通道准备阶段使用。先缩放再取整，避免对已舍入的 Q28 补零。 */
    const float factor = nn_affine_power(shift);
    const int32_t multiplier = nn_round_bounded_i32(gain * factor);
    const int64_t offset = nn_affine_round(bias * factor);

    return (nn_affine_t){multiplier, offset, bits, 0};
}

/**
 * @brief 在零交点附近修正倍率与偏置独立舍入带来的抵消误差。
 *
 * 斜率和偏置分别缩放可能破坏精确抵消。K 小于 22 且零交点落在点积范围时，
 * 单步变化至少为 512 个码。保留最靠近零交点的整数位置，避免尾差被放大。
 * K 非正时，该位置的小偏置另行编码，逐点运算仍使用整数。
 * @param[in] row 归一化后的整数参数。
 * @param[in] gain 原始增益。
 * @param[in] bias 原始偏置。
 * @param[in] unit 将浮点结果换算成初始定点单位的比例。
 * @return 修正后的通道参数。
 */
static inline nn_affine_t nn_affine_center(nn_affine_t row, float gain, float bias, float unit)
{
    if (row.bits >= 22 || row.multiplier == 0 || gain == 0.0f) {
        return row;
    }

    const float root = -bias / gain;

    if (!(root >= -0x1p31f && root < 0x1p31f)) {
        return row;
    }

    const int32_t center = nn_round_bounded_i32(root);
    const volatile float product = (float)center * gain;
    const float residual = product + bias;

    if (row.bits <= 0 || residual == 0.0f) {
        const float code = residual * (unit * 0x1p-28f);

        row.offset = -(int64_t)center * row.multiplier;
        row.center_code =
            code <= -255.0f ? -255 : (code >= 255.0f ? 255 : nn_round_bounded_i32(code));
    }

    return row;
}

#if defined(__GNUC__) && defined(__arm__) && !defined(__clang__)
/* 将一次性的指数分解留在通道边界，减少 M 系列像素循环的寄存器压力。 */
#define NN_AFFINE_SETUP __attribute__((noinline, unused))
#else
#define NN_AFFINE_SETUP inline
#endif /* __GNUC__ */

/**
 * @brief 为通道选择可表示的整数乘加与移位参数。
 *
 * 若连预放大的浮点倍率都无法表示，先把共同指数降低 80 位。最小输出步长
 * 为 1e-12，所以调整后的比例小于 1。该处理只在通道边界执行一次。
 * @param[in] gain 点积增益。
 * @param[in] bias 浮点偏置。
 * @param[in] unit 将浮点结果换算成初始定点单位的比例。
 * @return 通道参数，无法表示时 bits 为 NN_AFFINE_INVALID。
 */
static NN_AFFINE_SETUP nn_affine_t nn_affine_rescale(float gain, float bias, float unit)
{
    const float multiplier = gain * unit;
    const float offset = bias * unit;
    nn_affine_t row;

    if (isfinite(multiplier) && isfinite(offset)) {
        row = nn_affine_normalize(multiplier, offset, NN_AFFINE_BASE);
    } else {
        if (!isfinite(gain) || !isfinite(bias) || !isfinite(unit)) {
            return (nn_affine_t){0, 0, NN_AFFINE_INVALID, 0};
        }

        const float reduced = unit * 0x1p-80f;

        row = nn_affine_normalize(gain * reduced, bias * reduced, NN_AFFINE_BASE - 80);
    }

    return nn_affine_center(row, gain, bias, unit);
}

#undef NN_AFFINE_SETUP

/**
 * @brief 计算单个有符号输出码，在移位前处理零交点与饱和。
 *
 * 允许负移位。先限幅再用乘法放大，避免对负数做左移及越宽移位。
 * @param[in] row 有效的定点通道参数。
 * @param[in] sum 整数点积。
 * @return 重定标后的编码，调用方再按激活范围限幅。
 */
static inline int32_t nn_affine_code(const nn_affine_t *row, int32_t sum)
{
    const int64_t value = (int64_t)sum * (int32_t)row->multiplier + row->offset;
    const int32_t bits = row->bits;

    if (bits <= 0) {
        if (value == 0) {
            return row->center_code;
        }

        if (bits <= -8 || value >= 255 || value <= -255) {
            return value > 0 ? 255 : -255;
        }

        const int32_t scaled = (int32_t)value * (1 << -bits);

        return scaled < -255 ? -255 : (scaled > 255 ? 255 : scaled);
    }

    const uint64_t magnitude = (uint64_t)(value < 0 ? -value : value);
    const uint64_t half = UINT64_C(1) << (bits - 1);
    const uint64_t integer = magnitude >> bits;
    const uint64_t rounded = (magnitude + half - 1u + (integer & 1u)) >> bits;
    const int32_t code = rounded > 255u ? 255 : (int32_t)rounded;

    return value < 0 ? -code : code;
}

#endif /* NN_REQUANT_H_ */
