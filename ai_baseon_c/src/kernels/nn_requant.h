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
#endif

enum {
    NN_AFFINE_INVALID = -512,
    NN_AFFINE_BASE = 28,
    /* Q28 乘数达到 4096 时，单次舍入的相对误差至多为 1/8192。 */
    NN_AFFINE_FAST_MIN = 4096,
    NN_AFFINE_MAX = 48
};

typedef struct nn_affine {
    int64_t multiplier;
    int64_t offset;
    int32_t bits;
    int32_t center_code;
} nn_affine_t;

#if FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && defined(__SIZEOF_FLOAT__)        \
    && __SIZEOF_FLOAT__ == 4 && defined(__FLOAT_WORD_ORDER__) && defined(__BYTE_ORDER__)           \
    && __FLOAT_WORD_ORDER__ == __BYTE_ORDER__
#define NN_AFFINE_BINARY32 1
#else
#define NN_AFFINE_BINARY32 0
#endif

/* 输入范围为 -97 至 100，只需要生成正规数。 */
static inline float nn_affine_power(int32_t shift)
{
#if NN_AFFINE_BINARY32
    const uint32_t word = (uint32_t)(shift + 127) << 23;
    float power;

    memcpy(&power, &word, sizeof(power));

    return power;
#else
    return ldexpf(1.0f, shift);
#endif
}

/* 返回 frexp 对应的指数。极小值不需要超过 48 位小数。 */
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
#endif
}

/* 当输入量级超过 2^31 时，binary32 已没有小数。转换前拆成两个无符号字，
 * 避免部分 32 位编译器为 float 到 int64_t 转换链接双精度软件运算。 */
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

/* 输入为按 2^base 放大的倍率与偏置。保留有符号乘数的 31 个幅度位，
 * 其与任意 INT32 的乘积小于 2^62。偏置再占用不足 2^62，求和不会越界。 */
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

/* 斜率和偏置分别缩放可能破坏精确抵消。K 小于 22 且零交点落在点积范围时，
 * 单步变化至少为 512 个码。保留最靠近零交点的整数位置，避免尾差被放大。
 * K 非正时，该位置的小偏置另行编码，逐点运算仍使用整数。 */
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
#endif

/* 若连预放大的浮点倍率都无法表示，先把共同指数降低 80 位。最小输出步长
 * 为 1e-12，所以调整后的比例小于 1。该处理只在通道边界执行一次。 */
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

/* 允许负移位。先限幅再用乘法放大，避免对负数做左移及越宽移位。 */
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

#endif
