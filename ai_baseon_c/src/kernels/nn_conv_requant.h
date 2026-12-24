/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file nn_conv_requant.h
 * @brief 将卷积点积转换为 ReLU 后的无符号输出码。
 *
 * 动态路径按通道调用 nn_prepare_requant，随后逐点转换或批量读取缓存的点积。
 * 静态路径已携带定点系数，可直接使用 nn_q28_to_u8 完成舍入和饱和。
 * 两条路径都在截断前保留宽乘积，避免偏置相加前发生溢出。
 */

#ifndef AI_BASEON_C_NN_CONV_REQUANT_H_
#define AI_BASEON_C_NN_CONV_REQUANT_H_

#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "../quantization.h"
#include "nn_requant.h"

/**
 * @brief 将卷积的浮点比例和偏置折算为逐通道整数重定标参数。
 * @param[in] multiplier 输入步长与权重步长之积。
 * @param[in] bias 通道的浮点偏置。
 * @param[in] scale 有限且为正的输出步长。
 * @return 包含移位信息的定点变换参数。
 */
static nn_affine_t nn_prepare_requant(float multiplier, float bias, float scale)
{
    /* 目标是 (sum * multiplier + bias) / scale。先把乘数和偏置换算到输出尺度，
     * 再放大 2^28 倍保存为整数，这样每个通道只需做一次系数转换。 */
    const double unit = (double)(UINT64_C(1) << NN_QUANT_BITS);
    const double fixed_multiplier = (double)multiplier / (double)scale * unit;
    const double fixed_bias = (double)bias / (double)scale * unit;

    /* 通道倍率和偏置均已验证为有限值。常用区间保留双精度舍入规则，
     * 极大或过小的倍率在进入像素循环之前选择独立的二进制指数。 */
    if (fixed_multiplier >= NN_AFFINE_FAST_MIN && fixed_multiplier <= (double)INT32_MAX
        && fabs(fixed_bias) < 0x1p62) {
        return (nn_affine_t){llrint(fixed_multiplier), llrint(fixed_bias), NN_QUANT_BITS, 0};
    }

    return nn_affine_rescale(multiplier, bias, (float)unit / scale);
}

/**
 * @brief 将带 28 位小数的结果按最近偶数舍入并饱和到字节。
 *
 * 先限幅再舍入。恰好位于两个输出码中间时取偶数，批量路径须保持同一规则。
 * @param[in] value 已含输出偏置的定点值。
 * @return 范围为 0 到 255 的编码。
 */
static uint8_t nn_q28_to_u8(int64_t value)
{
    const uint32_t unit = UINT32_C(1) << NN_QUANT_BITS;
    const uint32_t low = (uint32_t)value;

    /* 负数转为无符号后也落在上界之外。只有范围内的值才截取整数部分。 */
    if ((uint64_t)value >= UINT64_C(255) * unit) {
        return value < 0 ? 0u : 255u;
    }

    /* 低字含全部小数和整数的奇偶位。先按最高小数位进位，
     * 仅在“偶数 + 恰好半个单位”时撤销进位，例如 2.5 得 2，3.5 得 4。 */
    const uint32_t whole = (uint32_t)((uint64_t)value >> NN_QUANT_BITS);
    const uint32_t carry = (low >> (NN_QUANT_BITS - 1u)) & 1u;
    const uint32_t even_half = (low & (2u * unit - 1u)) == unit / 2u;

    return (uint8_t)(whole + carry - even_half);
}

/**
 * @brief 按通道的移位和倍率对一个点积舍入与限幅。
 * @param[in] sum 已校正零点的点积。
 * @param[in] quant 当前通道的重定标参数。
 * @return ReLU 后的无符号输出码。
 */
static uint8_t nn_requantize(int32_t sum, const nn_affine_t *quant)
{
    if (quant->bits == NN_AFFINE_BASE) {
        return nn_q28_to_u8((int64_t)sum * (int32_t)quant->multiplier + quant->offset);
    }

    const int32_t value = nn_affine_code(quant, sum);

    return (uint8_t)(value < 0 ? 0 : value);
}

/**
 * @brief 沿通道连续重定标已缓存的点积。
 *
 * 输出尺度确定后，按通道连续读取暂存的点积，将结果映射到 0 至 255。
 * @param[in] sums 连续点积数组。
 * @param[in] count 点积数。
 * @param[in] quant 当前通道的重定标参数。
 * @param[out] output 与点积数等长的输出码数组。
 * @return 无。
 */
static void nn_requantize_buffer(const int32_t *sums, uint32_t count, const nn_affine_t *quant,
                                 uint8_t *output)
{
#if NN_HAS_ARM_DSP
    if (quant->bits == NN_AFFINE_BASE) {
        /* 系数能放进 32 位时，Cortex-M4 可用 SMULL 得到完整的 64 位乘积。 */
        const int32_t multiplier = (int32_t)quant->multiplier;
        const int64_t bias = quant->offset;
        const uint64_t unit = UINT64_C(1) << NN_QUANT_BITS;

        for (uint32_t index = 0; index < count; index++) {
            const int64_t value = (int64_t)sums[index] * multiplier + bias;
            uint32_t result;

            if (value <= 0) {
                result = 0;
            } else if ((uint64_t)value >= 255u * unit) {
                result = 255;
            } else {
                const uint32_t remainder = (uint32_t)value & (uint32_t)(unit - 1u);

                result = (uint32_t)((uint64_t)value >> NN_QUANT_BITS);

                /* 加半个单位减一，再加整数最低位。恰好一半时只有奇数进位，
                 * 与 nn_q28_to_u8 舍入一致，且无需单独判断中点。 */
                result += (remainder + (uint32_t)(unit / 2u - 1u) + (result & 1u)) >> NN_QUANT_BITS;
            }

            output[index] = (uint8_t)result;
        }

        return;
    }
#endif /* NN_HAS_ARM_DSP */

    if (quant->bits == NN_AFFINE_BASE) {
        for (uint32_t index = 0u; index < count; index++) {
            output[index] =
                nn_q28_to_u8((int64_t)sums[index] * (int32_t)quant->multiplier + quant->offset);
        }
    } else {
        for (uint32_t index = 0u; index < count; index++) {
            output[index] = nn_requantize(sums[index], quant);
        }
    }
}

#endif /* AI_BASEON_C_NN_CONV_REQUANT_H_ */
