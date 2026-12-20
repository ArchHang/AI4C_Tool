/*
 * Copyright (c) 2025, VeriSilicon Holdings Co., Ltd. All rights reserved
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its contributors
 * may be used to endorse or promote products derived from this software without
 * specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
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

/* 先限幅再舍入。恰好位于两个输出码中间时取偶数，批量路径须保持同一规则。 */
static uint8_t nn_q28_to_u8(int64_t value)
{
    const uint64_t unit = UINT64_C(1) << NN_QUANT_BITS;

    if (value <= 0) {
        return 0;
    }

    if ((uint64_t)value >= 255u * unit) {
        return 255;
    }

    /* 按最近值舍入，中点取偶数。例如 2.5 舍入到 2，3.5 舍入到 4。 */
    const uint64_t remainder = (uint64_t)value & (unit - 1u);
    uint32_t result = (uint32_t)((uint64_t)value >> NN_QUANT_BITS);

    if (remainder > unit / 2u || (remainder == unit / 2u && (result & 1u))) {
        result++;
    }

    return (uint8_t)result;
}

static uint8_t nn_requantize(int32_t sum, const nn_affine_t *quant)
{
    if (quant->bits == NN_AFFINE_BASE) {
        return nn_q28_to_u8((int64_t)sum * (int32_t)quant->multiplier + quant->offset);
    }

    const int32_t value = nn_affine_code(quant, sum);

    return (uint8_t)(value < 0 ? 0 : value);
}

/* 输出尺度确定后，按通道连续读取暂存的点积，将结果映射到 0 至 255。 */
static void nn_requantize_buffer(const int32_t *sums, uint32_t size, const nn_affine_t *quant,
                                 uint8_t *output)
{
#if NN_HAS_ARM_DSP
    if (quant->bits == NN_AFFINE_BASE) {
        /* 系数能放进 32 位时，Cortex-M4 可用 SMULL 得到完整的 64 位乘积。 */
        const int32_t multiplier = (int32_t)quant->multiplier;
        const int64_t bias = quant->offset;
        const uint64_t unit = UINT64_C(1) << NN_QUANT_BITS;

        for (uint32_t index = 0; index < size; index++) {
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
#endif

    if (quant->bits == NN_AFFINE_BASE) {
        for (uint32_t index = 0; index < size; index++) {
            output[index] =
                nn_q28_to_u8((int64_t)sums[index] * (int32_t)quant->multiplier + quant->offset);
        }
    } else {
        for (uint32_t index = 0; index < size; index++) {
            output[index] = nn_requantize(sums[index], quant);
        }
    }
}

#endif /* AI_BASEON_C_NN_CONV_REQUANT_H_ */
