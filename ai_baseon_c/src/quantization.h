/**
 * @file quantization.h
 * @brief 标量量化、舍入规则和循环网络隐藏状态的量化参数计算。
 */

#ifndef AI_BASEON_C_SRC_QUANTIZATION_H_
#define AI_BASEON_C_SRC_QUANTIZATION_H_

#include <math.h>
#include <stdint.h>

#include "../include/ai_baseon_c/nn_platform.h"
#include "kernels/nn_round.h"

/* 每项的绝对值最多为 255 × 128。将点积长度限制在 32896 项，
 * 即使分别按最坏情况估算原始点积和零点修正量，两者之差仍在 int32_t 范围内。 */
#define NN_MAX_MACS 32896u
#define NN_QUANT_BITS 28u /*!< 静态卷积和全连接共用的二进制小数位数。 */

/**
 * @brief 检查无符号字节编码的步长和零点。
 * @param[in] scale 量化步长。
 * @param[in] zero_point 零点编码。
 * @return 步长有限且为正，零点在字节范围内时为真。
 */
static inline int32_t nn_quant_metadata_is_valid(float scale, int32_t zero_point)
{
    return isfinite(scale) && scale > 0.0f && zero_point >= 0 && zero_point <= 255;
}

/**
 * @brief 按步长与零点编码并在窄化之前限制范围。
 * @param[in] value 待编码的浮点标量。
 * @param[in] scale 有限正步长。
 * @param[in] zero_point 零点编码，范围为 0 到 255。
 * @return 饱和到无符号字节的编码。
 */
static inline uint8_t nn_quantize_u8_scalar(float value, float scale, int32_t zero_point)
{
    const float normalized = value / scale;

    /* NaN 映射到零点。先按零点平移后的边界限幅，正负无穷也会落到对应端点。 */
    if (isnan(normalized)) {
        return (uint8_t)zero_point;
    }

    if (normalized <= (float)-zero_point) {
        return 0u;
    }

    if (normalized >= (float)(255 - zero_point)) {
        return 255u;
    }

    return (uint8_t)(nn_round_bounded_i32(normalized) + zero_point);
}

/**
 * @brief 按同一组参数编码一行浮点值。
 *
 * 公开入口已验证参数，循环网络的步长和零点由当前隐藏状态计算得到。
 * @param[in] input 连续浮点输入。
 * @param[in] count 元素个数。
 * @param[in] scale 有限正步长。
 * @param[in] zero_point 合法的字节零点。
 * @param[out] output 至少容纳同样元素个数的编码区。
 * @return 无。
 */
static inline void nn_quantize_u8_row(const float *input, uint32_t count, float scale,
                                      int32_t zero_point, uint8_t *output)
{
    for (uint32_t index = 0u; index < count; index++) {
        output[index] = nn_quantize_u8_scalar(input[index], scale, zero_point);
    }
}

/* 设为 0 可复现只依据隐藏状态极差定标的模型分数。 */
#ifndef NN_RECURRENT_INCLUDE_ZERO
#define NN_RECURRENT_INCLUDE_ZERO 1
#endif /* NN_RECURRENT_INCLUDE_ZERO */

#if NN_RECURRENT_INCLUDE_ZERO != 0 && NN_RECURRENT_INCLUDE_ZERO != 1
#error "NN_RECURRENT_INCLUDE_ZERO must be 0 or 1"
#endif /* NN_RECURRENT_INCLUDE_ZERO */

/**
 * @brief 依据本帧的隐藏值范围计算下一次反馈所需的量化参数。
 *
 * RNN 和 LSTM 每个时间步共用一组隐藏状态量化参数，整行算完后再确定步长。
 * @param[in] minimum 本帧最小值。
 * @param[in] maximum 本帧最大值。
 * @param[out] scale 量化步长。
 * @param[out] zero_point 无符号字节零点。
 * @return 无。
 */
static inline void nn_recurrent_quant_params(float minimum, float maximum, float *scale,
                                             int32_t *zero_point)
{
    *scale = (maximum - minimum) / 255.0f;

    if (*scale < 1e-9f) {
        /* 各值几乎相等时，极差无法反映幅度。例如整行都是 0.5，极差为零，
         * 但下一步仍需这个状态。改用绝对峰值定标，让峰值距零点约 128 级。 */
        const float low = fabsf(minimum);
        const float high = fabsf(maximum);
        const float magnitude = low > high ? low : high;

        if (magnitude > 1e-9f) {
            *scale = magnitude / 128.0f;
            *zero_point = minimum < 0.0f ? 255 : 0;
        } else {
            /* 整行接近零，仍需正步长，供后续量化做除法。 */
            *scale = 1e-9f;
            *zero_point = 0;
        }

        return;
    }

#if NN_RECURRENT_INCLUDE_ZERO
    /* 同号状态要让量程覆盖实数零。例如 [0.45, 0.50] 需要覆盖 [0, 0.50]，
     * 否则零点限位后最大可表示值仅为 0.05，整行都会饱和。 */
    if (minimum > 0.0f || maximum < 0.0f) {
        *scale = (minimum > 0.0f ? maximum : -minimum) / 255.0f;
        *zero_point = minimum > 0.0f ? 0 : 255;

        return;
    }

#endif /* NN_RECURRENT_INCLUDE_ZERO */
    /* 零点先限制在字节范围内，再向零截断。这里的取整规则与样本量化不同。 */
    const float offset = -minimum / *scale;

    *zero_point = (int32_t)(offset < 0.0f ? 0.0f : (offset > 255.0f ? 255.0f : offset));
}

#endif /* AI_BASEON_C_SRC_QUANTIZATION_H_ */
