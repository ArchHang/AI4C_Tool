/**
 * @file quantization.h
 * @brief 标量量化、舍入规则和循环网络隐藏状态的量化参数计算。
 */

#ifndef AI_BASEON_C_SRC_QUANTIZATION_H_
#define AI_BASEON_C_SRC_QUANTIZATION_H_

#include <math.h>
#include <stdint.h>

#include "../include/ai_baseon_c/nn_platform.h"

/* 每项的绝对值最多为 255 × 128。将点积长度限制在 32896 项，
 * 即使分别按最坏情况估算原始点积和零点修正量，两者之差仍在 int32_t 范围内。 */
#define NN_MAX_MACS 32896u
#define NN_QUANT_BITS 28u

static inline int32_t nn_quant_metadata_is_valid(float scale, int32_t zero_point)
{
    return isfinite(scale) && scale > 0.0f && zero_point >= 0 && zero_point <= 255;
}

/* 仅在以下 Arm 硬浮点配置中启用 VFP 舍入指令，其他配置使用 lrintf。 */
#if defined(__ARM_ARCH_7EM__) && defined(__ARM_FP) && ((__ARM_FP & 4) != 0)                        \
    && defined(__ARM_PCS_VFP) && (defined(__GNUC__) || defined(__clang__)) && NN_HAS_ARM_DSP
#define NN_ARM_HW_RNE_AVAILABLE 1
#else
#define NN_ARM_HW_RNE_AVAILABLE 0
#endif

#ifndef NN_USE_ARM_HW_RNE
#define NN_USE_ARM_HW_RNE NN_ARM_HW_RNE_AVAILABLE
#endif
#if NN_USE_ARM_HW_RNE != 0 && NN_USE_ARM_HW_RNE != 1
#error "NN_USE_ARM_HW_RNE must be 0 or 1"
#endif

/* 调用方已处理 NaN 和饱和值。传入的数在 (-255, 255) 内，可以直接舍入为整数。 */
static inline int32_t nn_round_bounded_i32(float value)
{
#if NN_USE_ARM_HW_RNE && NN_ARM_HW_RNE_AVAILABLE
    int32_t result;

    /* VCVTR 按 FPSCR 设置舍入，部署时应选择就近舍入、中点取偶。
     * 输出约束 =t 指定浮点寄存器，编译器直接读取其中的整数位模式，无需再次转换。 */
    __asm__ __volatile__("vcvtr.s32.f32 %0, %1" : "=t"(result) : "t"(value));

    return result;
#else
    return (int32_t)lrintf(value);
#endif
}

static inline uint8_t nn_quantize_u8_scalar(float value, float scale, int32_t zero_point)
{
    const float normalized = value / scale;

    /* NaN 映射到零点。先按零点平移后的边界限幅，正负无穷也会落到对应端点。 */
    if (isnan(normalized)) {
        return (uint8_t)zero_point;
    }

    if (normalized <= (float)-zero_point) {
        return 0;
    }

    if (normalized >= (float)(255 - zero_point)) {
        return 255;
    }

    return (uint8_t)(nn_round_bounded_i32(normalized) + zero_point);
}

/* RNN 和 LSTM 每个时间步共用一组隐藏状态量化参数，整行算完后再确定步长。 */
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
    } else {
        /* 零点先限制在字节范围内，再向零截断。这里的取整规则与样本量化不同。 */
        const float offset = -minimum / *scale;

        *zero_point = (int32_t)(offset < 0.0f ? 0.0f : (offset > 255.0f ? 255.0f : offset));
    }
}

#endif
