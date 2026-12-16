/**
 * @file graph_quantization.h
 * @brief 有符号对称量化。权重和输入采用相同位宽，每行权重独立定标。
 */

#ifndef AI4C_GRAPH_QUANTIZATION_H_
#define AI4C_GRAPH_QUANTIZATION_H_

#if GRAPH_INT16
typedef int16_t graph_code_t;
typedef int64_t graph_acc_t;
#define GRAPH_CODE_LIMIT 32767.0f
#else
typedef int8_t graph_code_t;
typedef int32_t graph_acc_t;
#define GRAPH_CODE_LIMIT 127.0f
#endif

#if GRAPH_QUANTIZE
/* 生产者在检查结果时同时计算下一个算子的步长，只遍历一次浮点张量。 */
static inline int32_t graph_check_scale(const float *values, size_t count, float *step)
{
    float peak = 0.0f;

    for (size_t i = 0; i < count; i++) {
        const float magnitude = fabsf(values[i]);

        if (!isfinite(magnitude)) {
            return CNN_DATA_EXCEPTION;
        }

        if (magnitude > peak) {
            peak = magnitude;
        }
    }

    const float scale = peak / GRAPH_CODE_LIMIT;

    *step = scale > 1e-12f ? scale : 1e-12f;

    return CNN_NORMAL;
}

static inline float graph_rescale(graph_acc_t sum, float weight_scale, float input_scale)
{
    const float weighted = (float)sum * weight_scale;

#if GRAPH_WIDE_RESCALE
    /* 权重步长很大时，第一次乘法可能溢出。先乘较小的输入步长仍可能得到有限结果。 */
    if (!isfinite(weighted)) {
        return ((float)sum * input_scale) * weight_scale;
    }
#endif

    return weighted * input_scale;
}

/* 入口和上游算子已排除非有限值，可以直接比较绝对值并限幅。 */
static inline float graph_symmetric_scale(const float *input, size_t count)
{
    float maximum = 0.0f;

    for (size_t i = 0; i < count; i++) {
        const float magnitude = fabsf(input[i]);

        if (magnitude > maximum) {
            maximum = magnitude;
        }
    }

    const float scale = maximum / GRAPH_CODE_LIMIT;

    return scale > 1e-12f ? scale : 1e-12f;
}

/* 中点按最近偶数舍入。乘近似倒数可能把中点错分到相邻编码。 */
static inline graph_code_t graph_symmetric_code(float input, float scale)
{
    float value = input / scale;

    if (value > GRAPH_CODE_LIMIT) {
        value = GRAPH_CODE_LIMIT;
    } else if (value < -GRAPH_CODE_LIMIT) {
        value = -GRAPH_CODE_LIMIT;
    }

    return (graph_code_t)nn_round_bounded_i32(value);
}

static inline void graph_encode(const float *input, size_t count, graph_code_t *codes, float scale)
{
    for (size_t i = 0; i < count; i++) {
        codes[i] = graph_symmetric_code(input[i], scale);
    }
}

static inline float graph_quantize(const float *input, size_t count, graph_code_t *codes)
{
    const float scale = graph_symmetric_scale(input, count);

    graph_encode(input, count, codes, scale);

    return scale;
}

#if !GRAPH_INT16
/* 满量程无符号输入恒有 round(127*x/255) = x/2 向下取整。每个字节
 * 的最高位都被清除，因而字节序和输入地址对齐都不影响连续四项的结果。 */
static inline void graph_encode_full(const uint8_t *input, size_t count, int8_t *codes)
{
    size_t i = 0;

    for (; count - i >= 4u; i += 4u) {
        uint32_t bytes;

        memcpy(&bytes, input + i, sizeof(bytes));
        bytes = (bytes >> 1) & UINT32_C(0x7f7f7f7f);
        memcpy(codes + i, &bytes, sizeof(bytes));
    }

    for (; i < count; i++) {
        codes[i] = (int8_t)(input[i] >> 1);
    }
}

typedef struct graph_byte_ratio {
    int32_t zero_point;
    uint32_t peak;
    uint32_t rounding;
} graph_byte_ratio_t;

/* 令 d 为峰值码距。非中点到半码至少相隔 1/(2d)，Q16 乘数的误差
 * 至多 d/131072。偶数 d 的非中点间隔至少为 1/d，可再留 128 个低位
 * 调节中点方向。除 d=254 外，偶数 d 只有 d/2 这一个正中点。 */
static inline void graph_encode_ratio(const uint8_t *input, size_t count, int8_t *codes,
                                       const graph_byte_ratio_t *ratio)
{
    const uint32_t peak = ratio->peak;
    const uint32_t gain = ((127u << 16) + peak / 2u) / peak;

    for (size_t i = 0; i < count; i++) {
        const int32_t diff = (int32_t)input[i] - ratio->zero_point;
        const uint32_t distance = (uint32_t)(diff < 0 ? -diff : diff);
        const int32_t code = (int32_t)((distance * gain + ratio->rounding) >> 16);

        codes[i] = (int8_t)(diff < 0 ? -code : code);
    }
}
#endif

/* 输入范围只有 256 种距离。找到可能的最大值后即可结束扫描。 */
static inline int32_t graph_byte_peak(const uint8_t *input, size_t count, int32_t zero_point)
{
    const int32_t limit = zero_point > 127 ? zero_point : 255 - zero_point;
    int32_t peak = 0;

    for (size_t i = 0; i < count; i++) {
        const int32_t delta = (int32_t)input[i] - zero_point;
        const int32_t distance = delta < 0 ? -delta : delta;

        peak = distance > peak ? distance : peak;
        if (peak == limit) {
            break;
        }
    }

    return peak;
}

/* 步长沿用浮点参考的运算顺序。INT16、量程下限和多中点情形保留逐项编码。 */
static inline float graph_encode_bytes(const uint8_t *input, size_t count, graph_code_t *codes,
                                       float input_scale, int32_t zero_point)
{
    const int32_t distance = graph_byte_peak(input, count, zero_point);
    const float peak = (float)distance * input_scale;

    if (!isfinite(peak)) {
        return 0.0f;
    }

    const float step = peak / GRAPH_CODE_LIMIT;
    const float scale = step > 1e-12f ? step : 1e-12f;

#if !GRAPH_INT16
    if (distance == 0) {
        memset(codes, 0, count);
        return scale;
    }

    if (step >= 1e-12f && distance != 254) {
        if (distance == 255 && zero_point == 0) {
            graph_encode_full(input, count, codes);
            return scale;
        }

        /* 复现 binary32 在半码处的实际舍入方向，负值使用相反数。 */
        uint32_t rounding = 32768u;

        if ((distance & 1) == 0) {
            const float middle = (float)(distance / 2) * input_scale;

            rounding = graph_symmetric_code(middle, scale) == 64 ? 32896u : 32640u;
        }

        const graph_byte_ratio_t ratio = {zero_point, (uint32_t)distance, rounding};

        graph_encode_ratio(input, count, codes, &ratio);
        return scale;
    }

#endif
    for (size_t i = 0; i < count; i++) {
        const float value = (float)(input[i] - zero_point) * input_scale;

        codes[i] = graph_symmetric_code(value, scale);
    }

    return scale;
}
#endif

#endif
