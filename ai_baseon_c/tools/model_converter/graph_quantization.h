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

/* 字节入口的仿射解码是单调的。只需解码两个端点就能求峰值。
 * 编码仍严格按先解码、再除以步长的顺序执行，避免半码误差。 */
static inline float graph_encode_bytes(const uint8_t *input, size_t count, graph_code_t *codes,
                                       float input_scale, int32_t zero_point)
{
    uint8_t low = UINT8_MAX;
    uint8_t high = 0;

    for (size_t i = 0; i < count; i++) {
        const uint8_t value = input[i];

        low = value < low ? value : low;
        high = value > high ? value : high;
    }

    const int32_t left = zero_point - low;
    const int32_t right = high - zero_point;
    const float peak = (float)(left > right ? left : right) * input_scale;

    if (!isfinite(peak)) {
        return 0.0f;
    }

    const float step = peak / GRAPH_CODE_LIMIT;
    const float scale = step > 1e-12f ? step : 1e-12f;

    for (size_t i = 0; i < count; i++) {
        const float value = (float)(input[i] - zero_point) * input_scale;

        codes[i] = graph_symmetric_code(value, scale);
    }

    return scale;
}
#endif

#endif
