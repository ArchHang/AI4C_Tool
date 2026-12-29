/**
 * @file graph_silu_project.h
 * @brief 逐点投影、SiLU 和深度卷积之间的无损累加值传递。
 */

#ifndef GRAPH_PACKED_SILU
#define GRAPH_PACKED_SILU 1

#if defined(GRAPH_SILU_ESCAPE)
enum { GRAPH_SILU_BYTES = 2 };

/** @brief INT16_MIN 唯一表示重算。原值恰为 INT16_MIN 也走重算。 */
static inline void graph_silu_save(unsigned char *dst, int32_t sum)
{
    const int16_t code = (sum > INT16_MAX || sum < INT16_MIN) ? INT16_MIN : (int16_t)sum;

    memcpy(dst, &code, sizeof(code));
}

/** @brief 越界时仅重做一个短点积，不重复定标或激活。
 * @pre 原输入在投影结束前未被覆盖，terms ≤ 16，权重为当前输出通道的一行。
 */
static inline int32_t graph_silu_restore(const unsigned char *src, const int8_t *input,
                                        const int8_t *weights, size_t area, int32_t terms)
{
    int16_t code;
    int32_t sum = 0;

    memcpy(&code, src, sizeof(code));

    if (code != INT16_MIN) {
        return code;
    }

    /* 从原始输入的相同空间位置逐通道取数，保持权重顺序。 */
    for (int32_t i = 0; i < terms; i++) {
        sum += (int32_t)input[(size_t)i * area] * weights[i];
    }

    return sum;
}
#else
enum { GRAPH_SILU_BYTES = 3 };

/* 转换器保证 128 × 127 × 输入通道数不超过 2^23-1。
 * 使用偏移二进制，避免负数移位及非对齐的宽访问。 */
static inline void graph_silu_save(unsigned char *dst, int32_t sum)
{
    const uint32_t code = (uint32_t)(sum + 8388608);

    dst[0] = (unsigned char)code;
    dst[1] = (unsigned char)(code >> 8);
    dst[2] = (unsigned char)(code >> 16);
}
#endif

/* 保留投影的两次浮点舍入、偏置与 BN 次序，负系数也适用。 */
static inline float graph_silu_affine(const graph_filter_int8_t *filter, int32_t c, int32_t sum,
                                      float input_step)
{
    const float bias = filter->bias ? filter->bias[c] : 0.0f;
    const float value = graph_rescale(sum, filter->scales[c], input_step) + bias;

    return graph_postprocess(value, filter->post, c);
}

/**
 * @brief 原位缩窄一个平面，写回深度卷积所需的编码和对齐的步长。
 * @pre 目标起址不高于输入，每平面至少八项。当前平面完全消费后才写步长。
 */
static void graph_silu_compact_plane(const graph_filter_int8_t *filter, int32_t c,
                                      const unsigned char *src, size_t area,
#if defined(GRAPH_SILU_ESCAPE)
                                      const int8_t *input, int32_t terms,
#endif
                                      float input_step, float step, float *dst)
{
    const float factor = step >= 12.0f ? 98304.0f : step * 8192.0f;
    int8_t *bytes = (int8_t *)(void *)dst;
    int32_t peak = 0;

    for (size_t i = 0; i < area; i++) {
#if defined(GRAPH_SILU_ESCAPE)
        const int32_t sum = graph_silu_restore(src, input + i, filter->weights + c * terms,
                                                area, terms);
#else
        const int32_t raw = src[0] | ((int32_t)src[1] << 8) | ((int32_t)src[2] << 16);
        const int32_t sum = raw - 8388608;
#endif
        const float value = graph_silu_affine(filter, c, sum, input_step);
        const int16_t code = graph_silu16_code(value, step, factor);
        const int32_t magnitude = code < 0 ? -(int32_t)code : (int32_t)code;

        src += GRAPH_SILU_BYTES;
        memcpy(bytes + 2u * i, &code, sizeof(code));
        peak = magnitude > peak ? magnitude : peak;
    }

    const float channel_step = graph_silu16_value(peak, step) / 127.0f;
    const float scale = channel_step > 1e-12f ? channel_step : 1e-12f;

    graph_silu16_encode(bytes, area, step, scale);
    dst[area / 4u] = scale;
}

/**
 * @brief 以整数端点取得全张量量程，保持原有 SiLU 网格及逐通道缩放。
 * @pre 单样本无填充逐点投影。空间长度和输入通道数为八的倍数，输出通道为四的倍数。
 * @return 非有限端点拒绝进入激活编码。
 */
static int32_t graph_project_silu(const graph_conv_t *cfg, const int8_t *input,
                                  const graph_filter_int8_t *filter, float step, float *output)
{
    const size_t area = (size_t)cfg->spatial.width * cfg->spatial.height;
    unsigned char *storage = (unsigned char *)(void *)output;
    float maximum = 0.0f;

#if defined(GRAPH_NEON_POINTWISE4) && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
    enum { rows = 4, width = 8 };
#else
    enum { rows = 1, width = 4 };
#endif

    /* 各行独立归约两个端点。仅相邻行共享输入，点积次序不改变。 */
    for (int32_t c = 0; c < cfg->outputs; c += rows) {
        const int8_t *w = filter->weights + c * cfg->inputs;
        int32_t low[rows] = {0};
        int32_t high[rows] = {0};

        for (size_t p = 0; p < area; p += width) {
            int32_t sums[rows][width];

#if defined(GRAPH_NEON_POINTWISE4) && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
            graph_neon_pointwise4(input + p, w, area, cfg->inputs, sums);
#elif GRAPH_DSP_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
            graph_dsp_pointwise(input + p, w, area, cfg->inputs, sums[0]);
#else
            /* 标量参考路径。 */
            for (int32_t k = 0; k < width; k++) {
                int32_t dot = 0;

                for (int32_t i = 0; i < cfg->inputs; i++) {
                    dot += (int32_t)input[(size_t)i * area + p + k] * w[i];
                }

                sums[0][k] = dot;
            }
#endif

            for (int32_t row = 0; row < rows; row++) {
                unsigned char *dst = storage + GRAPH_SILU_BYTES * ((size_t)(c + row) * area + p);

                for (int32_t k = 0; k < width; k++) {
                    const int32_t sum = sums[row][k];

                    low[row] = (p == 0 && k == 0) || sum < low[row] ? sum : low[row];
                    high[row] = (p == 0 && k == 0) || sum > high[row] ? sum : high[row];
                    graph_silu_save(dst + GRAPH_SILU_BYTES * k, sum);
                }
            }
        }

        for (int32_t row = 0; row < rows; row++) {
            const float a = graph_silu_affine(filter, c + row, low[row], step);
            const float b = graph_silu_affine(filter, c + row, high[row], step);

            if (!isfinite(a) || !isfinite(b)) {
                return CNN_DATA_EXCEPTION;
            }

            maximum = fabsf(a) > maximum ? fabsf(a) : maximum;
            maximum = fabsf(b) > maximum ? fabsf(b) : maximum;
        }
    }

    /* 每通道先读取整数和，再原位写宽码。最终 area + 4 字节不会覆盖下一通道。 */
    const float scale = maximum / 32767.0f;

    for (int32_t c = 0; c < cfg->outputs; c++) {
        const unsigned char *src = storage + GRAPH_SILU_BYTES * (size_t)c * area;

        graph_silu_compact_plane(filter, c, src, area,
#if defined(GRAPH_SILU_ESCAPE)
                                 input, cfg->inputs,
#endif
                                 step,
                                 scale > 1e-12f ? scale : 1e-12f,
                                 output + (size_t)c * (area / 4u + 1u));
    }

    return CNN_NORMAL;
}

#endif
