/**
 * @file graph_dynamic.h
 * @brief 动态 Q28。按本次输入确定量程，按层选择保存或重算点积。
 */
#ifndef AI4C_GRAPH_DYNAMIC_H_
#define AI4C_GRAPH_DYNAMIC_H_

enum graph_dynamic_activation {
    GRAPH_DYN_IDENTITY,
    GRAPH_DYN_RELU,
    GRAPH_DYN_RELU6,
    GRAPH_DYN_ABS,
    GRAPH_DYN_SILU,
    GRAPH_DYN_HARDSIGMOID,
    GRAPH_DYN_HARDSWISH
};

typedef struct graph_q28_scale {
    float input;
    float output;
    float unit;
    int32_t terms;
#if GRAPH_Q28_SILU
    uint64_t silu_key;
#endif
#if GRAPH_Q28_HARDSWISH
    int64_t slope;
#endif
} graph_q28_scale_t;

typedef struct graph_q28_row {
    int64_t multiplier;
    int64_t offset;
    int32_t fixed;
} graph_q28_row_t;

/* 动态量程取自实际累加值。BN 系数为负时两个端点的大小关系会反转。 */
static inline float graph_q28_real(const graph_q28_filter_t *filter, int32_t channel,
                                   int32_t sum, float step)
{
    float value = graph_rescale(sum, filter->scales[channel], step);

    if (filter->bias != NULL) {
        value += filter->bias[channel];
    }

    if (filter->bn_scale != NULL) {
        value = value * filter->bn_scale[channel] + filter->bn_offset[channel];
    }

    return value;
}

/* 调用方已检查绝对值小于 2^63。常见系数用单条有符号舍入指令。 */
static inline int64_t graph_q28_round(float value)
{
    const float magnitude = fabsf(value);

    if (magnitude < 2147483648.0f) {
        return nn_round_bounded_i32(value);
    }

    /* 此范围的 binary32 已是整数。按 2^32 拆分不会丢位，且可避免
     * 部分 32 位工具链为 float 到 int64_t 转换链接双精度软件运算。 */
    const float radix = 4294967296.0f;
    const uint32_t high = (uint32_t)(magnitude * (1.0f / radix));
    const uint32_t low = (uint32_t)(magnitude - (float)high * radix);
    const int64_t result = (int64_t)(((uint64_t)high << 32) | low);

    return value < 0.0f ? -result : result;
}

/* 单调激活可先在端点上限幅。SiLU 和 Hardswish 保留门控前的有符号尺度。 */
static inline float graph_q28_range(const graph_q28_filter_t *filter, float value)
{
    (void)filter;

#if GRAPH_Q28_RELU6
    if (filter->activation == GRAPH_DYN_RELU6 && value > 6.0f) {
        return 6.0f;
    }

#endif
#if GRAPH_Q28_HARDSIGMOID
    if (filter->activation == GRAPH_DYN_HARDSIGMOID) {
        value = value * (1.0f / 6.0f) + 0.5f;

        return value > 1.0f ? 1.0f : value;
    }

#endif
    return value;
}

/* 首遍只需比较通道边界的实值。偏置、负 BN 和不同权重步长均参与比较。 */
static inline int32_t graph_q28_peak(const graph_q28_filter_t *filter, float value, float *peak)
{
    if (!isfinite(value)) {
        return CNN_DATA_EXCEPTION;
    }

    const float mapped = graph_q28_range(filter, value);
    const float magnitude = filter->relu ? mapped : fabsf(mapped);

    *peak = magnitude > *peak ? magnitude : *peak;

    return CNN_NORMAL;
}

/* 整层共享一次除法。零张量及极小量程也必须向下一层提供正的步长。 */
static inline void graph_q28_scale(graph_q28_scale_t *scale, float peak)
{
    const float step = peak / 127.0f;

    scale->output = step > 1e-12f ? step : 1e-12f;
    scale->unit = 268435456.0f / scale->output;
#if GRAPH_Q28_SILU
    scale->silu_key = nn_silu_scale_q48(scale->output);
#endif
#if GRAPH_Q28_HARDSWISH
    /* 步长大于等于 3 时，非零输入的门已经饱和。 */
    const float bounded = scale->output < 3.0f ? scale->output : 3.0f;

    scale->slope = graph_q28_round(bounded * (268435456.0f / 6.0f));
#endif
}

/* 合并卷积、偏置、BN 和线性门控项。先验证最坏累加值，再转换到定点。 */
static inline graph_q28_row_t graph_q28_prepare(const graph_q28_filter_t *filter,
                                                int32_t channel, const graph_q28_scale_t *scale)
{
    float gain = filter->scales[channel] * scale->input;
    float bias = filter->bias == NULL ? 0.0f : filter->bias[channel];

    if (filter->bn_scale != NULL) {
        gain *= filter->bn_scale[channel];
        bias = bias * filter->bn_scale[channel] + filter->bn_offset[channel];
    }

#if GRAPH_Q28_HARDSIGMOID
    if (filter->activation == GRAPH_DYN_HARDSIGMOID) {
        gain *= 1.0f / 6.0f;
        bias = bias * (1.0f / 6.0f) + 0.5f;
    }

#endif
    const float multiplier = gain * scale->unit;
    const float offset = bias * scale->unit;
    const float bound = (fabsf(multiplier) + 1.0f) * (float)scale->terms * 16129.0f
                      + fabsf(offset) + 1.0f;

    if (!(bound < 8.0e18f)) {
        return (graph_q28_row_t){0, 0, 0};
    }

    return (graph_q28_row_t){graph_q28_round(multiplier), graph_q28_round(offset), 1};
}

/* 绝对值和非单调门控都在整数码上完成。未选中的激活在生成时裁掉。 */
static inline int8_t graph_q28_gate(const graph_q28_filter_t *filter,
                                    const graph_q28_scale_t *scale, int8_t code)
{
    (void)filter;
    (void)scale;

#if GRAPH_Q28_ABS
    if (filter->activation == GRAPH_DYN_ABS && code < 0) {
        return (int8_t)-code;
    }

#endif
#if GRAPH_Q28_SILU
    if (filter->activation == GRAPH_DYN_SILU) {
        return nn_silu_s8_code(code, scale->silu_key);
    }

#endif
#if GRAPH_Q28_HARDSWISH
    if (filter->activation == GRAPH_DYN_HARDSWISH) {
        const int64_t gate = (INT64_C(1) << 27) + code * scale->slope;

        if (gate < (INT64_C(1) << 28)) {
            return gate <= 0 ? 0 : graph_q28_code(code * gate, 0);
        }
    }

#endif
    return code;
}

/* 两种存储策略共用此处的舍入规则。超出安全范围时只对当前通道回退。 */
static inline int8_t graph_q28_encode(const graph_q28_filter_t *filter,
                                      const graph_q28_scale_t *scale, const graph_q28_row_t *row,
                                      int32_t channel, int32_t sum)
{
    int8_t code;

    if (row->fixed) {
        code = graph_q28_code(sum * row->multiplier + row->offset, filter->relu);
    } else {
        const float value = graph_q28_real(filter, channel, sum, scale->input);
        const float mapped = graph_q28_range(filter, value);

        code = graph_symmetric_code(filter->relu && mapped < 0.0f ? 0.0f : mapped, scale->output);
    }

    return graph_q28_gate(filter, scale, code);
}

typedef struct graph_q28_layout {
    int32_t batches;
    int32_t channels;
    int32_t plane;
} graph_q28_layout_t;

/* 先读完四字节累加值，再写对应的单字节。写入位置不会越过下个未读元素。 */
static void graph_q28_pack(const graph_q28_filter_t *filter, const graph_q28_scale_t *scale,
                            int8_t *buffer, graph_q28_layout_t layout)
{
    const int8_t *source = buffer;

    for (int32_t batch = 0; batch < layout.batches; batch++) {
        for (int32_t oc = 0; oc < layout.channels; oc++) {
            const graph_q28_row_t row = graph_q28_prepare(filter, oc, scale);

            for (int32_t i = 0; i < layout.plane; i++) {
                int32_t sum;

                memcpy(&sum, source, sizeof(sum));
                source += sizeof(sum);
                *buffer++ = graph_q28_encode(filter, scale, &row, oc, sum);
            }
        }
    }
}

#if GRAPH_Q28_CONV
#if GRAPH_Q28_POOL
/* 负 BN 反转顺序。池化前的激活均单调，故可以直接比较累加值。 */
static inline int32_t graph_q28_pair(int32_t a, int32_t b, int32_t reverse)
{
    return reverse ? (a < b ? a : b) : (a > b ? a : b);
}
#endif

/* 同一池化窗口的两行按列同步扫描。跨块只需暂存左列，奇数尾部不参与定标。 */
static int32_t graph_q28_conv(const graph_conv_t *cfg, const int8_t *input,
                              const graph_q28_filter_t *filter, int8_t *output, float *step)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t terms = inputs * s->kernel_height * s->kernel_width;
    const int32_t plane = s->height * s->width;
    const int32_t height = filter->pool_height == 2 ? 2 : 1;
    const int32_t width = filter->pool_height == 0 ? 1 : 2;
    const int32_t end_x = s->output_width / width * width;
    const int32_t end_y = s->output_height / height * height;
    const int32_t replay = GRAPH_Q28_REPLAY && filter->recompute;
    graph_q28_scale_t scale = {.input = *step, .terms = terms};
    float peak = 0.0f;

    for (int32_t run = 0; run <= replay; run++) {
        int8_t *cursor = output;

        for (int32_t batch = 0; batch < cfg->batches; batch++) {
            for (int32_t oc = 0; oc < cfg->outputs; oc++) {
                const int32_t first = (oc / outputs) * inputs;
                const int8_t *group = input + (batch * cfg->inputs + first) * plane;
                const int8_t *weights = filter->weights + oc * terms;
#if GRAPH_Q28_POOL
                const int32_t reverse = filter->bn_scale != NULL && filter->bn_scale[oc] < 0.0f;
#endif
                int32_t low = INT32_MAX;
                int32_t high = INT32_MIN;
#if GRAPH_Q28_REPLAY
                graph_q28_row_t row = {0};

                if (run) {
                    row = graph_q28_prepare(filter, oc, &scale);
                }

#endif
                for (int32_t y = 0; y < end_y; y += height) {
                    const int32_t top = y * s->stride_y - s->pad_y;
#if GRAPH_Q28_POOL
                    int32_t previous = 0;
#endif

                    for (int32_t x = 0; x < end_x;) {
                        const int32_t left = x * s->stride_x - s->pad_x;
                        const int32_t full = s->stride_x == 1 && s->dilation_x == 1 && left >= 0
                            && end_x - x >= GRAPH_TILE_WIDTH
                            && s->width - left - s->kernel_width >= GRAPH_TILE_WIDTH - 1;
                        const graph_window_t win = {top, left, full ? GRAPH_TILE_WIDTH : 1};
                        int32_t sums[GRAPH_TILE_WIDTH] = {0};

                        graph_window_int8(cfg, group, weights, win, sums);
#if GRAPH_Q28_POOL
                        if (height == 2) {
                            const graph_window_t below = {top + s->stride_y, left, win.outputs};
                            int32_t other[GRAPH_TILE_WIDTH] = {0};

                            graph_window_int8(cfg, group, weights, below, other);

                            for (int32_t i = 0; i < win.outputs; i++) {
                                sums[i] = graph_q28_pair(sums[i], other[i], reverse);
                            }
                        }

#endif
                        for (int32_t i = 0; i < win.outputs; i++) {
                            int32_t sum = sums[i];

#if GRAPH_Q28_POOL
                            if (width == 2) {
                                if (!((x + i) & 1)) {
                                    previous = sum;
                                    continue;
                                }

                                sum = graph_q28_pair(previous, sum, reverse);
                            }

#endif
#if GRAPH_Q28_REPLAY
                            if (run) {
                                *cursor++ = graph_q28_encode(filter, &scale, &row, oc, sum);
                                continue;
                            }

#endif
                            low = sum < low ? sum : low;
                            high = sum > high ? sum : high;

                            if (!replay) {
                                memcpy(cursor, &sum, sizeof(sum));
                                cursor += sizeof(sum);
                            }
                        }

                        x += win.outputs;
                    }
                }

                /* 各通道的权重尺度不同，必须将端点换算为实值后再合并。 */
                if (!run) {
                    const float a = graph_q28_real(filter, oc, low, scale.input);
                    const float b = graph_q28_real(filter, oc, high, scale.input);

                    if (graph_q28_peak(filter, a, &peak) != CNN_NORMAL
                            || graph_q28_peak(filter, b, &peak) != CNN_NORMAL) {
                        return CNN_DATA_EXCEPTION;
                    }
                }
            }
        }

        if (!run) {
            graph_q28_scale(&scale, peak);
            *step = scale.output;
        }
    }

    if (!replay) {
        const int32_t area = (end_y / height) * (end_x / width);
        const graph_q28_layout_t layout = {cfg->batches, cfg->outputs, area};

        graph_q28_pack(filter, &scale, output, layout);
    }

    return CNN_NORMAL;
}
#endif

#if GRAPH_Q28_LINEAR
/* 全连接共享整张量步长，多行输入以行优先次序存放。 */
static int32_t graph_q28_linear(const graph_dense_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, int8_t *output, float *step)
{
    const int32_t replay = GRAPH_Q28_REPLAY && filter->recompute;
    graph_q28_scale_t scale = {.input = *step, .terms = cfg->inputs};
    int8_t *cursor = output;
    float peak = 0.0f;

    for (int32_t i = 0; i < cfg->rows; i++) {
        const int8_t *src = input + i * cfg->inputs;

        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int8_t *weights = filter->weights + oc * cfg->inputs;
            const int32_t sum = graph_dot_s8(src, weights, (size_t)cfg->inputs);
            const float value = graph_q28_real(filter, oc, sum, scale.input);

            if (graph_q28_peak(filter, value, &peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

            if (!replay) {
                memcpy(cursor, &sum, sizeof(sum));
                cursor += sizeof(sum);
            }
        }
    }

    graph_q28_scale(&scale, peak);
    *step = scale.output;

    if (!replay) {
        const graph_q28_layout_t layout = {cfg->rows, cfg->outputs, 1};

        graph_q28_pack(filter, &scale, output, layout);
        return CNN_NORMAL;
    }

    /* 只读输入编码和权重，未分配的累加区不会被访问。 */
    for (int32_t i = 0; i < cfg->rows; i++) {
        const int8_t *src = input + i * cfg->inputs;

        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int8_t *weights = filter->weights + oc * cfg->inputs;
            const int32_t sum = graph_dot_s8(src, weights, (size_t)cfg->inputs);
            const graph_q28_row_t row = graph_q28_prepare(filter, oc, &scale);

            *cursor++ = graph_q28_encode(filter, &scale, &row, oc, sum);
        }
    }

    return CNN_NORMAL;
}
#endif

#endif
