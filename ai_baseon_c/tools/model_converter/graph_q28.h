/**
 * @file graph_q28.h
 * @brief 相邻整数算子直接传递有符号编码。动态路径只在通道边界计算尺度。
 */
#ifndef AI4C_GRAPH_Q28_H_
#define AI4C_GRAPH_Q28_H_

typedef struct graph_q28_filter {
    const int8_t *weights;
#if GRAPH_Q28_STATIC
    const int64_t *rows;
#if GRAPH_Q28_LUT
    const int8_t *lookup;
#endif
#else
    const float *scales;
    const float *bias;
    const float *bn_scale;
    const float *bn_offset;
    int32_t pool_height;
#endif
    int32_t relu;
} graph_q28_filter_t;

#if GRAPH_Q28_MEAN
typedef struct graph_q28_mean {
    int32_t planes;
    int32_t height;
    int32_t width;
    int32_t kernel_height;
    int32_t kernel_width;
    int32_t relu;
} graph_q28_mean_t;
#endif

/* 先限幅，再对绝对值取最近偶数。避免对负数右移或对 INT64_MIN 取反。 */
static inline int8_t graph_q28_code(int64_t value, int32_t relu)
{
    const int64_t limit = INT64_C(127) << 28;

    if (value >= limit) {
        return 127;
    }

#if GRAPH_Q28_RELU
    (void)relu;

    if (value <= 0) {
        return 0;
    }

    const uint64_t magnitude = (uint64_t)value;
#else
    if (value <= 0 && relu) {
        return 0;
    }

    if (value <= -limit) {
        return -127;
    }

    const uint64_t magnitude = (uint64_t)(value < 0 ? -value : value);
#endif
    /* 加半单位减一，仅在整数部分为奇数时补一，实现中点取偶数。 */
    const uint64_t increment = UINT32_C(0x07ffffff) + ((magnitude >> 28) & 1u);
    const int32_t code = (int32_t)((magnitude + increment) >> 28);

    return (int8_t)(value < 0 ? -code : code);
}

#if GRAPH_Q28_STATIC
typedef struct graph_q28_target {
    int8_t *data;
#if GRAPH_Q28_RESIDUAL
    const int8_t *skip;
    int64_t skip_gain;
#endif
} graph_q28_target_t;

/* 定点累加值一次舍入到查表网格，避免先截成 INT8 再对激活值舍入。 */
static inline int8_t graph_q28_store(const graph_q28_filter_t *filter, int64_t value)
{
#if GRAPH_Q28_LUT
    if (filter->lookup != NULL) {
        const int64_t limit = (int64_t)GRAPH_Q28_RADIUS << 28;
        const int64_t bounded = value < -limit ? -limit : (value > limit ? limit : value);
        const uint64_t mag = (uint64_t)(bounded < 0 ? -bounded : bounded);
        const uint64_t extra = UINT32_C(0x07ffffff) + ((mag >> 28) & 1u);
        const int32_t code = (int32_t)((mag + extra) >> 28);
        const int32_t index = GRAPH_Q28_RADIUS + (bounded < 0 ? -code : code);

        return filter->lookup[index];
    }

#endif
    return graph_q28_code(value, filter->relu);
}

/* 将跳连输入换算到投影输出的 Q28 单位。两路相加后再统一舍入和限幅。 */
static inline void graph_q28_write(const graph_q28_filter_t *filter,
                                   graph_q28_target_t *target, int64_t value)
{
#if GRAPH_Q28_RESIDUAL
    if (target->skip != NULL) {
        value += target->skip_gain * (int64_t)(*target->skip);
        target->skip++;
    }

#endif
    *target->data++ = graph_q28_store(filter, value);
}
#else
typedef struct graph_q28_layout {
    int32_t batches;
    int32_t channels;
    int32_t plane;
    int32_t terms;
} graph_q28_layout_t;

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

/* 按输出编码单位生成系数。单精度 MCU 不需要为每个通道调用双精度数学库。 */
static int32_t graph_q28_prepare(const graph_q28_filter_t *filter, int32_t channel,
                                 float input_step, float unit, int32_t terms,
                                 int64_t row[2])
{
    float gain = filter->scales[channel] * input_step;
    float bias = filter->bias == NULL ? 0.0f : filter->bias[channel];

    if (filter->bn_scale != NULL) {
        gain *= filter->bn_scale[channel];
        bias = bias * filter->bn_scale[channel] + filter->bn_offset[channel];
    }

    const float multiplier = gain * unit;
    const float offset = bias * unit;
    const float bound = (fabsf(multiplier) + 1.0f) * (float)terms * 16129.0f + fabsf(offset) + 1.0f;

    /* 预留舍入和上界计算的误差。非有限值或范围过大时逐点还原。 */
    if (!(bound < 8.0e18f)) {
        return 0;
    }

    row[0] = graph_q28_round(multiplier);
    row[1] = graph_q28_round(offset);

    return 1;
}

/* 同一片内存先存四字节累加值，再按正序压缩成单字节，写指针不会越过读指针。
 * 用 memcpy 访问对象表示，避免将浮点工作区强制解释为 int32_t 数组。 */
static void graph_q28_pack(const graph_q28_layout_t *layout, const graph_q28_filter_t *filter,
                            float input_step, float output_step, int8_t *buffer)
{
    const int32_t plane = layout->plane;
    const int32_t terms = layout->terms;
    const float unit = 268435456.0f / output_step;
    const int8_t *source = buffer;

    for (int32_t batch = 0; batch < layout->batches; batch++) {
        for (int32_t oc = 0; oc < layout->channels; oc++) {
            int64_t row[2];

            if (graph_q28_prepare(filter, oc, input_step, unit, terms, row)) {
                for (int32_t i = 0; i < plane; i++) {
                    int32_t sum;

                    memcpy(&sum, source, sizeof(sum));
                    source += sizeof(sum);
                    *buffer++ = graph_q28_code(sum * row[0] + row[1], filter->relu);
                }
            } else {
                /* 极小量程或大偏置使定点上界过大。端点已检查，逐点还原仍有限。 */
                for (int32_t i = 0; i < plane; i++) {
                    int32_t sum;

                    memcpy(&sum, source, sizeof(sum));
                    source += sizeof(sum);

                    const float value = graph_q28_real(filter, oc, sum, input_step);

                    *buffer++ = graph_symmetric_code(filter->relu && value < 0.0f ? 0.0f : value,
                                                     output_step);
                }
            }
        }
    }
}
#endif

#if GRAPH_Q28_CONV
#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
/* 1×1 卷积按空间平面扫描。相邻位置共用权重，省去逐元素窗口和边界检查。 */
static void graph_q28_pointwise(const graph_conv_t *cfg, const int8_t *input,
                                 const graph_q28_filter_t *filter, graph_q28_target_t output)
{
#if defined(__ARM_ARCH_7EM__) || defined(__ARM_ARCH_7M__)
    enum { lanes = 4 };
#else
    enum { lanes = 16 };
#endif
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t plane = cfg->spatial.height * cfg->spatial.width;

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = batch * cfg->inputs + (oc / outputs) * inputs;
            const int8_t *group = input + first * plane;
            const int8_t *weights = filter->weights + oc * inputs;
            const int64_t *row = filter->rows + 2 * oc;
            int32_t pos = 0;

            /* 全局池化后的通道门控可直接复用连续向量点积。 */
            if (plane == 1) {
                const int32_t sum = graph_dot_s8(group, weights, (size_t)inputs);

                graph_q28_write(filter, &output, sum * row[0] + row[1]);
                continue;
            }

            for (; plane - pos >= lanes; pos += lanes) {
                int32_t sums[lanes] = {0};

                for (int32_t ic = 0; ic < inputs; ic++) {
                    const int8_t *x = group + ic * plane + pos;
                    const int32_t weight = weights[ic];

                    for (int32_t lane = 0; lane < lanes; lane++) {
                        sums[lane] += x[lane] * weight;
                    }
                }

                for (int32_t lane = 0; lane < lanes; lane++) {
                    graph_q28_write(filter, &output, sums[lane] * row[0] + row[1]);
                }
            }

            /* 尾部单独处理，每次读取都位于当前输入平面内。 */
            for (; pos < plane; pos++) {
                int32_t sum = 0;

                for (int32_t ic = 0; ic < inputs; ic++) {
                    sum += group[ic * plane + pos] * weights[ic];
                }

                graph_q28_write(filter, &output, sum * row[0] + row[1]);
            }
        }
    }
}
#endif

#if GRAPH_Q28_POOL && !GRAPH_Q28_STATIC
/* 不重叠的 2 或 2×2 窗口只需保留一个累加值。负 BN 缩放会把最小值变成最大值。 */
static inline void graph_q28_reduce(int8_t *row, int32_t x, int32_t sum, int32_t first,
                                    int32_t reverse)
{
    int8_t *slot = row + (size_t)(x / 2) * sizeof(sum);

    if (!first || (x & 1)) {
        int32_t saved;

        memcpy(&saved, slot, sizeof(saved));
        sum = reverse ? (saved < sum ? saved : sum) : (saved > sum ? saved : sum);
    }

    memcpy(slot, &sum, sizeof(sum));
}
#endif

/* 与常规 INT8 卷积共用边界处理及多列点积。静态版本直接写码，不保存累加张量。 */
#if GRAPH_Q28_STATIC
static void graph_q28_conv(const graph_conv_t *cfg, const int8_t *input,
                            const graph_q28_filter_t *filter, graph_q28_target_t output)
#else
static int32_t graph_q28_conv(const graph_conv_t *cfg, const int8_t *input,
                              const graph_q28_filter_t *filter, int8_t *output,
                              float *step)
#endif
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t plane = s->height * s->width;
    const int32_t kernel = s->kernel_height * s->kernel_width;
#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
    if (kernel == 1 && s->stride_x == 1 && s->stride_y == 1 && s->pad_x == 0 && s->pad_y == 0) {
        graph_q28_pointwise(cfg, input, filter, output);
        return;
    }

#endif
#if !GRAPH_Q28_STATIC
    const float input_step = *step;
    int8_t *sums_begin = output;
    float peak = 0.0f;
#endif

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = (oc / outputs) * inputs;
            const int8_t *group = input + (batch * cfg->inputs + first) * plane;
            const int8_t *weights = filter->weights + oc * inputs * kernel;
#if GRAPH_Q28_STATIC
            const int64_t *row = filter->rows + 2 * oc;
#else
            int32_t low = INT32_MAX;
            int32_t high = INT32_MIN;
#if GRAPH_Q28_POOL
            const int32_t reverse = filter->bn_scale != NULL && filter->bn_scale[oc] < 0.0f;
#endif
#endif

            for (int32_t y = 0; y < s->output_height; y++) {
                const int32_t top = y * s->stride_y - s->pad_y;

                for (int32_t x = 0; x < s->output_width;) {
                    const int32_t left = x * s->stride_x - s->pad_x;
                    const int32_t full = s->stride_x == 1 && s->dilation_x == 1 && left >= 0
                        && s->output_width - x >= GRAPH_TILE_WIDTH
                        && s->width - left - s->kernel_width >= GRAPH_TILE_WIDTH - 1;
                    const graph_window_t window = {top, left, full ? GRAPH_TILE_WIDTH : 1};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};

                    graph_window_int8(cfg, group, weights, window, sums);

                    for (int32_t lane = 0; lane < window.outputs; lane++) {
                        const int32_t sum = sums[lane];

#if GRAPH_Q28_STATIC
                        graph_q28_write(filter, &output, sum * row[0] + row[1]);
#else
                        low = sum < low ? sum : low;
                        high = sum > high ? sum : high;
#if GRAPH_Q28_POOL
                        if (filter->pool_height) {
                            const int32_t first = filter->pool_height == 1 || !(y & 1);

                            graph_q28_reduce(output, x + lane, sum, first, reverse);
                            continue;
                        }

#endif
                        memcpy(output, &sum, sizeof(sum));
                        output += sizeof(sum);
#endif
                    }

                    x += window.outputs;
                }

#if GRAPH_Q28_POOL && !GRAPH_Q28_STATIC
                if (filter->pool_height == 1 || (filter->pool_height == 2 && (y & 1))) {
                    output += (size_t)(s->output_width / 2) * sizeof(int32_t);
                }
#endif
            }

#if !GRAPH_Q28_STATIC
            /* 线性变换的极值在端点。ReLU 只保留正半轴，其他输出按绝对值定标。 */
            const float a = graph_q28_real(filter, oc, low, input_step);
            const float b = graph_q28_real(filter, oc, high, input_step);

            if (!isfinite(a) || !isfinite(b)) {
                return CNN_DATA_EXCEPTION;
            }

            const float left = filter->relu ? a : fabsf(a);
            const float right = filter->relu ? b : fabsf(b);

            peak = left > peak ? left : peak;
            peak = right > peak ? right : peak;
#endif
        }
    }

#if !GRAPH_Q28_STATIC
    const int32_t area = s->output_width * s->output_height;
    const graph_q28_layout_t layout = {
        cfg->batches, cfg->outputs, area >> filter->pool_height, inputs * kernel
    };
    const float next = peak / 127.0f;

    *step = next > 1e-12f ? next : 1e-12f;
    graph_q28_pack(&layout, filter, input_step, *step, sums_begin);

    return CNN_NORMAL;
#endif
}
#endif

#if GRAPH_Q28_LINEAR
#if GRAPH_Q28_STATIC
/* 静态全连接按输出通道选择固定系数，多行输入重复使用同一组系数。 */
static void graph_q28_linear(const graph_dense_t *cfg, const int8_t *input,
                              const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    for (int32_t row = 0; row < cfg->rows; row++) {
        const int8_t *src = input + row * cfg->inputs;

        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int8_t *weights = filter->weights + oc * cfg->inputs;
            const int64_t *coeff = filter->rows + 2 * oc;
            const int32_t sum = graph_dot_s8(src, weights, (size_t)cfg->inputs);

            graph_q28_write(filter, &output, sum * coeff[0] + coeff[1]);
        }
    }
}
#else
/* 动态全连接先完成各行点积，按整个张量的峰值生成下一层编码。 */
static int32_t graph_q28_linear(const graph_dense_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, int8_t *output, float *step)
{
    const graph_q28_layout_t layout = {cfg->rows, cfg->outputs, 1, cfg->inputs};
    const float input_step = *step;
    int8_t *cursor = output;
    float peak = 0.0f;

    for (int32_t row = 0; row < cfg->rows; row++) {
        const int8_t *src = input + row * cfg->inputs;

        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int8_t *weights = filter->weights + oc * cfg->inputs;
            const int32_t sum = graph_dot_s8(src, weights, (size_t)cfg->inputs);
            const float value = graph_q28_real(filter, oc, sum, input_step);
            const float magnitude = filter->relu ? value : fabsf(value);

            if (!isfinite(value)) {
                return CNN_DATA_EXCEPTION;
            }

            peak = magnitude > peak ? magnitude : peak;
            memcpy(cursor, &sum, sizeof(sum));
            cursor += sizeof(sum);
        }
    }

    const float next = peak / 127.0f;

    *step = next > 1e-12f ? next : 1e-12f;
    graph_q28_pack(&layout, filter, input_step, *step, output);

    return CNN_NORMAL;
}
#endif
#endif

#if GRAPH_Q28_MEAN
/* 不重叠平均池化。除数已折入离线系数，先按窗口求和，最后只舍入一次。 */
static void graph_q28_mean(const graph_q28_mean_t *cfg, const int8_t *input,
                            int64_t multiplier, int8_t *output)
{
    const int32_t rows = cfg->height / cfg->kernel_height;
    const int32_t cols = cfg->width / cfg->kernel_width;

    for (int32_t plane = 0; plane < cfg->planes; plane++) {
        for (int32_t y = 0; y < rows; y++) {
            const int8_t *top = input + y * cfg->kernel_height * cfg->width;

            for (int32_t x = 0; x < cols; x++) {
                int32_t sum = 0;

                for (int32_t dy = 0; dy < cfg->kernel_height; dy++) {
                    const int8_t *row = top + dy * cfg->width + x * cfg->kernel_width;

                    for (int32_t dx = 0; dx < cfg->kernel_width; dx++) {
                        sum += row[dx];
                    }
                }

                *output++ = graph_q28_code(multiplier * sum, cfg->relu);
            }
        }

        input += cfg->height * cfg->width;
    }
}
#endif

#if GRAPH_Q28_POOL
/* 同一量程的最大池化只比较编码。转换器已检查窗口、步幅、填充和尾部。 */
static void graph_q28_pool(const graph_pool_t *cfg, const int8_t *input, int8_t *output)
{
    const graph_spatial_t *s = &cfg->spatial;

#if GRAPH_Q28_STATIC
    for (int32_t channel = 0; channel < cfg->planes; channel++) {
        for (int32_t y = 0; y < s->output_height; y++) {
            const int8_t *top = input + y * s->kernel_height * s->width;
            const int8_t *bottom = top + (s->kernel_height - 1) * s->width;

            for (int32_t x = 0; x < s->output_width; x++) {
                const int32_t i = x * 2;
                const int8_t a = top[i] > top[i + 1] ? top[i] : top[i + 1];
                const int8_t b = bottom[i] > bottom[i + 1] ? bottom[i] : bottom[i + 1];

                *output++ = a > b ? a : b;
            }
        }

        input += s->height * s->width;
    }
#else
    /* 动态卷积已在累加域完成池化。此处只转移压缩后的字节。 */
    memcpy(output, input, (size_t)cfg->planes * s->output_height * s->output_width);
#endif
}
#endif

#endif
