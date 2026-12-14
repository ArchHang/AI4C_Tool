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
    int32_t activation;
    int32_t recompute;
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

#if GRAPH_Q28_CONV || GRAPH_Q28_FUSED_MAX
/* 必须保证每个卷积核列对应的四个输入中，中间两列都在行内。 */
static inline int32_t graph_q28_columns(const graph_spatial_t *s, int32_t left,
                                         int32_t remaining)
{
#if defined(GRAPH_Q28_PAD4) && !defined(__OPTIMIZE_SIZE__)
    _Static_assert(GRAPH_TILE_WIDTH == 4, "Padded tiles require four adjacent columns");

    /* 最右核位置为 left + kernel_width - 1，第三列再加 2。移项避免下标溢出。 */
    const int32_t full = s->stride_x == 1 && s->dilation_x == 1 && left >= -1
        && remaining >= GRAPH_TILE_WIDTH && s->width - s->kernel_width - 2 >= left;
#else
    const int32_t full = s->stride_x == 1 && s->dilation_x == 1 && left >= 0
        && remaining >= GRAPH_TILE_WIDTH
        && s->width - left - s->kernel_width >= GRAPH_TILE_WIDTH - 1;
#endif

    return full ? GRAPH_TILE_WIDTH : 1;
}
#endif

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

#if GRAPH_Q28_FUSED_MAX
/* 静态重定标对累加值单调。乘数为负时，较小的累加值产生较大的输出码。
 * 直接比较整数，避免对 INT32_MIN 取负。乘数为零时任意输入都映射到同一偏置。 */
static inline int32_t graph_q28_pick(int32_t a, int32_t b, int32_t is_reversed)
{
    return is_reversed ? (a < b ? a : b) : (a > b ? a : b);
}

/* 无重叠最大池化。相邻两行共用卷积核，只对完整窗口的胜出值重定标。
 * 步幅、膨胀和补零仍由通用卷积窗口处理，池化窗口自身不补零。 */
static void graph_q28_conv_max(const graph_conv_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, int32_t rows, int8_t *output)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t terms = inputs * s->kernel_height * s->kernel_width;
    const int32_t plane = s->height * s->width;
    const int32_t end_y = s->output_height / rows * rows;
    const int32_t end_x = s->output_width / 2 * 2;

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = (oc / outputs) * inputs;
            const int8_t *group = input + (batch * cfg->inputs + first) * plane;
            const int8_t *weights = filter->weights + oc * terms;
            const int64_t *row = filter->rows + 2 * oc;
            const int64_t gain = row[0];
            const int64_t bias = row[1];
            const int32_t is_reversed = gain < 0;

            for (int32_t y = 0; y < end_y; y += rows) {
                const int32_t top = y * s->stride_y - s->pad_y;
                int32_t previous = 0;

                for (int32_t x = 0; x < end_x;) {
                    const int32_t left = x * s->stride_x - s->pad_x;
                    const int32_t columns = graph_q28_columns(s, left, end_x - x);
                    const graph_window_t win = {top, left, columns};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};

                    graph_window_int8(cfg, group, weights, win, sums);

                    if (rows == 2) {
                        const graph_window_t below = {top + s->stride_y, left, win.outputs};
                        int32_t other[GRAPH_TILE_WIDTH] = {0};

                        graph_window_int8(cfg, group, weights, below, other);

                        for (int32_t i = 0; i < win.outputs; i++) {
                            sums[i] = graph_q28_pick(sums[i], other[i], is_reversed);
                        }
                    }

                    /* 首列可能是单点边界。跨分块保留左列，按全局列号配对。 */
                    for (int32_t i = 0; i < win.outputs; i++) {
                        if (((x + i) & 1) == 0) {
                            previous = sums[i];
                            continue;
                        }

                        const int32_t best = graph_q28_pick(previous, sums[i], is_reversed);

                        *output++ = graph_q28_code(best * gain + bias, filter->relu);
                    }

                    x += win.outputs;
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

/* 与常规 INT8 卷积共用边界处理及多列点积。静态版本直接写码，不保存累加张量。 */
static void graph_q28_conv(const graph_conv_t *cfg, const int8_t *input,
                            const graph_q28_filter_t *filter, graph_q28_target_t output)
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

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = (oc / outputs) * inputs;
            const int8_t *group = input + (batch * cfg->inputs + first) * plane;
            const int8_t *weights = filter->weights + oc * inputs * kernel;
            const int64_t *row = filter->rows + 2 * oc;

            for (int32_t y = 0; y < s->output_height; y++) {
                const int32_t top = y * s->stride_y - s->pad_y;

                for (int32_t x = 0; x < s->output_width;) {
                    const int32_t left = x * s->stride_x - s->pad_x;
                    const int32_t columns = graph_q28_columns(s, left, s->output_width - x);
                    const graph_window_t window = {top, left, columns};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};

                    graph_window_int8(cfg, group, weights, window, sums);

                    for (int32_t lane = 0; lane < window.outputs; lane++) {
                        const int32_t sum = sums[lane];

                        graph_q28_write(filter, &output, sum * row[0] + row[1]);
                    }

                    x += window.outputs;
                }
            }
        }
    }
}
#endif

#if GRAPH_Q28_LINEAR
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
    if (input != output) {
        memcpy(output, input, (size_t)cfg->planes * s->output_height * s->output_width);
    }
#endif
}
#endif

#endif
