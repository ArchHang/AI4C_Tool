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
    int32_t replay_channels; /* 末尾需要重算的输出通道数，零表示单遍。 */
    uint8_t pool_height;
    uint8_t activation;
#endif
    uint8_t relu;
#if GRAPH_Q28_LUT && GRAPH_Q28_MIXED_LUT
    int8_t lookup_parity; /* 0 表示完整表，1 表示偶函数，-1 表示奇函数。 */
#endif
#if GRAPH_Q28_CHANNELS
    int32_t read_steps;  /* 按 float 计的输入步长偏移，负数表示使用公共步长。 */
    int32_t write_steps; /* 连续深度卷积的读写区间互不重叠。 */
#endif
#if GRAPH_Q28_DIRECT_POOL
    int32_t compact_back; /* 从累加区起点回退的字节数，零表示原位压缩。 */
#endif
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

/* 只约束仿射投影。池化、独立残差与门函数各自使用约定的内部单位。 */
typedef char
    graph_valid_projection_shift_t[GRAPH_AFFINE_BITS >= 16u && GRAPH_AFFINE_BITS <= 48u ? 1 : -1];

/* 先限幅，再对绝对值取最近偶数。避免对负数右移或对 INT64_MIN 取反。 */
static inline int8_t graph_fixed_code(int64_t value, int32_t relu, uint32_t bits)
{
    const int64_t limit = INT64_C(127) << bits;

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
    const uint64_t half = UINT64_C(1) << (bits - 1u);
    const uint64_t increment = half - 1u + ((magnitude >> bits) & 1u);
    const int32_t code = (int32_t)((magnitude + increment) >> bits);

    return (int8_t)(value < 0 ? -code : code);
}

/* 普通节点使用固定的 Q28 步长，在编译时展开常量移位。 */
static inline int8_t graph_q28_code(int64_t value, int32_t relu)
{
    return graph_fixed_code(value, relu, 28u);
}

#if GRAPH_Q28_CONV || GRAPH_Q28_FUSED_MAX
#if defined(GRAPH_Q28_PAD4) && !defined(__OPTIMIZE_SIZE__) && !GRAPH_USE_NEON && !GRAPH_USE_RVV
typedef char graph_padding_requires_four_columns_t[GRAPH_TILE_WIDTH == 4 ? 1 : -1];
#endif

/* 必须保证每个卷积核列对应的四个输入中，中间两列都在行内。 */
static inline int32_t graph_q28_columns(const graph_spatial_t *s, int32_t left, int32_t remaining)
{
#if defined(GRAPH_Q28_PAD4) && !defined(__OPTIMIZE_SIZE__) && !GRAPH_USE_NEON && !GRAPH_USE_RVV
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

/* 调用方传入当前行剩余输出数，返回实际完成列数。池化的下行使用相同
 * 水平起点与列数，因而即使上行包含补零，两行的分块边界也保持一致。 */
#if defined(GRAPH_INLINE_POOL_ROWS) && defined(GRAPH_SEPARABLE_ROWS)
#define GRAPH_SCAN_INLINE inline __attribute__((always_inline))
#else
#define GRAPH_SCAN_INLINE GRAPH_Q28_INLINE
#endif
static GRAPH_SCAN_INLINE int32_t graph_q28_scan(const graph_conv_t *cfg, const int8_t *input,
                                                const int8_t *weights, graph_window_t win,
                                                int32_t *sums)
{
#if defined(GRAPH_INLINE_POOL_ROWS) && defined(GRAPH_REGULAR_ROWS)
    graph_four_columns_int8(cfg, input, weights, win, sums);

    return 4;
#elif defined(GRAPH_USE_VECTOR_ROWS)
    graph_eight_columns(cfg, input, weights, win.y, sums);

    return 8;
#elif defined(GRAPH_USE_FIVE) && GRAPH_FIVE_ONLY && defined(GRAPH_NEON_WINDOWS)
    return graph_five_scan(cfg, input, weights, win, sums);
#else
    const graph_spatial_t *s = &cfg->spatial;

#if defined(GRAPH_USE_FIVE)
    if (graph_five_matches(s)) {
        return graph_five_scan(cfg, input, weights, win, sums);
    }

#endif
#if defined(GRAPH_QUAD_INT8) && (!defined(NN_GRAPH_USE_Q28_TILES) || NN_GRAPH_USE_Q28_TILES)
    if (graph_quad_matches(s)) {
        return graph_quad_int8(cfg, input, weights, win, sums);
    }

#endif
#if defined(GRAPH_USE_NEON_STRIPS)
    /* 同图可混用其他几何参数。尾列由原窗口裁剪，池化上下行的分块保持一致。 */
    if (win.outputs >= 8 && s->kernel_width == 3 && s->kernel_height == 3
        && s->pad_x == 1 && s->pad_y == 1 && s->stride_x == 1 && s->stride_y == 1
        && s->dilation_x == 1 && s->dilation_y == 1) {
        graph_neon_strip8(cfg, input, weights, win, sums);
        return 8;
    }

#endif
#if defined(GRAPH_INLINE_POOL_ROWS) && defined(GRAPH_SEPARABLE_ROWS)
    /* 已证明三层依次为普通卷积、逐通道卷积和无补零的逐点投影。 */
    if (s->kernel_width == 3) {
        graph_four_columns_int8(cfg, input, weights, win, sums);
        return 4;
    }

#if defined(GRAPH_M4_DYNAMIC) && GRAPH_DSP_POINTWISE && NN_GRAPH_USE_POINTWISE
    /* 投影步幅为一且行宽是四的倍数。即使融合池化，也能直接取四列。 */
    graph_dsp_pointwise(input + win.y * s->width + win.x, weights, (size_t)s->height * s->width,
                        cfg->inputs, sums);

    return 4;
#endif
#endif
#if defined(GRAPH_USE_Q28_TILES) && GRAPH_USE_Q28_TILES
    const int32_t depthwise = cfg->groups == cfg->inputs && cfg->groups > 1;

    if ((depthwise || s->stride_x == 2) && s->dilation_x == 1
#if GRAPH_RESIZE_WINDOW
        && cfg->source_width == 0
#endif
        && (s->kernel_width == 3 || s->kernel_width == 5) && s->stride_x <= 2
        && win.outputs >= GRAPH_TILE_WIDTH && win.x >= 0
        && s->width - win.x - s->kernel_width >= (GRAPH_TILE_WIDTH - 1) * s->stride_x) {
        graph_int8_tile(cfg, input, weights, win, sums);
        return GRAPH_TILE_WIDTH;
    }

#endif
    win.outputs = graph_q28_columns(s, win.x, win.outputs);
    graph_window_int8(cfg, input, weights, win, sums);

    return win.outputs;
#endif
}
#undef GRAPH_SCAN_INLINE
#endif

#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
#if GRAPH_USE_NEON
enum { GRAPH_Q28_LANES = GRAPH_TILE_WIDTH };
#elif GRAPH_DSP_POINTWISE || defined(__ARM_ARCH_7EM__) || defined(__ARM_ARCH_7M__)
enum { GRAPH_Q28_LANES = 4 };
#elif defined(__SSE2__) && !defined(__AVX2__)
/* 128 位向量可容纳八个扩展后的半字，减少短平面上的寄存器压力。 */
enum { GRAPH_Q28_LANES = 8 };
#else
enum { GRAPH_Q28_LANES = 16 };
#endif

/* 动态与静态路径使用完全相同的连续平面点积。调用者单独处理不足一块的尾部。 */
static inline void graph_q28_pointwise_block(const int8_t *input, const int8_t *weights,
                                             int32_t plane, int32_t inputs, int32_t *sums)
{
#if GRAPH_USE_RVV
    graph_rvv_pointwise(input, weights, (size_t)plane, inputs, sums, GRAPH_Q28_LANES);
#elif GRAPH_USE_NEON
    graph_neon_pointwise(input, weights, (size_t)plane, inputs, sums);
#elif GRAPH_DSP_POINTWISE
    graph_dsp_pointwise(input, weights, (size_t)plane, inputs, sums);
#else
    for (int32_t ic = 0; ic < inputs; ic++) {
        const int8_t *x = input + ic * plane;
        const int32_t weight = weights[ic];

        for (int32_t lane = 0; lane < GRAPH_Q28_LANES; lane++) {
            sums[lane] += x[lane] * weight;
        }
    }
#endif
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

/* 仅在所有输出通道的定点乘数都可用有符号 32 位表示时缩窄乘数。
 * 乘积、偏置和残差一直使用 64 位，避免把乘法误写成 32 位截断。 */
static inline int64_t graph_affine_gain(const int64_t *row)
{
#if GRAPH_GAIN_INT32
    return (int64_t)(int32_t)row[0];
#else
    return row[0];
#endif
}

/* 转换器已验证最大累加值加半个单位不会溢出，移位结果也能放入 int32_t。
 * 算术右移向下取整。中点时只让奇数商加一，对负数同样成立。 */
static inline int8_t graph_affine_code(int64_t value, int32_t relu)
{
#if GRAPH_ROUND_INT32 && ((-3 >> 1) == -2)
    const uint32_t bits = GRAPH_AFFINE_BITS;
    const uint64_t half = UINT64_C(1) << (bits - 1u);
    const uint64_t extra = half - 1u + (((uint64_t)value >> bits) & 1u);
    const int32_t code = (int32_t)((value + (int64_t)extra) >> bits);
    const int32_t lower = relu ? 0 : -127;

    return (int8_t)(code < lower ? lower : (code > 127 ? 127 : code));
#else
    return graph_fixed_code(value, relu, GRAPH_AFFINE_BITS);
#endif
}

/* 定点累加值一次舍入到查表网格，避免先截成 INT8 再对激活值舍入。 */
static inline int8_t graph_q28_store(const graph_q28_filter_t *filter, int64_t value)
{
#if GRAPH_Q28_LUT
    if (filter->lookup != NULL) {
        const uint32_t bits = GRAPH_AFFINE_BITS;
        const int64_t limit = (int64_t)GRAPH_Q28_RADIUS << bits;
        const int64_t bounded = value < -limit ? -limit : (value > limit ? limit : value);
        const uint64_t mag = (uint64_t)(bounded < 0 ? -bounded : bounded);
        const uint64_t half = UINT64_C(1) << (bits - 1u);
        const uint64_t extra = half - 1u + ((mag >> bits) & 1u);
        const int32_t code = (int32_t)((mag + extra) >> bits);
#if GRAPH_Q28_MIXED_LUT
        const int32_t parity = filter->lookup_parity;
#else
        const int32_t parity = GRAPH_Q28_LUT_PARITY;
#endif

        /* 保持原有的饱和与就近偶数舍入。半表只存非负下标，奇函数再恢复符号。 */
        if (parity != 0) {
            const int8_t positive = filter->lookup[code];

            return parity < 0 && bounded < 0 ? (int8_t)-positive : positive;
        }

        return filter->lookup[GRAPH_Q28_RADIUS + (bounded < 0 ? -code : code)];
    }

#endif
    return graph_affine_code(value, filter->relu);
}

/* 将跳连输入换算到投影输出的 Q28 单位。两路相加后再统一舍入和限幅。 */
static inline void graph_q28_write(const graph_q28_filter_t *filter, graph_q28_target_t *target,
                                   int64_t value)
{
#if GRAPH_Q28_RESIDUAL
    if (target->skip != NULL) {
        value += target->skip_gain * (int64_t)(*target->skip);
        target->skip++;
    }

#endif
    *target->data++ = graph_q28_store(filter, value);
}

#if GRAPH_Q28_FUSED_MAX || GRAPH_PACK_CONV
/* 静态重定标对累加值单调。乘数为负时，较小的累加值产生较大的输出码。
 * 直接比较整数，避免对 INT32_MIN 取负。乘数为零时任意输入都映射到同一偏置。 */
static inline int32_t graph_q28_pick(int32_t a, int32_t b, int32_t is_reversed)
{
    return is_reversed ? (a < b ? a : b) : (a > b ? a : b);
}
#endif

#if GRAPH_Q28_FUSED_MAX
#if GRAPH_DIRECT_MAX && GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 4 && defined(GRAPH_DSP_WINDOW)     \
    && GRAPH_DSP_WINDOW
#define GRAPH_DIRECT_MAX_ACTIVE 1

/* 单批次、无填充、步幅与膨胀为一。直接从各输入平面读取相邻的四个窗口，
 * 两两池化后写入两个编码。无需保存扩展权重，也不分配输入打包数组。 */
static inline void graph_direct_max(const graph_conv_t *cfg, const int8_t *input,
                                    const graph_q28_filter_t *filter, int8_t *output)
{
    const int32_t columns = cfg->spatial.output_width / 2;
    const int32_t taps = cfg->spatial.kernel_width;
    const int32_t width = cfg->spatial.width;
    const int32_t channels = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;

    for (int32_t oc = 0; oc < cfg->outputs; oc++) {
        const int64_t *row = filter->rows + 2 * oc;
        const int64_t gain = graph_affine_gain(row);
        const int8_t *data = input + (oc / outputs) * channels * width;
        const int8_t *weights = filter->weights + oc * channels * taps;
        int32_t x = 0;

        for (; x + 1 < columns; x += 2) {
            int32_t sums[4] = {0};

            for (int32_t c = 0; c < channels; c++) {
                graph_dsp_taps(data + 2 * x + c * width, weights + c * taps, taps, sums);
            }

            const int32_t a = graph_q28_pick(sums[0], sums[1], gain < 0);
            const int32_t b = graph_q28_pick(sums[2], sums[3], gain < 0);

            *output++ = graph_affine_code(a * gain + row[1], filter->relu);
            *output++ = graph_affine_code(b * gain + row[1], filter->relu);
        }

        /* 只剩一个池化输出时，读取两个有效窗口，不访问被池化丢弃的尾列。 */
        if (x < columns) {
            int32_t a = 0;
            int32_t b = 0;

            for (int32_t c = 0; c < channels; c++) {
                const int8_t *src = data + 2 * x + c * width;

                for (int32_t k = 0; k < taps; k++) {
                    a += src[k] * weights[c * taps + k];
                    b += src[k + 1] * weights[c * taps + k];
                }
            }

            const int32_t best = graph_q28_pick(a, b, gain < 0);

            *output++ = graph_affine_code(best * gain + row[1], filter->relu);
        }
    }
}
#else
#define GRAPH_DIRECT_MAX_ACTIVE 0
#endif

/* 无重叠最大池化。相邻两行共用卷积核，只对完整窗口的胜出值重定标。
 * 步幅、膨胀和补零仍由通用卷积窗口处理，池化窗口自身不补零。 */
static inline void graph_q28_conv_max(const graph_conv_t *cfg, const int8_t *input,
                                      const graph_q28_filter_t *filter, int32_t rows,
                                      int8_t *output)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t terms = inputs * s->kernel_height * s->kernel_width;
    const int32_t plane = graph_input_plane(cfg);
    const int32_t end_y = s->output_height / rows * rows;
    const int32_t end_x = s->output_width / 2 * 2;

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = (oc / outputs) * inputs;
            const int8_t *group = input + (batch * cfg->inputs + first) * plane;
            const int8_t *weights = filter->weights + oc * terms;
            const int64_t *row = filter->rows + 2 * oc;
            const int64_t gain = graph_affine_gain(row);
            const int64_t bias = row[1];
            const int32_t is_reversed = gain < 0;

            for (int32_t y = 0; y < end_y; y += rows) {
                const int32_t top = y * s->stride_y - s->pad_y;
                int32_t previous = 0;

                for (int32_t x = 0; x < end_x;) {
                    const int32_t left = x * s->stride_x - s->pad_x;
                    graph_window_t win = {top, left, end_x - x};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};

                    win.outputs = graph_q28_scan(cfg, group, weights, win, sums);

                    if (rows == 2) {
                        const graph_window_t below = {top + s->stride_y, left, win.outputs};
                        int32_t other[GRAPH_TILE_WIDTH] = {0};

                        (void)graph_q28_scan(cfg, group, weights, below, other);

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

                        *output++ = graph_affine_code(best * gain + bias, filter->relu);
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
/* GRAPH_POINTWISE_PANEL */

/* 1×1 卷积按空间平面扫描。相邻位置共用权重，省去逐元素窗口和边界检查。 */
static void graph_q28_pointwise(const graph_conv_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    enum { lanes = GRAPH_Q28_LANES };
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t plane = cfg->spatial.height * cfg->spatial.width;
    const int32_t full = plane - plane % lanes;

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = batch * cfg->inputs + (oc / outputs) * inputs;
            const int8_t *group = input + first * plane;
            const int8_t *weights = filter->weights + oc * inputs;
            const int64_t *row = filter->rows + 2 * oc;

            /* 全局池化后的通道门控可直接复用连续向量点积。 */
            if (plane == 1) {
                const int32_t sum = graph_dot_s8(group, weights, (size_t)inputs);

                graph_q28_write(filter, &output, sum * graph_affine_gain(row) + row[1]);
                continue;
            }

            for (int32_t pos = 0; pos < full; pos += lanes) {
                int32_t sums[lanes] = {0};

                graph_q28_pointwise_block(group + pos, weights, plane, inputs, sums);

                for (int32_t lane = 0; lane < lanes; lane++) {
                    const int64_t value = sums[lane] * graph_affine_gain(row) + row[1];

                    graph_q28_write(filter, &output, value);
                }
            }

            /* 从已知的整块边界开始。完整平面没有尾列，不形成越界的候选地址。 */
            for (int32_t pos = full; pos < plane; pos++) {
                int32_t sum = 0;

                for (int32_t ic = 0; ic < inputs; ic++) {
                    sum += group[ic * plane + pos] * weights[ic];
                }

                graph_q28_write(filter, &output, sum * graph_affine_gain(row) + row[1]);
            }
        }
    }
}
#endif

/* 与常规 INT8 卷积共用边界处理及多列点积。静态版本直接写码，不保存累加张量。 */
static inline void graph_q28_conv(const graph_conv_t *cfg, const int8_t *input,
                                  const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t plane = graph_input_plane(cfg);
    const int32_t kernel = s->kernel_height * s->kernel_width;
#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
    if (kernel == 1 && s->stride_x == 1 && s->stride_y == 1 && s->pad_x == 0 && s->pad_y == 0) {
#if GRAPH_PANEL_ENABLED
        /* 规划后分块可能改变实际输出数，执行前再检查一次。 */
        if (cfg->batches == 1 && cfg->groups == 1 && inputs >= 8 && inputs % 4 == 0
            && cfg->outputs >= 8 && plane >= 4) {
            graph_panel_conv(cfg, input, filter, output);
            return;
        }

#endif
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
                    graph_window_t window = {top, left, s->output_width - x};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};

                    window.outputs = graph_q28_scan(cfg, group, weights, window, sums);

                    for (int32_t lane = 0; lane < window.outputs; lane++) {
                        const int32_t sum = sums[lane];
                        const int64_t value = sum * graph_affine_gain(row) + row[1];

                        graph_q28_write(filter, &output, value);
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
        int32_t oc = 0;

#if GRAPH_USE_DUAL_ROW
        if (cfg->inputs >= 32 && cfg->outputs >= 4) {
            for (; oc + 1 < cfg->outputs; oc += 2) {
                int32_t sums[2];

                graph_dense_pair(src, filter->weights + oc * cfg->inputs, cfg->inputs, sums);

                for (int32_t j = 0; j < 2; j++) {
                    const int64_t *coeff = filter->rows + 2 * (oc + j);

                    const int64_t value = sums[j] * graph_affine_gain(coeff) + coeff[1];

                    graph_q28_write(filter, &output, value);
                }
            }
        }

#endif
        for (; oc < cfg->outputs; oc++) {
            const int8_t *weights = filter->weights + oc * cfg->inputs;
            const int64_t *coeff = filter->rows + 2 * oc;
            const int32_t sum = graph_dot_s8(src, weights, (size_t)cfg->inputs);

            graph_q28_write(filter, &output, sum * graph_affine_gain(coeff) + coeff[1]);
        }
    }
}
#endif

#endif

#if GRAPH_Q28_MEAN
/* 不重叠平均池化。除数已折入离线系数，先按窗口求和，最后只舍入一次。 */
static void graph_q28_mean(const graph_q28_mean_t *cfg, const int8_t *input, int64_t multiplier,
                           int8_t *output)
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
