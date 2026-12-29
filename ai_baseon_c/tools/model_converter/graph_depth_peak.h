/**
 * @file graph_depth_peak.h
 * @brief 对分离的 ReLU 深度卷积按上界探测峰值，借用输出尾部暂存首个通道。
 */
#ifndef AI4C_GRAPH_DEPTH_PEAK_H_
#define AI4C_GRAPH_DEPTH_PEAK_H_

typedef struct graph_peak_context {
    const graph_q28_filter_t *filter;
    const graph_spatial_t *shape;
    const int8_t *input;
    const float *steps;
    const int16_t *limits;
    graph_q28_scale_t scale;
} graph_peak_context_t;

typedef struct graph_peak_rows {
    const int8_t *top;
    const int8_t *middle;
    const int8_t *bottom;
} graph_peak_rows_t;

#if defined(GRAPH_NEON_A64)
/* 八列共享同一行的三个系数。两项合并上限为 32258，第三项扩到 32 位再加。 */
static inline int32x4x2_t graph_peak_eight(int32x4x2_t acc, const int8_t *row,
                                          const int8_t *w, int32_t x, int32_t width)
{
    const int8x8_t zero = vdup_n_s8(0);
    const int8x8_t mid = vld1_s8(row + x);
    const int8x8_t left = x ? vld1_s8(row + x - 1) : vext_s8(zero, mid, 7);
    const int8x8_t right = x + 8 < width ? vld1_s8(row + x + 1) : vext_s8(mid, zero, 1);
    const int16x8_t last = vmull_s8(right, vdup_n_s8(w[2]));
    int16x8_t pair = vmull_s8(left, vdup_n_s8(w[0]));

    pair = vmlal_s8(pair, mid, vdup_n_s8(w[1]));
    acc.val[0] = vaddw_s16(vaddw_s16(acc.val[0], vget_low_s16(pair)), vget_low_s16(last));
    acc.val[1] = vaddw_s16(vaddw_s16(acc.val[1], vget_high_s16(pair)), vget_high_s16(last));

    return acc;
}
#elif GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 7
/* 四字节窗口包含相邻两列的全部输入，偶、奇字节分别对应两列的左右端点。 */
static inline void graph_peak_pair(const int8_t *x, const int8_t *w, int32_t *a, int32_t *b)
{
    const uint32_t word = graph_load_four(x);
    const uint32_t pair = (uint16_t)w[0] | ((uint32_t)(uint16_t)w[2] << 16);
    const int16x2_t even = __sxtb16((int8x4_t)word);
    const int16x2_t odd = graph_extend_odd(word);

    *a = __smlad(even, (int16x2_t)pair, *a) + x[1] * w[1];
    *b = __smlad(odd, (int16x2_t)pair, *b) + x[2] * w[1];
}
#endif

/* 标量边界与尾列只读取有效输入，行首、行末缺失的像素按零处理。 */
static inline int32_t graph_peak_pixel(const int8_t *row, const int8_t *w, int32_t x, int32_t width)
{
    return (x ? row[x - 1] * w[0] : 0) + row[x] * w[1]
           + (x + 1 < width ? row[x + 1] * w[2] : 0);
}

/* 步长、填充、膨胀都为一。不同硬件复用同一套行边界和标量参考实现。 */
static inline void graph_peak_line(const graph_peak_rows_t *r, const int8_t *w,
                                   int32_t width, int32_t *sums)
{
    int32_t x = 0;

#if defined(GRAPH_NEON_A64)
    for (; x + 8 <= width; x += 8) {
        int32x4x2_t sum = {0};

        sum = graph_peak_eight(sum, r->top, w, x, width);
        sum = graph_peak_eight(sum, r->middle, w + 3, x, width);
        sum = graph_peak_eight(sum, r->bottom, w + 6, x, width);
        vst1q_s32(sums + x, sum.val[0]);
        vst1q_s32(sums + x + 4, sum.val[1]);
    }

#elif GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 7
    sums[0] = graph_peak_pixel(r->top, w, 0, width) + graph_peak_pixel(r->middle, w + 3, 0, width)
              + graph_peak_pixel(r->bottom, w + 6, 0, width);
    for (x = 1; x + 2 < width; x += 2) {
        int32_t a = 0;
        int32_t b = 0;

        graph_peak_pair(r->top + x - 1, w, &a, &b);
        graph_peak_pair(r->middle + x - 1, w + 3, &a, &b);
        graph_peak_pair(r->bottom + x - 1, w + 6, &a, &b);
        sums[x] = a;
        sums[x + 1] = b;
    }

#endif
    for (; x < width; ++x) {
        sums[x] = graph_peak_pixel(r->top, w, x, width)
                  + graph_peak_pixel(r->middle, w + 3, x, width)
                  + graph_peak_pixel(r->bottom, w + 6, x, width);
    }
}

/* 两个端点均走真实点积的缩放、偏置和 BN 路径，兼容负斜率。
 * 仅理论端点溢出时强制实测这个通道，不能据此拒绝实际可表示的输入。 */
static inline float graph_peak_bound(const graph_peak_context_t *ctx, int32_t c)
{
    const float step = ctx->steps[c];
    const float a = graph_q28_real(ctx->filter, c, 127 * ctx->limits[2 * c], step);
    const float b = graph_q28_real(ctx->filter, c, 127 * ctx->limits[2 * c + 1], step);

    if (!isfinite(a) || !isfinite(b)) {
        return FLT_MAX;
    }

    return a > b ? a : b;
}

/* 探测阶段只取整数端点，可选保存整个平面。步长冻结后逐行输出最终编码。 */
static int32_t graph_peak_plane(graph_peak_context_t *ctx, int32_t c, int8_t *dst, float *peak)
{
    static const int8_t zeros[32] = {0};
    const int32_t width = ctx->shape->width;
    const int32_t height = ctx->shape->height;
    const int8_t *weights = ctx->filter->weights + c * 9;
    const int8_t *src = ctx->input + c * height * width;
    int32_t low = INT32_MAX;
    int32_t high = INT32_MIN;
#if defined(GRAPH_NEON_A64)
    int32_t sums[64];
#else
    int32_t sums[32];
#endif
#if GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 7
    graph_q28_row_t row = {0};
#endif

    ctx->scale.input = ctx->steps[c];
#if GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 7
    if (peak == NULL) {
        row = graph_q28_prepare(ctx->filter, c, &ctx->scale);
    }

#endif
    for (int32_t y = 0; y < height; ++y) {
        const int8_t *mid = src + y * width;
        const graph_peak_rows_t rows = {y ? mid - width : zeros, mid,
                                        y + 1 < height ? mid + width : zeros};

#if defined(GRAPH_NEON_A64)
        /* 只有输出阶段才合并相邻两行，探测阶段始终复用首行。 */
        const int32_t offset = peak == NULL ? y % 2 : 0;

        graph_peak_line(&rows, weights, width, sums + offset * width);
#else
        graph_peak_line(&rows, weights, width, sums);
#endif
        if (peak == NULL) {
#if GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 7
            /* 每个通道只准备一次乘数。非默认小数位沿用通用编码器。 */
            if (row.bits == 28) {
                for (int32_t x = 0; x < width; ++x) {
                    *dst++ = graph_q28_code(sums[x] * row.multiplier + row.offset, 1);
                }
            } else {
                for (int32_t x = 0; x < width; ++x) {
                    *dst++ = graph_q28_encode(ctx->filter, &ctx->scale, &row, c, sums[x]);
                }
            }
#elif defined(GRAPH_NEON_A64)
            /* 奇数高度的最后一行独立收尾，不能读取上一组遗留的点积。 */
            if (offset == 1 || y + 1 == height) {
                const int32_t count = width * (offset + 1);
                const graph_pack_span_t span = {(const int8_t *)(const void *)sums, dst, count};

                graph_q28_pack_channel(ctx->filter, &ctx->scale, c, &span);
                dst += count;
            }
#else
            const graph_pack_span_t span = {(const int8_t *)(const void *)sums, dst, width};

            graph_q28_pack_channel(ctx->filter, &ctx->scale, c, &span);
            dst += width;
#endif
            continue;
        }

        for (int32_t x = 0; x < width; ++x) {
            low = sums[x] < low ? sums[x] : low;
            high = sums[x] > high ? sums[x] : high;
        }

        if (dst != NULL) {
            memcpy(dst, sums, (size_t)width * sizeof(int32_t));
            dst += width * (int32_t)sizeof(int32_t);
        }
    }

    if (peak != NULL) {
        const float a = graph_q28_real(ctx->filter, c, low, ctx->scale.input);
        const float b = graph_q28_real(ctx->filter, c, high, ctx->scale.input);

        if (graph_q28_peak(ctx->filter, a, peak) != CNN_NORMAL
            || graph_q28_peak(ctx->filter, b, peak) != CNN_NORMAL) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

/**
 * @brief 先实测上界最大的通道，其余通道仅在可能改变全层峰值时探测。
 * @param cfg [in] 单批同形的 3×3 深度卷积，宽高 12 至 32，通道 16 至 64。
 * @param input [in] 独立的 ReLU 输入平面，元素取值 0 至 127。
 * @param filter [in] 带有逐通道权重步长和可选 BN 参数的 ReLU 滤波器。
 * @param output [out] 与输入不重叠的 INT8 输出，尾部可临时借用四个平面。
 * @param step [out] 由实际峰值确定的输出步长。
 * @param steps [in] 输入的逐通道步长表。
 * @param limits [in] 每个通道的负权重和、正权重和，来自最终整数权重。
 * @return 成功返回 CNN_NORMAL，实测范围异常返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_q28_depth_peak(const graph_conv_t *cfg, const int8_t *input,
                                    const graph_q28_filter_t *filter, int8_t *output,
                                    float *step, const float *steps, const int16_t *limits)
{
    const int32_t channels = cfg->outputs;
    const int32_t area = cfg->spatial.height * cfg->spatial.width;
    int8_t *scratch = output + (channels - 4) * area;
    graph_peak_context_t ctx = {filter, &cfg->spatial, input, steps + filter->read_steps,
                                limits, {.terms = 9, .sum_limit = 9 * 16129}};
    float largest = 0.0f;
    float second = 0.0f;
    float peak = 0.0f;
    int32_t first = 0;

    /* 只跟踪最大的两个上界，平局保留较早的通道，栈不随通道数增长。 */
    for (int32_t c = 0; c < channels; ++c) {
        const float bound = graph_peak_bound(&ctx, c);

        if (bound > largest) {
            second = largest;
            largest = bound;
            first = c;
        } else if (bound > second) {
            second = bound;
        }
    }

    if (graph_peak_plane(&ctx, first, scratch, &peak) != CNN_NORMAL) {
        return CNN_DATA_EXCEPTION;
    }

    /* 已知峰值单调不减。上界未超过它的通道无需参与探测，仍须生成完整输出。 */
    if (peak < second || second == FLT_MAX) {
        for (int32_t c = 0; c < channels; ++c) {
            const float bound = graph_peak_bound(&ctx, c);

            if (c != first && (bound > peak || bound == FLT_MAX)
                && graph_peak_plane(&ctx, c, NULL, &peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    graph_q28_scale(&ctx.scale, peak, filter);
    *step = ctx.scale.output;
    if (graph_zero_relu(filter, peak, output, (size_t)channels * area)) {
        return CNN_NORMAL;
    }

    /* 压缩时每读四字节才写一字节。目标在暂存内部则先原地压缩，再搬到目标。 */
    int8_t *dst = output + first * area;
    const graph_pack_span_t span = {scratch, dst > scratch ? scratch : dst, area};

    ctx.scale.input = ctx.steps[first];
    graph_q28_pack_channel(filter, &ctx.scale, first, &span);
    if (dst > scratch) {
        memcpy(dst, scratch, (size_t)area);
    }

    for (int32_t c = 0; c < channels; ++c) {
        if (c != first && graph_peak_plane(&ctx, c, output + c * area, NULL) != CNN_NORMAL) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}
#endif /* AI4C_GRAPH_DEPTH_PEAK_H_ */
