/**
 * @file graph_pool_tile.h
 * @brief 将窗口点积、最大池化、通道极值统计与无损写回放在同一次扫描内。
 * @details 切换条件只依赖算子几何、目标指令集及离线证明。暂存字节数和重算后缀不变。
 *          定义 NN_GRAPH_POOL_TILES=0 可回到通用扫描，便于验证新编译器或处理器。
 */
#ifndef AI4C_GRAPH_POOL_TILE_H_
#define AI4C_GRAPH_POOL_TILE_H_

#ifndef NN_GRAPH_POOL_TILES
#define NN_GRAPH_POOL_TILES 1
#endif

/* M7 的五点窗口优先保留四路 DSP 累加，避免分块池化重复扫描最后一对。 */
#if NN_GRAPH_POOL_TILES && (GRAPH_POOL_PH == 2 \
    || (GRAPH_USE_ARM_DSP && (GRAPH_SPECIAL_M7 || NN_GRAPH_M_CORE == 7) \
        && !(GRAPH_POOL_KW == 5 && defined(GRAPH_M7_FIVE) && defined(GRAPH_RESIDENT_POOL))) \
    || (GRAPH_USE_NEON && defined(__aarch64__) && defined(__AARCH64EL__) && defined(__GNUC__)))
#define GRAPH_POOL_TILE 1

typedef struct graph_pool_range {
    int32_t low;  /*!< 当前输出通道池化后的最小点积。 */
    int32_t high; /*!< 当前输出通道池化后的最大点积。 */
} graph_pool_range_t;

#if GRAPH_USE_NEON && defined(__aarch64__) && defined(__AARCH64EL__) && defined(__GNUC__)
#define GRAPH_POOL_BATCH 4
#if GRAPH_POOL_PH == 1
#define GRAPH_POOL_DUET 1
typedef struct graph_pool_duet {
    int32_t reverse[2];           /*!< 每个输出通道分别判断 BN 方向。 */
    graph_pool_range_t range[2];  /*!< 写回两个通道各自的原始极值。 */
    int32_t bytes;                /*!< 每项占用的字节数。 */
} graph_pool_duet_t;
#endif

/* GRAPH_POOL_NEON_CODE */
#else
#define GRAPH_POOL_BATCH 2

/**
 * @brief 展开四条独立的累加链，复用输入窗口内的相邻字节。
 * @param[in] cfg 单批单组卷积参数。
 * @param[in] input 当前窗口左上角。
 * @param[in] weights 当前输出通道的权重。
 * @param[in,out] sums 调用方已清零的四个 INT32 点积。
 */
static inline void graph_pool_columns(const graph_conv_t *cfg, const int8_t *input,
                                      const int8_t *weights, int32_t sums[4])
{
#if GRAPH_POOL_PH == 2
    const int32_t width = GRAPH_POOL_WIDTH;
    const int32_t inputs = GRAPH_POOL_INPUTS;

    (void)cfg;
#else
    const int32_t width = cfg->spatial.width;
    const int32_t inputs = cfg->inputs;
#endif

    for (int32_t c = 0; c < inputs; ++c) {
        for (int32_t y = 0; y < GRAPH_POOL_KH; ++y) {
            const int8_t *p = input + (c * GRAPH_POOL_HEIGHT + y) * width;
            const int8_t *w = weights + (c * GRAPH_POOL_KH + y) * GRAPH_POOL_KW;

            /* 直接按有符号字节乘加，避免为短窗口反复构造 DSP 半字对。 */
            for (int32_t j = 0; j < GRAPH_POOL_KW; ++j) {
                sums[0] += p[j] * w[j];
                sums[1] += p[j + 1] * w[j];
                sums[2] += p[j + 2] * w[j];
                sums[3] += p[j + 3] * w[j];
            }
        }
    }
}
#endif

/**
 * @brief 核对每次调用的实际几何，保护同图中的填充、分组和非标准窗口。
 * @param[in] cfg 卷积形状。
 * @param[in] filter 定点滤波和暂存配置。
 * @return 非零表示可使用本次导出的窗口内核。
 */
static inline int32_t graph_pool_match(const graph_conv_t *cfg, const graph_q28_filter_t *filter)
{
    const graph_spatial_t *s = &cfg->spatial;

    if (cfg->groups != 1 || cfg->batches != 1 || filter->pool_height != GRAPH_POOL_PH
        || s->kernel_height != GRAPH_POOL_KH || s->kernel_width != GRAPH_POOL_KW
        || s->pad_x || s->pad_y || s->stride_x != 1 || s->stride_y != 1
        || s->dilation_x != 1 || s->dilation_y != 1 || s->output_width < 8
        || s->output_width != s->width - GRAPH_POOL_KW + 1
        || s->output_height != s->height - GRAPH_POOL_KH + 1) {
        return 0;
    }

#if GRAPH_POOL_PH == 2
    return cfg->inputs == GRAPH_POOL_INPUTS && s->width == GRAPH_POOL_WIDTH
           && s->height == GRAPH_POOL_HEIGHT && filter->compact == 3;
#else
    /* 同核宽的后继层也能复用四列或八列的计算，仍按各自的宽度写回。 */
    return cfg->inputs >= 8 && s->height == 1 && (filter->compact == 3 || !filter->compact);
#endif
}

/**
 * @brief 暂存一个输出平面。最后一块向左对齐到最后一对，重复写入的值完全相同。
 * @param[in] cfg 卷积参数。
 * @param[in] bytes 2 表示自适应低半字，3 和 4 表示等宽记录。
 * @param[in] input 输入张量。
 * @param[in] weights 当前输出通道的权重。
 * @param[out] dst 规划器预留的记录区。
 * @param[out] extra 自适应暂存可用的高字节平面，空间不足时为空。
 * @param[in] reverse 非零时选择较小点积，保持负斜率 BN 后的最大池化语义。
 * @return 整个平面经池化后的原始极值。
 */
static graph_pool_range_t graph_pool_write(const graph_conv_t *cfg, int32_t bytes,
                                           const int8_t *input, const int8_t *weights,
                                           int8_t *dst, unsigned char *extra, int32_t reverse)
{
#if GRAPH_POOL_PH == 2
    const int32_t width = GRAPH_POOL_WIDTH;
    const int32_t lines = (GRAPH_POOL_HEIGHT - GRAPH_POOL_KH + 1) / 2;
#else
    const int32_t width = cfg->spatial.width;
    const int32_t lines = 1;
#endif
    const int32_t columns = (width - GRAPH_POOL_KW + 1) / 2;
    graph_pool_range_t range = {INT32_MAX, INT32_MIN};

#if GRAPH_POOL_BATCH == 4 && GRAPH_POOL_PH == 2
    (void)cfg;
#endif

    for (int32_t y = 0; y < lines; ++y) {
        for (int32_t n = 0; n < columns; n += GRAPH_POOL_BATCH) {
            const int32_t x = n + GRAPH_POOL_BATCH <= columns ? n : columns - GRAPH_POOL_BATCH;
            const int8_t *p = input + y * GRAPH_POOL_PH * width + 2 * x;
            int32_t pair[GRAPH_POOL_BATCH];

#if GRAPH_POOL_BATCH == 4
#if GRAPH_POOL_PH == 2
            vst1q_s32(pair, graph_pool_square(p, weights, reverse));
#else
            vst1q_s32(pair, graph_pool_horizontal(cfg, p, weights, reverse));
#endif
#else
            int32_t sums[4] = {0};

            graph_pool_columns(cfg, p, weights, sums);
#if GRAPH_POOL_PH == 2
            int32_t other[4] = {0};

            graph_pool_columns(cfg, p + width, weights, other);
            for (int32_t i = 0; i < 4; ++i) {
                sums[i] = graph_q28_pair(sums[i], other[i], reverse);
            }

#endif
            pair[0] = graph_q28_pair(sums[0], sums[1], reverse);
            pair[1] = graph_q28_pair(sums[2], sums[3], reverse);
#endif

            /* 保持原布局。自适应行交由调用方根据真实跨度决定是否提交。 */
            for (int32_t i = 0; i < GRAPH_POOL_BATCH; ++i) {
                const int32_t sum = pair[i];
                const size_t index = (size_t)y * columns + x + i;

                range.low = sum < range.low ? sum : range.low;
                range.high = sum > range.high ? sum : range.high;

                if (bytes == 4) {
                    memcpy(dst + 4u * index, &sum, sizeof(sum));
                } else if (bytes == 3) {
                    graph_store_sum24(dst + 3u * index, sum);
                } else {
                    const uint16_t low = (uint16_t)sum;

                    memcpy(dst + 2u * index, &low, sizeof(low));
                    if (extra != NULL) {
                        extra[index] = (unsigned char)((uint32_t)sum >> 16);
                    }
                }
            }
        }
    }

    return range;
}

/**
 * @brief 合并一个通道的整数上界和真实端点。必须在整层扫描结束后才能确定输出步长。
 * @param[in] filter 仿射变换和激活配置。
 * @param[in,out] scale 更新定点乘数的安全范围。
 * @param[in] oc 输出通道编号。
 * @param[in] range 该通道的点积极值。
 * @param[in,out] peak 当前全层峰值。
 * @return 非有限值触发原有的数值异常处理。
 */
static inline int32_t graph_pool_measure(const graph_q28_filter_t *filter,
                                         graph_q28_scale_t *scale, int32_t oc,
                                         graph_pool_range_t range, float *peak)
{
    const float a = graph_q28_real(filter, oc, range.low, scale->input);
    const float b = graph_q28_real(filter, oc, range.high, scale->input);

    graph_track_limit(scale, range.low, range.high);
    if (graph_q28_peak(filter, a, peak) != CNN_NORMAL
        || graph_q28_peak(filter, b, peak) != CNN_NORMAL) {
        return CNN_DATA_EXCEPTION;
    }

    return CNN_NORMAL;
}

/**
 * @brief 首遍只加速确定可写的通道前缀，后缀保留原来的量程统计和重算路径。
 * @param[in] cfg 已匹配的单批卷积。
 * @param[in] input 输入张量。
 * @param[in] filter 权重与定点配置。
 * @param[out] dst 暂存区首地址。
 * @param[in,out] scale 输入尺度与整数上界。
 * @param[in,out] peak 本层峰值。
 * @return 成功返回 CNN_NORMAL，非有限量程返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_pool_prefix(const graph_conv_t *cfg, const int8_t *input,
                                 const graph_q28_filter_t *filter, int8_t *dst,
                                 graph_q28_scale_t *scale, float *peak)
{
    const int32_t bytes = filter->compact ? 3 : 4;
    const int32_t saved = cfg->outputs - filter->replay_channels;
    const size_t plane = (size_t)(cfg->spatial.output_height / GRAPH_POOL_PH)
                         * (cfg->spatial.output_width / 2);
    int32_t oc = 0;

#if defined(GRAPH_POOL_DUET)
    graph_pool_duet_t pair = {.bytes = bytes};

    for (; oc + 1 < saved; oc += 2) {
        for (int32_t j = 0; j < 2; ++j) {
            pair.reverse[j] = filter->bn_scale != NULL && filter->bn_scale[oc + j] < 0.0f;
        }

        graph_pool_duet(cfg, input, filter->weights + oc * scale->terms, dst, &pair);

        for (int32_t j = 0; j < 2; ++j) {
            if (graph_pool_measure(filter, scale, oc + j, pair.range[j], peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }
        }

        dst += 2u * plane * bytes;
    }

#endif
    /* 覆盖单通道内核和双通道内核的奇数尾部。 */
    for (; oc < saved; ++oc) {
        const int32_t reverse = filter->bn_scale != NULL && filter->bn_scale[oc] < 0.0f;
        const int8_t *weights = filter->weights + oc * scale->terms;
        const graph_pool_range_t range =
            graph_pool_write(cfg, bytes, input, weights, dst, NULL, reverse);

        if (graph_pool_measure(filter, scale, oc, range, peak) != CNN_NORMAL) {
            return CNN_DATA_EXCEPTION;
        }

        dst += plane * bytes;
    }

    return CNN_NORMAL;
}
#endif
#endif
