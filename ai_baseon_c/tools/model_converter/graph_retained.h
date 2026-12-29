/**
 * @file graph_retained.h
 * @brief 在原有点积预算内，按输出平面的实际跨度无损暂存通道前缀。
 * @details 按通道连续放置。仅改变暂存表示，点积和极值保持 INT32，不引入舍入。
 */
#ifndef AI4C_GRAPH_RETAINED_H_
#define AI4C_GRAPH_RETAINED_H_

/* 转换器只为单批、单组、共享输出步长的卷积生成此入口。
 * 每个通道一位。宽行保存每个值的高八位，窄行使用短标签或完整下界。
 * 暂存只在一次调用内有效，半字按本机字节序经 memcpy 读写。 */
typedef struct graph_retained_rows {
    unsigned char *next; /*!< 下一行的写入起点。 */
    size_t available;    /*!< 仍可用于试写的字节数。 */
    uint32_t wide[GRAPH_ROW_WORDS]; /*!< 位号对应输出通道，置位表示该行保存高八位。 */
    int32_t count;       /*!< 已完整提交的前缀行数。 */
#if defined(GRAPH_ROW_BANDS)
    int8_t base[GRAPH_ROW_BANDS]; /*!< 单位为 4096，INT8_MIN 表示读取行尾的完整下界。 */
    int32_t bands;                /*!< 只有已证明通道数和预算的层才使用短标签。 */
#endif
} graph_retained_rows_t;

/**
 * @brief 写低 16 位，有完整宽行空间时同时预写高八位。
 * @param rows [in,out] 当前行和未提交的暂存区。
 * @param plane [in] 每个通道的池化结果数。
 * @param index [in] 行内位置。
 * @param sum [in] 已完成池化的有符号点积。
 * @pre index 小于 plane，至少剩余 2 * plane 字节。行宽须等所有值到齐后确定。
 * @return 无。
 */
static inline void graph_retain_sum(const graph_retained_rows_t *rows, size_t plane,
                                    size_t index, int32_t sum)
{
    const uint16_t low = (uint16_t)sum;

    memcpy(rows->next + 2u * index, &low, sizeof(low));
    if (rows->available >= 3u * plane) {
        rows->next[2u * plane + index] = (unsigned char)((uint32_t)sum >> 16);
    }
}

/**
 * @brief 根据实际跨度提交一行。试写失败时终止暂存，后缀仍参与定标。
 * @param rows [in,out] 保存行描述和下一次试写的位置。
 * @param plane [in] 每行的点积数。
 * @param minimum [in] 本行点积最小值。
 * @param maximum [in] 本行点积最大值。
 * @pre 行号小于 32 × GRAPH_ROW_WORDS，行已写完。点积在有符号 24 位内，两端之差不会溢出 INT32。
 * @return 无。
 */
static inline void graph_commit_row(graph_retained_rows_t *rows, size_t plane,
                                    int32_t minimum, int32_t maximum)
{
    size_t size = 3u * plane;

#if defined(GRAPH_ROW_BANDS)
    /* 点积在有符号 24 位内。先平移到非负区再整除，负数也向下取整。
     * 只有全部值落在同一个 65536 级窗口内才省掉四字节下界。 */
    if (rows->bands) {
        const int32_t band = (minimum + 8388608) / 4096 - 2048;

        if (band > INT8_MIN && band <= INT8_MAX && maximum - band * 4096 <= UINT16_MAX) {
            rows->base[rows->count] = (int8_t)band;
            rows->next += 2u * plane;
            rows->available -= 2u * plane;
            rows->count++;
            return;
        }

        rows->base[rows->count] = INT8_MIN;
    }

#endif
    if (maximum - minimum <= UINT16_MAX && rows->available >= 2u * plane + sizeof(minimum)) {
        memcpy(rows->next + 2u * plane, &minimum, sizeof(minimum));
        size = 2u * plane + sizeof(minimum);
    } else if (rows->available < size) {
        rows->available = 0;

        return;
    } else {
        rows->wide[rows->count / 32] |= UINT32_C(1) << (rows->count % 32);
    }

    rows->next += size;
    rows->available -= size;
    rows->count++;
}

/**
 * @brief 恢复点积并原位重定标。先读最小值，再从行首读取低位，避免覆盖未读数据。
 * @param filter [in] 卷积和激活参数。
 * @param scale [in] 已按全层峰值确定的量化系数。
 * @param output [in,out] 起始为暂存区，返回时前缀为 INT8 输出。
 * @param rows [in] 已提交行的数量和格式。
 * @param plane [in] 每行的点积数。
 * @pre 步长已经确定，所有已提交行的低位和行尾均可读。
 * @return 无。
 */
static inline void graph_restore_rows(const graph_q28_filter_t *filter,
                                      const graph_q28_scale_t *scale, int8_t *output,
                                      const graph_retained_rows_t *rows, size_t plane)
{
    const unsigned char *src = (const unsigned char *)output;

    for (int32_t channel = 0; channel < rows->count; channel++) {
        const graph_q28_row_t row = graph_q28_prepare(filter, channel, scale);
        const unsigned char *tail = src + 2u * plane;
        const uint32_t wide = (rows->wide[channel / 32] >> (channel % 32)) & 1u;
        int32_t minimum = 0;
        size_t header = sizeof(minimum);

#if defined(GRAPH_ROW_BANDS)
        if (rows->bands && rows->base[channel] != INT8_MIN) {
            minimum = rows->base[channel] * 4096;
            header = 0;
        }

#endif
        if (!wide && header) {
            memcpy(&minimum, tail, sizeof(minimum));
        }

        for (size_t i = 0; i < plane; i++) {
            uint16_t low;
            int32_t sum;

            memcpy(&low, src + 2u * i, sizeof(low));
            if (wide) {
                const uint32_t raw = low | ((uint32_t)tail[i] << 16);

                sum = (int32_t)(raw ^ UINT32_C(0x800000)) - INT32_C(0x800000);
            } else {
                /* 真差值在 [0,65535] 内，模 65536 的差就是完整差值。 */
                sum = minimum + (int32_t)(uint16_t)((uint32_t)low - (uint32_t)minimum);
            }

            *output++ = graph_q28_encode(filter, scale, &row, channel, sum);
        }

        src = tail + (wide ? plane : header);
    }
}

/**
 * @brief 普通卷积与最大池化，先收集全层峰值，再编码前缀和重算尾部。
 * @param cfg [in] 卷积几何和通道数。
 * @param input [in] 不能与暂存区重叠的量化输入。
 * @param filter [in] 权重、激活参数和规划器给出的重算上界。
 * @param output [out] 兼作累加值暂存和最终编码的区域。
 * @param step [in,out] 共享输入步长，成功时替换为共享输出步长。
 * @pre 单组，按相邻两列或 2×2 窗口融合最大池化。
 *      转换器证明每个点积可用有符号 24 位保存，平面大于四项。
 * @return 成功返回 CNN_NORMAL，非有限量程返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_q28_retained(const graph_conv_t *cfg, const int8_t *input,
                                  const graph_q28_filter_t *filter, int8_t *output,
                                  float *step)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t terms = cfg->inputs * s->kernel_height * s->kernel_width;
    const int32_t height = filter->pool_height == 2 ? 2 : 1;
    const int32_t width = 2;
    const int32_t end_x = s->output_width / width * width;
    const int32_t end_y = s->output_height / height * height;
    const int32_t plane = (end_y / height) * (end_x / width);
    const int32_t saved = cfg->outputs - filter->replay_channels;
#if defined(GRAPH_Q28_COMPACT)
    const size_t bytes = filter->compact ? 3u : 4u;
#else
    const size_t bytes = 4u;
#endif
    const size_t capacity = (size_t)saved * plane * bytes;
    graph_retained_rows_t rows = {.next = (unsigned char *)output, .available = capacity};
    size_t required = 2u * (size_t)plane + sizeof(int32_t);
    graph_q28_scale_t scale = {.input = *step, .terms = terms};
    float peak = graph_q28_initial(filter);

#if defined(GRAPH_ROW_BANDS)
    if (height == 1 && cfg->outputs <= GRAPH_ROW_BANDS
        && capacity >= 2u * (size_t)plane * cfg->outputs && capacity < required * cfg->outputs) {
        rows.bands = 1;
        required = 2u * (size_t)plane;
    }

#endif
    for (int32_t pass = 0; pass < 2; pass++) {
        const int32_t begin = pass ? rows.count : 0;

        for (int32_t c = begin; c < cfg->outputs; c++) {
            const int8_t *weights = filter->weights + c * terms;
            const int32_t keep = !pass && rows.available >= required;
            const int32_t reverse = filter->bn_scale != NULL && filter->bn_scale[c] < 0.0f;
            graph_q28_row_t row = {0};
            int32_t low = INT32_MAX;
            int32_t high = INT32_MIN;
            int32_t position = 0;

#if defined(GRAPH_SUFFIX_WINDOW)
            /* 上游 ReLU 保证输入和补零均在 [0, 127]。只检查装不下的平面，
             * 以免破坏已提交的连续前缀。池化从窗口中取值，不会扩大此区间。 */
            if (!pass && !keep && filter->suffix) {
                int32_t negative = 0;
                int32_t positive = 0;

                for (int32_t j = 0; j < terms; ++j) {
                    const int32_t w = weights[j];

                    negative += w < 0 ? w : 0;
                    positive += w > 0 ? w : 0;
                }

                if (graph_suffix_below(filter, &scale, c, peak, 127 * negative, 127 * positive)) {
                    continue;
                }
            }

#endif
            if (pass) {
                row = graph_q28_prepare(filter, c, &scale);
            }

#if defined(GRAPH_POOL_TILE)
            /* 只在有空间试写当前通道时联算。实际提交仍由整行跨度决定。 */
            if (keep && graph_pool_match(cfg, filter)) {
                unsigned char *extra = rows.available >= 3u * (size_t)plane
                                           ? rows.next + 2u * (size_t)plane
                                           : NULL;
                const graph_pool_range_t range =
                    graph_pool_write(cfg, 2, input, weights, (int8_t *)rows.next, extra, reverse);

                low = range.low;
                high = range.high;
                position = plane;
            }

#endif
            for (int32_t y = position ? end_y : 0; y < end_y; y += height) {
                const int32_t top = y * s->stride_y - s->pad_y;
                int32_t previous = 0;

                /* 同一池化窗口可能跨扫描块，左列只在当前输出行内有效。 */
                for (int32_t x = 0; x < end_x;) {
                    const int32_t left = x * s->stride_x - s->pad_x;
                    graph_window_t win = {top, left, end_x - x};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};

                    win.outputs = graph_q28_scan(cfg, input, weights, win, sums);
                    if (height == 2) {
                        const graph_window_t below = {top + s->stride_y, left, win.outputs};
                        int32_t other[GRAPH_TILE_WIDTH] = {0};

                        (void)graph_q28_scan(cfg, input, weights, below, other);
                        for (int32_t i = 0; i < win.outputs; i++) {
                            sums[i] = graph_q28_pair(sums[i], other[i], reverse);
                        }
                    }

                    for (int32_t i = 0; i < win.outputs; i++) {
                        int32_t sum = sums[i];

                        if (!((x + i) & 1)) {
                            previous = sum;
                            continue;
                        }

                        sum = graph_q28_pair(previous, sum, reverse);

                        if (pass) {
                            output[c * plane + position++] =
                                graph_q28_encode(filter, &scale, &row, c, sum);
                            continue;
                        }

                        low = sum < low ? sum : low;
                        high = sum > high ? sum : high;
                        if (keep) {
                            graph_retain_sum(&rows, plane, position++, sum);
                        }
                    }

                    x += win.outputs;
                }
            }

            /* 即使不能提交该平面，也必须把它的两个端点纳入全层量程。 */
            if (!pass) {
                const float a = graph_q28_real(filter, c, low, scale.input);
                const float b = graph_q28_real(filter, c, high, scale.input);

                graph_track_limit(&scale, low, high);
                if (graph_q28_peak(filter, a, &peak) != CNN_NORMAL
                    || graph_q28_peak(filter, b, &peak) != CNN_NORMAL) {
                    return CNN_DATA_EXCEPTION;
                }

                if (keep) {
                    graph_commit_row(&rows, plane, low, high);
                }
            }
        }

        /* 首遍结束后才允许覆盖暂存区。第二遍只写已提交前缀之后的输出。 */
        if (!pass) {
            graph_q28_scale(&scale, peak, filter);
            *step = scale.output;
            if (graph_zero_relu(filter, peak, output, (size_t)cfg->outputs * plane)) {
                return CNN_NORMAL;
            }

            graph_restore_rows(filter, &scale, output, &rows, plane);
        }
    }

    return CNN_NORMAL;
}
#endif
