/**
 * @file graph_dynamic_project.h
 * @brief Cortex-M7 逐点卷积。复用转置输入，在已保留的点积或编码区内调度。
 */
#if GRAPH_SPECIAL_M7 && GRAPH_DSP_POINTWISE
#define GRAPH_PROJECT_DUAL 1

/**
 * @brief 将通道优先输入转为逐位置的连续字节序列，供多个输出通道共享。
 * @pre 两区不重叠，各有 terms × area 字节。
 * @param[in] input NCHW 布局中的一批输入。
 * @param[in] terms 输入通道数。
 * @param[in] area 每个输入通道的空间位置数。
 * @param[out] pack 本次点积期间独占的转置区。
 */
static inline void graph_project_transpose(const int8_t *input, int32_t terms, int32_t area,
                                           int8_t *pack)
{
    int32_t i = 0;

#if defined(NN_GRAPH_BLOCK_TRANSPOSE)
    /* 每次访问一个通道的连续四字节，同时推进四条写入流。
     * 只改变访问次序，末尾不足四个位置沿用单点路径。 */
    for (; i <= area - 4; i += 4) {
        int8_t *dst = pack + (size_t)i * terms;

        for (int32_t k = 0; k < terms; k++) {
            const int8_t *src = input + (size_t)k * area + i;

            dst[k] = src[0];
            dst[terms + k] = src[1];
            dst[2 * terms + k] = src[2];
            dst[3 * terms + k] = src[3];
        }
    }

#endif
    for (; i < area; i++) {
        for (int32_t k = 0; k < terms; k++) {
            pack[(size_t)i * terms + k] = input[(size_t)k * area + i];
        }
    }
}

/**
 * @brief 复用两位置的输入，保存两个输出通道的无损点积。
 * @pre 通道数为四的倍数。两路目的区各容纳一个完整的 INT32 平面。
 * @param[in] pack 已按位置排列的输入。
 * @param[in] row 相邻两个输出通道的权重。
 * @param[in] cfg 单批逐点卷积。
 * @param[out] store 两个相邻点积平面。
 * @param[out] range 依通道记录最小值、最大值。
 */
static void graph_project_dual(const int8_t *pack, const int8_t *row, const graph_conv_t *cfg,
                               int8_t *store, int32_t range[4])
{
    const int32_t channels = cfg->inputs;
    const int32_t area = graph_input_plane(cfg);
    int8_t *next = store + (size_t)area * sizeof(int32_t);
    int32_t i = 0;

    range[0] = INT32_MAX;
    range[1] = INT32_MIN;
    range[2] = INT32_MAX;
    range[3] = INT32_MIN;

    for (; i <= area - 2; i += 2) {
        int32_t a[2] = {0};
        int32_t b[2] = {0};
        const int8_t *x = pack + (size_t)i * channels;

        /* 两路权重与两路位置形成四条独立累加链。 */
        for (int32_t k = 0; k < channels; k += 4) {
            const uint32_t u = graph_load_four(x + k);
            const uint32_t v = graph_load_four(x + k + channels);
            const uint32_t p = graph_load_four(row + k);
            const uint32_t q = graph_load_four(row + k + channels);
            const int16x2_t wa = __sxtb16((int8x4_t)p);
            const int16x2_t wb = __sxtb16((int8x4_t)q);
            const int16x2_t left = __sxtb16((int8x4_t)u);
            const int16x2_t right = __sxtb16((int8x4_t)v);

            a[0] = __smlad(left, wa, a[0]);
            b[0] = __smlad(left, wb, b[0]);
            a[1] = __smlad(right, wa, a[1]);
            b[1] = __smlad(right, wb, b[1]);
            a[0] = __smlad(graph_extend_odd(u), graph_extend_odd(p), a[0]);
            b[0] = __smlad(graph_extend_odd(u), graph_extend_odd(q), b[0]);
            a[1] = __smlad(graph_extend_odd(v), graph_extend_odd(p), a[1]);
            b[1] = __smlad(graph_extend_odd(v), graph_extend_odd(q), b[1]);
        }

        for (int32_t j = 0; j < 2; j++) {
            range[0] = a[j] < range[0] ? a[j] : range[0];
            range[1] = a[j] > range[1] ? a[j] : range[1];
            range[2] = b[j] < range[2] ? b[j] : range[2];
            range[3] = b[j] > range[3] ? b[j] : range[3];
        }

        memcpy(store + (size_t)i * sizeof(int32_t), a, sizeof(a));
        memcpy(next + (size_t)i * sizeof(int32_t), b, sizeof(b));
    }

    if (i < area) {
        for (int32_t j = 0; j < 2; j++) {
            const int32_t sum =
                graph_dot_s8(pack + i * channels, row + j * channels, (size_t)channels);

            range[2 * j] = sum < range[2 * j] ? sum : range[2 * j];
            range[2 * j + 1] = sum > range[2 * j + 1] ? sum : range[2 * j + 1];
            memcpy(store + ((size_t)j * area + i) * sizeof(sum), &sum, sizeof(sum));
        }
    }
}

#if defined(GRAPH_M7_TRANSPOSE)
#define GRAPH_PROJECT_ENABLED 1

/** @brief 两个空间位置共用同一组权重。通道数已在转换期证明为四的倍数。 */
static inline void graph_project_pair(const int8_t *x, const int8_t *row, int32_t channels,
                                      int32_t sums[2])
{
    int32_t a = 0;
    int32_t b = 0;

    for (int32_t k = 0; k < channels; k += 4) {
        const uint32_t w = graph_load_four(row + k);
        const uint32_t u = graph_load_four(x + k);
        const uint32_t v = graph_load_four(x + k + channels);
        const int16x2_t wa = __sxtb16((int8x4_t)w);
        const int16x2_t wb = graph_extend_odd(w);

        a = __smlad(wa, __sxtb16((int8x4_t)u), a);
        b = __smlad(wa, __sxtb16((int8x4_t)v), b);
        a = __smlad(wb, graph_extend_odd(u), a);
        b = __smlad(wb, graph_extend_odd(v), b);
    }

    sums[0] = a;
    sums[1] = b;
}

/**
 * @brief 在点积产生时归约两端，最后一个奇数位置只计算一次。
 * @param pack [in] 按空间位置连续排列的输入通道。
 * @param row [in] 一个输出通道的权重。
 * @param cfg [in] 单批、无填充、单位步幅、无分组的逐点卷积。
 * @param store [out] 点积写入地址，允许非对齐。
 * @param range [out] 当前输出通道的最小和最大点积。
 */
static inline void graph_project_range(const int8_t *pack, const int8_t *row,
                                       const graph_conv_t *cfg, int8_t *store, int32_t range[2])
{
    const int32_t channels = cfg->inputs;
    const int32_t area = graph_input_plane(cfg);
    int32_t low = INT32_MAX;
    int32_t high = INT32_MIN;
    int32_t i = 0;

#if defined(GRAPH_PIPE_MIDDLE) && !defined(__OPTIMIZE_SIZE__)
    /* 四个相邻空间位置共用同一组权重。每个点积的通道顺序不变，
     * 余下的位置仍由下方双点和单点路径完成。 */
    for (; i <= area - 4; i += 4) {
        int32_t values[4] = {0};

        for (int32_t k = 0; k < channels; k += 4) {
            const uint32_t w = graph_load_four(row + k);
            const int16x2_t wa = __sxtb16((int8x4_t)w);
            const int16x2_t wb = graph_extend_odd(w);

            for (int32_t j = 0; j < 4; j++) {
                const uint32_t v = graph_load_four(pack + (i + j) * channels + k);

                values[j] = __smlad(wa, __sxtb16((int8x4_t)v), values[j]);
                values[j] = __smlad(wb, graph_extend_odd(v), values[j]);
            }
        }

        for (int32_t j = 0; j < 4; j++) {
            low = values[j] < low ? values[j] : low;
            high = values[j] > high ? values[j] : high;
        }

        memcpy(store + 4u * i, values, sizeof(values));
    }

#endif
    for (; i <= area - 2; i += 2) {
        int32_t pair[2];

        graph_project_pair(pack + i * channels, row, channels, pair);
        low = pair[0] < low ? pair[0] : low;
        low = pair[1] < low ? pair[1] : low;
        high = pair[0] > high ? pair[0] : high;
        high = pair[1] > high ? pair[1] : high;
        memcpy(store + 4u * i, pair, sizeof(pair));
    }

    if (i < area) {
        const int32_t total = graph_dot_s8(pack + i * channels, row, (size_t)channels);

        low = total < low ? total : low;
        high = total > high ? total : high;
        memcpy(store + 4u * i, &total, sizeof(total));
    }

    range[0] = low;
    range[1] = high;
}

/**
 * @brief 每个位置只收集一次输入。逐通道定标时立即编码，共享步长时保留点积。
 * @pre 输入通道数是四的倍数，每个通道的点积均通过 INT32 上界检查。
 * @param cfg [in] 转换器验证过的逐点卷积。
 * @param input [in] 原始 NCHW 输入码，不覆盖最后一个消费者的读区。
 * @param filter [in] 权重、偏置和激活参数。
 * @param output [out] 独占的输出和宽写入区。
 * @param step [in,out] 输入步长，共享定标时返回整层输出步长。
 * @param steps [out] 启用逐通道定标时的步长数组。
 * @param pack [out] 已核验生命周期的输入转置区，不得与输入、点积或其他活跃张量重叠。
 * @return 成功返回 CNN_NORMAL，非有限端点返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_m7_project(const graph_conv_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, int8_t *output, float *step,
#if GRAPH_Q28_CHANNELS
                                float *steps,
#endif
                                int8_t *pack)
{
    const int32_t area = graph_input_plane(cfg);
    const int32_t channels = cfg->inputs;
#if GRAPH_Q28_CHANNELS
    const int32_t own = filter->write_steps >= 0;
#else
    const int32_t own = 0;
#endif
    float peak = graph_q28_initial(filter);
    graph_q28_scale_t scale = {.input = *step, .terms = channels};

#if defined(GRAPH_M7_FEED)
    /* 上一层直写的面板与输入同址。普通平面与转置目标必须完全分离。 */
    if (input != pack)
#endif
    {
        graph_project_transpose(input, channels, area, pack);
    }

    /* 整层定标保留全部宽点积。独立定标只使用尚未编码的字节平面，
     * 两路同时写需要八个平面，余量不足时切回原有的单路暂存。 */
    for (int32_t oc = 0; oc < cfg->outputs;) {
        const int32_t left = cfg->outputs - oc;
        const int32_t rows = left >= (own ? 8 : 2) ? 2 : 1;
        const int8_t *row = filter->weights + (size_t)oc * channels;
        int8_t *dest = output + (size_t)oc * area * (own ? 1u : 4u);
        int8_t *store = dest;
        int32_t range[4];

#if GRAPH_Q28_CHANNELS
        int32_t local[16];

        if (own && rows == 1 && area <= 16) {
            store = (int8_t *)(void *)local;
        }

#endif
        if (rows == 2) {
            graph_project_dual(pack, row, cfg, store, range);
        } else {
            graph_project_range(pack, row, cfg, store, range);
        }

        for (int32_t j = 0; j < rows; j++) {
            const int32_t c = oc + j;
            const int32_t low = range[2 * j];
            const int32_t high = range[2 * j + 1];

            if (own) {
                peak = graph_q28_initial(filter);
                scale.sum_limit = 0;
            }

            graph_track_limit(&scale, low, high);
            if (graph_q28_peak(filter, graph_q28_real(filter, c, low, scale.input), &peak)
                    != CNN_NORMAL
                || graph_q28_peak(filter, graph_q28_real(filter, c, high, scale.input), &peak)
                       != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

#if GRAPH_Q28_CHANNELS
            if (own) {
                int8_t *result = dest + (size_t)j * area;
                const graph_pack_span_t span = {store + (size_t)j * area * sizeof(int32_t), result,
                                                area};

                graph_q28_scale(&scale, peak, filter);
                steps[filter->write_steps + c] = scale.output;
                if (!graph_zero_relu(filter, peak, result, (size_t)area)) {
                    graph_q28_pack_channel(filter, &scale, c, &span);
                }
            }

#endif
        }

        oc += rows;
    }

    if (!own) {
        const graph_q28_layout_t layout = {1, cfg->outputs, area};

        graph_q28_scale(&scale, peak, filter);
        *step = scale.output;
        graph_q28_pack(filter, &scale, output, layout, peak);
    }

    return CNN_NORMAL;
}
#endif
#endif
