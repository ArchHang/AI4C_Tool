/**
 * @file graph_pipeline.h
 * @brief 动态逐点卷积和逐通道卷积的流水执行，保持两次独立的量程归约。
 */
#if defined(GRAPH_SPLIT_PIPE)
/** @brief 主区前段保留足够的 INT32 平面，解码时可容纳全部 INT8 结果。 */
static inline int32_t graph_pipe_raw(const graph_pipe_t *job)
{
#if defined(GRAPH_PIPE_MIDDLE)
    return job->split_after - GRAPH_PIPE_MIDDLE;
#else
    return job->split_after;
#endif
}

#if defined(GRAPH_PIPE_RECORD)
/** @brief 主区末尾和已释放的生产者尾部分别容纳一组等长记录。 */
static inline int8_t *graph_pipe_record(const graph_pipe_t *job, int32_t plane, int32_t c)
{
#if defined(GRAPH_PIPE_MIDDLE)
    if (c < job->split_after) {
        const int32_t raw = graph_pipe_raw(job);

        return job->output + (size_t)raw * plane * 4u + (size_t)(c - raw) * GRAPH_PIPE_RECORD;
    }

#else
    (void)plane;
#endif
    return job->spill + (size_t)(c - job->split_after) * GRAPH_PIPE_RECORD;
}
#endif
#endif

typedef struct graph_pipe_window {
    const int8_t *weights;
    int8_t *pad;
    int8_t *output;
    int32_t pitch;
    int32_t kernel;
} graph_pipe_window_t;

#if defined(GRAPH_DYNAMIC_STRIP) && defined(GRAPH_USE_DYNAMIC_QUAD)
/** @brief 每对乘积的绝对值和不超过 2 × 128 × 127，先在半字内相加再扩展。 */
static inline void graph_pipe_vector(graph_neon_tile_t *tile, const graph_pipe_window_t *win,
                                     const int8_t *x, int32_t k)
{
    int16x8_t tail = vdupq_n_s16(0);

    for (int32_t row = 0; row < k; row++) {
        const int8_t *w = win->weights + row * k;
        const int8_t *line = x + row * win->pitch;
        const int8x8_t last = vld1_s8(line + k - 1);

        for (int32_t j = 0; j < k - 1; j += 2) {
            const int16x8_t first = vmull_s8(vld1_s8(line + j), vdup_n_s8(w[j]));

            graph_neon_widen(tile, vmlal_s8(first, vld1_s8(line + j + 1), vdup_n_s8(w[j + 1])));
        }

        if ((row & 1) != 0) {
            graph_neon_widen(tile, vmlal_s8(tail, last, vdup_n_s8(w[k - 1])));
        } else {
            tail = vmull_s8(last, vdup_n_s8(w[k - 1]));
        }
    }

    graph_neon_widen(tile, tail);
}
#else
#if defined(GRAPH_USE_DYNAMIC_DSP)
/**
 * @brief 一次从同一行读取两个并排位置，五点窗口的四个乘积用 DSP 合并。
 * @pre k 为 3 或 5，行内至少还可读取 k+1 字节。
 * @param[in] x 行内首样本。
 * @param[in] w 行权重。
 * @param[in] k 窗口宽度。
 * @param[in,out] sum 两个空间位置的部分和。
 */
static inline void graph_pipe_two(const int8_t *x, const int8_t *w, int32_t k, int32_t sum[2])
{
    const uint32_t u = graph_load_four(x);
    const int16x2_t even = __sxtb16((int8x4_t)u);
    const int16x2_t odd = graph_extend_odd(u);

    if (k == 5) {
        const uint32_t word = graph_load_four(w);
        const int16x2_t a = __sxtb16((int8x4_t)word);
        const int16x2_t b = graph_extend_odd(word);
        const int16x2_t extra = __sxtb16((int8x4_t)graph_load_four(x + 2));

        sum[0] = __smlad(a, even, sum[0]);
        sum[1] = __smlad(a, odd, sum[1]);
        sum[0] = __smlatb(extra, w[4], __smlad(b, odd, sum[0]));
        sum[1] = __smlad(b, extra, sum[1]) + x[5] * w[4];
    } else {
        const int16x2_t pair =
            __sxtb16((int8x4_t)((uint8_t)w[0] | ((uint32_t)(uint8_t)w[2] << 16)));

        /* 中心两列已在交错半字中，直接选低、高半字，省去两次重读。 */
        sum[0] = __smlabb(odd, w[1], __smlad(pair, even, sum[0]));
        sum[1] = __smlatb(even, w[1], __smlad(pair, odd, sum[1]));
    }
}

/**
 * @brief 将相邻两个窗口重叠的行交给上下两路累加器。
 * @pre 上下行有效，右端按八列对齐补零。禁止读出补零缓冲区。
 * @param[in] win 本通道的权重和缓冲区。
 * @param[in] x 两行共用的左上角。
 * @param[in] k 窗口宽度。
 * @param[out] pair 两行两列累加结果。
 */
static inline void graph_pipe_square(const graph_pipe_window_t *win, const int8_t *x,
                                     int32_t k, int32_t pair[4])
{
    const int8_t *weights = win->weights;

    graph_pipe_two(x, weights, k, pair);
    for (int32_t i = 1; i < k; i++) {
        const int8_t *row = x + i * win->pitch;

        graph_pipe_two(row, weights + i * k, k, pair);
        graph_pipe_two(row, weights + (i - 1) * k, k, pair + 2);
    }

    graph_pipe_two(x + k * win->pitch, weights + (k - 1) * k, k, pair + 2);
}
#endif

/** @brief 一行八列。DSP 用两组半字乘加处理前四项，标量路径按原始整数累加。 */
static inline void graph_pipe_taps(const int8_t *x, const int8_t *w, int32_t k, int32_t *sums)
{
#if defined(GRAPH_USE_DYNAMIC_DSP)
#if defined(GRAPH_PIPE_RECORD)
    if (k == 3) {
        const int16x2_t pair =
            __sxtb16((int8x4_t)((uint8_t)w[0] | ((uint32_t)(uint8_t)w[2] << 16)));
        const int32_t mid = w[1];

        /* 相邻两个输出需要四个输入，最末一次读取恰好停在右填充。 */
        for (int32_t i = 0; i < 8; i += 2) {
            const uint32_t v = graph_load_four(x + i);
            const int16x2_t a = __sxtb16((int8x4_t)v);
            const int16x2_t b = graph_extend_odd(v);

            sums[i] = __smlad(pair, a, sums[i]) + x[i + 1] * mid;
            sums[i + 1] = __smlad(pair, b, sums[i + 1]) + x[i + 2] * mid;
        }

        return;
    }

#endif
    if (k == 5) {
        const uint32_t word = graph_load_four(w);
        const int16x2_t even = __sxtb16((int8x4_t)word);
        const int16x2_t odd = graph_extend_odd(word);

        for (int32_t i = 0; i < 8; i++) {
            const uint32_t v = graph_load_four(x + i);
            const int32_t part = __smlad(even, __sxtb16((int8x4_t)v), sums[i]);

            sums[i] = __smlad(odd, graph_extend_odd(v), part) + x[i + 4] * w[4];
        }

        return;
    }

#endif
    for (int32_t i = 0; i < 8; i++) {
        sums[i] += x[i] * w[0] + x[i + 1] * w[1] + x[i + 2] * w[2];
        if (k == 5) {
            sums[i] += x[i + 3] * w[3] + x[i + 4] * w[4];
        }
    }
}
#endif

/** @brief 仅在有效列上提交点积并更新端点。外圈和右侧尾块的补零跨通道复用。 */
/* M7 分段存储和混合窗口的标量路径单独编译行循环，减少寄存器竞争。
 * 单一窗口保留常量传播，优化选项不改变暂存区契约。 */
#if defined(GRAPH_PIPE_RECORD) && defined(GRAPH_USE_DYNAMIC_DSP) && defined(__GNUC__) \
    && !defined(__clang__) && __GNUC__ >= 8
__attribute__((noinline))
#elif !defined(GRAPH_PIPE_KERNEL) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8  \
    && ((defined(__aarch64__) && !defined(__ARM_NEON))                                        \
        || (NN_GRAPH_M_CORE == 7 && !GRAPH_USE_ARM_DSP))
__attribute__((noinline))
#endif
static void graph_pipe_depth(const graph_spatial_t *s, const int8_t *input,
                              const graph_pipe_window_t *win, int32_t range[2])
{
#if defined(GRAPH_PIPE_KERNEL)
    const int32_t k = GRAPH_PIPE_KERNEL;
#else
    const int32_t k = win->kernel;
#endif
    const int32_t pad = k / 2;
    int8_t *at = win->pad + pad * win->pitch + pad;
    const int32_t width = s->width;

#if defined(GRAPH_PIPE_KERNEL) && defined(GRAPH_DYNAMIC_STRIP) && defined(GRAPH_USE_DYNAMIC_QUAD)
    /* 固定核的 NEON 路径保留单个复制循环，避免展开多个宽度分支挤占寄存器。 */
    for (int32_t y = 0; y < s->height; y++) {
        memcpy(at + y * win->pitch, input + y * width, (size_t)width);
    }
#else
    /* 宽度下限为七。两次定长复制只覆盖本行首尾，重叠处写入相同的字节。
     * 最后一行之后不再构造行首指针，避免超出转换器预留的窗口。 */
    if (width < 8) {
        for (int32_t y = 0; y < s->height; y++) {
            int8_t *row = at + y * win->pitch;

            memcpy(row, input, 4);
            memcpy(row + width - 4, input + width - 4, 4);
            input += width;
        }
    } else if (width <= 16) {
        for (int32_t y = 0; y < s->height; y++) {
            int8_t *row = at + y * win->pitch;

            memcpy(row, input, 8);
            memcpy(row + width - 8, input + width - 8, 8);
            input += width;
        }
    } else if (width <= 32) {
        for (int32_t y = 0; y < s->height; y++) {
            int8_t *row = at + y * win->pitch;

            memcpy(row, input, 16);
            memcpy(row + width - 16, input + width - 16, 16);
            input += width;
        }
    } else {
        for (int32_t y = 0; y < s->height; y++) {
            memcpy(at + y * win->pitch, input, (size_t)width);
            input += width;
        }
    }
#endif

#if defined(GRAPH_DYNAMIC_STRIP) && defined(GRAPH_USE_DYNAMIC_QUAD)
    graph_dynamic_range_t bounds = {vdupq_n_s32(INT32_MAX), vdupq_n_s32(INT32_MIN)};

    for (int32_t y = 0; y < s->height; y++) {
        for (int32_t x = 0; x < s->width; x += 8) {
            const int32_t pos = s->width >= 8 && s->width - x < 8 ? s->width - 8 : x;
            const int8_t *line = win->pad + y * win->pitch + pos;
            graph_neon_tile_t tile = {0};

            if (k == 5) {
                graph_pipe_vector(&tile, win, line, 5);
            } else {
                graph_pipe_vector(&tile, win, line, 3);
            }

            /* 宽度大于七时，最后一个完整块向左对齐，不读写下一行。 */
            if (s->width == 7) {
                graph_dynamic_reduce(&bounds, tile, win->output, (size_t)y * 7, 7);
            } else {
                graph_dynamic_reduce(&bounds, tile, win->output, (size_t)y * s->width + pos, 8);
            }
        }
    }

    range[0] = vminvq_s32(bounds.lower);
    range[1] = vmaxvq_s32(bounds.upper);
#else
    int8_t *dest = win->output;
    int32_t low = INT32_MAX;
    int32_t high = INT32_MIN;
    int32_t y = 0;

#if defined(GRAPH_USE_DYNAMIC_DSP)
    /* 右尾对齐最后两个有效位置。重叠点幂等，奇数高度的末行走单行内核。 */
    for (; y <= s->height - 2; y += 2) {
        for (int32_t x = 0; x < width; x += 2) {
            const int32_t pos = width - x < 2 ? width - 2 : x;
            const int8_t *line = win->pad + y * win->pitch + pos;
            int32_t pair[4] = {0};

            if (k == 5) {
                graph_pipe_square(win, line, 5, pair);
            } else {
                graph_pipe_square(win, line, 3, pair);
            }

            for (int32_t j = 0; j < 4; j++) {
                low = pair[j] < low ? pair[j] : low;
                high = pair[j] > high ? pair[j] : high;
            }

            memcpy(dest + 4u * pos, pair, 8u);
            memcpy(dest + 4u * (width + pos), pair + 2, 8u);
        }

        dest += (size_t)width * 8u;
    }

#endif
    for (; y < s->height; y++) {
        for (int32_t x = 0; x < s->width; x += 8) {
            const int32_t count = s->width - x >= 8 ? 8 : s->width - x;
            int32_t sums[8] = {0};

            for (int32_t row = 0; row < k; ++row) {
                const int8_t *line = win->pad + (y + row) * win->pitch + x;

                graph_pipe_taps(line, win->weights + row * k, k, sums);
            }

            for (int32_t i = 0; i < count; i++) {
                low = sums[i] < low ? sums[i] : low;
                high = sums[i] > high ? sums[i] : high;
            }

            if (count == 8) {
                memcpy(dest, sums, sizeof(sums));
            } else {
                for (int32_t i = 0; i < count; i++) {
                    memcpy(dest + 4 * i, sums + i, sizeof(int32_t));
                }
            }

            dest += (size_t)count * sizeof(int32_t);
        }
    }

    range[0] = low;
    range[1] = high;
#endif
}

/**
 * @brief 逐点卷积只保留一个并行块，编码后直接交给对应的空间窗口。
 * @pre 单批逐点卷积后接单位步长、同尺寸的 3×3 或 5×5 深度卷积。
 * @param[in] job 已验证不交叠的输入、临时平面与深度卷积输出。
 * @param[in,out] step 传入首层输入步长，返回下游整层步长。
 * @return 成功返回 CNN_NORMAL，端点异常返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_pipe_run(const graph_pipe_t *job, float *step)
{
    const graph_spatial_t *s = &job->consumer->spatial;
    const int32_t terms = job->producer->inputs;
    const int32_t channels = job->producer->outputs;
    const int32_t plane = s->width * s->height;
    const int32_t k = s->kernel_width;
    const int32_t pitch = (s->width + 7) / 8 * 8 + k - 1;
    const graph_q28_layout_t layout = {1, channels, plane};
    graph_q28_scale_t out = {.terms = k * k, .input_steps = job->steps, .outputs_per_input = 1};
    float peak = graph_q28_initial(job->depth);
#if defined(GRAPH_PROJECT_ENABLED)
    /* 转置投影逐通道运行，和 AArch64 的四路并行共享同一份静态上界。 */
#if defined(GRAPH_SPLIT_PIPE)
    int8_t *pad = job->tile + (job->spill != NULL ? 4 : 16) * plane;
#else
    int8_t *pad = job->tile + 16 * plane;
#endif
    int8_t *pack = pad + (s->height + k - 1) * pitch;

    graph_project_transpose(job->input, terms, plane, pack);

#else
    int8_t *pad = job->tile + 16 * plane;
#endif
#if defined(GRAPH_USE_DYNAMIC_QUAD) && NN_GRAPH_USE_INPUT_PANEL
    int32_t retained = channels;

#if defined(GRAPH_SPLIT_PIPE)
    if (job->spill != NULL) {
        retained = graph_pipe_raw(job);
    }

#endif
    /* 只借尚未生产的完整深度点积。首个相交的四通道组开始前停止读取。 */
    const int32_t available = retained - terms / 4;
    const int32_t can_pack = terms % 4 == 0 && available >= 16;
    const int32_t until = can_pack && graph_panel_reuses(plane, available, 4) ? available : 0;

    if (until != 0) {
        graph_panel_interleave(job->input, plane, terms,
                               job->output + (size_t)until * 4u * plane);
    }

#endif
    memset(pad, 0, (size_t)(s->height + k - 1) * pitch);
    for (int32_t start = 0; start < channels;) {
        const int8_t *weights = job->expand->weights + start * terms;
        int32_t rows = 1;

#if defined(GRAPH_USE_DYNAMIC_QUAD)
        graph_panel_t panel = {job->input, weights, job->tile, terms, plane, {0}, {0}};

        rows = channels - start < 4 ? channels - start : 4;
#if NN_GRAPH_USE_INPUT_PANEL
        if (rows == 4 && start <= until - 4) {
            graph_panel_packed(&panel, job->output + (size_t)until * 4u * plane);
        } else
#endif
        if (rows > 1) {
            graph_neon_project(&panel, rows);
        }

#endif
#if defined(GRAPH_PROJECT_ENABLED)
        int32_t pair[4];
        int8_t *staging = job->tile;

        if (channels - start >= 2
#if defined(GRAPH_SPLIT_PIPE)
            && (job->spill == NULL || start <= graph_pipe_raw(job) - 2)
#endif
        ) {
            rows = 2;
#if defined(GRAPH_SPLIT_PIPE)
            /* 拆分区只给生产者留一个平面。尚未写出的两个原始深度点积
             * 可借给上游，复制完各自的补零窗口后再原位覆盖。 */
            if (job->spill != NULL) {
                staging = job->output + (size_t)start * plane * 4u;
            }
#endif
            graph_project_dual(pack, weights, job->producer, staging, pair);
        }

#endif
        for (int32_t j = 0; j < rows; j++) {
            const int32_t c = start + j;
#if defined(GRAPH_PROJECT_ENABLED)
            int8_t *data = staging + 4 * j * plane;
#else
            int8_t *data = job->tile + 4 * j * plane;
#endif
            graph_q28_scale_t in = {.input = *step, .terms = terms};
            float local = graph_q28_initial(job->expand);
            int32_t range[2];
            int8_t *sums = job->output;
            int32_t index = c;

#if defined(GRAPH_SPLIT_PIPE)
            /* 保留区按整面切分。先选择所属区间，再构造地址，避免越界指针。 */
            if (job->spill != NULL && c >= graph_pipe_raw(job)) {
#if defined(GRAPH_PIPE_RECORD)
                /* 窗口先复制完整的输入再写点积，此时可原位复用生产者平面。 */
                sums = data;
                index = 0;
#else
                sums = job->spill;
                index -= job->split_after;
#endif
            }

#endif
            const graph_pipe_window_t win = {
                job->depth->weights + c * k * k, pad, sums + (size_t)index * 4u * plane, pitch, k
            };

#if defined(GRAPH_PROJECT_ENABLED)
            if (rows == 2) {
                range[0] = pair[j * 2];
                range[1] = pair[j * 2 + 1];
            } else {
                graph_project_range(pack, weights, job->producer, data, range);
            }

            if (graph_pipe_reduce(job->expand, c, &in, range, &local) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }
#else
#if defined(GRAPH_USE_DYNAMIC_QUAD)
            if (rows > 1) {
                range[0] = panel.low[j];
                range[1] = panel.high[j];
                if (graph_pipe_reduce(job->expand, c, &in, range, &local) != CNN_NORMAL) {
                    return CNN_DATA_EXCEPTION;
                }
            } else
#endif
            {
#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
                const graph_q28_plane_t one = {job->input, weights, data, plane, c, 0};

                if (graph_q28_plane_run(&one, job->expand, &in, &local) != CNN_NORMAL) {
                    return CNN_DATA_EXCEPTION;
                }
#else
                /* 关闭逐点内核或选择体积优化时，仍须遵守分段内存布局。 */
                range[0] = INT32_MAX;
                range[1] = INT32_MIN;
                for (int32_t pos = 0; pos < plane; pos++) {
                    int32_t sum = 0;

                    for (int32_t t = 0; t < terms; t++) {
                        sum += weights[t] * job->input[(size_t)t * plane + pos];
                    }

                    range[0] = sum < range[0] ? sum : range[0];
                    range[1] = sum > range[1] ? sum : range[1];
                    memcpy(data + 4 * pos, &sum, sizeof(sum));
                }

                if (graph_pipe_reduce(job->expand, c, &in, range, &local) != CNN_NORMAL) {
                    return CNN_DATA_EXCEPTION;
                }
#endif
            }
#endif

            /* 保留逐通道激活、舍入和步长。只有当前通道编码完成后才能读入窗口。 */
            graph_q28_finish_channel(job->expand, &in, c, plane, data, &local);
            job->steps[c] = local;
            out.input = local;
            graph_pipe_depth(s, data, &win, range);
            if (graph_pipe_reduce(job->depth, c, &out, range, &peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

#if defined(GRAPH_PIPE_RECORD)
            /* 主区也可能暂借给生产者，只有转入暂存平面的尾部才需要编码记录。 */
            if (sums != job->output) {
                graph_front_write(graph_pipe_record(job, plane, c), data, plane, range);
            }
#endif
        }

        start += rows;
    }

    /* 深度卷积仍使用全层量程。所有通道归约完成前不得写最终编码。 */
    graph_q28_scale(&out, peak, job->depth);
    *step = out.output;
#if defined(GRAPH_SPLIT_PIPE)
    /* 主区压缩后足以容纳所有输出。尾部按记录格式借生产者的空闲平面解码。 */
    if (job->spill != NULL) {
        graph_q28_layout_t prefix = {1, graph_pipe_raw(job), plane};

        graph_q28_pack(job->depth, &out, job->output, prefix, peak);
        if (graph_zero_relu(job->depth, peak, job->output, (size_t)channels * plane)) {
            return CNN_NORMAL;
        }

        for (int32_t c = graph_pipe_raw(job); c < channels; c++) {
#if defined(GRAPH_PIPE_RECORD)
            const graph_pack_span_t span = {job->tile, job->output + (size_t)c * plane, plane};

            graph_front_read(job->tile, graph_pipe_record(job, plane, c), plane);
#else
            const size_t offset = (size_t)(c - job->split_after) * 4u * plane;
            const graph_pack_span_t span = {
                job->spill + offset, job->output + (size_t)c * plane, plane
            };
#endif

            out.input = job->steps[c];
            graph_q28_pack_channel(job->depth, &out, c, &span);
        }

        return CNN_NORMAL;
    }

#endif
    graph_q28_pack(job->depth, &out, job->output, layout, peak);

    return CNN_NORMAL;
}
