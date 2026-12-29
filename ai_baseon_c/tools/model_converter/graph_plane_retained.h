/**
 * @file graph_plane_retained.h
 * @brief 普通或深度卷积在原有 INT32 区内压缩平面，重算尾部继续使用平台扫描内核。
 */
#ifndef AI4C_GRAPH_PLANE_RETAINED_H_
#define AI4C_GRAPH_PLANE_RETAINED_H_

/**
 * @brief 完整扫描一个通道。暂存耗尽时仍要更新全层定标所需的两个端点。
 * @param cfg [in] 卷积形状。
 * @param input [in] 当前通道的输入。
 * @param weights [in] 当前卷积核。
 * @param dst [out] 暂存地址，可为 NULL。
 * @param low [out] 该平面原始点积的最小值。
 * @param high [out] 该平面原始点积的最大值。
 * @pre 输出平面非空，无融合池化。非空 dst 可容纳一整面 INT32。
 * @return 无。
 */
static void graph_plane_scan(const graph_conv_t *cfg, const int8_t *input, const int8_t *weights,
                             int8_t *dst, int32_t *low, int32_t *high)
{
    const graph_spatial_t *s = &cfg->spatial;
    int32_t lo = INT32_MAX;
    int32_t hi = INT32_MIN;

#if defined(GRAPH_DYNAMIC_STRIP)
    if (graph_dynamic_strip_matches(cfg)) {
        graph_dynamic_strip(cfg, input, weights, dst, low, high);
        return;
    }

#endif
    for (int32_t y = 0; y < s->output_height; y++) {
        const int32_t top = y * s->stride_y - s->pad_y;

        for (int32_t x = 0; x < s->output_width;) {
            const int32_t left = x * s->stride_x - s->pad_x;
            graph_window_t win = {top, left, s->output_width - x};
            int32_t sums[GRAPH_TILE_WIDTH] = {0};

            win.outputs = graph_q28_scan(cfg, input, weights, win, sums);
            for (int32_t i = 0; i < win.outputs; i++) {
                lo = sums[i] < lo ? sums[i] : lo;
                hi = sums[i] > hi ? sums[i] : hi;
                if (dst != NULL) {
                    memcpy(dst, sums + i, sizeof(int32_t));
                    dst += sizeof(int32_t);
                }
            }

            x += win.outputs;
        }
    }

    *low = lo;
    *high = hi;
}

/**
 * @brief 将跨度不超过 65535 的点积按最小值作差，原地压缩为无符号半字。
 * @param data [in,out] 整面 INT32，压缩后在尾部追加最小值。
 * @param plane [in] 输出的空间位置数。
 * @param low [in] 该通道的最小点积。
 * @pre 从低地址开始读写。同一位置先读四字节，再写两字节。
 * @return 无。
 */
static inline void graph_plane_shrink(int8_t *data, size_t plane, int32_t low)
{
    size_t i = 0;

#if defined(GRAPH_NEON_A64)
    for (; i < plane - plane % 8u; i += 8) {
        const int32x4_t a = vreinterpretq_s32_s8(vld1q_s8(data + 4 * i));
        const int32x4_t b = vreinterpretq_s32_s8(vld1q_s8(data + 4 * i + 16));
        const int16x8_t packed = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
        const uint16x8_t diff =
            vsubq_u16(vreinterpretq_u16_s16(packed), vdupq_n_u16((uint16_t)low));

        vst1q_s8(data + 2 * i, vreinterpretq_s8_u16(diff));
    }

#endif
    for (; i < plane; i++) {
        int32_t sum;
        uint16_t offset;

        memcpy(&sum, data + 4 * i, sizeof(sum));
        offset = (uint16_t)(sum - low);
        memcpy(data + 2 * i, &offset, sizeof(offset));
    }

    memcpy(data + 2 * plane, &low, sizeof(low));
}

/**
 * @brief 用已释放的前缀空间恢复当前平面，随后交给原有批量重定标内核。
 * @param src [in] 半字差值和尾部最小值。
 * @param dst [out] 恢复的 INT32 平面，起始地址比源至少提前 2 × plane 字节。
 * @param plane [in] 平面上的点积数。
 * @pre 对第 i 项，写入结束位置不超过下一未读半字。先读出尾部最小值。
 * @return 无。
 */
static inline void graph_plane_expand(const int8_t *src, int8_t *dst, size_t plane)
{
    int32_t low;
    size_t i = 0;

    memcpy(&low, src + 2 * plane, sizeof(low));
#if defined(GRAPH_NEON_A64)
    for (; i < plane - plane % 8u; i += 8) {
        const uint16x8_t diff = vreinterpretq_u16_s8(vld1q_s8(src + 2 * i));
        const uint32x4_t base = vdupq_n_u32((uint32_t)low);
        const uint32x4_t a = vaddw_u16(base, vget_low_u16(diff));
        const uint32x4_t b = vaddw_u16(base, vget_high_u16(diff));

        vst1q_s8(dst + 4 * i, vreinterpretq_s8_u32(a));
        vst1q_s8(dst + 4 * i + 16, vreinterpretq_s8_u32(b));
    }

#endif
    for (; i < plane; i++) {
        uint16_t offset;
        int32_t sum;

        memcpy(&offset, src + 2 * i, sizeof(offset));
        sum = low + (int32_t)offset;
        memcpy(dst + 4 * i, &sum, sizeof(sum));
    }
}

#if defined(GRAPH_PLANE_DIRECT_TAIL)
/**
 * @brief 重算尾部单个通道，每个窗口的点积只在局部数组中存活。
 * @param cfg [in] 已验证的深度卷积形状。
 * @param input [in] 当前输入通道的起点。
 * @param filter [in] 全层权重和量化参数。
 * @param scale [in] 当前输入步长与首遍确定的全层输出步长。
 * @param channel [in] 输出通道索引。
 * @param dst [out] 当前通道的最终编码区，只写一个平面的字节数。
 * @pre 全部暂存记录已消费。输入在重算结束前仍可读。
 * @return 无。
 */
static inline void graph_plane_write_codes(const graph_conv_t *cfg, const int8_t *input,
                                            const graph_q28_filter_t *filter,
                                            const graph_q28_scale_t *scale, int32_t channel,
                                            int8_t *dst)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int8_t *weights = filter->weights + channel * scale->terms;
    const graph_q28_row_t row = graph_q28_prepare(filter, channel, scale);

    /* 首遍和重算共用窗口裁剪与点积顺序，末块只写实际返回的列。 */
    for (int32_t y = 0; y < s->output_height; y++) {
        const int32_t top = y * s->stride_y - s->pad_y;

        for (int32_t x = 0; x < s->output_width;) {
            const int32_t left = x * s->stride_x - s->pad_x;
            const graph_window_t win = {top, left, s->output_width - x};
            int32_t sums[GRAPH_TILE_WIDTH] = {0};
            const int32_t count = graph_q28_scan(cfg, input, weights, win, sums);

            for (int32_t i = 0; i < count; i++) {
                *dst++ = graph_q28_encode(filter, scale, &row, channel, sums[i]);
            }

            x += count;
        }
    }
}
#endif

/**
 * @brief 单组或深度乘数为一的卷积。首面保持原宽，保证后续可以向前展开当前平面。
 * @param cfg [in] 单批卷积形状。
 * @param input [in] 量化输入。
 * @param filter [in] 已验证的滤波器参数及重算上限。
 * @param output [out] 首遍暂存点积，次遍按通道生成编码。
 * @param step [in,out] 输入步长，成功时替换为共享输出步长。
 * @param steps [in] 逐通道输入步长数组，未启用时为 NULL。
 * @pre P 为平面大小，C 为通道数。写区至少为 CP 字节，未启用尾部直写时至少为 (C+3)P。
 *      仅允许规划器证明安全的深度卷积按行复用。
 * @return 成功返回 CNN_NORMAL，非有限量程返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_q28_plane_retained(const graph_conv_t *cfg, const int8_t *input,
                                        const graph_q28_filter_t *filter, int8_t *output,
                                        float *step, const float *steps)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t terms = cfg->inputs / cfg->groups * s->kernel_height * s->kernel_width;
    const int32_t plane = s->output_height * s->output_width;
    const int32_t pitch = cfg->groups == 1 ? 0 : graph_input_plane(cfg);
    const size_t full = (size_t)plane * sizeof(int32_t);
    const size_t small = (size_t)plane * 2 + sizeof(int32_t);
    const size_t capacity = (size_t)(cfg->outputs - filter->replay_channels) * full;
    size_t left = capacity;
    uint32_t compact[GRAPH_PLANE_WORDS] = {0};
    int32_t kept = 0;
    int8_t *cursor = output;
    graph_q28_scale_t scale = {.input = *step, .terms = terms};
    float peak = graph_q28_initial(filter);

#if GRAPH_Q28_CHANNELS
    steps = filter->read_steps < 0 ? NULL : steps + filter->read_steps;
#endif
    for (int32_t c = 0; c < cfg->outputs; c++) {
        const int32_t keep = left >= full;
        int32_t low;
        int32_t high;

        graph_plane_scan(cfg, input + c * pitch, filter->weights + c * terms,
                         keep ? cursor : NULL, &low, &high);

        /* 读入实际步长后再归约。即使不能暂存，也不跳过这个通道。 */
        const float unit = steps ? steps[c] : scale.input;
        const float a = graph_q28_real(filter, c, low, unit);
        const float b = graph_q28_real(filter, c, high, unit);

        graph_track_limit(&scale, low, high);
        if (graph_q28_peak(filter, a, &peak) != CNN_NORMAL
            || graph_q28_peak(filter, b, &peak) != CNN_NORMAL) {
            return CNN_DATA_EXCEPTION;
        }

        if (keep) {
            size_t used = full;

            /* 能直接保留所有剩余平面时停止压缩。无符号减法避免极端跨度溢出。 */
            if (c > 0 && left / sizeof(int32_t) < (size_t)(cfg->outputs - c) * plane
                && (uint32_t)high - (uint32_t)low <= UINT16_MAX) {
                graph_plane_shrink(cursor, (size_t)plane, low);
                compact[c / 32] |= UINT32_C(1) << (c % 32);
                used = small;
            }

            kept++;
            cursor += used;
            left -= used;
        }
    }

    graph_q28_scale(&scale, peak, filter);
    *step = scale.output;
    if (graph_zero_relu(filter, peak, output, (size_t)cfg->outputs * plane)) {
        return CNN_NORMAL;
    }

    cursor = output;
    for (int32_t c = 0; c < cfg->outputs; c++) {
        int8_t *dst = output + c * plane;
        graph_pack_span_t span = {dst, dst, plane};

        if (steps != NULL) {
            scale.input = steps[c];
        }

        if (c >= kept) {
            int32_t low;
            int32_t high;

#if defined(GRAPH_PLANE_DIRECT_TAIL)
            /* 暂存从 cP 开始需要 4P 字节。剩余不足时只能写最后的 P 个编码。 */
            if (capacity - (size_t)c * (size_t)plane < full) {
                graph_plane_write_codes(cfg, input + c * pitch, filter, &scale, c, dst);
                continue;
            }

#endif
            /* 已无未读的暂存记录，直接在输出尾部借用一整面空间。 */
            graph_plane_scan(cfg, input + c * pitch, filter->weights + c * terms, dst, &low, &high);
        } else if (compact[c / 32] & (UINT32_C(1) << (c % 32))) {
            graph_plane_expand(cursor, dst, (size_t)plane);
            cursor += small;
        } else {
            span.source = cursor;
            cursor += full;
        }

        graph_q28_pack_channel(filter, &scale, c, &span);
    }

    return CNN_NORMAL;
}
#endif
