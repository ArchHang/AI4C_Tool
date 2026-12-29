/**
 * @file graph_dynamic_pairs.h
 * @brief 单消费者动态编码直写。布局只改变完整的十六列块，量程和尾列不变。
 */
#if defined(GRAPH_DIRECT_LAYOUT)                                                                   \
    && (!defined(GRAPH_DYNAMIC_GROUPED_INPUT) || defined(GRAPH_DYNAMIC_PAIRED_GATE))
/**
 * @brief 交错已经完成编码的平面对。用于首对原位压缩或精确舍入回退。
 * @param[in,out] data 两个源向量都读完后才能覆盖原地址。
 * @param[in] plane 每通道的元素数。
 * @param[in] channels 偶数个完整通道。
 */
static void graph_zip_planes(int8_t *data, int32_t plane, int32_t channels)
{
    for (int32_t c = 0; c < channels; c += 2) {
        for (int32_t i = 0; i <= plane - 16; i += 16) {
            const int8x16_t a = vld1q_s8(data + i);
            const int8x16_t b = vld1q_s8(data + plane + i);

            vst1q_s8(data + i, vzip1q_s8(a, b));
            vst1q_s8(data + plane + i, vzip2q_s8(a, b));
        }

        data += 2 * (size_t)plane;
    }
}
#endif

#if defined(GRAPH_DIRECT_LAYOUT) && defined(GRAPH_DYNAMIC_PAIRED_CONV)
/**
 * @brief 检查定点系数能否左移四位。原始点积仍为 INT32。
 * @param[in] row 单个输出通道的实际定点参数。
 * @return 对齐后乘数绝对值至多 2^30，偏置绝对值小于 2^62 时可用。
 */
static inline int32_t graph_pair_range(const graph_q28_row_t *row)
{
    return row->bits == 28 && row->multiplier >= -67108864 && row->multiplier <= 67108864
           && row->offset > -(INT64_C(1) << 58) && row->offset < (INT64_C(1) << 58);
}

/**
 * @brief 按原有的长乘加和低字判偶规则生成单通道编码。
 * @param[in] s 连续十六个 INT32 点积的首字节，允许非对齐。
 * @param[in] r 已通过范围检查的通道参数。
 * @param[in] lo 有符号输出下限为 -127，非负激活下限为零。
 * @return 保持空间顺序的十六个饱和编码。
 */
static inline int8x16_t graph_pair_codes(const int8_t *s, const graph_q28_row_t *r, int8_t lo)
{
    const int32_t m = (int32_t)r->multiplier * 16;
    const int64x2_t b = vdupq_n_s64(r->offset * 16 + INT64_C(0x80000000));
    const int32x4_t x = graph_neon_high4(vreinterpretq_s32_s8(vld1q_s8(s)), m, b);
    const int32x4_t y = graph_neon_high4(vreinterpretq_s32_s8(vld1q_s8(s + 16)), m, b);
    const int32x4_t u = graph_neon_high4(vreinterpretq_s32_s8(vld1q_s8(s + 32)), m, b);
    const int32x4_t v = graph_neon_high4(vreinterpretq_s32_s8(vld1q_s8(s + 48)), m, b);
    const int16x8_t a = vcombine_s16(vqmovn_s32(x), vqmovn_s32(y));
    const int16x8_t d = vcombine_s16(vqmovn_s32(u), vqmovn_s32(v));

    return vmaxq_s8(vcombine_s8(vqmovn_s16(a), vqmovn_s16(d)), vdupq_n_s8(lo));
}

/**
 * @brief 将完整 INT32 平面按通道对压缩，四通道紧邻或保留原平面步长，中点均取偶。
 * @pre 平面为十六的倍数，全部通道均已完成量程统计，源和目标同起点。
 * @param[in] filter 只允许恒等、ReLU 或 ReLU6。
 * @param[in,out] scale 当前输入步长按通道更新，输出步长不变。
 * @param[in,out] buf 连续 INT32 区，压缩后前四分之一为交错编码。
 * @param[in] layout 单批布局。
 */
static void graph_pack_pairs(const graph_q28_filter_t *filter, graph_q28_scale_t *scale,
                             int8_t *buf, graph_q28_layout_t layout)
{
    const int32_t area = layout.plane;
    const size_t bytes = (size_t)area * sizeof(int32_t);
    const int8_t *source = buf;

    for (int32_t c = 0; c < layout.channels; c += 2) {
        graph_q28_scale_t next = *scale;

#if GRAPH_Q28_CHANNELS
        if (scale->input_steps != NULL) {
            scale->input = scale->input_steps[c / scale->outputs_per_input];
            next.input = scale->input_steps[(c + 1) / scale->outputs_per_input];
        }

#endif
        const graph_q28_row_t a = graph_q28_prepare(filter, c, scale);
        const graph_q28_row_t b = graph_q28_prepare(filter, c + 1, &next);

#if defined(GRAPH_DYNAMIC_GROUPED_INPUT)
        /* 四通道一组，前一对写块的低 32 字节，后一对写高 32 字节。
         * 首对每块的写入末端 4i+32 不超过未读起点 4i+64。
         * 第二对开始，整组目标已落在读完的第一个平面中。 */
        if (graph_pair_range(&a) && graph_pair_range(&b)) {
            const int8_t low = filter->relu ? 0 : -127;

            for (int32_t i = 0; i < area; i += 16) {
                const size_t offset = (size_t)i * sizeof(int32_t);
                const int8x16_t x = graph_pair_codes(source + offset, &a, low);
                const int8x16_t y = graph_pair_codes(source + bytes + offset, &b, low);
                int8_t *pair = buf + 4 * (size_t)i;

                vst1q_s8(pair, vzip1q_s8(x, y));
                vst1q_s8(pair + 16, vzip2q_s8(x, y));
            }
        } else {
            /* 保留通用舍入。先编码到最终的两个向量位置，再在原位交错。 */
            for (int32_t i = 0; i < area; i += 16) {
                const size_t offset = (size_t)i * sizeof(int32_t);
                const graph_pack_span_t first = {source + offset, buf + 4 * (size_t)i, 16};
                const graph_pack_span_t second = {source + bytes + offset, first.output + 16, 16};

                graph_q28_pack_channel(filter, scale, c, &first);
                graph_q28_pack_channel(filter, &next, c + 1, &second);

                const int8x16_t x = vld1q_s8(first.output);
                const int8x16_t y = vld1q_s8(second.output);

                vst1q_s8(first.output, vzip1q_s8(x, y));
                vst1q_s8(second.output, vzip2q_s8(x, y));
            }
        }

        source += 2 * bytes;
        buf += c % 4 == 0 ? 32u : 4 * (size_t)area - 32;
#else
        /* 第零对的第二个目标可能覆盖首个平面尚未读取的点积。
         * 从第二对起，(c + 2) × area ≤ 4 × c × area，两个目标均安全。 */
        if (c != 0 && graph_pair_range(&a) && graph_pair_range(&b)) {
            const int8_t low = filter->relu ? 0 : -127;

            for (int32_t i = 0; i < area; i += 16) {
                const size_t offset = (size_t)i * sizeof(int32_t);
                const int8x16_t x = graph_pair_codes(source + offset, &a, low);
                const int8x16_t y = graph_pair_codes(source + bytes + offset, &b, low);

                vst1q_s8(buf + i, vzip1q_s8(x, y));
                vst1q_s8(buf + area + i, vzip2q_s8(x, y));
            }
        } else {
            const graph_pack_span_t first = {source, buf, area};
            const graph_pack_span_t second = {source + bytes, buf + area, area};

            graph_q28_pack_channel(filter, scale, c, &first);
            graph_q28_pack_channel(filter, &next, c + 1, &second);
            graph_zip_planes(buf, area, 2);
        }

        source += 2 * bytes;
        buf += 2 * (size_t)area;
#endif
    }
}
#endif

#if defined(GRAPH_DIRECT_LAYOUT) && defined(GRAPH_DYNAMIC_PAIRED_GATE)
/**
 * @brief 将八个门控乘积按 Q28 倍率精确重定标。饱和区间为 [-127,127]。
 * @pre 调用方已排除半整数，且 0 ≤ aligned = 8 × gain ≤ INT32_MAX。
 * @param[in] raw 原始 INT8 乘积。
 * @param[in] aligned 等价的 Q31 倍率。
 * @return 平面顺序中的八个编码。
 */
static inline int8x8_t graph_gate_eight(int16x8_t raw, int32_t aligned)
{
    const int32x4_t lo = vqrdmulhq_n_s32(vmovl_s16(vget_low_s16(raw)), aligned);
    const int32x4_t hi = vqrdmulhq_n_s32(vmovl_high_s16(raw), aligned);
    const int16x8_t q = vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));

    return vmax_s8(vqmovn_s16(q), vdup_n_s8(-127));
}

/**
 * @brief 在寄存器内完成门控乘法和两次窄化。
 * @param[in] data 当前平面的十六个相邻值。
 * @param[in] factor 本通道的有符号门值。
 * @param[in] aligned 通过中点检查的 Q31 倍率。
 * @return 保持空间顺序的十六个编码。
 */
static inline int8x16_t graph_gate_vector(const int8_t *data, int8_t factor, int32_t aligned)
{
    const int8x16_t x = vld1q_s8(data);
    const int8x16_t g = vdupq_n_s8(factor);
    const int16x8_t a = vmull_s8(vget_low_s8(x), vget_low_s8(g));
    const int16x8_t b = vmull_high_s8(x, g);

    return vcombine_s8(graph_gate_eight(a, aligned), graph_gate_eight(b, aligned));
}

/**
 * @brief 直接生成后继四路投影使用的通道对。短尾仍按平面读取。
 * @pre 单一消费者。原位写覆盖同一位置，连续片在两个节点期间独占空洞。
 * @param[in] cfg 广播门控的输入、尺寸和离线验证过的输出布局。
 * @param[out] output 原始平面起点，允许与大输入相同。
 * @param[in] gain 本帧的 Q28 增益，放大八倍仍在 INT32 内且排除了半码。
 */
static void graph_gate_pairs(const graph_q28_join_t *cfg, int8_t *output, int64_t gain)
{
    const int8_t *gate = cfg->left_gate ? cfg->left : cfg->right;
    const int8_t *data = cfg->left_gate ? cfg->right : cfg->left;
    const int32_t plane = cfg->width * cfg->height;
    const int32_t full = plane / 16 * 16;
    const int32_t delta = cfg->route.delta;
    int8_t *panel = output + delta;
    const int32_t aligned = (int32_t)gain * 8;

    if (delta != 0) {
        /* 独占的连续片按空间块优先。消费者每次顺序读四个向量。 */
        for (int32_t i = 0; i < full; i += 16) {
            for (int32_t c = 0; c < cfg->planes; c += 2) {
                const int8_t *x = data + (size_t)c * plane + i;
                const int8x16_t a = graph_gate_vector(x, gate[c], aligned);
                const int8x16_t b = graph_gate_vector(x + plane, gate[c + 1], aligned);

                vst1q_s8(panel, vzip1q_s8(a, b));
                vst1q_s8(panel + 16, vzip2q_s8(a, b));
                panel += 32;
            }
        }
    } else {
        for (int32_t c = 0; c < cfg->planes; c += 2) {
            const size_t start = (size_t)c * plane;

            /* 两路都读完再覆盖同一对地址，避免破坏下一个块。 */
            for (int32_t i = 0; i < full; i += 16) {
                const int8_t *x = data + start + i;
                const int8x16_t a = graph_gate_vector(x, gate[c], aligned);
                const int8x16_t b = graph_gate_vector(x + plane, gate[c + 1], aligned);

                vst1q_s8(output + start + i, vzip1q_s8(a, b));
                vst1q_s8(output + start + plane + i, vzip2q_s8(a, b));
            }
        }
    }

    if (full < plane) {
        for (int32_t c = 0; c < cfg->planes; c++) {
            const size_t start = (size_t)c * plane;

            for (int32_t i = full; i < plane; i++) {
                output[start + i] = graph_q28_code((int64_t)data[start + i] * gate[c] * gain, 0);
            }
        }
    }
}
#endif
