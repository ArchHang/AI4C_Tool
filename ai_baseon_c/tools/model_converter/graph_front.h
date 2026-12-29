/**
 * @file graph_front.h
 * @brief 两级步幅二卷积的逐通道调度，保留中间激活和两次定标。
 */

/** @brief 行区间按完整输出平面编号。局部下标不能决定卷积填充。 */
typedef struct graph_front_rows {
    int32_t first;
    int32_t end;
    int32_t range[2];
} graph_front_rows_t;

/** @brief 当前行参与运算的输入与三抽头。DSP 将左右列预先组合成半字对。 */
typedef struct graph_front_line {
    const int8_t *src;
#if defined(GRAPH_DYNAMIC_STRIP)
    const int8_t *kernel;
#elif defined(GRAPH_M7_STEM_ENABLED)
    int16x2_t pair;
    int32_t mid;
#else
    int32_t kernel[3];
#endif
} graph_front_line_t;

/**
 * @brief 在有效输入行上扫描步幅为二的 3×3 窗口。
 * @param cfg [in] 单批、填充一、无膨胀的卷积描述。
 * @param x [in] 至多三个连续输入平面，深度卷积只传入一个平面。
 * @param w [in] 当前输出通道的有符号权重。
 * @param dst [out] 区间内连续的 INT32 行，仅可复用本次扫描已不再读取的行。
 * @param band [in,out] 左闭右开的行区间，返回偏置和激活之前的整数端点。
 * @pre 高度为偶数，宽度至少 32 且为八的倍数。最后一个窗口恰好在右下角结束。
 */
#if defined(GRAPH_DYNAMIC_STRIP) && defined(__GNUC__) && defined(__OPTIMIZE__) \
    && !defined(__OPTIMIZE_SIZE__)
#if defined(GRAPH_FRONT_CAPACITY)
/* 行流水线有多个调用点。共享 NEON 扫描体，避免重复展开三行窗口。 */
static __attribute__((noinline))
#else
static inline __attribute__((always_inline))
#endif
#else
static
#endif
void graph_front_scan(const graph_conv_t *cfg, const int8_t *x, const int8_t *w, int8_t *dst,
                      graph_front_rows_t *band)
{
    const graph_spatial_t *s = &cfg->spatial;
#if defined(GRAPH_DYNAMIC_STRIP)
    /* 入口是普通卷积，下游是单通道深度卷积。两者共享同一套向量扫描。 */
    const int32_t planes = cfg->groups == 1 ? GRAPH_FRONT_PLANES : 1;
#else
    const int32_t planes = cfg->inputs / cfg->groups;
#endif
    const int32_t stride = s->width;
    const int32_t pitch = s->height * stride;
#if defined(GRAPH_DYNAMIC_STRIP)
    int32x4_t lo = vdupq_n_s32(INT32_MAX);
    int32x4_t hi = vdupq_n_s32(INT32_MIN);
#else
    int32_t lo = INT32_MAX;
    int32_t hi = INT32_MIN;
#endif

    for (int32_t y = band->first; y < band->end; y++) {
        graph_front_line_t lines[9];
        int32_t count = 0;

        /* 首行不读图像上方，后续每次纵移两行。行地址供整行的窗口共用。 */
        for (int32_t i = 0; i < planes; i++) {
            for (int32_t k = (y == 0); k < 3; k++) {
                const int8_t *q = w + 9 * i + 3 * k;
                graph_front_line_t *line = &lines[count];

                line->src = x + i * pitch + (y * 2 + k - 1) * stride;
#if defined(GRAPH_DYNAMIC_STRIP)
                line->kernel = q;
#elif defined(GRAPH_M7_STEM_ENABLED)
                line->pair = __sxtb16((int8x4_t)((uint8_t)q[0] | ((uint32_t)(uint8_t)q[2] << 16)));
                line->mid = q[1];
#else
                line->kernel[0] = q[0];
                line->kernel[1] = q[1];
                line->kernel[2] = q[2];
#endif
                count++;
            }
        }

#if defined(GRAPH_DYNAMIC_STRIP)
        /* 最后不足十六列时从本行末端回退，重复列写入同值，不参与求和。 */
        for (int32_t ix = 0; ix < stride; ix += 32) {
            const int32_t j = ix > stride - 32 ? stride - 32 : ix;
            int32x4_t a = vdupq_n_s32(0);
            int32x4_t b = vdupq_n_s32(0);
            int32x4_t c = vdupq_n_s32(0);
            int32x4_t d = vdupq_n_s32(0);

            /* 中、右抽头连续存放，向量的奇数列右移一位就是左抽头。
             * 先在相邻的两个输入行上做同位置乘加，再成对扩宽到 INT32。
             * 每个半字的绝对值至多为 2 × 128 × 127，不能在扩宽前再加第三项。 */
            for (int32_t k = 0; k < count; k += 2) {
                const int8_t *p = lines[k].src + j;
                const int8_t *w0 = lines[k].kernel;
                const int8x16_t x = vld1q_s8(p);
                const int8x16_t y0 = vld1q_s8(p + 16);
                const int8x16_t left = vextq_s8(vdupq_n_s8(j ? p[-1] : 0), vuzp2q_s8(x, y0), 15);
                uint16_t bits;

                memcpy(&bits, w0 + 1, sizeof(bits));
                const int8x16_t pair = vreinterpretq_s8_u16(vdupq_n_u16(bits));
                const int8x16_t first = vdupq_n_s8(w0[0]);
                int16x8_t u = vmull_s8(vget_low_s8(left), vget_low_s8(first));
                int16x8_t v = vmull_high_s8(left, first);
                int16x8_t x0 = vmull_s8(vget_low_s8(x), vget_low_s8(pair));
                int16x8_t x1 = vmull_high_s8(x, pair);
                int16x8_t x2 = vmull_s8(vget_low_s8(y0), vget_low_s8(pair));
                int16x8_t x3 = vmull_high_s8(y0, pair);

                /* 奇数行的最后一行直接扩宽，不访问下一行指针。 */
                if (k + 1 < count) {
                    const int8_t *q = lines[k + 1].src + j;
                    const int8_t *w1 = lines[k + 1].kernel;
                    const int8x16_t s0 = vld1q_s8(q);
                    const int8x16_t s1 = vld1q_s8(q + 16);
                    const int8x16_t l = vextq_s8(vdupq_n_s8(j ? q[-1] : 0), vuzp2q_s8(s0, s1), 15);

                    memcpy(&bits, w1 + 1, sizeof(bits));
                    const int8x16_t taps = vreinterpretq_s8_u16(vdupq_n_u16(bits));
                    const int8x16_t edge = vdupq_n_s8(w1[0]);

                    u = vmlal_s8(u, vget_low_s8(l), vget_low_s8(edge));
                    v = vmlal_high_s8(v, l, edge);
                    x0 = vmlal_s8(x0, vget_low_s8(s0), vget_low_s8(taps));
                    x1 = vmlal_high_s8(x1, s0, taps);
                    x2 = vmlal_s8(x2, vget_low_s8(s1), vget_low_s8(taps));
                    x3 = vmlal_high_s8(x3, s1, taps);
                }

                /* 左抽头逐列扩宽，中心和右侧的相邻半字由 SADALP 合并。 */
                a = vpadalq_s16(vaddw_s16(a, vget_low_s16(u)), x0);
                b = vpadalq_s16(vaddw_high_s16(b, u), x1);
                c = vpadalq_s16(vaddw_s16(c, vget_low_s16(v)), x2);
                d = vpadalq_s16(vaddw_high_s16(d, v), x3);
            }

            lo = vminq_s32(lo, vminq_s32(vminq_s32(a, b), vminq_s32(c, d)));
            hi = vmaxq_s32(hi, vmaxq_s32(vmaxq_s32(a, b), vmaxq_s32(c, d)));
            memcpy(dst + j * 2, &a, 16);
            memcpy(dst + j * 2 + 16, &b, 16);
            memcpy(dst + j * 2 + 32, &c, 16);
            memcpy(dst + j * 2 + 48, &d, 16);
        }

        dst += 2 * stride;
#else
        for (int32_t j = 0; j < stride; j += 8) {
            int32_t t[4] = {0};

            for (int32_t k = 0; k < count; k++) {
                const int8_t *p = lines[k].src + j;
                const int32_t left = j ? p[-1] : 0;

#if defined(GRAPH_M7_STEM_ENABLED)
                const int16x2_t pair = lines[k].pair;
                const int32_t mid = lines[k].mid;
                const uint32_t a = graph_load_four(p);
                const uint32_t b = graph_load_four(p + 4);
                const int16x2_t u = __sxtb16((int8x4_t)((a << 8) | (uint8_t)left));
                const int16x2_t v = graph_extend_odd(a);
                const int16x2_t r = __sxtb16((int8x4_t)((b << 8) | (a >> 24)));
                const int16x2_t z = graph_extend_odd(b);
                const int16x2_t first = __sxtb16((int8x4_t)a);
                const int16x2_t last = __sxtb16((int8x4_t)b);

                /* 中心列也来自这两个字，选择上下半字即可合入第三项。 */
                t[0] = __smlabb(first, mid, __smlad(pair, u, t[0]));
                t[1] = __smlatb(first, mid, __smlad(pair, v, t[1]));
                t[2] = __smlabb(last, mid, __smlad(pair, r, t[2]));
                t[3] = __smlatb(last, mid, __smlad(pair, z, t[3]));
#else
                const int32_t *q = lines[k].kernel;

                t[0] += left * q[0] + p[0] * q[1] + p[1] * q[2];
                t[1] += p[1] * q[0] + p[2] * q[1] + p[3] * q[2];
                t[2] += p[3] * q[0] + p[4] * q[1] + p[5] * q[2];
                t[3] += p[5] * q[0] + p[6] * q[1] + p[7] * q[2];
#endif
            }

            for (int32_t k = 0; k < 4; k++) {
                lo = lo < t[k] ? lo : t[k];
                hi = hi > t[k] ? hi : t[k];
            }

            memcpy(dst, t, 16);
            dst += 16;
        }
#endif
    }

#if defined(GRAPH_DYNAMIC_STRIP)
    band->range[0] = vminvq_s32(lo);
    band->range[1] = vmaxvq_s32(hi);
#else
    band->range[0] = lo;
    band->range[1] = hi;
#endif
}

/**
 * @brief 分开保存两个点积的低半字和高四位。位移只作用于无符号整数。
 * @param dst [out] 预留 5n/2 字节的记录。
 * @param src [in] n 个 INT32 点积，绝对值至多 27 × 128 × 128。
 * @param n [in] 正偶数，两个数组不重叠。
 */
static void graph_front_store(int8_t *dst, const int8_t *src, int32_t n)
{
    int8_t *tail = dst + 2 * n;

    for (int32_t i = 0; i < n; i += 2) {
        uint32_t z[2];

        memcpy(z, src + 4 * i, sizeof(z));
        const uint32_t pair = (z[0] & 65535u) | (z[1] << 16);
        const uint8_t top = (uint8_t)(((z[0] >> 16) & 15u) | ((z[1] >> 12) & 240u));

        memcpy(dst + 2 * i, &pair, 4);
        memcpy(tail + i / 2, &top, 1);
    }
}

/**
 * @brief 恢复两个有符号二十位点积，翻转符号位后减去偏移，避免负数右移。
 * @param dst [out] n 个 INT32 点积。
 * @param src [in] 同一平台上生成的低半字区和高四位区。
 * @param n [in] 正偶数，两个数组不重叠。
 */
static void graph_front_load(int8_t *dst, const int8_t *src, int32_t n)
{
    const int8_t *tail = src + 2 * n;

    for (int32_t i = 0; i < n; i += 2) {
        uint32_t pair;
        uint8_t top;
        int32_t z[2];

        memcpy(&pair, src + 2 * i, 4);
        memcpy(&top, tail + i / 2, 1);
        z[0] = (int32_t)(((pair & 65535u) | ((uint32_t)(top & 15u) << 16)) ^ 524288u) - 524288;
        z[1] = (int32_t)(((pair >> 16) | ((uint32_t)(top & 240u) << 12)) ^ 524288u) - 524288;
        memcpy(dst + 4 * i, z, 8);
    }
}

/**
 * @brief 跨度不超过 65535 时存无符号差值，否则无损保存二十位点积。
 * @param record [out] 至少 4 + 5m/2 字节，首字为基数或 INT32_MAX。
 * @param sums [in] 连续的 INT32 点积，与记录不重叠。
 * @param m [in] 八的倍数，每个点积最多含 27 个有符号字节乘积。
 * @param range [in] 本段点积的整数上下界。
 */
static void graph_front_write(int8_t *record, const int8_t *sums, int32_t m, const int32_t range[2])
{
    const int32_t base = range[1] - range[0] <= 65535 ? range[0] : INT32_MAX;

    memcpy(record, &base, 4);
    if (base != INT32_MAX) {
        /* m 是八的倍数。跨度已检查，低半字按模 65536 相减即为精确差值。 */
#if defined(GRAPH_DYNAMIC_STRIP)
        const uint16x8_t bias = vdupq_n_u16((uint16_t)base);

        for (int32_t i = 0; i < m; i += 8) {
            uint32x4_t a;
            uint32x4_t b;

            memcpy(&a, sums + 4 * i, 16);
            memcpy(&b, sums + 4 * i + 16, 16);
            const uint16x8_t low = vmovn_high_u32(vmovn_u32(a), b);
            const uint16x8_t code = vsubq_u16(low, bias);

            memcpy(record + 4 + i * 2, &code, 16);
        }
#else
        for (int32_t i = 0; i < m; i++) {
            int32_t value;

            memcpy(&value, sums + 4 * i, 4);
            const uint16_t code = (uint16_t)(value - base);

            memcpy(record + 4 + i * 2, &code, 2);
        }
#endif
    } else {
        graph_front_store(record + 4, sums, m);
    }
}

/**
 * @brief 将同一平台写入的记录还原到独立的 INT32 行缓冲。
 * @param sums [out] m 个 INT32 点积。
 * @param record [in] 由 graph_front_write 写出的记录。
 * @param m [in] 与写入时相同的元素数。
 */
static void graph_front_read(int8_t *sums, const int8_t *record, int32_t m)
{
    int32_t base;

    memcpy(&base, record, 4);
    if (base != INT32_MAX) {
        /* 先将无符号差值扩到 32 位，再按位还原带符号基数。 */
#if defined(GRAPH_DYNAMIC_STRIP)
        const uint32x4_t bias = vdupq_n_u32((uint32_t)base);

        for (int32_t i = 0; i < m; i += 8) {
            uint16x8_t code;

            memcpy(&code, record + 4 + i * 2, 16);
            const uint32x4_t a = vaddw_u16(bias, vget_low_u16(code));
            const uint32x4_t b = vaddw_high_u16(bias, code);

            memcpy(sums + 4 * i, &a, 16);
            memcpy(sums + 4 * i + 16, &b, 16);
        }
#else
        for (int32_t i = 0; i < m; i++) {
            uint16_t code;

            memcpy(&code, record + 4 + i * 2, 2);
            const int32_t value = base + code;

            memcpy(sums + 4 * i, &value, 4);
        }
#endif
    } else {
        graph_front_load(sums, record + 4, m);
    }
}

#if defined(GRAPH_FRONT_NARROW)
#define GRAPH_FRONT_MASK ((1u << GRAPH_FRONT_HIGH_BITS) - 1u)
#define GRAPH_FRONT_SIGN (1u << (15 + GRAPH_FRONT_HIGH_BITS))

/**
 * @brief 深度窗口按实际权重选用 17 至 19 位。跨度足够小时沿用连续的 16 位差值。
 * @pre m 为 32 的倍数，9 个有符号字节乘积之和的绝对值至多 147456。
 * @param[out] record 4 字节标志、m 个低半字及最多 3m/8 个扩展字节。
 * @param[in] sums 互不重叠的原始点积。
 * @param[in] m 单通道点积数。
 * @param[in] range 当前通道的准确最小值和最大值。
 */
static void graph_front_depth_write(int8_t *record, const int8_t *sums, int32_t m,
                                    const int32_t range[2])
{
    const int32_t tag = INT32_MAX;
    uint8_t *high = (uint8_t *)record + 4 + m * 2;

    if (range[1] - range[0] <= 65535) {
        graph_front_write(record, sums, m, range);
        return;
    }

    /* 低 16 位连续存放。高位流每次追加 1 至 3 位，最多有 10 位尚未写出。 */
    uint32_t pending = 0;
    int32_t count = 0;

    memcpy(record, &tag, 4);
    for (int32_t i = 0; i < m; i++) {
        uint32_t bits;

        memcpy(&bits, sums + 4 * i, 4);
        const uint16_t low = (uint16_t)bits;

        memcpy(record + 4 + 2 * i, &low, 2);
        pending |= ((bits >> 16) & GRAPH_FRONT_MASK) << count;
        count += GRAPH_FRONT_HIGH_BITS;

        if (count >= 8) {
            *high++ = (uint8_t)pending;
            pending >>= 8;
            count -= 8;
        }
    }
}

/**
 * @brief 在前级输入已退役的平面上还原完整深度点积，避免负值右移。
 * @param[out] sums m 个 INT32 点积。
 * @param[in] record 对应通道的差值或变宽有符号记录。
 * @param[in] m 与写入时相同的元素数。
 */
static void graph_front_depth_read(int8_t *sums, const int8_t *record, int32_t m)
{
    const uint8_t *high = (const uint8_t *)record + 4 + m * 2;
    int32_t tag;

    memcpy(&tag, record, 4);
    if (tag != INT32_MAX) {
        graph_front_read(sums, record, m);
        return;
    }

    uint32_t pending = 0;
    int32_t count = 0;

    for (int32_t i = 0; i < m; i++) {
        uint16_t low;

        if (count < GRAPH_FRONT_HIGH_BITS) {
            pending |= (uint32_t)*high++ << count;
            count += 8;
        }

        /* 翻转符号位再减去偏移，无符号右移避免实现定义的符号扩展。 */
        memcpy(&low, record + 4 + 2 * i, 2);
        const uint32_t bits = low | ((pending & GRAPH_FRONT_MASK) << 16);
        const int32_t value = (int32_t)(bits ^ GRAPH_FRONT_SIGN) - (int32_t)GRAPH_FRONT_SIGN;

        memcpy(sums + 4 * i, &value, 4);
        pending >>= GRAPH_FRONT_HIGH_BITS;
        count -= GRAPH_FRONT_HIGH_BITS;
    }
}
#endif

#if !defined(GRAPH_FRONT_NARROW)
#define graph_front_depth_write graph_front_write
#define graph_front_depth_read graph_front_read
#endif

/**
 * @brief 按剩余容量扫描一个通道，共享一次定标。空间充足时只扫描一整块。
 * @param job [in] 两级卷积描述，当前通道之后的记录尚未写入。
 * @param c [in] 生产者输出通道。
 * @param buf [in,out] 前部保存各块记录，尾部借作一块 INT32 临时区。
 * @param scale [in,out] 输入步长、乘积项数及该通道最终步长。
 * @return 数值检查失败时返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_front_bands(const graph_pipe_t *job, int32_t c, int8_t *buf,
                                 graph_q28_scale_t *scale)
{
    const graph_spatial_t *s = &job->consumer->spatial;
    const int32_t n = s->height * s->width;
#if defined(GRAPH_FRONT_CAPACITY)
    const int32_t slack = GRAPH_FRONT_CAPACITY - GRAPH_FRONT_TAIL - (int32_t)(buf - job->tile);
#else
    const int32_t pitch = 4 + 5 * (n / 4) / 2;
    const int32_t slack = (job->producer->outputs - 1 - c) * pitch;
#endif
    const int32_t full = GRAPH_FRONT_TAIL + slack >= 4 * n;
    const int32_t head = full ? s->height : slack / (s->width * 3 / 2);
    const int8_t *w = job->expand->weights + c * scale->terms;
    int8_t *const records = buf + 4 * head * s->width;
    int8_t *record = records;
    int8_t *scratch = buf + (GRAPH_FRONT_TAIL - 4 * GRAPH_FRONT_ROWS * s->width) + slack;
    int32_t limits[2] = {INT32_MAX, INT32_MIN};
    float peak = graph_q28_initial(job->expand);

    /* 保留一行原始点积比二十位记录多用 3W/2 字节。先留前缀，再分块写尾部。
     * 行号始终相对原图。两块相接处的卷积窗口仍然读取前一块的末行。 */
    for (int32_t y = 0; y < s->height;) {
        const int32_t end = y < head ? head : y + GRAPH_FRONT_ROWS;
        graph_front_rows_t band = {y, end < s->height ? end : s->height, {0}};
        const int32_t count = (band.end - y) * s->width;

        graph_front_scan(job->producer, job->input, w, y < head ? buf : scratch, &band);
        limits[0] = limits[0] < band.range[0] ? limits[0] : band.range[0];
        limits[1] = limits[1] > band.range[1] ? limits[1] : band.range[1];

        if (y >= head) {
            graph_front_write(record, scratch, count, band.range);
            record += 4 + count * 5 / 2;
        }

        y = band.end;
    }

    /* 对整个通道的真实端点做 BN 和激活，保持负增益时的比较次序。 */
    if (graph_pipe_reduce(job->expand, c, scale, limits, &peak) != CNN_NORMAL) {
        return CNN_DATA_EXCEPTION;
    }

    graph_q28_scale(scale, peak, job->expand);
    if (graph_zero_relu(job->expand, peak, buf, (size_t)n)) {
        return CNN_NORMAL;
    }

    const graph_q28_filter_t *filter = job->expand;

#if defined(GRAPH_CHANNEL_TABLE)
    graph_q28_filter_t linear;

    if (n >= GRAPH_GATE_TABLE_MIN && filter->activation == GRAPH_DYN_HARDSWISH) {
        linear = *filter;
        linear.activation = GRAPH_DYN_IDENTITY;
        filter = &linear;
    }

#endif
    /* 原始前缀就地编码。其余行先完整解出再写码，读指针始终领先写指针。 */
    record = records;
    for (int32_t y = 0; y < s->height;) {
        const int32_t end = y < head ? head : y + GRAPH_FRONT_ROWS;
        const int32_t next = end < s->height ? end : s->height;
        const int32_t count = (next - y) * s->width;
        const graph_pack_span_t span = {y < head ? buf : scratch, buf + y * s->width, count};

        if (y >= head) {
            graph_front_read(scratch, record, count);
            record += 4 + count * 5 / 2;
        }

        graph_q28_pack_channel(filter, scale, c, &span);
        y = next;
    }

#if defined(GRAPH_CHANNEL_TABLE)
    /* 表只能在最后一条记录读完后借用编码区的尾部。 */
    if (filter != job->expand) {
        graph_apply_gate(job->expand, scale, buf, (size_t)n);
    }

#endif
    return CNN_NORMAL;
}

#if defined(GRAPH_FRONT_CAPACITY)
/**
 * @brief 将最后几路生产者的点积写回输入编码中已结束生命周期的行。
 * @param job [in,out] 输出与工作区内的输入编码同址，外部原始输入只读。
 * @param heads [out] 每路首段暂借该路之后才会写入的记录槽。
 * @param range [out] 每路独立的整数端点，等待完整扫描后再定标。
 * @pre 一次扫描 B 行，写入位置滞后 B+1 行，保留跨块窗口的最后一行。
 */
static void graph_front_retire(const graph_pipe_t *job, int8_t *heads, int32_t range[][2])
{
    const graph_spatial_t *s = &job->consumer->spatial;
    const int32_t plane = s->width * s->height;
#if defined(GRAPH_FRONT_NARROW)
    const int32_t pitch = GRAPH_FRONT_NARROW;
#else
    const int32_t pitch = 4 + 5 * (plane / 4) / 2;
#endif
    const int32_t first = job->producer->outputs - GRAPH_FRONT_PLANES;
    const int32_t lead = GRAPH_FRONT_ROWS + 1;

    for (int32_t y = 0; y < s->height;) {
        const int32_t stop = y == 0 ? lead : y + GRAPH_FRONT_ROWS;
        const int32_t end = stop < s->height ? stop : s->height;

        /* 各路需要相同的原始输入。当前块最早读取第 2y-1 行，
         * 已提交的点积最多覆盖到第 2y-3 行，任何通道都能安全读取。 */
        for (int32_t j = 0; j < GRAPH_FRONT_PLANES; j++) {
            const int8_t *w = job->expand->weights + (first + j) * (9 * GRAPH_FRONT_PLANES);
            int8_t *dst = y == 0 ? heads + j * pitch
                                 : job->output + 4 * (j * plane + (y - lead) * s->width);
            graph_front_rows_t band = {y, end, {0}};

            graph_front_scan(job->producer, job->input, w, dst, &band);
            if (y == 0 || range[j][0] > band.range[0]) {
                range[j][0] = band.range[0];
            }

            if (y == 0 || range[j][1] < band.range[1]) {
                range[j][1] = band.range[1];
            }
        }

        y = end;
    }
}

/** @brief 已写记录取实际长度，解码同步按标记前进，分配仍按最坏长度。 */
static inline int32_t graph_front_length(const int8_t *record, int32_t m)
{
    int32_t tag;

    memcpy(&tag, record, 4);

#if defined(GRAPH_FRONT_NARROW)
    return tag == INT32_MAX ? GRAPH_FRONT_NARROW : 4 + 2 * m;
#else
    return 4 + (tag == INT32_MAX ? m * 5 / 2 : 2 * m);
#endif
}

/**
 * @brief 通道量程确定后逐段编码，立即交给深度卷积，跨段只延续一行。
 * @param job [in,out] 当前图的两级卷积描述和已退役的输入编码区。
 * @param c [in] 生产者通道号。
 * @param scale [in] 该通道唯一的一组定标系数。
 * @param peak [in] 生产者的真实通道峰值。
 * @param head [in] 首段点积，其余点积保存在本通道的原输入平面。
 * @param range [out] 深度卷积整数端点，供所有通道统一定标。
 * @pre 一次至少完成八行，首段最多五行。写回深度卷积点积不会覆盖未读的输入。
 */
static void graph_front_stream(const graph_pipe_t *job, int32_t c, graph_q28_scale_t *scale,
                               float peak, const int8_t *head, int32_t range[2])
{
    const graph_spatial_t *s = &job->consumer->spatial;
    const int32_t plane = s->height * s->width;
    const int32_t prefix = (GRAPH_FRONT_ROWS + 1) * s->width;
#if defined(GRAPH_FRONT_NARROW)
    const int32_t pitch = GRAPH_FRONT_NARROW;
#else
    const int32_t pitch = 4 + 5 * (plane / 4) / 2;
#endif
    const int32_t j = c - (job->producer->outputs - GRAPH_FRONT_PLANES);
    int8_t *sums = job->output + j * plane * 4;
    int8_t *pad = job->tile + job->producer->outputs * pitch;
    int8_t *codes = pad + 2 * s->width;
    const graph_q28_filter_t *filter = job->expand;
#if defined(GRAPH_CHANNEL_TABLE)
    graph_q28_filter_t linear;

    if (plane >= GRAPH_GATE_TABLE_MIN && filter->activation == GRAPH_DYN_HARDSWISH) {
        linear = *filter;
        linear.activation = GRAPH_DYN_IDENTITY;
        filter = &linear;
    }

#endif
    range[0] = INT32_MAX;
    range[1] = INT32_MIN;
    for (int32_t y = 0; y < s->height;) {
        const int32_t left = s->height - y;
        const int32_t rows = left < GRAPH_FRONT_BLOCK ? left : GRAPH_FRONT_BLOCK;
        const int32_t count = rows * s->width;
        const int32_t skip = y == 0 ? prefix : 0;
        const int32_t first = y == 0 ? 0 : 1;
        graph_front_rows_t band = {first, first + rows / 2, {0}};

        if (!graph_zero_relu(filter, peak, codes, (size_t)count)) {
            if (skip != 0) {
                const graph_pack_span_t top = {head, codes, skip};

                graph_q28_pack_channel(filter, scale, c, &top);
            }

            const int32_t pos = y * s->width + skip - prefix;
            const graph_pack_span_t part = {sums + 4 * pos, codes + skip, count - skip};

            graph_q28_pack_channel(filter, scale, c, &part);
#if defined(GRAPH_CHANNEL_TABLE)
            if (filter != job->expand) {
                graph_apply_gate(job->expand, scale, codes, (size_t)count);
            }

#endif
        }

        /* 首块由扫描器补零。后续块从局部输出第 1 行开始，窗口读取保留行。 */
        graph_front_scan(job->consumer, y == 0 ? codes : pad, job->depth->weights + 9 * c,
                         sums + y * s->width, &band);
        range[0] = range[0] < band.range[0] ? range[0] : band.range[0];
        range[1] = range[1] > band.range[1] ? range[1] : band.range[1];
        y += rows;
        if (y < s->height) {
            memcpy(pad + s->width, codes + count - s->width, (size_t)s->width);
        }
    }
}
#endif

/**
 * @brief 一个通道激活后直接交给深度卷积，只在第二次定标前保留累加值。
 * @param job [in] 生产者、消费者与转换器验证过的独占区间。
 * @param step [in,out] 输入步长，成功后为深度卷积的全层步长。
 * @return 成功返回 CNN_NORMAL，量程异常返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_front_run(const graph_pipe_t *job, float *step)
{
    const int32_t terms = job->producer->inputs * 9;
    const int32_t channels = job->producer->outputs;
    const graph_spatial_t *s = &job->consumer->spatial;
    const int32_t n = s->width * s->height;
    const int32_t m = n / 4;
    graph_q28_scale_t out = {.terms = 9, .input_steps = job->steps, .outputs_per_input = 1};
    float peak = graph_q28_initial(job->depth);
#if defined(GRAPH_FRONT_NARROW)
    const int32_t pitch = GRAPH_FRONT_NARROW;
#else
    const int32_t pitch = m * 5 / 2 + 4;
#endif
    int8_t *record = job->tile;
#if defined(GRAPH_FRONT_CAPACITY)
    /* 全部输入平面失效后，末尾 n 字节和最终输出互不重叠。 */
    int8_t *decoded = job->output + (4 * GRAPH_FRONT_PLANES - 1) * n;
    int32_t limits[GRAPH_FRONT_PLANES][2];
    int8_t *heads = NULL;
#else
    int8_t *decoded = job->tile + channels * pitch;
#endif

    for (int32_t c = 0; c < channels; c++) {
        graph_q28_scale_t in = {.input = *step, .terms = terms};
        graph_front_rows_t band = {0, s->output_height, {0}};
        int8_t *sums;
#if defined(GRAPH_FRONT_CAPACITY)
        const int32_t j = c - (channels - GRAPH_FRONT_PLANES);

        /* 输入只剩最后几路读取。先归约每个完整通道，再启动下游行窗口。 */
        if (j >= 0) {
            float local = graph_q28_initial(job->expand);

            if (j == 0) {
                heads = record;
                graph_front_retire(job, heads, limits);
            }

            if (graph_pipe_reduce(job->expand, c, &in, limits[j], &local) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

            graph_q28_scale(&in, local, job->expand);
            sums = job->output + j * n * 4;
            graph_front_stream(job, c, &in, local, heads + j * pitch, band.range);
        } else
#endif
        {
            /* 输入仍有其他读者，当前记录后方可容纳完整激活和深度点积。 */
            sums = record + n;
            if (graph_front_bands(job, c, record, &in) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

            graph_front_scan(job->consumer, record, job->depth->weights + c * 9, sums, &band);
        }

        job->steps[c] = in.output;
        out.input = in.output;
        if (graph_pipe_reduce(job->depth, c, &out, band.range, &peak) != CNN_NORMAL) {
            return CNN_DATA_EXCEPTION;
        }

        graph_front_depth_write(record, sums, m, band.range);
#if defined(GRAPH_FRONT_CAPACITY)
        record += graph_front_length(record, m);
#else
        record += pitch;
#endif
    }

    /* 所有输入读取完毕，才允许最终输出覆盖输入编码。 */
    graph_q28_scale(&out, peak, job->depth);
    *step = out.output;
    if (graph_zero_relu(job->depth, peak, job->output, (size_t)channels * m)) {
        return CNN_NORMAL;
    }

    record = job->tile;
    for (int32_t c = 0; c < channels; c++) {
        const graph_pack_span_t span = {decoded, job->output + c * m, m};

        graph_front_depth_read(decoded, record, m);
#if defined(GRAPH_FRONT_CAPACITY)
        record += graph_front_length(record, m);
#else
        record += pitch;
#endif
        out.input = job->steps[c];
        graph_q28_pack_channel(job->depth, &out, c, &span);
    }

    return CNN_NORMAL;
}

/**
 * @brief 仅对刚完成全量有限性检查的输入复用倒数，靠近半码的块保留逐项除法。
 * @param src [in] 模型浮点输入。
 * @param count [in] 元素个数。
 * @param out [out] 对称 INT8 编码。
 * @param step [in] 同一输入的绝对峰值除以 127，最小为 1e-12。
 */
static inline void graph_front_encode(const float *src, size_t count, int8_t *out, float step)
{
#if defined(GRAPH_VECTOR_INPUT) && NN_GRAPH_FAST_DYNAMIC
    const float32x4_t inverse = vdupq_n_f32(1.0f / step);
    const float32x4_t scale = vdupq_n_f32(step);

    for (; count >= 8u; count -= 8u) {
        const float32x4_t a = vld1q_f32(src);
        const float32x4_t b = vld1q_f32(src + 4);
        const float32x4_t u = vmulq_f32(a, inverse);
        const float32x4_t v = vmulq_f32(b, inverse);
        const float32x4_t dx = vabdq_f32(u, vrndnq_f32(u));
        const float32x4_t dy = vabdq_f32(v, vrndnq_f32(v));
        int32x4_t x = vcvtnq_s32_f32(u);
        int32x4_t y = vcvtnq_s32_f32(v);

        /* binary32 的倒数、乘法和除法合计误差小于 2^-14 码。 */
        if (vmaxvq_f32(vmaxq_f32(dx, dy)) >= 0.5f - 0x1p-14f) {
            x = vcvtnq_s32_f32(vdivq_f32(a, scale));
            y = vcvtnq_s32_f32(vdivq_f32(b, scale));
        }
        vst1_s8(out, vmovn_s16(vmovn_high_s32(vmovn_s32(x), y)));
        out += 8;
        src += 8;
    }
#endif

    graph_encode_dynamic(src, count, out, step);
}
