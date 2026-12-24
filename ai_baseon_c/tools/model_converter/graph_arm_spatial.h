/**
 * @file graph_arm_spatial.h
 * @brief 静态整平面的定点卷积。PC 已验证几何参数、通道范围及整数累加界。
 */
#if defined(GRAPH_PATCH4_ACTIVE) && (defined(GRAPH_SITE_PATCH) \
    || (defined(GRAPH_SITE_PATCH_M7) && GRAPH_SPECIAL_M7))
/**
 * @brief 每四个相邻输出共享输入采集，逐通道使用原始定点系数及残差。
 * @param[in] cfg 3×3、单批次、单组、输出宽度为四的倍数。
 * @param[in] input 首个输入平面。
 * @param[in] filter 权重与定点写回参数。
 * @param[in,out] output 完整的输出平面和可选跳连。
 */
GRAPH_SHARED_CONV
static void graph_patch4_conv(const graph_conv_t *cfg, const int8_t *input,
                              const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t count = cfg->inputs * 9;
    graph_patch4_t patch;

    for (int32_t y = 0; y < s->output_height; y++) {
        const int32_t top = y * s->stride_y - s->pad_y;

        for (int32_t x = 0; x < s->output_width; x += 4) {
            const graph_window_t win = {top, x * s->stride_x - s->pad_x, 4};

            graph_patch4_fill(&patch, cfg, input, win);

            for (int32_t c = 0; c < cfg->outputs; c++) {
                const size_t at = ((size_t)c * s->output_height + y) * s->output_width + x;
                graph_q28_target_t dst = output;
                int32_t sums[4] = {0};
                int64_t row[2];

                graph_patch4_dot(&patch, filter->weights + c * count, count, sums);
                graph_load_constants(filter, c, row);
                dst.data += at;
#if GRAPH_Q28_RESIDUAL
                if (dst.skip != NULL) {
                    dst.skip += at;
                }

#endif
                for (int32_t j = 0; j < 4; j++) {
                    graph_q28_write(filter, &dst, sums[j] * graph_affine_gain(row) + row[1]);
                }
            }
        }
    }
}
#endif

#if defined(GRAPH_RING_BYTES) && NN_GRAPH_USE_WINDOW
#if GRAPH_SPECIAL_M7
#define GRAPH_RING_ACTIVE 1
enum { GRAPH_RING_LANES = 4 };

#if defined(GRAPH_RING_FIVE)
/**
 * @brief 步幅为一的五列卷积。四个窗口覆盖八列，复用相邻窗口的半字对。
 * @param[in] lines 五行已经补零的输入，各行至少可读八字节。
 * @param[in] weights 当前通道的 25 个连续权重。
 * @param[in,out] sums 四个相邻窗口的点积。
 */
static inline void graph_ring_five(const int8_t *const *lines, const int8_t *weights,
                                    int32_t sums[4])
{
    /* 限制同时存活的中间量，避免将五行全部展开后反复访问栈。 */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    for (int32_t y = 0; y < 5; y++) {
        const uint32_t w = graph_load_four(weights + y * 5);
        const int16x2_t even = __sxtb16((int8x4_t)w);
        const int16x2_t odd = graph_extend_odd(w);
        const int32_t last = weights[y * 5 + 4];
        const int8_t *x = lines[y];
        const uint32_t p = graph_load_four(x);
        const uint32_t q = graph_load_four(x + 2);
        const uint32_t r = graph_load_four(x + 4);
        const int16x2_t x0 = __sxtb16((int8x4_t)p);
        const int16x2_t x1 = graph_extend_odd(p);
        const int16x2_t x2 = __sxtb16((int8x4_t)q);
        const int16x2_t x3 = graph_extend_odd(q);
        const int16x2_t x4 = __sxtb16((int8x4_t)r);

        /* 第 i 对是 (x[i], x[i+2])。同一对先乘奇列权重，再供右邻窗口乘偶列。 */
        sums[0] = __smlad(x1, odd, __smlad(x0, even, sums[0])) + x[4] * last;
        sums[1] = __smlad(x2, odd, __smlad(x1, even, sums[1])) + x[5] * last;
        sums[2] = __smlad(x3, odd, __smlad(x2, even, sums[2])) + x[6] * last;
        sums[3] = __smlad(x4, odd, __smlad(x3, even, sums[3])) + x[7] * last;
    }
}
#endif

/**
 * @brief 一行的第 0、2 列用双乘加。三列核单独乘第 1 列，五列核再处理第 1、3、4 列。
 * @param[in] lines 已补零并以窗口左列对齐的三行或五行。
 * @param[in] weights 当前深度卷积通道的原始连续权重。
 * @param[in] width 核宽，调用点固定为三或五。
 * @param[in] step 水平步幅为一或二。
 * @param[in,out] sums 四列的 INT32 部分和。
 */
static inline void graph_ring_dot4(const int8_t *const *lines, const int8_t *weights,
                                    int32_t width, int32_t step, int32_t sums[4])
{
    for (int32_t y = 0; y < width; y++) {
        const int8_t *w = weights + y * width;
        const uint32_t bits = width == 3 ? (uint8_t)w[0] | ((uint32_t)(uint8_t)w[1] << 8)
                                              | ((uint32_t)(uint8_t)w[2] << 16)
                                         : graph_load_four(w);
        const int16x2_t even = __sxtb16((int8x4_t)bits);
        const int16x2_t odd = graph_extend_odd(bits);

        for (int32_t i = 0; i < 4; i++) {
            const int8_t *p = lines[y] + i * step;
            const uint32_t x = graph_load_four(p);
            const int32_t part = __smlad(__sxtb16((int8x4_t)x), even, sums[i]);

            if (width == 3) {
                sums[i] = __smlabb(graph_extend_odd(x), odd, part);
            } else {
                sums[i] = __smlad(graph_extend_odd(x), odd, part) + p[4] * w[4];
            }
        }
    }
}
#elif GRAPH_SPECIAL_A64 && defined(GRAPH_SITE_ROWS) && defined(GRAPH_USE_DEPTH_PATCH) \
    && defined(GRAPH_DOT_PAIR_SAFE)
#define GRAPH_RING_ACTIVE 1
enum { GRAPH_RING_LANES = 8 };
#endif

#if defined(GRAPH_RING_ACTIVE)
/**
 * @brief 每前进一行，只更新步幅对应的新行。旧行在最后一次使用后才被覆盖。
 * @param[in] cfg 单批次、深度倍率一、居中填充，三列核最大行宽 112，五列核 56。
 * @param[in] input 连续的有符号编码，填充值为零。
 * @param[in] filter 逐通道权重、乘数、偏置和激活。
 * @param[in,out] dst 按通道顺序推进的写回游标。
 */
GRAPH_SHARED_CONV
static void graph_ring_conv(const graph_conv_t *cfg, const int8_t *input,
                            const graph_q28_filter_t *filter, graph_q28_target_t dst)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t width = s->kernel_width;
    const int32_t pitch = width == 3 ? GRAPH_RING_PITCH3 : GRAPH_RING_PITCH5;
    int8_t data[GRAPH_RING_BYTES] = {0};

    for (int32_t c = 0; c < cfg->outputs; c++) {
        const int8_t *weights = filter->weights + c * width * width;
        const int8_t *lines[5];
        int64_t row[2];
        int32_t next = 0;
        int32_t slot = 0;

        graph_load_constants(filter, c, row);

        for (int32_t y = 0; y < s->output_height; y++) {
            const int32_t bottom = y * s->stride_y + width;

            /* 两侧填充和尾块保护区只清零一次。垂直越界则清除被复用的有效行。 */
            while (next < bottom) {
                const int32_t source = next - s->pad_y;
                int8_t *line = data + slot * pitch + s->pad_x;

                if ((uint32_t)source < (uint32_t)s->height) {
                    memcpy(line, input + source * s->width, (size_t)s->width);
                } else {
                    memset(line, 0, (size_t)s->width);
                }

                next++;
                slot = slot + 1 == width ? 0 : slot + 1;
            }

            /* slot 指向最早的一行。窗口内不需要取模或重新判断边界。 */
            int32_t index = slot;

            for (int32_t k = 0; k < width; k++) {
                lines[k] = data + index * pitch;
                index = index + 1 == width ? 0 : index + 1;
            }

            for (int32_t x = 0; x < s->output_width; x += GRAPH_RING_LANES) {
                int32_t sums[GRAPH_RING_LANES] = {0};

#if GRAPH_SPECIAL_M7
                if (width == 3) {
                    graph_ring_dot4(lines, weights, 3, s->stride_x, sums);
#if defined(GRAPH_RING_FIVE)
                } else if (s->stride_x == 1) {
                    graph_ring_five(lines, weights, sums);
#endif
                } else {
                    graph_ring_dot4(lines, weights, 5, s->stride_x, sums);
                }

#else
                graph_neon_tile_t tile = {0};

                for (int32_t k = 0; k < width; k++) {
                    graph_tile_neon_row(&tile, lines[k], weights + k * width, s);
                }

                graph_neon_store(sums, &tile);
#endif
                for (int32_t k = 0; k < width; k++) {
                    lines[k] += GRAPH_RING_LANES * s->stride_x;
                }

#if GRAPH_SPECIAL_A64
                if (s->output_width - x >= 8
                    && graph_neon_write8(filter, dst, row, width * width, sums)) {
                    dst.data += 8;
                    continue;
                }

#endif
                /* 末块有足够的输入保护区，但只向输出平面提交真实列。 */
                for (int32_t j = 0; j < GRAPH_RING_LANES && x + j < s->output_width; j++) {
                    graph_q28_write(filter, &dst, sums[j] * graph_affine_gain(row) + row[1]);
                }
            }
        }

        input += s->height * s->width;
    }
}
#endif
#endif
