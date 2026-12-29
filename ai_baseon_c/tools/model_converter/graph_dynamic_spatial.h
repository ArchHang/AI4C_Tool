/**
 * @file graph_dynamic_spatial.h
 * @brief AArch64 动态卷积。每次计算一个平面的八个相邻输出，同时归约真实累加范围。
 */
#if defined(GRAPH_DYNAMIC_SPATIAL) && GRAPH_SPECIAL_A64 && defined(GRAPH_USE_Q28_TILES)            \
    && defined(GRAPH_DOT_PAIR_SAFE)
#define GRAPH_DYNAMIC_STRIP 1

/* 转换器从覆盖证明中写入分块高度。这是允许覆盖已读输入时的输出行数，
 * 与横向向量宽度、局部输入缓冲区高度无关。 */
enum { GRAPH_DEPTH_HANDOFF_ROWS = @BAND_ROWS@ };

/* 调度器只为无池化的完整平面生成此分支。同图的分组、膨胀和变步长层需再次排除。 */
static inline int32_t graph_dynamic_strip_matches(const graph_conv_t *cfg)
{
    const graph_spatial_t *s = &cfg->spatial;

    return graph_depth_patch_matches(cfg)
           || (cfg->batches == 1 && cfg->groups == 1 && cfg->inputs <= 4 && cfg->outputs >= 8
               && s->kernel_height == 3 && s->kernel_width == 3 && s->pad_x == 1 && s->pad_y == 1
               && s->stride_x == 2 && s->stride_y == 2 && s->dilation_x == 1 && s->dilation_y == 1
               && s->output_width >= 7 && s->output_height >= 7);
}

/* 一至四个输入通道的首层卷积。每个输出独立定标，只能暂存一个完整平面。
 * 一行的八个窗口覆盖 17 个字节，内部直接取数，边缘截取有效区后补零。 */
static inline graph_neon_tile_t graph_dynamic_stem(const graph_conv_t *cfg, const int8_t *input,
                                                  const int8_t *weights, int32_t top, int32_t left)
{
    const graph_spatial_t *s = &cfg->spatial;
    graph_neon_tile_t tile = {0};

    for (int32_t c = 0; c < cfg->inputs; c++) {
        const int8_t *plane = input + (size_t)c * s->height * s->width;

        for (int32_t k = 0; k < 3; k++) {
            const int32_t y = top + k;

            if ((uint32_t)y >= (uint32_t)s->height) {
                continue;
            }

            const int8_t *row = plane + (size_t)y * s->width;
            const int8_t *w = weights + c * 9 + k * 3;
            int8_t edge[17];
            const int8_t *src;

            if (left >= 0 && s->width - left >= 17) {
                src = row + left;
            } else {
                const int32_t start = left < 0 ? 0 : left;
                const int32_t offset = start - left;
                const int32_t valid = s->width - start;
                const int32_t count = valid < 17 - offset ? valid : 17 - offset;

                memset(edge, 0, sizeof(edge));
                if (count > 0) {
                    memcpy(edge + offset, row + start, (size_t)count);
                }

                src = edge;
            }

            const int8x8x2_t pair = vld2_s8(src);
            const int8x8_t last = vld2_s8(src + 1).val[1];
            const int16x8_t first = vmull_s8(pair.val[0], vdup_n_s8(w[0]));

            graph_neon_widen(&tile, vmlal_s8(first, pair.val[1], vdup_n_s8(w[1])));
            graph_neon_widen(&tile, vmull_s8(last, vdup_n_s8(w[2])));
        }
    }

    return tile;
}

/* 缓存平面和仅统计范围的平面共享同一遍点积。宽度不足八时只使用有效列。
 * 其他短尾向左平移，重复的若干项不影响极值，且只会覆写相同的累加值。 */
typedef struct graph_dynamic_range {
    int32x4_t lower;
    int32x4_t upper;
} graph_dynamic_range_t;

/* 填充列不能参与归约。复制第一个真实点，不会改变全正或全负平面的量程。 */
static inline void graph_dynamic_reduce(graph_dynamic_range_t *range, graph_neon_tile_t tile,
                                        int8_t *output, size_t offset, int32_t width)
{
#if defined(GRAPH_DYNAMIC_FRINGE)
    if (width < 8) {
        const int32x4_t first = vdupq_laneq_s32(tile.low, 0);
        const int32x4_t lanes = {0, 1, 2, 3};
        const int32x4_t bound = vdupq_n_s32(width);

        tile.low = vbslq_s32(vcltq_s32(lanes, bound), tile.low, first);
        tile.high = vbslq_s32(vcltq_s32(lanes, vdupq_n_s32(width - 4)), tile.high, first);
    }

#else
    if (width == 7) {
        tile.high = vsetq_lane_s32(vgetq_lane_s32(tile.low, 0), tile.high, 3);
    }

#endif
    range->lower = vminq_s32(range->lower, vminq_s32(tile.low, tile.high));
    range->upper = vmaxq_s32(range->upper, vmaxq_s32(tile.low, tile.high));
    if (output != NULL) {
        int8_t *dst = output + offset * sizeof(int32_t);

#if defined(GRAPH_DYNAMIC_FRINGE)
        if (width <= 4) {
            memcpy(dst, &tile.low, (size_t)width * sizeof(int32_t));
            return;
        }

        const int32_t count = width < 8 ? width - 4 : 4;

        vst1q_s8(dst, vreinterpretq_s8_s32(tile.low));
        memcpy(dst + 16, &tile.high, (size_t)count * sizeof(int32_t));
#else
        vst1q_s8(dst, vreinterpretq_s8_s32(tile.low));
        memcpy(dst + 16, &tile.high, width == 7 ? 12u : 16u);
#endif
    }
}

#if defined(GRAPH_DYNAMIC_WIDE)
/**
 * @brief 计算步幅二、居中补零的三点方核，每次处理十六个输出。
 * @param cfg [in] 输入宽度是 32 的整数倍，每组恰好读取 32 字节及一个左邻点。
 * @param input [in] 各输入通道的连续编码。
 * @param weights [in] 当前输出通道的全部系数。
 * @param output [out] 保留的累加区，空指针表示只归约不存储。
 * @param range [in,out] 有效点积的两个端点。
 */
static inline void graph_stem16(const graph_conv_t *cfg, const int8_t *input,
                                 const int8_t *weights, int8_t *output,
                                 graph_dynamic_range_t *range)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t pitch = s->width;
    const int32_t width = s->output_width;

    for (int32_t y = 0; y < s->output_height; y++) {
        for (int32_t x = 0; x < width; x += 16) {
            graph_neon_tile_t low = {0};
            graph_neon_tile_t high = {0};

            for (int32_t c = 0; c < cfg->inputs; c++) {
                const int8_t *base = input + (size_t)c * pitch * s->height;

                for (int32_t k = 0; k < 3; k++) {
                    const int32_t row = y * 2 - 1 + k;

                    if ((uint32_t)row >= (uint32_t)s->height) {
                        continue;
                    }

                    const int8_t *w = weights + c * 9 + k * 3;
                    const int8_t *line = base + (size_t)row * pitch;
                    const int32_t col = 2 * x;

                    /* 奇列右移一位并补上左邻点，偶列即窗口中心。 */
                    const int8x16x2_t pair = vld2q_s8(line + col);
                    const int8x16_t before = vdupq_n_s8(col > 0 ? line[col - 1] : 0);
                    const int8x16_t left = vextq_s8(before, pair.val[1], 15);
                    const int8x16_t a = vld1q_dup_s8(w);
                    const int8x16_t b = vld1q_dup_s8(w + 1);
                    const int8x16_t d = vld1q_dup_s8(w + 2);
                    const int16x8_t lo = vmull_s8(vget_low_s8(left), vget_low_s8(a));
                    const int16x8_t hi = vmull_high_s8(left, a);

                    graph_neon_widen(&low, vmlal_s8(lo, vget_low_s8(pair.val[0]), vget_low_s8(b)));
                    graph_neon_widen(&high, vmlal_high_s8(hi, pair.val[0], b));
                    graph_neon_widen(&low, vmull_s8(vget_low_s8(pair.val[1]), vget_low_s8(d)));
                    graph_neon_widen(&high, vmull_high_s8(pair.val[1], d));
                }
            }

            const size_t offset = (size_t)y * width + x;

            graph_dynamic_reduce(range, low, output, offset, 8);
            graph_dynamic_reduce(range, high, output, offset + 8, 8);
        }
    }
}
#endif

/* 返回本通道的真实极值。仅统计时 output 为空，绝不移动空指针。 */
static void graph_dynamic_strip(const graph_conv_t *cfg, const int8_t *input, const int8_t *weights,
                                int8_t *output, int32_t *low, int32_t *high)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t width = s->output_width;
    graph_dynamic_range_t range = {vdupq_n_s32(INT32_MAX), vdupq_n_s32(INT32_MIN)};

#if defined(GRAPH_DYNAMIC_WIDE)
    if (cfg->groups == 1 && s->width % 32 == 0) {
        graph_stem16(cfg, input, weights, output, &range);
    } else
#endif
    if (cfg->groups == 1) {
        for (int32_t y = 0; y < s->output_height; y++) {
            for (int32_t x = 0; x < width; x += 8) {
                const int32_t pos = width >= 8 && width - x < 8 ? width - 8 : x;
                const graph_neon_tile_t tile =
                    graph_dynamic_stem(cfg, input, weights, 2 * y - 1, 2 * pos - 1);

                graph_dynamic_reduce(&range, tile, output, (size_t)y * width + pos, width);
            }
        }
    } else {
        graph_depth_patch_t patch;

        /* 纵向尽量填满当前行区。相邻输出仍共享重叠行，尾块只搬有效行。
         * 由 (行数 - 1) × 步幅 + 核高 ≤ 行区高度得出上限。 */
        const int32_t capacity = (GRAPH_DEPTH_ROWS - s->kernel_height) / s->stride_y + 1;
        int32_t block_rows = capacity;

        /* 规划器保证重叠时写起点不晚于本通道的读起点。先完成整带的所有列，
         * 才能覆盖下一带仍需读取的行。局部行区过小时逐行走，避免跨越带界。 */
        if (output != NULL && (uintptr_t)input - (uintptr_t)output
                                  < (size_t)width * s->output_height * sizeof(int32_t)) {
            block_rows = capacity >= GRAPH_DEPTH_HANDOFF_ROWS ? GRAPH_DEPTH_HANDOFF_ROWS : 1;
        }

        for (int32_t y = 0; y < s->output_height; y += block_rows) {
            const int32_t top = y * s->stride_y - s->pad_y;
            const int32_t height = s->output_height - y;
            const int32_t rows = height < block_rows ? height : block_rows;

            for (int32_t x = 0; x < width; x += GRAPH_DEPTH_BLOCK) {
                const int32_t cols = width - x < 8 ? width - x : 8;
#if defined(GRAPH_DYNAMIC_FRINGE)
                const int32_t pos = x;
                const int32_t valid = cols;
#else
                const int32_t pos = width >= 8 && cols < 8 ? width - 8 : x;
                const int32_t valid = width < 8 ? width : 8;
#endif
                const graph_window_t window = {top, pos * s->stride_x - s->pad_x, valid};

                graph_depth_gather(s, input, window, rows, &patch);
                for (int32_t i = 0; i < rows; i++) {
                    graph_neon_tile_t tile = {0};

                    if (s->kernel_width == 3) {
                        graph_depth_pair8(&tile, &patch, i * s->stride_y, weights, 3, s->stride_x);
#if defined(GRAPH_DYNAMIC_FRINGE)
                    } else if (s->kernel_width == 7) {
                        graph_depth_pair8(&tile, &patch, i * s->stride_y, weights, 7, s->stride_x);
#endif
                    } else {
                        graph_depth_pair8(&tile, &patch, i * s->stride_y, weights, 5, s->stride_x);
                    }

                    const size_t offset = (size_t)(y + i) * width + pos;

                    graph_dynamic_reduce(&range, tile, output, offset, valid);
                }
            }
        }
    }

    *low = vminvq_s32(range.lower);
    *high = vmaxvq_s32(range.upper);
}
#endif
