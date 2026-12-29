/**
 * @file graph_neon_spatial.h
 * @brief 静态与动态卷积共用的局部输入分块及成对乘加。
 */
#ifndef AI4C_GRAPH_NEON_SPATIAL_H_
#define AI4C_GRAPH_NEON_SPATIAL_H_

#if defined(GRAPH_NEON_A64) && defined(GRAPH_USE_Q28_TILES)
/* 两处均直接调用已有的向量与标量写回。此处再包一层通用函数会使
 * GCC 12 在 A35 上复制卷积调度和深度卷积的函数体。 */
#if defined(GRAPH_NEON_INPUT_PATCH) && defined(GRAPH_USE_PLANE_PATCH)
#define GRAPH_USE_INPUT_PATCH 1

/**
 * @brief 在每个空间块上顺序计算全部输出通道，不产生浮点中间平面。
 * @param[in] cfg 单批次、单组、水平步幅为二的 3×3 卷积。
 * @param[in] input 首个输入平面的起点。
 * @param[in] filter 权重与逐通道定点系数。
 * @param[out] output 输出平面与可选的残差输入。
 * @return 已写出整个输出平面组时返回 1。不满足条件时返回 0，输出保持不变。
 */
static int32_t graph_input_patches(const graph_conv_t *cfg, const int8_t *input,
                                   const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    /* 将四通道容量检查和数组访问放在同一函数，所有调用点共用这一上界。 */
    if (!graph_plane_patch_matches(cfg)) {
        return 0;
    }

    const graph_spatial_t *s = &cfg->spatial;
    const size_t plane = (size_t)s->output_height * s->output_width;
    const int32_t count = cfg->inputs * 9;
    graph_plane_patch_t patch;

    for (int32_t y = 0; y < s->output_height; y++) {
        const int32_t top = y * s->stride_y - s->pad_y;

        for (int32_t x = 0; x < s->output_width;) {
            const int32_t remaining = s->output_width - x;
            const int32_t lanes = remaining < 8 ? remaining : 8;
            const graph_window_t window = {top, x * 2 - s->pad_x, lanes};

            graph_plane_gather(cfg, input, window, &patch);

            for (int32_t oc = 0; oc < cfg->outputs; oc++) {
                const size_t at = oc * plane + (size_t)y * s->output_width + x;
                int64_t row[2];

                graph_load_constants(filter, oc, row);
                graph_q28_target_t block = output;
                int32_t sums[8];

                graph_plane_dot8(&patch, filter->weights + oc * count, count, sums);

                /* 空间块优先，不能沿用上一通道结束时的数据和残差指针。 */
                block.data += at;
#if GRAPH_Q28_RESIDUAL
                if (block.skip != NULL) {
                    block.skip += at;
                }

#endif
                if (lanes == 8 && graph_neon_write8(filter, block, row, count, sums)) {
                    continue;
                }

                for (int32_t i = 0; i < lanes; i++) {
                    const int64_t value = sums[i] * graph_affine_gain(row) + row[1];

                    graph_q28_write(filter, &block, value);
                }
            }

            x += lanes;
        }
    }

    return 1;
}
#endif

#if defined(GRAPH_NEON_DEPTH_PATCH) || defined(GRAPH_DYNAMIC_SPATIAL)
#define GRAPH_USE_DEPTH_PATCH 1

/* 步幅二的七点核，最后一次交织加载读取第 6 至 21 字节。缩小纵向块，
 * 让补零区不超过普通五点核的 400 字节。静态路径保留原大小。 */
#if defined(GRAPH_DYNAMIC_FRINGE) && !GRAPH_Q28_STATIC
enum { GRAPH_DEPTH_BLOCK = 8, GRAPH_DEPTH_PITCH = 22, GRAPH_DEPTH_ROWS = 18 };
#else
enum { GRAPH_DEPTH_BLOCK = 8, GRAPH_DEPTH_PITCH = 20, GRAPH_DEPTH_ROWS = 20 };
#endif

typedef struct graph_depth_patch {
    int8_t rows[GRAPH_DEPTH_ROWS][GRAPH_DEPTH_PITCH];
} graph_depth_patch_t;

/**
 * @brief 执行时复核分组和边界。普通卷积、通道倍增和扩张卷积保留原路径。
 * @param[in] cfg 当前层或通道切片的实际卷积配置。
 * @return 一进一出的逐通道卷积能复用此分块时返回非零。
 */
static inline int32_t graph_depth_patch_matches(const graph_conv_t *cfg)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t k = s->kernel_width;

#if defined(GRAPH_DYNAMIC_FRINGE) && !GRAPH_Q28_STATIC
    const int32_t minimum = 3;
    const int32_t supported = k == 3 || k == 5 || k == 7;
#else
    const int32_t minimum = 7;
    const int32_t supported = k == 3 || k == 5;
#endif

    return cfg->batches == 1 && cfg->groups > 1 && cfg->inputs == cfg->groups
           && cfg->outputs == cfg->groups && supported && s->kernel_height == k
           && s->stride_x == s->stride_y && (s->stride_x == 1 || s->stride_x == 2)
           && s->pad_x == k / 2 && s->pad_y == k / 2 && s->dilation_x == 1 && s->dilation_y == 1
           && s->output_width >= minimum && s->output_height >= minimum;
}

/**
 * @brief 提取一个输出块所需的最小输入矩形。行尾和图像外的元素补零。
 * @param[in] s 已通过分块检查的空间参数。
 * @param[in] input 当前通道起点。
 * @param[in] window 输入左上角及本块有效输出列数。
 * @param[in] rows 本块有效输出行数。
 * @param[out] patch 可安全读取完整向量的局部输入块。
 */
static inline void graph_depth_gather(const graph_spatial_t *s, const int8_t *input,
                                      graph_window_t window, int32_t rows,
                                      graph_depth_patch_t *patch)
{
    const int32_t height = (rows - 1) * s->stride_y + s->kernel_height;
    const int32_t width = (window.outputs - 1) * s->stride_x + s->kernel_width;
    const int32_t begin = window.x < 0 ? 0 : window.x;
    const int32_t offset = begin - window.x;
    const int32_t available = s->width - begin;
    const int32_t count = available < width - offset ? available : width - offset;

    /* 行距与有效宽度分离。固定宽度复制只在本行内重叠，右端不跨过真实输入。
     * 上下边缘和尾列仍由完整清零保证，下一块复用同一局部存储。 */
    memset(patch, 0, sizeof(*patch));
    for (int32_t i = 0; i < height; i++) {
        const int32_t y = window.y + i;

        if ((uint32_t)y < (uint32_t)s->height && count > 0) {
            const int8_t *src = input + (size_t)y * s->width + begin;
            int8_t *target = patch->rows[i] + offset;

#if defined(GRAPH_DYNAMIC_SPATIAL) && !GRAPH_Q28_STATIC
            /* 只处理最大 22 字节的局部行。短行仍按有效长度复制。 */
            if (count >= 16 && count <= 24) {
                memcpy(target, src, 16u);
                memcpy(target + count - 8, src + count - 8, 8u);
            } else if (count >= 8 && count < 16) {
                memcpy(target, src, 8u);
                memcpy(target + count - 8, src + count - 8, 8u);
            } else
#endif
            {
                memcpy(target, src, (size_t)count);
            }
        }
    }
}

#if defined(GRAPH_DOT_PAIR_SAFE)
/**
 * @brief 合并相邻两行各自剩下的一项，再立即扩宽到 INT32。
 * @param[in,out] tile 八个输出位置的整数部分和。
 * @param[in] patch 已按 GRAPH_DEPTH_PITCH 补零的局部输入。
 * @param[in] top 本次窗口在局部输入中的首行。
 * @param[in] weights 当前通道的连续方形卷积核。
 * @param[in] width 经分块条件验证的奇数核宽。
 * @param[in] step 水平步幅，取 1 或 2。
 */
static inline void graph_depth_pair8(graph_neon_tile_t *tile, const graph_depth_patch_t *patch,
                                     int32_t top, const int8_t *weights, int32_t width,
                                     int32_t step)
{
    int16x8_t tail = vdupq_n_s16(0);

    /* 每行先合并相邻两列，最后一列留给下一行。 */

    for (int32_t y = 0; y < width; y++) {
        const int8_t *row = patch->rows[top + y];
        const int8_t *w = weights + width * y;

        for (int32_t k = 0; k < width - 1; k += 2) {
            int8x8_t a, b;

            if (step == 2) {
                const int8x8x2_t pair = vld2_s8(row + k);

                a = pair.val[0];
                b = pair.val[1];
            } else {
                a = vld1_s8(row + k);
                b = vld1_s8(row + k + 1);
            }

            const int16x8_t first = vmull_s8(a, vdup_n_s8(w[k]));

            graph_neon_widen(tile, vmlal_s8(first, b, vdup_n_s8(w[k + 1])));
        }

        /* 交织加载最后一个字节的下标为 width - 1 + 15，严格小于行距。 */
        const int8_t *end = row + width - 1;
        const int8x8_t x = step == 2 ? vld2_s8(end).val[0] : vld1_s8(end);
        const int8x8_t last = vdup_n_s8(w[width - 1]);

        if ((y & 1) != 0) {
            graph_neon_widen(tile, vmlal_s8(tail, x, last));
        } else {
            tail = vmull_s8(x, last);
        }
    }

    /* 奇数行的核恰好剩下最后一个乘积。 */
    graph_neon_widen(tile, tail);
}
#endif

#if GRAPH_Q28_STATIC
/**
 * @brief 以八列为单位读入一个通道，重复使用相邻输出行的重叠输入。
 * @param[in] cfg 一进一出的逐通道卷积。
 * @param[in] input 原始 NCHW 编码，不需要对齐或额外补零。
 * @param[in] filter 每个通道的权重、增益、偏置和激活参数。
 * @param[out] output 完整输出平面，可能同时带有残差读指针。
 */
static void graph_depth_patches(const graph_conv_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    const graph_spatial_t *s = &cfg->spatial;
    const size_t plane = (size_t)s->height * s->width;
    const size_t stride = (size_t)s->output_height * s->output_width;
    const int32_t kernel = s->kernel_width * s->kernel_height;
    graph_depth_patch_t patch;

    for (int32_t c = 0; c < cfg->outputs; c++) {
        const int8_t *weights = filter->weights + (size_t)c * kernel;
        int64_t row[2];

        graph_load_constants(filter, c, row);

        for (int32_t y = 0; y < s->output_height;) {
            const int32_t height = s->output_height - y;
            const int32_t rows = height < GRAPH_DEPTH_BLOCK ? height : GRAPH_DEPTH_BLOCK;
            const int32_t top = y * s->stride_y - s->pad_y;

            for (int32_t x = 0; x < s->output_width;) {
                const int32_t width = s->output_width - x;
                const int32_t cols = width < GRAPH_DEPTH_BLOCK ? width : GRAPH_DEPTH_BLOCK;
                const graph_window_t window = {top, x * s->stride_x - s->pad_x, cols};

                graph_depth_gather(s, input + c * plane, window, rows, &patch);

                for (int32_t i = 0; i < rows; i++) {
                    const size_t at = c * stride + (size_t)(y + i) * s->output_width + x;
                    graph_q28_target_t block = output;
                    graph_neon_tile_t tile = {0};
                    int32_t sums[GRAPH_DEPTH_BLOCK];

#if defined(GRAPH_DOT_PAIR_SAFE)
                    /* 在调用点固定核宽，便于编译器消去配对循环中的奇偶分支。 */
                    const int32_t top_row = i * s->stride_y;

                    if (s->kernel_width == 3) {
                        graph_depth_pair8(&tile, &patch, top_row, weights, 3, s->stride_x);
                    } else {
                        graph_depth_pair8(&tile, &patch, top_row, weights, 5, s->stride_x);
                    }
#else
                    for (int32_t k = 0; k < s->kernel_height; k++) {
                        const int8_t *src = patch.rows[i * s->stride_y + k];

                        graph_tile_neon_row(&tile, src, weights + k * s->kernel_width, s);
                    }
#endif

                    graph_neon_store(sums, &tile);
                    block.data += at;
#if GRAPH_Q28_RESIDUAL
                    if (block.skip != NULL) {
                        block.skip += at;
                    }

#endif
                    if (cols == GRAPH_DEPTH_BLOCK
                        && graph_neon_write8(filter, block, row, kernel, sums)) {
                        continue;
                    }

#if GRAPH_SPECIAL_A64
                    /* 局部输入已补齐，七列平面也能算满八路。仅复制真实列，
                     * 不跨行写回，也不允许额外读取任何残差字节。 */
                    if (cols < GRAPH_DEPTH_BLOCK
#if GRAPH_Q28_RESIDUAL
                        && block.skip == NULL
#endif
                    ) {
                        int8_t codes[GRAPH_DEPTH_BLOCK];
                        graph_q28_target_t temp = block;

                        temp.data = codes;
                        if (graph_neon_write8(filter, temp, row, kernel, sums)) {
                            memcpy(block.data, codes, (size_t)cols);
                            continue;
                        }
                    }

#endif
                    for (int32_t j = 0; j < cols; j++) {
                        const int64_t value = sums[j] * graph_affine_gain(row) + row[1];

                        graph_q28_write(filter, &block, value);
                    }
                }

                x += cols;
            }

            y += rows;
        }
    }
}
#endif
#endif
#endif
#endif
