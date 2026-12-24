/**
 * @file graph_neon_patch.h
 * @brief 小通道 3×3 卷积的输入分块，供逐平面编码和定点写回共同使用。
 */
#ifndef AI4C_GRAPH_NEON_PATCH_H_
#define AI4C_GRAPH_NEON_PATCH_H_

#if defined(GRAPH_NEON_A64) && defined(GRAPH_NEON_PLANE_PATCH)                                    \
    && (!defined(NN_GRAPH_USE_WINDOW) || NN_GRAPH_USE_WINDOW)
#define GRAPH_USE_PLANE_PATCH 1

/* 每个元素保存同一抽头的八个相邻输出位置。最多四个输入通道，面板占 288 字节。 */
typedef struct graph_plane_patch {
    int8x8_t taps[4 * 9];
} graph_plane_patch_t;

/**
 * @brief 为水平步幅为二的 3×3 卷积提取八个窗口，供全部输出通道复用。
 * @param[in] cfg 单批次、无分组、无膨胀的卷积配置。
 * @param[in] input 量化后的 NCHW 输入。
 * @param[in] window 首个窗口左上角，坐标可落在补零区。
 * @param[out] patch 按输入通道、核行、核列排列的八位置面板。
 */
static inline void graph_plane_gather(const graph_conv_t *cfg, const int8_t *input,
                                      graph_window_t window, graph_plane_patch_t *patch)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t left = window.x;

    for (int32_t ic = 0; ic < cfg->inputs; ic++) {
        for (int32_t k = 0; k < 3; k++) {
            const int32_t y = window.y + k;
            const int32_t first = ic * 9 + k * 3;
            int8_t edge[17] = {0};
            const int8_t *src = edge;

            /* 八个窗口覆盖 2×7+3 个字节。仅在整段都有效时直接从输入行读取。 */
            if ((uint32_t)y < (uint32_t)s->height) {
                const int8_t *row = input + ((size_t)ic * s->height + y) * s->width;

                if (left >= 0 && s->width - left >= 17) {
                    src = row + left;
                } else if (left > -17 && left < s->width) {
                    const int32_t begin = left < 0 ? 0 : left;
                    const int32_t offset = begin - left;
                    const int32_t valid = s->width - begin;
                    const int32_t count = valid < 17 - offset ? valid : 17 - offset;

                    memcpy(edge + offset, row + begin, (size_t)count);
                }
            }

            /* 偶数列、奇数列、偏移一个字节后的奇数列，最后一次正好读到第 17 字节。 */
            const int8x8x2_t pair = vld2_s8(src);

            patch->taps[first] = pair.val[0];
            patch->taps[first + 1] = pair.val[1];
            patch->taps[first + 2] = vld2_s8(src + 1).val[1];
        }
    }
}

/**
 * @brief 同时计算一个输出通道的八个点积。成对累加后立即扩宽。
 * @param[in] patch 同一行的窗口面板，输入编码范围为 [-127, 127]。
 * @param[in] weights 此输出通道的原始连续权重。
 * @param[in] count 有效抽头个数，每个输入通道九个。
 * @param[out] sums 未做偏置和缩放的八个整数点积。
 */
static inline void graph_plane_dot8(const graph_plane_patch_t *patch, const int8_t *weights,
                                    int32_t count, int32_t sums[8])
{
    graph_neon_tile_t tile = {0};
    int32_t i = 0;

    /* 即使权重为 -128，两个乘积之和的绝对值也不超过 32512。 */
    for (; i + 1 < count; i += 2) {
        const int16x8_t first = vmull_s8(patch->taps[i], vdup_n_s8(weights[i]));
        const int16x8_t pair = vmlal_s8(first, patch->taps[i + 1], vdup_n_s8(weights[i + 1]));

        graph_neon_widen(&tile, pair);
    }

    if (i < count) {
        graph_neon_widen(&tile, vmull_s8(patch->taps[i], vdup_n_s8(weights[i])));
    }

    graph_neon_store(sums, &tile);
}

/**
 * @brief 验证当前切片能否将所有通道的输入放入固定大小的面板。
 * @param[in] cfg 运行到该层时的实际卷积参数。
 * @return 非零表示允许按八列提取窗口，末块可不足八列。
 */
static inline int32_t graph_plane_patch_matches(const graph_conv_t *cfg)
{
    const graph_spatial_t *s = &cfg->spatial;

    return cfg->batches == 1 && cfg->groups == 1 && cfg->inputs <= 4 && cfg->outputs >= 8
           && s->kernel_height == 3 && s->kernel_width == 3 && s->stride_x == 2
           && s->dilation_x == 1 && s->dilation_y == 1 && s->output_width >= 7;
}
#endif
#endif
