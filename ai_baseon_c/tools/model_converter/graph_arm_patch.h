/**
 * @file graph_arm_patch.h
 * @brief 静态 3×3 卷积的四个相邻窗口。导出器按最大的实际输入通道数确定容量。
 */
#if NN_GRAPH_USE_WINDOW && (GRAPH_SPECIAL_M7 || (GRAPH_SPECIAL_A64 && defined(GRAPH_USE_DOT_PAIR)))
#define GRAPH_PATCH4_ACTIVE 1

typedef struct graph_patch4 {
    int8_t taps[4][GRAPH_PATCH_TAPS];
} graph_patch4_t;

/**
 * @brief 采集四个步幅为一或二的窗口，按原权重顺序排列。
 * @param[out] patch 仅写本层需要的连续抽头，未用尾部不参与点积。
 * @param[in] cfg 无分组、无膨胀、对称填充一格的完整卷积。
 * @param[in] input 零点为零的有符号输入平面，非原始接口字节。
 * @param[in] win 左上角可落在填充区，调用方保证四列输出有效。
 */
static inline void graph_patch4_fill(graph_patch4_t *patch, const graph_conv_t *cfg,
                                     const int8_t *input, graph_window_t win)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t span = 3 + 3 * s->stride_x;

    for (int32_t ic = 0; ic < cfg->inputs; ic++) {
        for (int32_t ky = 0; ky < 3; ky++) {
            const int32_t y = win.y + ky;
            const int32_t tap = 9 * ic + 3 * ky;
            int8_t edge[9] = {0};
            const int8_t *src = edge;

            /* 四个窗口重叠，仅在边界处将行的有效交集复制到零填充缓冲区。 */
            if ((uint32_t)y < (uint32_t)s->height) {
                const int8_t *row = input + ((size_t)ic * s->height + y) * s->width;

                if (win.x >= 0 && s->width - win.x >= span) {
                    src = row + win.x;
                } else {
                    const int32_t start = win.x < 0 ? 0 : win.x;
                    const int32_t offset = start - win.x;
                    const int32_t left = s->width - start;
                    const int32_t count = left < span - offset ? left : span - offset;

                    if (count > 0) {
                        memcpy(edge + offset, row + start, (size_t)count);
                    }
                }
            }

            for (int32_t j = 0; j < 4; j++) {
                memcpy(patch->taps[j] + tap, src + j * s->stride_x, 3u);
            }
        }
    }
}

/**
 * @brief 四个独立点积共用一次权重读取。只访问当前行内的有效字节。
 * @param[in] patch 采集后的四个完整窗口。
 * @param[in] weights 单个输出通道的原始权重。
 * @param[in] count 每个窗口的有效抽头数，最大为 144。
 * @param[in,out] sums 四个已清零的 INT32 累加器。
 */
static inline void graph_patch4_dot(const graph_patch4_t *patch, const int8_t *weights,
                                    int32_t count, int32_t sums[4])
{
    int32_t k = 0;

#if GRAPH_SPECIAL_A64 && defined(GRAPH_USE_DOT_PAIR)
    int32x4_t lanes[4] = {0};

#if GRAPH_PATCH_TAPS >= 16
    /* 只有九个抽头的单通道模型不生成十六字节加载。 */
    for (; k <= count - 16; k += 16) {
        const int8x16_t w = vld1q_s8(weights + k);

        for (int32_t j = 0; j < 4; j++) {
            const int8x16_t x = vld1q_s8(patch->taps[j] + k);

            lanes[j] = graph_neon_dot_pair(lanes[j], x, w);
        }
    }

#endif
    if (k <= count - 8) {
        const int8x8_t w = vld1_s8(weights + k);

        for (int32_t j = 0; j < 4; j++) {
            const int8x8_t x = vld1_s8(patch->taps[j] + k);

            lanes[j] = vpadalq_s16(lanes[j], vmull_s8(x, w));
        }

        k += 8;
    }

    for (int32_t j = 0; j < 4; j++) {
        sums[j] = vaddvq_s32(lanes[j]);
    }

#elif GRAPH_SPECIAL_M7
    for (; k <= count - 4; k += 4) {
        const uint32_t w = graph_load_four(weights + k);
        const int16x2_t even = __sxtb16((int8x4_t)w);
        const int16x2_t odd = graph_extend_odd(w);

        for (int32_t j = 0; j < 4; j++) {
            const uint32_t x = graph_load_four(patch->taps[j] + k);

            sums[j] = __smlad(__sxtb16((int8x4_t)x), even, sums[j]);
            sums[j] = __smlad(graph_extend_odd(x), odd, sums[j]);
        }
    }

#endif
    /* 灰度和 RGB 卷积的 9、27 个抽头均有尾项，不能读到下一行。 */
    for (; k < count; k++) {
        for (int32_t j = 0; j < 4; j++) {
            sums[j] += patch->taps[j][k] * weights[k];
        }
    }
}
#endif
