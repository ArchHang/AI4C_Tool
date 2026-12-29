/**
 * @file graph_dynamic_five.h
 * @brief 连续五点卷积的整块点积。池化、量程统计和暂存格式由调用方统一处理。
 */
#if GRAPH_SPECIAL_A64 && defined(GRAPH_NEON_A64) && defined(GRAPH_DOT_PAIR_SAFE)                   \
    && NN_GRAPH_USE_WINDOW
#define GRAPH_FIVE_ROW_ENABLED 1

/** @brief 八个无填充、单位步长的窗口共需十二个有效输入。短尾交回通用窗口。 */
static inline int32_t graph_five_row_matches(const graph_conv_t *cfg, graph_window_t win)
{
    const graph_spatial_t *s = &cfg->spatial;

    return GRAPH_TILE_WIDTH >= 8 && win.outputs >= 8 && win.y == 0 && win.x >= 0
           && cfg->groups == 1 && s->height == 1 && s->kernel_height == 1
           && s->kernel_width == 5 && s->stride_x == 1 && s->dilation_x == 1
           && s->pad_x == 0 && win.x <= s->width - 12;
}

/**
 * @brief 按输入通道遍历五个系数，交错累加两组部分和。
 * @param cfg [in] 已验证的连续窗口。
 * @param input [in] 第一通道当前窗口起点。
 * @param weights [in] 当前输出通道的五点权重，按输入通道连续存放。
 * @param sums [out] 八个相邻窗口的精确 INT32 点积。
 * @return 实际完成的窗口数。
 */
static inline int32_t graph_five_row(const graph_conv_t *cfg, const int8_t *input,
                                     const int8_t *weights, int32_t *sums)
{
    int32x4_t a = vdupq_n_s32(0);
    int32x4_t b = a;
    int32x4_t c = a;
    int32x4_t d = a;

    /* 转换器已证明双乘积的绝对值不超过 2 × 128 × 127。第五项单独扩宽。 */
    for (int32_t k = 0; k < cfg->inputs; k++) {
        const int8_t *x = input + k * cfg->spatial.width;
        const int8_t *w = weights + k * 5;
        const int16x8_t p = vmull_s8(vld1_s8(x), vld1_dup_s8(w));
        const int16x8_t q = vmull_s8(vld1_s8(x + 2), vld1_dup_s8(w + 2));
        const int16x8_t u = vmlal_s8(p, vld1_s8(x + 1), vld1_dup_s8(w + 1));
        const int16x8_t v = vmlal_s8(q, vld1_s8(x + 3), vld1_dup_s8(w + 3));
        const int16x8_t last = vmull_s8(vld1_s8(x + 4), vld1_dup_s8(w + 4));

        a = vaddw_s16(a, vget_low_s16(u));
        b = vaddw_high_s16(b, u);
        c = vaddw_s16(c, vget_low_s16(v));
        d = vaddw_high_s16(d, v);
        a = vaddw_s16(a, vget_low_s16(last));
        b = vaddw_high_s16(b, last);
    }

    vst1q_s32(sums, vaddq_s32(a, c));
    vst1q_s32(sums + 4, vaddq_s32(b, d));

    return 8;
}
#elif (defined(GRAPH_M7_FIVE) && GRAPH_USE_ARM_DSP && GRAPH_DSP_WINDOW && NN_GRAPH_M_CORE == 7     \
       && !GRAPH_LAYER_MIX && NN_GRAPH_USE_WINDOW == 2 && !defined(__OPTIMIZE_SIZE__))             \
    || (defined(__aarch64__) && defined(GRAPH_SCALAR_INT8) && NN_GRAPH_USE_WINDOW == 2             \
        && !defined(__OPTIMIZE_SIZE__))
#define GRAPH_FIVE_ROW_ENABLED 1

/**
 * @brief 验证四个相邻输出是否只需八个有效输入。
 * @param[in] cfg 当前卷积的采样与通道配置。
 * @param[in] win 当前窗口起点和剩余输出数。
 * @return 非零值表示可执行定长内核，零表示回到通用扫描。
 */
static inline int32_t graph_five_row_matches(const graph_conv_t *cfg, graph_window_t win)
{
    const graph_spatial_t *s = &cfg->spatial;

#if GRAPH_USE_ARM_DSP
    if (cfg->inputs < 24) {
        return 0;
    }

#endif
    return GRAPH_TILE_WIDTH >= 4 && win.outputs >= 4 && win.y == 0 && win.x >= 0
           && cfg->groups == 1 && s->height == 1 && s->kernel_height == 1
           && s->kernel_width == 5 && s->stride_x == 1 && s->dilation_x == 1
           && s->pad_x == 0 && s->pad_y == 0 && win.x <= s->width - 8;
}

/**
 * @brief 在四个窗口间共享每通道的八个输入和五个系数。
 * @param[in] cfg 已验证的连续五点卷积。
 * @param[in] input 第一通道的窗口起点。
 * @param[in] weights 当前输出通道的连续权重。
 * @param[out] sums 调用方已清零的四个 INT32 点积。池化和定标由调用方处理。
 * @return 实际完成的列数。
 */
static inline int32_t graph_five_row(const graph_conv_t *cfg, const int8_t *input,
                                     const int8_t *weights, int32_t *sums)
{
#if GRAPH_USE_ARM_DSP
    int32_t local[4] = {0};

    /* 输入与权重都是字节指针。先归约到独占的四条累加链，避免每通道写回再读出。 */
    for (int32_t k = 0; k < cfg->inputs; k++) {
        const int8_t *x = input + k * cfg->spatial.width;
        const int8_t *w = weights + k * 5;

        graph_dsp_taps(x, w, 5, local);
    }

    memcpy(sums, local, sizeof(local));
#else
    for (int32_t k = 0; k < cfg->inputs; k++) {
        const int8_t *x = input + k * cfg->spatial.width;
        const int8_t *w = weights + k * 5;

        for (int32_t j = 0; j < 5; j++) {
            sums[0] += x[j] * w[j];
            sums[1] += x[j + 1] * w[j];
            sums[2] += x[j + 2] * w[j];
            sums[3] += x[j + 3] * w[j];
        }
    }
#endif

    return 4;
}
#endif
