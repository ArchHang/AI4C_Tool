/**
 * @file graph_dense_panel.h
 * @brief 按导出布局执行八行全连接。权重常量与读取内核共用一个编译条件。
 */
#ifndef AI4C_GRAPH_DENSE_PANEL_H_
#define AI4C_GRAPH_DENSE_PANEL_H_

#if defined(GRAPH_NEON_A64) && GRAPH_USE_DUAL_ROW && !GRAPH_USE_DOTPROD                          \
    && (!defined(NN_GRAPH_NEON_PANEL8) || NN_GRAPH_NEON_PANEL8)
#define GRAPH_NEON_PANEL8 1
#define GRAPH_PANEL_END(end) , (end)

/**
 * @brief 一个输入向量与八行交错的 INT8 权重做点积。
 * @param[in] input 当前输入行，至少有 width 个元素。
 * @param[in] weights 按列块、输出行、列内偏移排列的权重。
 * @param[in] width 列数，转换器保证是 16 的正整数倍。
 * @param[out] sums 按原输出顺序返回八个精确的 INT32 点积。
 */
static inline void graph_neon_panel8(const int8_t *input, const int8_t *weights, int32_t width,
                                     int32_t *sums)
{
    int32x4_t a0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0);
    int32x4_t a4 = vdupq_n_s32(0);
    int32x4_t a5 = vdupq_n_s32(0);
    int32x4_t a6 = vdupq_n_s32(0);
    int32x4_t a7 = vdupq_n_s32(0);

    /* 展开行方向，保持八条独立累加链。每次顺序读 128 字节权重，只读一次输入。 */
    for (int32_t col = 0; col < width; col += 16) {
        const int8x16_t x = vld1q_s8(input + col);
        const int8x16_t w0 = vld1q_s8(weights + 0);
        const int8x16_t w1 = vld1q_s8(weights + 16);
        const int8x16_t w2 = vld1q_s8(weights + 32);
        const int8x16_t w3 = vld1q_s8(weights + 48);
        const int8x16_t w4 = vld1q_s8(weights + 64);
        const int8x16_t w5 = vld1q_s8(weights + 80);
        const int8x16_t w6 = vld1q_s8(weights + 96);
        const int8x16_t w7 = vld1q_s8(weights + 112);

        /* 转换器在所有权重调整后排除 -128。两项之和至多 2×128×127，
         * 因而可先在 INT16 合并上下半向量，再成对扩展到 INT32。 */
        int16x8_t p0 = vmull_s8(vget_low_s8(x), vget_low_s8(w0));
        int16x8_t p1 = vmull_s8(vget_low_s8(x), vget_low_s8(w1));
        int16x8_t p2 = vmull_s8(vget_low_s8(x), vget_low_s8(w2));
        int16x8_t p3 = vmull_s8(vget_low_s8(x), vget_low_s8(w3));
        int16x8_t p4 = vmull_s8(vget_low_s8(x), vget_low_s8(w4));
        int16x8_t p5 = vmull_s8(vget_low_s8(x), vget_low_s8(w5));
        int16x8_t p6 = vmull_s8(vget_low_s8(x), vget_low_s8(w6));
        int16x8_t p7 = vmull_s8(vget_low_s8(x), vget_low_s8(w7));

        p0 = vmlal_high_s8(p0, x, w0);
        p1 = vmlal_high_s8(p1, x, w1);
        p2 = vmlal_high_s8(p2, x, w2);
        p3 = vmlal_high_s8(p3, x, w3);
        p4 = vmlal_high_s8(p4, x, w4);
        p5 = vmlal_high_s8(p5, x, w5);
        p6 = vmlal_high_s8(p6, x, w6);
        p7 = vmlal_high_s8(p7, x, w7);

        a0 = vpadalq_s16(a0, p0);
        a1 = vpadalq_s16(a1, p1);
        a2 = vpadalq_s16(a2, p2);
        a3 = vpadalq_s16(a3, p3);
        a4 = vpadalq_s16(a4, p4);
        a5 = vpadalq_s16(a5, p5);
        a6 = vpadalq_s16(a6, p6);
        a7 = vpadalq_s16(a7, p7);
        weights += 128;
    }

    /* 每四行只做两级横向归约，避免逐行取回标量。 */
    vst1q_s32(sums, vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
    vst1q_s32(sums + 4, vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7)));
}
#else
#define GRAPH_PANEL_END(end)
#endif
#endif
