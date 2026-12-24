/**
 * @file graph_neon_groups.h
 * @brief 静态逐点卷积的权重感知分组。只在离线证明通过时嵌入。
 */
#if defined(GRAPH_NEON_TRIPLES)
/**
 * @brief 对四个输出通道的八个相邻位置执行两组三项和一组双项点积。
 *
 * 输入和权重仍按原序存储。转换器选择固定分量下标，并为当前四行的每个
 * 八通道片段证明两组三项均满足 INT16 上下界。剩余两项沿用双乘积证明。
 * @param[in] input 输入组首通道的空间块起点。
 * @param[in] weights 当前四行连续权重的起点。
 * @param[in] plane 输入通道间距，单位为字节。
 * @param[in] channels 每行输入通道数，已验证是八的倍数。
 * @param[out] sums 四行各八个 INT32 点积，尚未加偏置或执行重定标。
 */
static void graph_neon_grouped4(const int8_t *input, const int8_t *weights, size_t plane,
                                int32_t channels, int32_t sums[4][8])
{
    graph_neon_tile_t a = {0};
    graph_neon_tile_t b = {0};
    graph_neon_tile_t c = {0};
    graph_neon_tile_t d = {0};

    for (int32_t ic = 0; ic < channels; ic += 8) {
        const int8_t *w = weights + ic;
        const int8_t *src = input + (size_t)ic * plane;
        const int16x8_t wa = vmovl_s8(vld1_s8(w));
        const int16x8_t wb = vmovl_s8(vld1_s8(w + channels));
        const int16x8_t wc = vmovl_s8(vld1_s8(w + 2 * channels));
        const int16x8_t wd = vmovl_s8(vld1_s8(w + 3 * channels));

        /* 分量下标须为立即数。四条独立的乘加链共用相同的三次输入加载。 */
#define GRAPH_NEON_THREE(i, j, k)                                                                  \
    do {                                                                                           \
        const int16x8_t x = vmovl_s8(vld1_s8(src + (i) * plane));                                  \
        const int16x8_t y = vmovl_s8(vld1_s8(src + (j) * plane));                                  \
        const int16x8_t z = vmovl_s8(vld1_s8(src + (k) * plane));                                  \
        int16x8_t pa = vmulq_laneq_s16(x, wa, i);                                                  \
        int16x8_t pb = vmulq_laneq_s16(x, wb, i);                                                  \
        int16x8_t pc = vmulq_laneq_s16(x, wc, i);                                                  \
        int16x8_t pd = vmulq_laneq_s16(x, wd, i);                                                  \
                                                                                                   \
        pa = vmlaq_laneq_s16(pa, y, wa, j);                                                        \
        pb = vmlaq_laneq_s16(pb, y, wb, j);                                                        \
        pc = vmlaq_laneq_s16(pc, y, wc, j);                                                        \
        pd = vmlaq_laneq_s16(pd, y, wd, j);                                                        \
        graph_neon_widen(&a, vmlaq_laneq_s16(pa, z, wa, k));                                       \
        graph_neon_widen(&b, vmlaq_laneq_s16(pb, z, wb, k));                                       \
        graph_neon_widen(&c, vmlaq_laneq_s16(pc, z, wc, k));                                       \
        graph_neon_widen(&d, vmlaq_laneq_s16(pd, z, wd, k));                                       \
    } while (0)
        GRAPH_NEON_THREE(GRAPH_TAP_0, GRAPH_TAP_1, GRAPH_TAP_2);
        GRAPH_NEON_THREE(GRAPH_TAP_3, GRAPH_TAP_4, GRAPH_TAP_5);
#undef GRAPH_NEON_THREE

        /* 最后两个输入通道与上面六个通道互不重叠。 */
        const int16x8_t x = vmovl_s8(vld1_s8(src + GRAPH_TAP_6 * plane));
        const int16x8_t y = vmovl_s8(vld1_s8(src + GRAPH_TAP_7 * plane));
        const int16x8_t pa = vmulq_laneq_s16(x, wa, GRAPH_TAP_6);
        const int16x8_t pb = vmulq_laneq_s16(x, wb, GRAPH_TAP_6);
        const int16x8_t pc = vmulq_laneq_s16(x, wc, GRAPH_TAP_6);
        const int16x8_t pd = vmulq_laneq_s16(x, wd, GRAPH_TAP_6);

        graph_neon_widen(&a, vmlaq_laneq_s16(pa, y, wa, GRAPH_TAP_7));
        graph_neon_widen(&b, vmlaq_laneq_s16(pb, y, wb, GRAPH_TAP_7));
        graph_neon_widen(&c, vmlaq_laneq_s16(pc, y, wc, GRAPH_TAP_7));
        graph_neon_widen(&d, vmlaq_laneq_s16(pd, y, wd, GRAPH_TAP_7));
    }

    graph_neon_store(sums[0], &a);
    graph_neon_store(sums[1], &b);
    graph_neon_store(sums[2], &c);
    graph_neon_store(sums[3], &d);
}
#endif
