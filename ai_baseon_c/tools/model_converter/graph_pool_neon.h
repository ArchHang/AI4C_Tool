/**
 * @file graph_pool_neon.h
 * @brief AArch64 上每组并行八个卷积位置，池化后保留四个 INT32。
 * @details 一维卷积跨输出通道复用输入。二维卷积在同一通道内复用相邻两行。
 */
#ifndef AI4C_GRAPH_POOL_NEON_H_
#define AI4C_GRAPH_POOL_NEON_H_

typedef struct graph_pool_lanes {
    int32x4_t left;  /*!< 窗口的前四列。 */
    int32x4_t right; /*!< 窗口的后四列。 */
} graph_pool_lanes_t;

/**
 * @brief 用同一系数更新两个互不依赖的累加器。
 * @param[in,out] sums 八个原始点积。
 * @param[in] x 符号扩展后的八个输入。
 * @param[in] w 有符号权重，静态下标允许编译器直接选择向量中的半字。
 */
static inline void graph_pool_mac(graph_pool_lanes_t *sums, int16x8_t x, int16_t w)
{
    sums->left = vmlal_n_s16(sums->left, vget_low_s16(x), w);
    sums->right = vmlal_high_n_s16(sums->right, x, w);
}

/**
 * @brief 成对归约相邻列。负斜率 BN 会反转大小关系。
 * @param[in] sums 八个原始点积。
 * @param[in] reverse 非零时选择较小的点积。
 * @return 按列递增排列的四个池化结果。
 */
static inline int32x4_t graph_pool_reduce(graph_pool_lanes_t sums, int32_t reverse)
{
    return reverse ? vpminq_s32(sums.left, sums.right) : vpmaxq_s32(sums.left, sums.right);
}

#if GRAPH_POOL_PH == 2
/**
 * @brief 将两个卷积行的共同输入只读一次，每通道读取十二个水平窗口。
 * @param[in] input 当前 4×10 输入块左上角。
 * @param[in] weights 当前输出通道的 3×3 权重，按输入通道排列。
 * @param[in] reverse 启用反向池化时为非零。
 * @return 两行八列归约得到的四个点积。
 */
static inline int32x4_t graph_pool_square(const int8_t *input, const int8_t *weights,
                                          int32_t reverse)
{
    graph_pool_lanes_t top = {vdupq_n_s32(0), vdupq_n_s32(0)};
    graph_pool_lanes_t bottom = top;

    for (int32_t i = 0; i < GRAPH_POOL_INPUTS; ++i) {
        const int8_t *p = input + i * GRAPH_POOL_HEIGHT * GRAPH_POOL_WIDTH;
        const int8_t *k = weights + i * 9;
        const int16x8_t first = vmovl_s8(vld1_s8(k));
        const int16x8_t last = vmovl_s8(vld1_s8(k + 1));

        /* 分别从九个系数的首、尾取八个，第三行对应 last 的第 5 到 7 号元素。 */
        for (int32_t j = 0; j < 3; ++j) {
            const int16x8_t x0 = vmovl_s8(vld1_s8(p + j));
            const int16x8_t x1 = vmovl_s8(vld1_s8(p + j + GRAPH_POOL_WIDTH));
            const int16x8_t x2 = vmovl_s8(vld1_s8(p + j + 2 * GRAPH_POOL_WIDTH));
            const int16x8_t x3 = vmovl_s8(vld1_s8(p + j + 3 * GRAPH_POOL_WIDTH));

            graph_pool_mac(&top, x0, first[j]);
            graph_pool_mac(&bottom, x1, first[j]);
            graph_pool_mac(&top, x1, first[j + 3]);
            graph_pool_mac(&bottom, x2, first[j + 3]);
            graph_pool_mac(&top, x2, last[j + 5]);
            graph_pool_mac(&bottom, x3, last[j + 5]);
        }
    }

    if (reverse) {
        top.left = vminq_s32(top.left, bottom.left);
        top.right = vminq_s32(top.right, bottom.right);
    } else {
        top.left = vmaxq_s32(top.left, bottom.left);
        top.right = vmaxq_s32(top.right, bottom.right);
    }

    return graph_pool_reduce(top, reverse);
}
#else
/**
 * @brief 自适应暂存逐通道提交，单独计算一行的四个池化值。
 * @param[in] cfg 卷积形状。
 * @param[in] input 当前窗口左端。
 * @param[in] weights 当前输出通道的全部权重。
 * @param[in] reverse 非零时反向池化。
 * @return 水平池化后的四个整数。
 */
static inline int32x4_t graph_pool_horizontal(const graph_conv_t *cfg, const int8_t *input,
                                              const int8_t *weights, int32_t reverse)
{
    graph_pool_lanes_t sums = {vdupq_n_s32(0), vdupq_n_s32(0)};

    for (int32_t c = 0; c < cfg->inputs; ++c) {
        const int8_t *x = input + c * cfg->spatial.width;
        const int8_t *w = weights + c * GRAPH_POOL_KW;
        int8x8_t codes;

        /* 权重向量不能越过本通道。末尾从最后八字节旋转到有效起点。 */
        if ((cfg->inputs - c) * GRAPH_POOL_KW >= 8) {
            codes = vld1_s8(w);
        } else {
            const int8x8_t last = vld1_s8(weights + cfg->inputs * GRAPH_POOL_KW - 8);

            codes = vext_s8(last, last, 8 - GRAPH_POOL_KW);
#if GRAPH_POOL_KW == 3
            if (c == cfg->inputs - 2) {
                codes = vext_s8(last, last, 2);
            }
#endif
        }

        const int16x8_t taps = vmovl_s8(codes);

        for (int32_t j = 0; j < GRAPH_POOL_KW; ++j) {
            graph_pool_mac(&sums, vmovl_s8(vld1_s8(x + j)), taps[j]);
        }
    }

    return graph_pool_reduce(sums, reverse);
}

/**
 * @brief 精确写入四个等宽点积。三字节格式加 2^23 并剔除每个字的最高字节。
 * @param[out] out 至少可写 4 × bytes 字节，允许非对齐。
 * @param[in] values 四个已通过定界检查的池化结果。
 * @param[in] bytes 每个结果占 3 或 4 字节。
 */
static inline void graph_pool_store4(int8_t *out, int32x4_t values, int32_t bytes)
{
    if (bytes == 4) {
        memcpy(out, &values, sizeof(values));
        return;
    }

    /* 在低 24 位内翻转符号位，等价于加偏移后截取低三字节。 */
    static const uint8_t order[16] = {0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0};
    const uint32x4_t bits = veorq_u32(vreinterpretq_u32_s32(values), vdupq_n_u32(0x800000));
    const uint8x16_t record = vqtbl1q_u8(vreinterpretq_u8_u32(bits), vld1q_u8(order));

    memcpy(out, &record, 12);
}

/**
 * @brief 两个连续输出通道共享一次输入加载与符号扩展，分别维护原始极值。
 * @param[in] cfg 单组一维卷积，每通道至少八个权重。
 * @param[in] input 输入张量。
 * @param[in] weights 两个连续输出通道的权重。
 * @param[out] dst 按原通道顺序写入两段等长平面。
 * @param[in,out] pair 读入池化方向和记录宽度，返回两个通道各自的极值。
 */
static void graph_pool_duet(const graph_conv_t *cfg, const int8_t *input,
                            const int8_t *weights, int8_t *dst, graph_pool_duet_t *pair)
{
    const int32_t columns = cfg->spatial.output_width / 2;
    const int32_t terms = cfg->inputs * GRAPH_POOL_KW;
    int32x4_t lo0 = vdupq_n_s32(INT32_MAX);
    int32x4_t lo1 = lo0;
    int32x4_t hi0 = vdupq_n_s32(INT32_MIN);
    int32x4_t hi1 = hi0;

    for (int32_t n = 0; n < columns; n += 4) {
        const int32_t x = n + 4 <= columns ? n : columns - 4;
        graph_pool_lanes_t left = {vdupq_n_s32(0), vdupq_n_s32(0)};
        graph_pool_lanes_t right = left;

        for (int32_t i = 0; i < cfg->inputs; ++i) {
            const int8_t *p = input + 2 * x + i * cfg->spatial.width;
            const int8_t *w = weights + i * GRAPH_POOL_KW;
            const int16x8_t u = vmovl_s8(vld1_s8(w));
            const int16x8_t v = vmovl_s8(vld1_s8(w + terms + GRAPH_POOL_KW - 8));

            /* 一左一右对齐。最后一次读取止于第二个输出通道的最后一个权重。 */
            for (int32_t j = 0; j < GRAPH_POOL_KW; ++j) {
                const int16x8_t r = vmovl_s8(vld1_s8(p + j));

                graph_pool_mac(&left, r, u[j]);
                graph_pool_mac(&right, r, v[8 - GRAPH_POOL_KW + j]);
            }
        }

        const int32x4_t first = graph_pool_reduce(left, pair->reverse[0]);
        const int32x4_t second = graph_pool_reduce(right, pair->reverse[1]);

        lo0 = vminq_s32(lo0, first);
        hi0 = vmaxq_s32(hi0, first);
        lo1 = vminq_s32(lo1, second);
        hi1 = vmaxq_s32(hi1, second);
        graph_pool_store4(dst + x * pair->bytes, first, pair->bytes);
        graph_pool_store4(dst + (columns + x) * pair->bytes, second, pair->bytes);
    }

    /* 空间循环只更新向量极值，出循环后才跨通道内的各列归约。 */
    pair->range[0].low = vminvq_s32(lo0);
    pair->range[0].high = vmaxvq_s32(hi0);
    pair->range[1].low = vminvq_s32(lo1);
    pair->range[1].high = vmaxvq_s32(hi1);
}
#endif
#endif
