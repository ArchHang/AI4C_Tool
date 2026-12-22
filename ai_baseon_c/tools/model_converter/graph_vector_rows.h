/**
 * @file graph_vector_rows.h
 * @brief 计算连续八列。3×3 和 5×5 在寄存器中补零，1×1 直接读取输入。
 * 导出器验证固定行宽，混合图由调用方逐层检查。
 */
#ifndef AI4C_GRAPH_VECTOR_ROWS_H_
#define AI4C_GRAPH_VECTOR_ROWS_H_

#if defined(GRAPH_FIVE_POOL)
#if defined(GRAPH_USE_FIVE) && defined(GRAPH_NEON_WINDOWS)
#define GRAPH_USE_FIVE_POOL 1
#endif
#elif defined(GRAPH_NEON_STRIPS)
#if defined(GRAPH_NEON_WINDOWS)                                                                    \
    && (!defined(NN_GRAPH_USE_WINDOW) || NN_GRAPH_USE_WINDOW == 2)                                 \
    && (!defined(NN_GRAPH_USE_Q28_TILES) || NN_GRAPH_USE_Q28_TILES)
#define GRAPH_USE_NEON_STRIPS 1
#endif
#elif ((GRAPH_USE_NEON && (defined(GRAPH_VECTOR_ROWS) || defined(GRAPH_NEON_FAST)))                \
     || (GRAPH_USE_RVV && defined(GRAPH_VECTOR_ROWS)))                                             \
    && (!defined(GRAPH_NEON_SEPARABLE_ROWS) || defined(GRAPH_NEON_WINDOWS))                        \
    && !defined(__OPTIMIZE_SIZE__) && (!defined(NN_GRAPH_USE_WINDOW) || NN_GRAPH_USE_WINDOW == 2)  \
    && !defined(NN_GRAPH_POOL3_LAYER) && !defined(NN_GRAPH_PLAIN_LAYER)                            \
    && !defined(NN_GRAPH_DSP_LAYER)
#define GRAPH_USE_VECTOR_ROWS 1
#endif

#if defined(GRAPH_USE_VECTOR_ROWS) || defined(GRAPH_USE_NEON_STRIPS)
typedef char graph_vector_requires_eight_columns_t[GRAPH_TILE_WIDTH == 8 ? 1 : -1];

#if defined(GRAPH_NEON_WINDOWS)
/* 一次算出八个相邻的 3×3 点积。只在行边界拼零，禁止跨行读取或借用填充区。 */
static inline int32x4x2_t graph_neon_row3(int32x4x2_t acc, const int8_t *row, int32_t x,
                                         int32_t width, int16x4_t tap)
{
    const int8x8_t mid = vld1_s8(row);
    const int16x8_t b = vmovl_s8(mid);
    int16x8_t a, c;

    /* 恰好整行时，扩展一次再拼接左右零。宽行的内部块还要读相邻的真实像素。 */
    if (width == 8) {
        const int16x8_t zero = vdupq_n_s16(0);

        a = vextq_s16(zero, b, 7);
        c = vextq_s16(b, zero, 1);
    } else {
        const int8x8_t zero = vdup_n_s8(0);

        a = vmovl_s8(x ? vld1_s8(row - 1) : vext_s8(zero, mid, 7));
        c = vmovl_s8(width - x > 8 ? vld1_s8(row + 1) : vext_s8(mid, zero, 1));
    }

    acc.val[0] = vmlal_lane_s16(acc.val[0], vget_low_s16(a), tap, 0);
    acc.val[1] = graph_mlal_hi_lane_s16(acc.val[1], a, tap, 0);
    acc.val[0] = vmlal_lane_s16(acc.val[0], vget_low_s16(b), tap, 1);
    acc.val[1] = graph_mlal_hi_lane_s16(acc.val[1], b, tap, 1);
    acc.val[0] = vmlal_lane_s16(acc.val[0], vget_low_s16(c), tap, 2);
    acc.val[1] = graph_mlal_hi_lane_s16(acc.val[1], c, tap, 2);

    return acc;
}

/* 核的首八字节和末八字节均在权重内。中间行始终有效，只读取存在的相邻行。 */
static inline int32x4x2_t graph_neon_taps3(int32x4x2_t acc, const int8_t *row,
                                           const int8_t *kernel, int32_t y, int32_t height,
                                           int32_t x, int32_t width)
{
    const int16x8_t head = vmovl_s8(vld1_s8(kernel));

    if (y > 0) {
        acc = graph_neon_row3(acc, row - width, x, width, vget_low_s16(head));
    }

    acc = graph_neon_row3(acc, row, x, width, vget_low_s16(vextq_s16(head, head, 3)));
    if (y + 1 < height) {
        const int16x8_t tail = vmovl_s8(vld1_s8(kernel + 1));

        acc = graph_neon_row3(acc, row + width, x, width, vget_low_s16(vextq_s16(tail, tail, 5)));
    }

    return acc;
}
#endif
#endif

#if defined(GRAPH_USE_NEON_STRIPS)
/* 每组的输入首通道已经由调用方定位。不同通道累加到相同的八个输出像素。 */
static inline void graph_neon_strip8(const graph_conv_t *cfg, const int8_t *input,
                                     const int8_t *weights, graph_window_t win, int32_t *sums)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t channels = cfg->inputs / cfg->groups;
    const int32_t x = win.x + 1;
    const int32_t y = win.y + 1;
    int32x4x2_t acc = {0};

    for (int32_t ic = 0; ic < channels; ic++) {
        const int8_t *row = input + (ic * s->height + y) * s->width + x;

        acc = graph_neon_taps3(acc, row, weights + ic * 9, y, s->height, x, s->width);
    }

    vst1q_s32(sums, acc.val[0]);
    vst1q_s32(sums + 4, acc.val[1]);
}
#endif

#if (defined(GRAPH_NEON_A64) && defined(GRAPH_USE_VECTOR_ROWS)) || defined(GRAPH_USE_FIVE_POOL)
#if GRAPH_Q28_POOL && NN_GRAPH_DUAL_ROW
#define GRAPH_NEON_POOL_PAIR 1
typedef struct graph_neon_pair {
    int32x4x2_t first;
    int32x4x2_t second;
} graph_neon_pair_t;

#if defined(GRAPH_NEON_SEPARABLE_ROWS)
/* 可分离块既有 3×3 输入层，又有 1×1 投影层。投影逐行处理，限制寄存器占用。 */
static inline graph_neon_pair_t graph_neon_two_rows(const graph_conv_t *cfg, const int8_t *input,
                                                    const int8_t *weights, int32_t y)
{
    const int32_t height = cfg->spatial.height;
    const int32_t taps = cfg->spatial.kernel_width == 1 ? 1 : 9;
    const int8_t *next = weights + cfg->inputs * taps;
    graph_neon_pair_t acc = {0};

#if defined(__GNUC__) && __GNUC__ >= 8 && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int32_t ic = 0; ic < cfg->inputs; ic++) {
        const int8_t *row = input + (ic * height + y) * 8;

        if (taps == 1) {
            const int16x8_t x = vmovl_s8(vld1_s8(row));
            const int16x4_t low = vget_low_s16(x);

            acc.first.val[0] = vmlal_n_s16(acc.first.val[0], low, weights[ic]);
            acc.first.val[1] = vmlal_high_n_s16(acc.first.val[1], x, weights[ic]);
            acc.second.val[0] = vmlal_n_s16(acc.second.val[0], low, next[ic]);
            acc.second.val[1] = vmlal_high_n_s16(acc.second.val[1], x, next[ic]);
        } else {
            acc.first = graph_neon_taps3(acc.first, row, weights + ic * 9, y, height, 0, 8);
            acc.second = graph_neon_taps3(acc.second, row, next + ic * 9, y, height, 0, 8);
        }
    }

    return acc;
}
#endif

/* AArch32 先在各半向量内两两归约，再拼回四个相邻池化结果。
 * BN 比例为负时用最小点积，保持反量化后的最大值语义。 */
static inline int32x4_t graph_neon_pool8(int32x4x2_t a, int32x4x2_t b, int32_t reverse)
{
    if (reverse) {
        const int32x4_t x = vminq_s32(a.val[0], b.val[0]);
        const int32x4_t y = vminq_s32(a.val[1], b.val[1]);

#if defined(GRAPH_NEON_A64)
        return vpminq_s32(x, y);
#else
        return vcombine_s32(vpmin_s32(vget_low_s32(x), vget_high_s32(x)),
                            vpmin_s32(vget_low_s32(y), vget_high_s32(y)));
#endif
    }

    const int32x4_t x = vmaxq_s32(a.val[0], b.val[0]);
    const int32x4_t y = vmaxq_s32(a.val[1], b.val[1]);

#if defined(GRAPH_NEON_A64)
    return vpmaxq_s32(x, y);
#else
    return vcombine_s32(vpmax_s32(vget_low_s32(x), vget_high_s32(x)),
                        vpmax_s32(vget_low_s32(y), vget_high_s32(y)));
#endif
}

/* 同时生成两个输出平面中的两行，归约成各四个池化值。普通 3×3 路径复用
 * 相邻两行的权重与中间输入行。调用方保证 y 和 y + 1 都在图像内。 */
static inline int32x4x2_t graph_neon_pool_block(const graph_conv_t *cfg, const int8_t *input,
                                                const int8_t *weights, int32_t y,
                                                int32_t rev0, int32_t rev1)
{
#if defined(GRAPH_NEON_SEPARABLE_ROWS)
    const graph_neon_pair_t a = graph_neon_two_rows(cfg, input, weights, y);
    const graph_neon_pair_t b = graph_neon_two_rows(cfg, input, weights, y + 1);
#elif defined(GRAPH_USE_FIVE_POOL)
    const int32_t height = cfg->spatial.height;
    const int8_t *next = weights + cfg->inputs * 25;
    graph_neon_pair_t a = {0};
    graph_neon_pair_t b = {0};

    /* 上下输出相差一个核行，相邻通道共用输入。先定位有效行，再访问对应权重。 */
    for (int32_t ic = 0; ic < cfg->inputs; ic++) {
        const int8_t *plane = input + ic * height * 8;

        for (int32_t k = 0; k < 6; k++) {
            const int32_t iy = y + k - 2;

            if (iy < 0 || iy >= height) {
                continue;
            }

            const int8_t *row = plane + iy * 8;
            const int32_t index = ic * 25 + k * 5;

            if (k < 5) {
                a.first = graph_five_row(a.first, row, weights + index, 0, 8);
                a.second = graph_five_row(a.second, row, next + index, 0, 8);
            }

            if (k > 0) {
                b.first = graph_five_row(b.first, row, weights + (index - 5), 0, 8);
                b.second = graph_five_row(b.second, row, next + (index - 5), 0, 8);
            }
        }
    }

#else
    const int32_t height = cfg->spatial.height;
    const int8_t *next = weights + cfg->inputs * 9;
    graph_neon_pair_t a = {0};
    graph_neon_pair_t b = {0};

    /* 八个向量累加器已能交错执行。继续展开会增加寄存器压力。 */
#if defined(__GNUC__) && __GNUC__ >= 8 && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int32_t ic = 0; ic < cfg->inputs; ic++) {
        const int8_t *row = input + (ic * height + y) * 8;
        const int8_t *first = weights + ic * 9;
        const int8_t *second = next + ic * 9;

        a.first = graph_neon_taps3(a.first, row, first, y, height, 0, 8);
        a.second = graph_neon_taps3(a.second, row, second, y, height, 0, 8);
        b.first = graph_neon_taps3(b.first, row + 8, first, y + 1, height, 0, 8);
        b.second = graph_neon_taps3(b.second, row + 8, second, y + 1, height, 0, 8);
    }

#endif
    const int32x4x2_t sums = {{graph_neon_pool8(a.first, b.first, rev0),
                               graph_neon_pool8(a.second, b.second, rev1)}};

    return sums;
}
#endif
#endif

#if defined(GRAPH_USE_VECTOR_ROWS)
/* 一个向量的各个元素对应不同输出列，不做水平归约。输入只读取有效行。
 * 先扩展到 16 位再乘加到 32 位，累加上限与标量路径相同。 */
static inline void graph_eight_columns(const graph_conv_t *cfg, const int8_t *input,
                                       const int8_t *weights, int32_t top, int32_t sums[8])
{
    const int32_t height = cfg->spatial.height;
#if defined(GRAPH_NEON_WINDOWS)
    const int32_t inputs = cfg->groups == 1 ? cfg->inputs : 1;
    int32x4x2_t acc = {{vdupq_n_s32(0), vdupq_n_s32(0)}};

#if defined(GRAPH_NEON_SEPARABLE_ROWS)
    /* 可分离块的末层用一个权重乘整行，不使用左右移位。 */
    if (cfg->spatial.kernel_width == 1) {
        for (int32_t ic = 0; ic < inputs; ic++) {
            const int16x8_t row = vmovl_s8(vld1_s8(input + (ic * height + top) * 8));

            acc.val[0] = vmlal_n_s16(acc.val[0], vget_low_s16(row), weights[ic]);
            acc.val[1] = graph_mlal_hi_n_s16(acc.val[1], row, weights[ic]);
        }

        vst1q_s32(sums, acc.val[0]);
        vst1q_s32(sums + 4, acc.val[1]);
        return;
    }

#endif
    for (int32_t ic = 0; ic < inputs; ic++) {
        const int8_t *mid = input + (ic * height + top + 1) * 8;

        acc = graph_neon_taps3(acc, mid, weights + ic * 9, top + 1, height, 0, 8);
    }

    vst1q_s32(sums, acc.val[0]);
    vst1q_s32(sums + 4, acc.val[1]);
#else
    const int32_t begin = top < 0 ? 1 : 0;
    const int32_t end = top + 3 > height ? 2 : 3;

#if GRAPH_USE_NEON
    const int16x8_t zero = vdupq_n_s16(0);
    int32x4_t low = vdupq_n_s32(0);
    int32x4_t high = vdupq_n_s32(0);

    for (int32_t ic = 0; ic < cfg->inputs; ic++) {
        for (int32_t y = begin; y < end; y++) {
            const int8_t *row = input + (ic * height + top + y) * 8;
            const int8_t *kernel = weights + ic * 9 + y * 3;
            const int16x8_t mid = vmovl_s8(vld1_s8(row));
            const int16x8_t left = vextq_s16(zero, mid, 7);
            const int16x8_t right = vextq_s16(mid, zero, 1);

            low = vmlal_n_s16(low, vget_low_s16(left), kernel[0]);
            high = vmlal_n_s16(high, vget_high_s16(left), kernel[0]);
            low = vmlal_n_s16(low, vget_low_s16(mid), kernel[1]);
            high = vmlal_n_s16(high, vget_high_s16(mid), kernel[1]);
            low = vmlal_n_s16(low, vget_low_s16(right), kernel[2]);
            high = vmlal_n_s16(high, vget_high_s16(right), kernel[2]);
        }
    }

    vst1q_s32(sums, low);
    vst1q_s32(sums + 4, high);
#else
    size_t pos = 0u;

    /* Zve32x 的向量可能装不下一整行。只有平面边界补零，块边界取真实相邻列。 */
    while (pos < 8u) {
        const size_t vl = __riscv_vsetvl_e8m1(8u - pos);
        vint32m4_t sum = __riscv_vmv_v_x_i32m4(0, vl);

        for (int32_t ic = 0; ic < cfg->inputs; ic++) {
            for (int32_t y = begin; y < end; y++) {
                const int8_t *row = input + (ic * height + top + y) * 8;
                const int8_t *kernel = weights + ic * 9 + y * 3;
                const int8_t first = pos == 0u ? 0 : row[pos - 1u];
                const int8_t last = pos + vl == 8u ? 0 : row[pos + vl];
                const vint8m1_t mid = __riscv_vle8_v_i8m1(row + pos, vl);
                const vint8m1_t left = __riscv_vslide1up_vx_i8m1(mid, first, vl);
                const vint8m1_t right = __riscv_vslide1down_vx_i8m1(mid, last, vl);

                sum =
                    __riscv_vwmacc_vx_i32m4(sum, kernel[0], __riscv_vsext_vf2_i16m2(left, vl), vl);
                sum = __riscv_vwmacc_vx_i32m4(sum, kernel[1], __riscv_vsext_vf2_i16m2(mid, vl), vl);
                sum =
                    __riscv_vwmacc_vx_i32m4(sum, kernel[2], __riscv_vsext_vf2_i16m2(right, vl), vl);
            }
        }

        __riscv_vse32_v_i32m4(sums + pos, sum, vl);
        pos += vl;
    }
#endif
#endif
}
#endif
#endif
