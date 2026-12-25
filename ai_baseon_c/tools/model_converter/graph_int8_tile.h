/**
 * @file graph_int8_tile.h
 * @brief Q28 深度卷积和横向步幅为 2 的卷积共用的行内分块。
 */
#ifndef AI4C_GRAPH_INT8_TILE_H_
#define AI4C_GRAPH_INT8_TILE_H_

#ifndef NN_GRAPH_USE_Q28_TILES
#define NN_GRAPH_USE_Q28_TILES 1
#endif
#if NN_GRAPH_USE_Q28_TILES != 0 && NN_GRAPH_USE_Q28_TILES != 1
#error "NN_GRAPH_USE_Q28_TILES must be 0 or 1"
#endif

#if NN_GRAPH_USE_Q28_TILES && !defined(__OPTIMIZE_SIZE__) && !defined(GRAPH_SCALAR_WINDOW) \
    && (!defined(NN_GRAPH_USE_WINDOW) || NN_GRAPH_USE_WINDOW)
#define GRAPH_USE_Q28_TILES 1

#if GRAPH_USE_RVV
/* 与普通卷积共用实际向量长度和步幅，避免把四列标量实现用于八列窗口。 */
#define graph_int8_tile graph_rvv_window
#else
#if GRAPH_USE_NEON
/* 两个有符号码乘积的和至多为 2 × 127²，先在半字内相加再扩宽。
 * 直接复用连续行，步幅为 2 时一次解交织得到相邻两列的八组输入。 */
static inline void graph_tile_neon_row(graph_neon_tile_t *tile, const int8_t *x,
                                     const int8_t *w, const graph_spatial_t *s)
{
    const int32_t last = s->kernel_width - 1;

    for (int32_t k = 0; k < last; k += 2) {
        int8x8_t a;
        int8x8_t b;

        if (s->stride_x == 2) {
            const int8x8x2_t pair = vld2_s8(x + k);

            a = pair.val[0];
            b = pair.val[1];
        } else {
            a = vld1_s8(x + k);
            b = vld1_s8(x + k + 1);
        }

        const int16x8_t first = vmull_s8(a, vdup_n_s8(w[k]));
        const int16x8_t both = vmlal_s8(first, b, vdup_n_s8(w[k + 1]));

        tile->low = vaddw_s16(tile->low, vget_low_s16(both));
        tile->high = vaddw_s16(tile->high, vget_high_s16(both));
    }

    /* 末项从前一列开始取奇数位，避免最后一次加载多读一个字节。 */
    const int8x8_t tail = s->stride_x == 2 ? vld2_s8(x + last - 1).val[1]
                                          : vld1_s8(x + last);
    const int16x8_t product = vmull_s8(tail, vdup_n_s8(w[last]));

    tile->low = vaddw_s16(tile->low, vget_low_s16(product));
    tile->high = vaddw_s16(tile->high, vget_high_s16(product));
}
#elif GRAPH_USE_ARM_DSP
/* 四个步幅为 2 的窗口分别从 0、2、4、6 开始。将偶数列直接符号扩展到
 * 两个半字交给 SMLAD，不在内存中构造 INT16 副本。 */
static inline void graph_tile_dsp_stride2(const int8_t *x, const int8_t *w,
                                        int32_t width, int32_t sums[4])
{
    if (width == 3) {
        const uint32_t code = (uint8_t)w[0] | ((uint32_t)(uint8_t)w[2] << 16);
        const int16x2_t even = __sxtb16((int8x4_t)code);

        for (int32_t lane = 0; lane < 4; lane++) {
            /* 最后一个窗口只剩三个字节，从第 5 列读取并丢弃低字节。 */
            const uint32_t data = lane == 3 ? graph_load_four(x + 5) >> 8
                                            : graph_load_four(x + 2 * lane);
            const int16x2_t pair = __sxtb16((int8x4_t)data);

            sums[lane] = __smlad(pair, even, sums[lane]) + x[2 * lane + 1] * w[1];
        }

        return;
    }

    const uint32_t weights = graph_load_four(w);
    const int16x2_t even = __sxtb16((int8x4_t)weights);
    const int16x2_t odd = __sxtb16((int8x4_t)(weights >> 8));

    for (int32_t lane = 0; lane < 4; lane++) {
        const uint32_t data = graph_load_four(x + 2 * lane);
        const int32_t a = __smlad(__sxtb16((int8x4_t)data), even, sums[lane]);
        const int32_t b = __smlad(__sxtb16((int8x4_t)(data >> 8)), odd, a);

        sums[lane] = b + x[2 * lane + 4] * w[4];
    }
}
#else
/* 普通 C 路径使用固定的三列或五列，便于编译器展开和向量化。 */
static inline void graph_tile_scalar_row(const int8_t *x, const int8_t *w,
                                        const graph_spatial_t *s, int32_t sums[GRAPH_TILE_WIDTH])
{
    for (int32_t lane = 0; lane < GRAPH_TILE_WIDTH; lane++) {
        const int8_t *p = x + lane * s->stride_x;
        int32_t sum = p[0] * w[0] + p[1] * w[1] + p[2] * w[2];

        if (s->kernel_width == 5) {
            sum += p[3] * w[3] + p[4] * w[4];
        }

        sums[lane] += sum;
    }
}
#endif

/* 调用方已验证横向的所有读取。纵向仍按真实膨胀率跳过补零行。
 * 先判断行号再构造地址，允许上边界为负和通道倍增。 */
static inline void graph_int8_tile(const graph_conv_t *cfg, const int8_t *input,
                                   const int8_t *weights, graph_window_t win, int32_t *sums)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t channels = cfg->inputs / cfg->groups;
    const int32_t plane = s->width * s->height;
    const int32_t kernel = s->kernel_height * s->kernel_width;
#if GRAPH_USE_NEON
    graph_neon_tile_t tile = {0};
#endif

    /* 深度卷积只执行一个输入平面。普通及分组降采样在寄存器中累加各平面。 */
    for (int32_t i = 0; i < channels; i++) {
        for (int32_t k = 0; k < s->kernel_height; k++) {
            const int32_t y = win.y + k * s->dilation_y;

            if ((uint32_t)y >= (uint32_t)s->height) {
                continue;
            }

            const int8_t *x = input + i * plane + y * s->width + win.x;
            const int8_t *w = weights + i * kernel + k * s->kernel_width;

#if GRAPH_USE_NEON
            graph_tile_neon_row(&tile, x, w, s);
#elif GRAPH_USE_ARM_DSP
            if (s->stride_x == 2) {
                graph_tile_dsp_stride2(x, w, s->kernel_width, sums);
            } else {
                graph_dsp_taps(x, w, s->kernel_width, sums);
            }
#else
            graph_tile_scalar_row(x, w, s, sums);
#endif
        }
    }

#if GRAPH_USE_NEON
    graph_neon_store(sums, &tile);
#endif
}
#endif
#endif
#endif
