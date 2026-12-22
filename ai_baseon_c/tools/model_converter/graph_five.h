/**
 * @file graph_five.h
 * @brief INT8 5×5 卷积，累加结果交给整数或浮点输出层。普通、分组和深度卷积共享单个输出通道的窗口。
 */
#ifndef AI4C_GRAPH_FIVE_H_
#define AI4C_GRAPH_FIVE_H_

#if !defined(__OPTIMIZE_SIZE__) && NN_GRAPH_USE_WINDOW == 2                                        \
    && (!defined(NN_GRAPH_USE_Q28_TILES) || NN_GRAPH_USE_Q28_TILES)                                \
    && (defined(GRAPH_NEON_WINDOWS)                                                                \
        || (GRAPH_USE_ARM_DSP && !GRAPH_LAYER_MIX && GRAPH_FIVE_STEP != 1))
#define GRAPH_USE_FIVE 1

#if !GRAPH_FIVE_ONLY || !defined(GRAPH_NEON_WINDOWS) || defined(GRAPH_FIVE_OUTPUT)
/* 混合图保留通用窗口。只有导出器证明整图卷积都匹配时，才省去逐层判断。 */
static inline int32_t graph_five_matches(const graph_spatial_t *s)
{
    const int32_t stride_two = s->stride_x == 2 && s->width >= 16;
#if defined(GRAPH_NEON_WINDOWS)
    const int32_t valid = stride_two || (s->stride_x == 1 && s->width >= 4);
#else
    /* DSP 只在完整四列上使用步长 2 的双半字乘加，避免重复计算短尾。 */
    const int32_t valid = stride_two && s->output_width % 4 == 0;
#endif

    return valid && (GRAPH_FIVE_STEP == 0 || GRAPH_FIVE_STEP == s->stride_x)
           && s->kernel_width == 5 && s->kernel_height == 5 && s->stride_x == s->stride_y
           && s->pad_x == 2 && s->pad_y == 2 && s->dilation_x == 1 && s->dilation_y == 1;
}
#endif

#if defined(GRAPH_NEON_WINDOWS)
typedef int32x4x2_t graph_five_sum_t;

typedef struct graph_five_lanes {
    int8x8_t a, b, c, d, e;
} graph_five_lanes_t;

/* 权重限制在 [-127,127]，两项乘积之和最多 32512。第三项起必须拓宽。 */
static inline graph_five_sum_t graph_five_mac(graph_five_sum_t acc, graph_five_lanes_t x,
                                              const int8_t *tap)
{
    const int16x8_t ab = vmlal_s8(vmull_s8(x.a, vdup_n_s8(tap[0])), x.b, vdup_n_s8(tap[1]));
    const int16x8_t cd = vmlal_s8(vmull_s8(x.c, vdup_n_s8(tap[2])), x.d, vdup_n_s8(tap[3]));
    const int16x8_t end = vmull_s8(x.e, vdup_n_s8(tap[4]));

    acc.val[0] = vaddw_s16(acc.val[0], vget_low_s16(ab));
    acc.val[1] = graph_addw_hi_s16(acc.val[1], ab);
    acc.val[0] = vaddw_s16(acc.val[0], vget_low_s16(cd));
    acc.val[1] = graph_addw_hi_s16(acc.val[1], cd);
    acc.val[0] = vaddw_s16(acc.val[0], vget_low_s16(end));
    acc.val[1] = graph_addw_hi_s16(acc.val[1], end);

    return acc;
}

#if GRAPH_FIVE_STEP != 1
/* 步长 2 时按奇偶位置解交织。最右块若只余 15 字节，向左借一个字节后丢弃。 */
static inline graph_five_sum_t graph_five_stride2(graph_five_sum_t acc, const int8_t *row,
                                                  const int8_t *tap, int32_t x, int32_t width)
{
    const int32_t n = width - x;
    const int8x8_t zero = vdup_n_s8(0);
    const int8x8x2_t mid = vld2_s8(n == 15 ? row - 1 : row);
    graph_five_lanes_t v;

    v.c = n == 15 ? mid.val[1] : mid.val[0];
    v.d = n == 15 ? vext_s8(mid.val[0], zero, 1) : mid.val[1];
    v.e = n >= 17 ? vld2_s8(row + 1).val[1] : vext_s8(v.c, zero, 1);

    if (x == 0) {
        v.a = vext_s8(zero, v.c, 7);
        v.b = vext_s8(zero, v.d, 7);
    } else {
        const int8x8x2_t left = vld2_s8(row - 2);

        v.a = left.val[0];
        v.b = left.val[1];
    }

    return graph_five_mac(acc, v, tap);
}
#endif

/* 行宽 4～7 时首尾各取四字节。重叠处是同一像素，按位或后高位自然补零。 */
static inline int8x8_t graph_five_short(const int8_t *row, int32_t width)
{
    uint32_t first, last;

    memcpy(&first, row, sizeof(first));
    memcpy(&last, row + (width - 4), sizeof(last));

    return vreinterpret_s8_u64(vcreate_u64(first | ((uint64_t)last << (8 * (width - 4)))));
}

/* 首尾两个向量覆盖十二个位置。中间三列在寄存器中滑动，禁止借用下一行补齐。 */
static inline graph_five_sum_t graph_five_row(graph_five_sum_t acc, const int8_t *row,
                                              const int8_t *tap, int32_t x, int32_t width)
{
    const int8x8_t zero = vdup_n_s8(0);
    const int32_t available = width - x;
    int8x8_t a, e;

    if (width < 8) {
        const int8x8_t mid = graph_five_short(row, width);

        a = vext_s8(zero, mid, 6);
        e = vext_s8(mid, zero, 2);
    } else {
        a = x >= 2 ? vld1_s8(row - 2) : x == 1 ? vext_s8(zero, vld1_s8(row - 1), 7)
                                                : vext_s8(zero, vld1_s8(row), 6);
        e = available >= 10 ? vld1_s8(row + 2)
                            : available == 9 ? vext_s8(vld1_s8(row + 1), zero, 1)
                                             : vext_s8(vld1_s8(row), zero, 2);
    }

    const int8x8_t tail = vext_s8(e, e, 4);
    const graph_five_lanes_t lanes = {
        a, vext_s8(a, tail, 1), vext_s8(a, tail, 2), vext_s8(a, tail, 3), e
    };

    return graph_five_mac(acc, lanes, tap);
}
#else
typedef struct graph_five_sum {
    int32_t val[4];
} graph_five_sum_t;

#if GRAPH_FIVE_STEP != 1
/* 四个窗口相隔两个字节。最后一列缺失的输入贡献严格为零。 */
static inline graph_five_sum_t graph_five_stride2(graph_five_sum_t acc, const int8_t *row,
                                                  const int8_t *tap, int32_t x, int32_t width)
{
    const int32_t n = width - x;
    const uint32_t w = graph_load_four(tap);
    const int16x2_t w02 = __sxtb16((int8x4_t)w);
    const int16x2_t w13 = graph_extend_odd(w);
    const uint32_t b = graph_load_four(row);
    const uint32_t a = x == 0 ? b << 16 : graph_load_four(row - 2);
    const uint32_t c = graph_load_four(row + 2);
    const uint32_t d = n == 7 ? graph_load_four(row + 3) >> 8 : graph_load_four(row + 4);

    acc.val[0] = __smlad(w02, __sxtb16((int8x4_t)a), acc.val[0]);
    acc.val[1] = __smlad(w02, __sxtb16((int8x4_t)b), acc.val[1]);
    acc.val[2] = __smlad(w02, __sxtb16((int8x4_t)c), acc.val[2]);
    acc.val[3] = __smlad(w02, __sxtb16((int8x4_t)d), acc.val[3]);

    acc.val[0] = __smlad(w13, graph_extend_odd(a), acc.val[0]) + row[2] * tap[4];
    acc.val[1] = __smlad(w13, graph_extend_odd(b), acc.val[1]) + row[4] * tap[4];
    acc.val[2] = __smlad(w13, graph_extend_odd(c), acc.val[2]) + row[6] * tap[4];
    acc.val[3] = __smlad(w13, graph_extend_odd(d), acc.val[3]) + (n > 8 ? row[8] * tap[4] : 0);

    return acc;
}
#endif

#endif

/* 首通道由上层按分组定位。短尾向左回移到最后一个完整窗口，只提交新列。 */
static inline int32_t graph_five_scan(const graph_conv_t *cfg, const int8_t *input,
                                      const int8_t *weights, graph_window_t win, int32_t *sums)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t channels = cfg->inputs / cfg->groups;
    const int32_t first = win.y < 0 ? -win.y : 0;
    const int32_t last = s->height - win.y < 5 ? s->height - win.y : 5;
#if defined(GRAPH_NEON_WINDOWS)
    const int32_t step = GRAPH_FIVE_STEP ? GRAPH_FIVE_STEP : s->stride_x;
#else
    const int32_t step = 2;
#endif
    const int32_t tiles = s->output_width - GRAPH_TILE_WIDTH;
    const int32_t limit = tiles > 0 ? tiles * step : 0;
    const int32_t x = win.x + 2 < limit ? win.x + 2 : limit;
    const int32_t skip = (win.x + 2 - x) / step;
    const int32_t count = win.outputs < GRAPH_TILE_WIDTH ? win.outputs : GRAPH_TILE_WIDTH;
    graph_five_sum_t acc = {0};

    for (int32_t ic = 0; ic < channels; ic++) {
        const int8_t *plane = input + (size_t)ic * s->height * s->width;

        /* 限制重复生成的边界选择，减轻分组卷积的寄存器压力。 */
#if (defined(GRAPH_NEON_WINDOWS) || defined(GRAPH_FIVE_GROUPS)) && defined(__GNUC__)               \
    && __GNUC__ >= 8 && !defined(__clang__)
#pragma GCC unroll 1
#endif
        for (int32_t k = first; k < last; k++) {
            const int8_t *row = plane + (win.y + k) * s->width + x;
            const int8_t *tap = weights + ic * 25 + k * 5;

#if !defined(GRAPH_NEON_WINDOWS)
            acc = graph_five_stride2(acc, row, tap, x, s->width);
#elif GRAPH_FIVE_STEP == 1
            acc = graph_five_row(acc, row, tap, x, s->width);
#else
            if (step == 2) {
                acc = graph_five_stride2(acc, row, tap, x, s->width);
            } else {
                acc = graph_five_row(acc, row, tap, x, s->width);
            }

#endif
        }
    }

    if (count == GRAPH_TILE_WIDTH) {
        memcpy(sums, &acc, GRAPH_TILE_WIDTH * sizeof(int32_t));
    } else {
        memcpy(sums, (const uint8_t *)&acc + skip * sizeof(int32_t), count * sizeof(int32_t));
    }

    return count;
}
#endif
#endif
