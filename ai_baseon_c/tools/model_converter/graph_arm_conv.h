/**
 * @file graph_arm_conv.h
 * @brief 通用图的 Arm 连续窗口。布局保持 NCHW，不需要额外对齐或工作区。
 * 调用者检查列范围，支持补零的窗口另行判断两端。量化范围保证每个部分和可表示。
 */
#ifndef AI4C_GRAPH_ARM_CONV_H_
#define AI4C_GRAPH_ARM_CONV_H_

#if GRAPH_CONV && !defined(__OPTIMIZE_SIZE__)
#ifndef NN_GRAPH_USE_WINDOW
#define NN_GRAPH_USE_WINDOW 2
#endif
#if NN_GRAPH_USE_WINDOW < 0 || NN_GRAPH_USE_WINDOW > 2
#error "NN_GRAPH_USE_WINDOW must be 0, 1 or 2"
#endif

/* GRAPH_PADDED_THREE */
/* 导出器验证动态 INT8 图，编译器确认处理器与指令集。M4 和 M7 都可能声明
 * Armv7E-M，不能仅凭 DSP 或 FPU 判定内核。关闭此开关可在同一份代码上对照。 */
#ifndef NN_GRAPH_M4_DYNAMIC
#define NN_GRAPH_M4_DYNAMIC 1
#endif
#if NN_GRAPH_M4_DYNAMIC != 0 && NN_GRAPH_M4_DYNAMIC != 1
#error "NN_GRAPH_M4_DYNAMIC must be 0 or 1"
#endif
#if defined(GRAPH_M4_CANDIDATE) && NN_GRAPH_M4_DYNAMIC && GRAPH_USE_ARM_DSP                        \
    && NN_GRAPH_M_CORE == 4 && defined(__ARM_ARCH_7EM__) && defined(__GNUC__) && __GNUC__ >= 8     \
    && !defined(__clang__) && defined(__OPTIMIZE__)
#define GRAPH_M4_DYNAMIC 1
#endif
#if defined(GRAPH_COMPACT_POOL_ROWS) || (defined(GRAPH_M4_DYNAMIC) && defined(GRAPH_M4_INLINE_ROWS))
#define GRAPH_REGULAR_ROWS 1
#endif

/* GCC 需要把窗口循环内联到扫描处，才可消去窄平面合并池化时的中间读写。
 * 标量内核也可复用此调度。显式选层、选窗口时遵循工程配置。 */
#if (defined(GRAPH_REGULAR_ROWS) || (defined(GRAPH_SEPARABLE_ROWS) && GRAPH_USE_ARM_DSP))          \
    && (!defined(GRAPH_SEPARABLE_ROWS) || !defined(GRAPH_Q28_STATIC) || !GRAPH_Q28_STATIC          \
        || NN_GRAPH_M_CORE == 4)                                                                   \
    && NN_GRAPH_USE_WINDOW == 2 && !GRAPH_LAYER_MIX                                                \
    && (defined(__ARM_ARCH_7EM__) || (defined(__ARM_ARCH_7M__) && NN_GRAPH_M_CORE != 0))           \
    && defined(__GNUC__) && !defined(__clang__) && defined(__OPTIMIZE__)                           \
    && !defined(NN_GRAPH_POOL3_LAYER) && (!defined(NN_GRAPH_INLINE_Q28) || NN_GRAPH_INLINE_Q28)    \
    && (!defined(NN_FORCE_PORTABLE) || !NN_FORCE_PORTABLE)                                         \
    && (!defined(NN_FORCE_SCALAR) || !NN_FORCE_SCALAR)
#define GRAPH_INLINE_POOL_ROWS 1
#endif

#if defined(GRAPH_INLINE_POOL_ROWS)                                                                \
    || (GRAPH_PADDED_THREE && NN_GRAPH_USE_WINDOW && GRAPH_ARM_ALLOWED                             \
        && (GRAPH_PACK_REFERENCE || (defined(__ARM_ARCH_PROFILE) && __ARM_ARCH_PROFILE == 'M')))
#define GRAPH_ROW3_WINDOW 1
typedef char graph_row_requires_four_columns_t[GRAPH_TILE_WIDTH == 4 ? 1 : -1];

/* 同一张图可以含有不同核宽。只有窄平面的 3×3 卷积允许跨过左右边缘。 */
static inline int32_t graph_row3_allowed(const graph_spatial_t *s)
{
    return s->kernel_height == 3 && s->kernel_width == 3 && s->pad_x == 1 && s->width >= 4
           && s->width <= 9;
}

/* 四个输出共享六个输入。调用方保证中间四项在行内，仅两端可能需要补零。
 * 先算中心下标再形成指针，左边界不会产生指向数组之前的临时指针。 */
static inline void graph_row3_mac(const graph_code_t *row, const graph_code_t *weights,
                                  int32_t center, int32_t width, graph_acc_t sums[4])
{
    const graph_code_t *mid = row + center;
    const int32_t left = center == 0 ? 0 : mid[-1];
    const int32_t right = width - center == 4 ? 0 : mid[4];

#if GRAPH_INT16 && GRAPH_USE_ARM_DSP
    /* 两个半字配对后直接长累加，保留满量程下超过 INT32 的部分和。 */
    const int16x2_t first = graph_load_pair(mid);
    const int16x2_t last = graph_load_pair(mid + 2);
    const int16x2_t a = graph_load_pair(weights);
    const int16x2_t b = graph_load_pair(weights + 1);

    sums[0] = __smlald(first, b, sums[0]) + left * weights[0];
    sums[1] = __smlald(first, a, sums[1]) + (int32_t)mid[2] * weights[2];
    sums[2] = __smlald(last, b, sums[2]) + (int32_t)mid[1] * weights[0];
    sums[3] = __smlald(last, a, sums[3]) + right * weights[2];
#elif defined(GRAPH_M4_DYNAMIC) && defined(GRAPH_M4_ROW_MAC) && NN_GRAPH_USE_WINDOW == 2           \
    && !GRAPH_LAYER_MIX && !defined(GRAPH_SEPARABLE_ROWS)
    /* 四个输入只扩展一次。中间两列将核的首尾系数配成双乘加，边列直接
     * 使用已有半字和补零值，避免为左右邻点再拼两对半字。 */
    const uint32_t x = graph_load_four(mid);
    const int32_t even = __sxtb16((int8x4_t)x);
    const int32_t odd = graph_extend_odd(x);
    const int32_t k02 = (int32_t)((uint16_t)weights[0] | ((uint32_t)weights[2] << 16));
    const int32_t k1 = weights[1];

    sums[0] = __smlabt(odd, k02, __smlabb(even, k1, sums[0] + left * weights[0]));
    sums[1] = __smlabb(odd, k1, __smlad(even, k02, sums[1]));
    sums[2] = __smlatb(even, k1, __smlad(odd, k02, sums[2]));
    sums[3] = __smlatb(even, k02, __smlatb(odd, k1, sums[3] + right * weights[2]));
#else
    /* 每个乘积独立加入目标位宽的累加器，避免先在 32 位内合并三个乘积。 */
    const int32_t a = mid[0];
    const int32_t b = mid[1];
    const int32_t c = mid[2];
    const int32_t d = mid[3];

    sums[0] += left * weights[0];
    sums[1] += a * weights[0];
    sums[2] += b * weights[0];
    sums[3] += c * weights[0];
    sums[0] += a * weights[1];
    sums[1] += b * weights[1];
    sums[2] += c * weights[1];
    sums[3] += d * weights[1];
    sums[0] += b * weights[2];
    sums[1] += c * weights[2];
    sums[2] += d * weights[2];
    sums[3] += right * weights[2];
#endif
}
#endif

#if GRAPH_USE_NEON
/* 每个向量元素对应一个空间位置。INT16 乘积先扩展到 64 位再跨通道相加。 */
#if GRAPH_INT16
typedef int64x2_t graph_neon_acc_t;
#else
typedef int32x4_t graph_neon_acc_t;
#endif

typedef struct graph_neon_tile {
    graph_neon_acc_t low;
    graph_neon_acc_t high;
} graph_neon_tile_t;

static inline void graph_neon_mac(graph_neon_tile_t *tile, const graph_code_t *x, graph_code_t w)
{
#if GRAPH_INT16
    const int32x4_t products = vmull_n_s16(vld1_s16(x), w);

    tile->low = vaddw_s32(tile->low, vget_low_s32(products));
    tile->high = vaddw_s32(tile->high, vget_high_s32(products));
#else
    const int16x8_t values = vmovl_s8(vld1_s8(x));

    tile->low = vmlal_n_s16(tile->low, vget_low_s16(values), w);
    tile->high = vmlal_n_s16(tile->high, vget_high_s16(values), w);
#endif
}

static inline void graph_neon_store(graph_acc_t *sums, const graph_neon_tile_t *tile)
{
#if GRAPH_INT16
    vst1q_s64(sums, tile->low);
    vst1q_s64(sums + 2, tile->high);
#else
    vst1q_s32(sums, tile->low);
    vst1q_s32(sums + 4, tile->high);
#endif
}

/* 同一输入通道内的横向窗口连续。上下补零只需逐核行判断一次。 */
static inline void graph_neon_window(const graph_conv_t *cfg, const graph_code_t *group,
                                     const graph_code_t *filter, graph_window_t window,
                                     graph_acc_t *sums)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t channels = cfg->inputs / cfg->groups;
    const int32_t plane = s->height * s->width;
    const int32_t kernel = s->kernel_height * s->kernel_width;
    graph_neon_tile_t tile = {0};

    for (int32_t ic = 0; ic < channels; ic++) {
        for (int32_t y = 0; y < s->kernel_height; y++) {
            const int32_t iy = window.y + y * s->dilation_y;

            if ((uint32_t)iy >= (uint32_t)s->height) {
                continue;
            }

            const graph_code_t *row = group + ic * plane + iy * s->width + window.x;
            const graph_code_t *weights = filter + ic * kernel + y * s->kernel_width;

            for (int32_t x = 0; x < s->kernel_width; x++) {
                graph_neon_mac(&tile, row + x, weights[x]);
            }
        }
    }

    graph_neon_store(sums, &tile);
}

#if defined(GRAPH_NEON_A64)
#define GRAPH_NEON_POINTWISE4 1

/**
 * @brief 为每个输出通道选择完整的八位置块。组边界和通道尾部不跨越。
 * @param[in] channels 每组输入通道数。
 * @param[in] outputs 每组输出通道数。
 * @param[in] plane 每通道的空间位置数。
 * @return 四通道内核处理的前缀长度。零表示保留单通道路径。
 */
static inline size_t graph_neon_prefix(int32_t channels, int32_t outputs, size_t plane)
{
    if (channels < 8 || channels % 8 != 0 || outputs % 4 != 0 || plane < 8u) {
        return 0u;
    }

    return plane - plane % 8u;
}

#if defined(GRAPH_NEON_PAIR_SAFE) || defined(GRAPH_NEON_PLANE_PATCH)                              \
    || defined(GRAPH_NEON_DEPTH_PATCH) || defined(GRAPH_DYNAMIC_SPATIAL)
/**
 * @brief 将已证明安全的 INT16 局部和扩展到 INT32，再跨组累加。
 * @param[in,out] tile 单个输出通道的八个部分和。
 * @param[in] pair 一组有符号乘积之和，范围由转换器验证。
 */
static inline void graph_neon_widen(graph_neon_tile_t *tile, int16x8_t pair)
{
    tile->low = vaddw_s16(tile->low, vget_low_s16(pair));
    tile->high = vaddw_high_s16(tile->high, pair);
}
#endif

#if !defined(GRAPH_NEON_PAIR_SAFE)
/**
 * @brief 单个输入通道的八个位置乘以同一个权重，以 INT32 累加。
 * @param[in,out] tile 当前输出通道的八个部分和。
 * @param[in] x 已扩展的输入，由四个输出通道共用。
 * @param[in] weight 从权重向量中选出的一个分量。
 */
static inline void graph_neon_accumulate(graph_neon_tile_t *tile, int16x8_t x, int16_t weight)
{
    tile->low = vmlal_n_s16(tile->low, vget_low_s16(x), weight);
    tile->high = vmlal_high_n_s16(tile->high, x, weight);
}
#endif

/* GRAPH_INT16_PARTITIONS */

/**
 * @brief 计算同组四个输出通道、八个空间位置的逐点卷积。
 *
 * 每轮加载四行、每行八个权重。输入只读取和扩展一次，八条独立累加链
 * 分别对应四个输出通道的前后半块。原始 NCHW 和权重布局均保持不变。
 * @param[in] input 输入组第一通道的块起点。
 * @param[in] weights 第一行权重。使用两项局部和时由转换器保证权重不含 -128。
 * @param[in] plane 输入通道之间的字节距离。
 * @param[in] channels 每行权重长度，已验证为 8 的正整数倍。
 * @param[out] sums 四行未重定标的点积，供定点和浮点后处理共用。
 */
#if defined(GRAPH_NEON_TRIPLES)
/* 两个内核在同一处调度。分离函数体可减少 A35 循环中的栈访问。 */
static void graph_neon_pointwise4(const int8_t *input, const int8_t *weights, size_t plane,
                                  int32_t channels, int32_t sums[4][8])
#else
static inline void graph_neon_pointwise4(const int8_t *input, const int8_t *weights, size_t plane,
                                         int32_t channels, int32_t sums[4][8])
#endif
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

#if defined(GRAPH_NEON_PAIR_SAFE)
        /* 先读两行输入，再交错处理四个独立通道。每个输入允许取 -128。
         * 转换器逐张量检查最终权重，2 × 128 × 127 = 32512，故两项可精确相加。 */
#define GRAPH_NEON_PAIR(lane)                                                                     \
    do {                                                                                          \
        const int16x8_t x = vmovl_s8(vld1_s8(src + (lane) * plane));                             \
        const int16x8_t y = vmovl_s8(vld1_s8(src + ((lane) + 1u) * plane));                      \
        const int16x8_t pa = vmulq_laneq_s16(x, wa, lane);                                       \
        const int16x8_t pb = vmulq_laneq_s16(x, wb, lane);                                       \
        const int16x8_t pc = vmulq_laneq_s16(x, wc, lane);                                       \
        const int16x8_t pd = vmulq_laneq_s16(x, wd, lane);                                       \
                                                                                                  \
        graph_neon_widen(&a, vmlaq_laneq_s16(pa, y, wa, (lane) + 1));                         \
        graph_neon_widen(&b, vmlaq_laneq_s16(pb, y, wb, (lane) + 1));                         \
        graph_neon_widen(&c, vmlaq_laneq_s16(pc, y, wc, (lane) + 1));                         \
        graph_neon_widen(&d, vmlaq_laneq_s16(pd, y, wd, (lane) + 1));                         \
    } while (0)
        GRAPH_NEON_PAIR(0);
        GRAPH_NEON_PAIR(2);
        GRAPH_NEON_PAIR(4);
        GRAPH_NEON_PAIR(6);
#undef GRAPH_NEON_PAIR
#else
        /* NEON 的分量下标必须为编译期常量。只在本循环内展开八次相同操作。 */
#define GRAPH_NEON_STEP(lane)                                                                     \
    do {                                                                                          \
        const int16x8_t x = vmovl_s8(vld1_s8(src + (lane) * plane));                             \
                                                                                                  \
        graph_neon_accumulate(&a, x, vgetq_lane_s16(wa, lane));                                   \
        graph_neon_accumulate(&b, x, vgetq_lane_s16(wb, lane));                                   \
        graph_neon_accumulate(&c, x, vgetq_lane_s16(wc, lane));                                   \
        graph_neon_accumulate(&d, x, vgetq_lane_s16(wd, lane));                                   \
    } while (0)
        GRAPH_NEON_STEP(0);
        GRAPH_NEON_STEP(1);
        GRAPH_NEON_STEP(2);
        GRAPH_NEON_STEP(3);
        GRAPH_NEON_STEP(4);
        GRAPH_NEON_STEP(5);
        GRAPH_NEON_STEP(6);
        GRAPH_NEON_STEP(7);
#undef GRAPH_NEON_STEP
#endif
    }

    graph_neon_store(sums[0], &a);
    graph_neon_store(sums[1], &b);
    graph_neon_store(sums[2], &c);
    graph_neon_store(sums[3], &d);
}
#endif /* GRAPH_NEON_A64 */

/* 逐点卷积按通道跨过一个输入平面。每个权重同时参与一整组位置的乘加。 */
static inline void graph_neon_pointwise(const graph_code_t *input, const graph_code_t *weights,
                                        size_t plane, int32_t channels, graph_acc_t *sums)
{
    graph_neon_tile_t tile = {0};

#if GRAPH_INT16
    /* 对称 INT16 权重不含 -32768。一次累加两个输入通道，随后扩展到 64 位。 */
    int32_t ic = 0;

    for (; channels - ic >= 2; ic += 2) {
        const int16_t *row = input + (size_t)ic * plane;
        const int32x4_t first = vmull_n_s16(vld1_s16(row), weights[ic]);
        const int32x4_t pair = vmlal_n_s16(first, vld1_s16(row + plane), weights[ic + 1]);

        tile.low = vaddw_s32(tile.low, vget_low_s32(pair));
        tile.high = graph_addw_hi_s32(tile.high, pair);
    }

    if (ic < channels) {
        graph_neon_mac(&tile, input + (size_t)ic * plane, weights[ic]);
    }

#else
    /* 每次只广播一个字节。适度展开让编译器交错安排加载、乘法和扩宽加法。 */
#if defined(GRAPH_NEON_FAST) && defined(__GNUC__) && __GNUC__ >= 8 && !defined(__clang__)
#if defined(GRAPH_NEON_SPEED)
#pragma GCC unroll 4
#else
#pragma GCC unroll 2
#endif
#endif
    for (int32_t ic = 0; ic < channels; ic++) {
#if defined(GRAPH_NEON_FAST)
        const int8x8_t x = vld1_s8(input + (size_t)ic * plane);
        const int16x8_t product = vmull_s8(x, vld1_dup_s8(weights + ic));

        tile.low = vaddw_s16(tile.low, vget_low_s16(product));
        tile.high = graph_addw_hi_s16(tile.high, product);
#else
        graph_neon_mac(&tile, input + (size_t)ic * plane, weights[ic]);
#endif
    }

#endif
    graph_neon_store(sums, &tile);
}
#elif GRAPH_USE_ARM_DSP
#if GRAPH_INT16
/* 3×3 每行只组一对半字，还要处理一个尾项。多窗口连续时，直接乘长累加
 * 避免了重复拼接和寄存器搬运。窄平面和一维核仍使用双半字乘加。 */
#define GRAPH_PREFER_TAPS(h, w, out) ((w) >= 2 && !((h) == 3 && (w) == 3 && (out) >= 10))
#else
/* 字节需要先扩展。小平面的长卷积核容易把收益消耗在寄存器搬运上。 */
#define GRAPH_PREFER_TAPS(h, w, out) ((w) == 3 || ((h) == 1 && (w) == 5 && (out) >= 16))
#endif

/* 整个图都用不到的分支在预处理时移除，避免改变标量内核的内联决策。 */
/* GRAPH_MODEL_WINDOWS */
#ifndef GRAPH_HAS_DSP_TAPS
#define GRAPH_HAS_DSP_TAPS 0
#endif
#ifndef GRAPH_HAS_SCALAR_TAPS
#define GRAPH_HAS_SCALAR_TAPS 0
#endif
#if GRAPH_LAYER_MIX
#define GRAPH_DSP_WINDOW (NN_GRAPH_USE_WINDOW != 0)
#define GRAPH_DSP_DIRECT 0
#define GRAPH_WINDOW_TAPS(cfg) ((cfg)->use_dsp_taps)
#else
#define GRAPH_DSP_WINDOW                                                                           \
    (NN_GRAPH_USE_WINDOW == 1 || (NN_GRAPH_USE_WINDOW == 2 && GRAPH_HAS_DSP_TAPS))

/* 同一图内的所有完整窗口都适用时，直接编译单一路径。 */
#define GRAPH_DSP_DIRECT (GRAPH_DSP_WINDOW && (NN_GRAPH_USE_WINDOW == 1 || !GRAPH_HAS_SCALAR_TAPS))
#define GRAPH_WINDOW_TAPS(cfg)                                                                     \
    GRAPH_PREFER_TAPS((cfg)->spatial.kernel_height, (cfg)->spatial.kernel_width,                   \
                      (cfg)->spatial.output_width)
#endif

#if GRAPH_INT16
#if GRAPH_DSP_WINDOW
/* 四个输出共享一对系数，奇数核末项单独处理。 */
static inline void graph_dsp_taps(const int16_t *row, const int16_t *weights, int32_t width,
                                  int64_t sums[4])
{
    int32_t x = 0;

    for (; width - x >= 2; x += 2) {
        const int16x2_t pair = graph_load_pair(weights + x);

        for (int32_t k = 0; k < 4; k++) {
            sums[k] = __smlald(graph_load_pair(row + x + k), pair, sums[k]);
        }
    }

    if (x < width) {
        for (int32_t k = 0; k < 4; k++) {
            sums[k] += (int32_t)row[x + k] * weights[x];
        }
    }
}
#endif
#else
#if GRAPH_DSP_POINTWISE
/* 每个累加器对应一个空间位置。调用方已检查平面剩余长度至少为四。 */
static inline void graph_dsp_pointwise(const int8_t *input, const int8_t *weights, size_t plane,
                                       int32_t channels, int32_t sums[4])
{
#if defined(GRAPH_M4_DYNAMIC) || (defined(GRAPH_DYNAMIC_ROWS) && GRAPH_SPECIAL_M7                  \
    && NN_GRAPH_USE_WINDOW)
    /* 逐通道广播权重，直接取偶、奇半字。四条累加链互不依赖，
     * 省下跨通道交织、拆包和奇数尾通道的分支。 */
    int32_t a = 0, b = 0, c = 0, d = 0;

    for (int32_t ic = 0; ic < channels; ic++) {
        const uint32_t x = graph_load_four(input + (size_t)ic * plane);
        const int32_t weight = weights[ic];
        const int32_t even = __sxtb16((int8x4_t)x);
        const int32_t odd = graph_extend_odd(x);

        a = __smlabb(even, weight, a);
        b = __smlabb(odd, weight, b);
        c = __smlatb(even, weight, c);
        d = __smlatb(odd, weight, d);
    }

#else
    /* 相邻通道交织后，SMLAD 每次更新同一位置的两个乘积。 */
    int32_t ic = 0;
    int32_t a = 0, b = 0, c = 0, d = 0;

    for (; channels - ic >= 2; ic += 2) {
        const int8_t *x = input + (size_t)ic * plane;
        const uint32_t first = graph_load_four(x);
        const uint32_t second = graph_load_four(x + plane);
        const uint32_t low = (first & 65535u) | (second << 16);
        const uint32_t high = (first >> 16) | (second & 0xffff0000u);
        const uint32_t w = (uint8_t)weights[ic] | ((uint32_t)(uint8_t)weights[ic + 1] << 16);
        const int16x2_t pair = __sxtb16((int8x4_t)w);

        a = __smlad(__sxtb16((int8x4_t)low), pair, a);
        b = __smlad(__sxtb16((int8x4_t)(low >> 8)), pair, b);
        c = __smlad(__sxtb16((int8x4_t)high), pair, c);
        d = __smlad(__sxtb16((int8x4_t)(high >> 8)), pair, d);
    }

    if (ic < channels) {
        const int8_t *x = input + (size_t)ic * plane;
        const int32_t w = weights[ic];

        a += x[0] * w;
        b += x[1] * w;
        c += x[2] * w;
        d += x[3] * w;
    }

#endif
    sums[0] = a;
    sums[1] = b;
    sums[2] = c;
    sums[3] = d;
}
#endif

#if GRAPH_DSP_WINDOW || (GRAPH_Q28_TILES && NN_GRAPH_USE_WINDOW)
/* 连续四个窗口需要 width + 3 个字节。每次只在至少还剩五个系数时
 * 读取八个输入字节。相邻输出复用已经符号扩展的通道内数据。 */
static inline void graph_dsp_taps(const int8_t *row, const int8_t *weights, int32_t width,
                                  int32_t sums[4])
{
    int32_t x = 0;

    for (; width - x >= 5; x += 4) {
        const uint32_t w = graph_load_four(weights + x);
        const uint32_t a = graph_load_four(row + x);
        const uint32_t b = graph_load_four(row + x + 2);
        const uint32_t c = graph_load_four(row + x + 4);
        const int16x2_t even = __sxtb16((int8x4_t)w);
        const int16x2_t odd = __sxtb16((int8x4_t)(w >> 8));
        const int16x2_t v13 = __sxtb16((int8x4_t)(a >> 8));
        const int16x2_t v24 = __sxtb16((int8x4_t)b);
        const int16x2_t v35 = __sxtb16((int8x4_t)(b >> 8));

        sums[0] = __smlad(v13, odd, __smlad(__sxtb16((int8x4_t)a), even, sums[0]));
        sums[1] = __smlad(v24, odd, __smlad(v13, even, sums[1]));
        sums[2] = __smlad(v35, odd, __smlad(v24, even, sums[2]));
        sums[3] = __smlad(__sxtb16((int8x4_t)c), odd, __smlad(v35, even, sums[3]));
    }

    /* 三个核系数只剩六个有效输入，不能越过权重行尾读取第四个系数。 */
    if (width - x >= 3) {
        const uint32_t a = graph_load_four(row + x);
        const uint32_t b = graph_load_four(row + x + 2);
        const uint32_t w = (uint8_t)weights[x] | ((uint32_t)(uint8_t)weights[x + 2] << 16);
        const int16x2_t pair = __sxtb16((int8x4_t)w);
        const int32_t center = weights[x + 1];

        sums[0] = __smlad(__sxtb16((int8x4_t)a), pair, sums[0]) + row[x + 1] * center;
        sums[1] = __smlad(__sxtb16((int8x4_t)(a >> 8)), pair, sums[1]) + row[x + 2] * center;
        sums[2] = __smlad(__sxtb16((int8x4_t)b), pair, sums[2]) + row[x + 3] * center;
        sums[3] = __smlad(__sxtb16((int8x4_t)(b >> 8)), pair, sums[3]) + row[x + 4] * center;
        x += 3;
    }

    for (; x < width; x++) {
        for (int32_t k = 0; k < 4; k++) {
            sums[k] += row[x + k] * weights[x];
        }
    }
}
#endif
#endif
#endif
#endif
#endif
