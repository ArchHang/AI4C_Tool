/**
 * @file graph_q28.h
 * @brief 相邻整数算子直接传递有符号编码。动态路径只在通道边界计算尺度。
 */
#ifndef AI4C_GRAPH_Q28_H_
#define AI4C_GRAPH_Q28_H_

/* 共享同一开关。关闭时，生产者和消费者同时回到普通平面布局。 */
#if defined(GRAPH_DYNAMIC_PAIRED_INPUT)
#ifndef NN_GRAPH_USE_DIRECT_LAYOUT
#define NN_GRAPH_USE_DIRECT_LAYOUT 1
#endif
#if GRAPH_SPECIAL_A64 && GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE                             \
    && defined(GRAPH_DOT_PAIR_SAFE) && NN_GRAPH_USE_DIRECT_LAYOUT && !defined(__OPTIMIZE_SIZE__)
#define GRAPH_DIRECT_LAYOUT 1
typedef struct graph_pair_route {
    uint8_t read;  /* 0 为普通平面，1 为图内默认交错，2 为混合图中的四通道块。 */
    uint8_t write; /* 最后一次编码直接生成交错块。 */
    int32_t delta; /* 字节偏移。零表示原位，非零指向验证过的临时区。 */
} graph_pair_route_t;

#define GRAPH_PAIR_ROUTE(r, w, d)                                                                  \
    ,                                                                                              \
    {                                                                                              \
        r, w, d                                                                                    \
    }
#else
#define GRAPH_PAIR_ROUTE(r, w, d)
#endif
#endif

typedef struct graph_q28_filter {
    const int8_t *weights;
#if GRAPH_Q28_STATIC
#if defined(GRAPH_COMPACT_ROWS)
    const void *rows;
    uint8_t layout; /* 仅控制系数的读取，点积后乘加和舍入的精度不变。 */
#else
    const int64_t *rows;
#endif /* GRAPH_COMPACT_ROWS */
#if GRAPH_Q28_LUT
    const int8_t *lookup;
#endif
#else
    const float *scales;
    const float *bias;
    const float *bn_scale;
    const float *bn_offset;
    int32_t replay_channels; /* 末尾需要重算的输出通道数，零表示单遍。 */
    uint8_t pool_height;
    uint8_t activation;
#endif
    uint8_t relu;
#if defined(GRAPH_Q28_COMPACT)
    uint8_t compact; /* 0 沿用 INT32。2、3 表示经证明可无损保存的字节数。 */
#endif
#if GRAPH_Q28_LUT && GRAPH_Q28_MIXED_LUT
    int8_t lookup_parity; /* 0 表示完整表，1 表示偶函数，-1 表示奇函数。 */
#endif
#if GRAPH_Q28_CHANNELS
    int32_t read_steps;  /* 按 float 计的输入步长偏移，负数表示使用公共步长。 */
    int32_t write_steps; /* 连续深度卷积的读写区间互不重叠。 */
#endif
#if GRAPH_Q28_DIRECT_POOL
    int32_t compact_back; /* 从累加区起点回退的字节数，零表示原位压缩。 */
#endif
#if defined(GRAPH_SUFFIX_REPLAY)
    uint8_t suffix; /* 普通池化卷积与逐点卷积在不同内核中消费此标志。 */
#endif
#if defined(GRAPH_RELU_GRID)
    const int32_t *correction; /* 对输入零点为 -128 的逐点卷积，保存每行的 128 × 权重和。 */
#endif
#if defined(GRAPH_DIRECT_LAYOUT)
    graph_pair_route_t route;
#endif
} graph_q28_filter_t;

#if GRAPH_Q28_MEAN
typedef struct graph_q28_mean {
    int32_t planes;
    int32_t height;
    int32_t width;
    int32_t kernel_height;
    int32_t kernel_width;
    int32_t relu;
} graph_q28_mean_t;
#endif

/* 只约束仿射投影。池化、独立残差与门函数各自使用约定的内部单位。 */
typedef char
    graph_valid_projection_shift_t[GRAPH_AFFINE_BITS >= 16u && GRAPH_AFFINE_BITS <= 48u ? 1 : -1];

/* 先限幅，再对绝对值取最近偶数。避免对负数右移或对 INT64_MIN 取反。 */
static inline int8_t graph_fixed_code(int64_t value, int32_t relu, uint32_t bits)
{
    const int64_t limit = INT64_C(127) << bits;

    if (value >= limit) {
        return 127;
    }

#if GRAPH_Q28_RELU
    (void)relu;

    if (value <= 0) {
        return 0;
    }

    const uint64_t magnitude = (uint64_t)value;
#else
    if (value <= 0 && relu) {
        return 0;
    }

    if (value <= -limit) {
        return -127;
    }

    const uint64_t magnitude = (uint64_t)(value < 0 ? -value : value);
#endif

    /* 加半单位减一，仅在整数部分为奇数时补一，实现中点取偶数。 */
    const uint64_t half = UINT64_C(1) << (bits - 1u);
    const uint64_t increment = half - 1u + ((magnitude >> bits) & 1u);
    const int32_t code = (int32_t)((magnitude + increment) >> bits);

    return (int8_t)(value < 0 ? -code : code);
}

/* 普通节点使用固定的 Q28 步长，在编译时展开常量移位。 */
static inline int8_t graph_q28_code(int64_t value, int32_t relu)
{
    return graph_fixed_code(value, relu, 28u);
}

#if GRAPH_Q28_CONV || GRAPH_Q28_FUSED_MAX
#if !defined(GRAPH_SCALAR_WINDOW)
#if defined(GRAPH_Q28_PAD4) && !defined(__OPTIMIZE_SIZE__) && !GRAPH_USE_NEON && !GRAPH_USE_RVV
typedef char graph_padding_requires_four_columns_t[GRAPH_TILE_WIDTH == 4 ? 1 : -1];
#endif

/* 必须保证每个卷积核列对应的四个输入中，中间两列都在行内。 */
static inline int32_t graph_q28_columns(const graph_spatial_t *s, int32_t left, int32_t remaining)
{
#if defined(GRAPH_Q28_PAD4) && !defined(__OPTIMIZE_SIZE__) && !GRAPH_USE_NEON && !GRAPH_USE_RVV
    /* 最右核位置为 left + kernel_width - 1，第三列再加 2。移项避免下标溢出。 */
    const int32_t full = s->stride_x == 1 && s->dilation_x == 1 && left >= -1
                         && remaining >= GRAPH_TILE_WIDTH && s->width - s->kernel_width - 2 >= left;
#else
    const int32_t full = s->stride_x == 1 && s->dilation_x == 1 && left >= 0
                         && remaining >= GRAPH_TILE_WIDTH
                         && s->width - left - s->kernel_width >= GRAPH_TILE_WIDTH - 1;
#endif

    return full ? GRAPH_TILE_WIDTH : 1;
}
#endif /* !GRAPH_SCALAR_WINDOW */

/* 调用方传入当前行剩余输出数，返回实际完成列数。池化的下行使用相同
 * 水平起点与列数，因而即使上行包含补零，两行的分块边界也保持一致。 */
/* GRAPH_DYNAMIC_FIVE_KERNEL */
#if defined(GRAPH_INLINE_POOL_ROWS) && defined(GRAPH_SEPARABLE_ROWS)
#define GRAPH_SCAN_INLINE inline __attribute__((always_inline))
#else
#define GRAPH_SCAN_INLINE GRAPH_Q28_INLINE
#endif
static GRAPH_SCAN_INLINE int32_t graph_q28_scan(const graph_conv_t *cfg, const int8_t *input,
                                                const int8_t *weights, graph_window_t win,
                                                int32_t *sums)
{
#if defined(GRAPH_FIVE_ROW_ENABLED)
    if (graph_five_row_matches(cfg, win)) {
        return graph_five_row(cfg, input + win.x, weights, sums);
    }

#endif
#if defined(GRAPH_INLINE_POOL_ROWS) && defined(GRAPH_REGULAR_ROWS)
    graph_four_columns_int8(cfg, input, weights, win, sums);

    return 4;
#elif defined(GRAPH_USE_VECTOR_ROWS)
    graph_eight_columns(cfg, input, weights, win.y, sums);

    return 8;
#elif defined(GRAPH_USE_FIVE) && GRAPH_FIVE_ONLY && defined(GRAPH_NEON_WINDOWS)
    return graph_five_scan(cfg, input, weights, win, sums);
#else
    const graph_spatial_t *s = &cfg->spatial;

#if defined(GRAPH_USE_FIVE)
    if (graph_five_matches(cfg)) {
        return graph_five_scan(cfg, input, weights, win, sums);
    }

#endif
#if defined(GRAPH_QUAD_INT8) && (!defined(NN_GRAPH_USE_Q28_TILES) || NN_GRAPH_USE_Q28_TILES)
    if (graph_quad_matches(s)) {
        return graph_quad_int8(cfg, input, weights, win, sums);
    }

#endif
#if defined(GRAPH_USE_NEON_STRIPS)
    /* 同图可混用其他几何参数。尾列由原窗口裁剪，池化上下行的分块保持一致。 */
    if (win.outputs >= 8 && s->kernel_width == 3 && s->kernel_height == 3 && s->pad_x == 1
        && s->pad_y == 1 && s->stride_x == 1 && s->stride_y == 1 && s->dilation_x == 1
        && s->dilation_y == 1) {
        graph_neon_strip8(cfg, input, weights, win, sums);
        return 8;
    }

#endif
#if defined(GRAPH_INLINE_POOL_ROWS) && defined(GRAPH_SEPARABLE_ROWS)
    /* 已证明三层依次为普通卷积、逐通道卷积和无补零的逐点投影。 */
    if (s->kernel_width == 3) {
        graph_four_columns_int8(cfg, input, weights, win, sums);
        return 4;
    }

#if defined(GRAPH_M4_DYNAMIC) && GRAPH_DSP_POINTWISE && NN_GRAPH_USE_POINTWISE
    /* 投影步幅为一且行宽是四的倍数。即使融合池化，也能直接取四列。 */
    graph_dsp_pointwise(input + win.y * s->width + win.x, weights, (size_t)s->height * s->width,
                        cfg->inputs, sums);

    return 4;
#endif
#endif
#if defined(GRAPH_SCALAR_INT8) && defined(__OPTIMIZE_SIZE__) && GRAPH_Q28_POINTWISE                \
    && NN_GRAPH_USE_POINTWISE && defined(GRAPH_SCALAR_EDGES) && !defined(GRAPH_SCALAR_WIDE)
    /* 短投影只保留单列循环。无补零的 1×1 采样点一定在平面内，不用逐通道裁剪。 */
    if (s->kernel_height == 1 && s->kernel_width == 1 && s->pad_y == 0 && s->pad_x == 0) {
        const int32_t channels = cfg->inputs / cfg->groups;
        const int32_t plane = s->height * s->width;
        const int32_t offset = win.y * s->width + win.x;
        int32_t sum = 0;

        for (int32_t ic = 0; ic < channels; ic++) {
            sum += (int32_t)input[ic * plane + offset] * weights[ic];
        }

        sums[0] = sum;
        return 1;
    }

#endif
#if defined(GRAPH_USE_Q28_TILES) && GRAPH_USE_Q28_TILES
    const int32_t depthwise = cfg->groups == cfg->inputs && cfg->groups > 1;

    if ((depthwise || s->stride_x == 2) && s->dilation_x == 1
#if GRAPH_RESIZE_WINDOW
        && cfg->source_width == 0
#endif
        && (s->kernel_width == 3 || s->kernel_width == 5) && s->stride_x <= 2
        && win.outputs >= GRAPH_TILE_WIDTH && win.x >= 0
        && s->width - win.x - s->kernel_width >= (GRAPH_TILE_WIDTH - 1) * s->stride_x) {
        graph_int8_tile(cfg, input, weights, win, sums);
        return GRAPH_TILE_WIDTH;
    }

#endif
#if defined(GRAPH_SCALAR_WINDOW)
    win.outputs = graph_scalar_columns(s, win.x, win.outputs);
#else
    win.outputs = graph_q28_columns(s, win.x, win.outputs);
#endif
    graph_window_int8(cfg, input, weights, win, sums);

    return win.outputs;
#endif
}
#undef GRAPH_SCAN_INLINE
#endif

#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
#if GRAPH_USE_NEON
enum { GRAPH_Q28_LANES = GRAPH_TILE_WIDTH };
#elif GRAPH_DSP_POINTWISE
enum { GRAPH_Q28_LANES = 4 };
#elif defined(GRAPH_SCALAR_ALIGNED) && defined(GRAPH_SCALAR_INT8) && NN_GRAPH_M_CORE == 7          \
    && defined(__arm__)
/* 此图的空间投影均无短尾。单点仍走独立点积，DSP 和向量路径在前面选定。 */
enum { GRAPH_Q28_LANES = 7 };
#elif defined(GRAPH_SCALAR_INT8) && defined(GRAPH_SCALAR_WIDE)
/* 仅对长通道且尾列代价较小的投影扩宽。保持相同的 INT32 点积和写回顺序。 */
enum { GRAPH_Q28_LANES = 16 };
#elif defined(__ARM_ARCH_7EM__) || defined(__ARM_ARCH_7M__)
enum { GRAPH_Q28_LANES = 4 };
#elif defined(GRAPH_SCALAR_EIGHT) && defined(__aarch64__)
/* 仅缩短标量 AArch64 的长尾。四列 DSP 和向量内核有各自的宽度约束。 */
enum { GRAPH_Q28_LANES = 8 };
#elif defined(__SSE2__) && !defined(__AVX2__)
/* 128 位向量可容纳八个扩展后的半字，减少短平面上的寄存器压力。 */
enum { GRAPH_Q28_LANES = 8 };
#else
enum { GRAPH_Q28_LANES = 16 };
#endif

/* 动态与静态路径使用完全相同的连续平面点积。调用者单独处理不足一块的尾部。 */
static inline void graph_q28_pointwise_block(const int8_t *input, const int8_t *weights,
                                             int32_t plane, int32_t inputs, int32_t *sums)
{
#if GRAPH_USE_RVV
    graph_rvv_pointwise(input, weights, (size_t)plane, inputs, sums, GRAPH_Q28_LANES);
#elif GRAPH_USE_NEON
    graph_neon_pointwise(input, weights, (size_t)plane, inputs, sums);
#elif GRAPH_DSP_POINTWISE
    graph_dsp_pointwise(input, weights, (size_t)plane, inputs, sums);
#else
    for (int32_t ic = 0; ic < inputs; ic++) {
        const int8_t *x = input + ic * plane;
        const int32_t weight = weights[ic];

        for (int32_t lane = 0; lane < GRAPH_Q28_LANES; lane++) {
            sums[lane] += x[lane] * weight;
        }
    }
#endif
}
#endif

#if GRAPH_Q28_STATIC
typedef struct graph_q28_target {
    int8_t *data;
#if GRAPH_Q28_RESIDUAL
    const int8_t *skip;
    int64_t skip_gain;
#endif
} graph_q28_target_t;

#if defined(GRAPH_COMPACT_ROWS)
/* 常用布局的编号等于一行的 32 位字数。宽乘数、窄偏置使用独立标记。 */
enum { GRAPH_ROW_I64_I32 = 1, GRAPH_ROW_I32_I32 = 2, GRAPH_ROW_I32_I64 = 3, GRAPH_ROW_I64_I64 = 4 };

/**
 * @brief 从低字和有符号高字恢复原值。使用乘法避开负数左移和非对齐读取。
 * @param[in] words 两个相邻的 32 位字，低字在前，与处理器字节序无关。
 * @return 导出时的精确有符号系数，包括 INT64_MIN。
 */
static inline int64_t graph_join_words(const int32_t *words)
{
    return (int64_t)words[1] * INT64_C(4294967296) + (uint32_t)words[0];
}
#endif /* GRAPH_COMPACT_ROWS */

/**
 * @brief 在输出通道边界读取逐通道定点系数。
 * @param[in] filter 转换器生成的系数表及其布局。
 * @param[in] channel 当前输出通道。
 * @param[out] row 依次写入乘数和偏置，后续计算始终在原位宽进行。
 * @return 无。
 */
static inline void graph_load_constants(const graph_q28_filter_t *filter, int32_t channel,
                                        int64_t row[2])
{
#if defined(GRAPH_COMPACT_ROWS)
    if (filter->layout != GRAPH_ROW_I64_I64) {
        const int32_t *words = (const int32_t *)filter->rows;

#if defined(GRAPH_WIDE_GAIN_ONLY)
        if (filter->layout == GRAPH_ROW_I64_I32) {
            words += (size_t)channel * 3u;
            row[0] = graph_join_words(words);
            row[1] = words[2];
            return;
        }

#endif /* GRAPH_WIDE_GAIN_ONLY */
        words += (size_t)channel * filter->layout;
        row[0] = words[0];
        row[1] = filter->layout == GRAPH_ROW_I32_I32 ? words[1] : graph_join_words(words + 1);
        return;
    }

#endif /* GRAPH_COMPACT_ROWS */
    const int64_t *wide = (const int64_t *)filter->rows + (size_t)channel * 2u;

    row[0] = wide[0];
    row[1] = wide[1];
}

/* 仅在所有输出通道的定点乘数都可用有符号 32 位表示时缩窄乘数。
 * 乘积、偏置和残差一直使用 64 位，避免把乘法误写成 32 位截断。 */
static inline int64_t graph_affine_gain(const int64_t *row)
{
#if GRAPH_GAIN_INT32
    return (int64_t)(int32_t)row[0];
#else
    return row[0];
#endif
}

/* 转换器已验证最大累加值加半个单位不会溢出，移位结果也能放入 int32_t。
 * 算术右移向下取整。中点时只让奇数商加一，对负数同样成立。 */
static inline int8_t graph_affine_code(int64_t value, int32_t relu)
{
#if GRAPH_ROUND_INT32 && ((-3 >> 1) == -2)
    const uint32_t bits = GRAPH_AFFINE_BITS;
    const uint64_t half = UINT64_C(1) << (bits - 1u);
    const uint64_t extra = half - 1u + (((uint64_t)value >> bits) & 1u);
    const int32_t code = (int32_t)((value + (int64_t)extra) >> bits);
    const int32_t lower = relu ? 0 : -127;

    return (int8_t)(code < lower ? lower : (code > 127 ? 127 : code));
#else
    return graph_fixed_code(value, relu, GRAPH_AFFINE_BITS);
#endif
}

#if ((GRAPH_ARM_M_TARGET && GRAPH_USE_ARM_DSP) || defined(GRAPH_SCALAR_INT8)) && GRAPH_Q28_LUT     \
    && !GRAPH_Q28_MIXED_LUT && GRAPH_Q28_LUT_PARITY == 0 && GRAPH_Q28_RADIUS <= 1024               \
    && ((-3 >> 1) == -2)
#define GRAPH_Q28_WORD_STORE 1

/**
 * @brief 用低 32 位完成舍入，保留乘加和残差的全部有效位。
 * @param[in] value 带 28 位小数的有符号定点和。
 * @return 最近偶数舍入后的编码，超出 [-1024, 1024] 时允许提前限幅。
 *
 * 高字的每个单位对应 16 个输出码。超出此范围时，字节与整张激活表
 * 都只会读取端点。其余值的商可由有符号 32 位表示，低字含余数和商的奇偶位。
 */
static inline int32_t graph_round_word28(int64_t value)
{
    const uint32_t low = (uint32_t)value;
    const int32_t upper = (int32_t)(value >> 32);

    if ((uint32_t)upper + 64u >= 128u) {
        return upper < 0 ? -1024 : 1024;
    }

    /* 算术右移取得向下取整的商。正负半码使用同一条奇偶规则。 */
    const int32_t whole = (int32_t)(value >> 28);
    const uint32_t fraction = low & 0x0fffffffu;
    const uint32_t carry = (fraction + 0x07ffffffu + ((low >> 28) & 1u)) >> 28;

    return whole + (int32_t)carry;
}
#endif

/* 定点累加值一次舍入到查表网格，避免先截成 INT8 再对激活值舍入。 */
static inline int8_t graph_q28_store(const graph_q28_filter_t *filter, int64_t value)
{
#if defined(GRAPH_Q28_WORD_STORE)
    if (GRAPH_AFFINE_BITS == 28u) {
        const int32_t rounded = graph_round_word28(value);

        if (filter->lookup != NULL) {
            const int32_t radius = GRAPH_Q28_RADIUS;
            const int32_t index =
                rounded < -radius ? -radius : (rounded > radius ? radius : rounded);

            return filter->lookup[radius + index];
        }

        const int32_t lower = filter->relu ? 0 : -127;

        return (int8_t)(rounded < lower ? lower : (rounded > 127 ? 127 : rounded));
    }

#endif
#if GRAPH_Q28_LUT
    if (filter->lookup != NULL) {
        const uint32_t bits = GRAPH_AFFINE_BITS;
        const int64_t limit = (int64_t)GRAPH_Q28_RADIUS << bits;
        const int64_t bounded = value < -limit ? -limit : (value > limit ? limit : value);
        const uint64_t mag = (uint64_t)(bounded < 0 ? -bounded : bounded);
        const uint64_t half = UINT64_C(1) << (bits - 1u);
        const uint64_t extra = half - 1u + ((mag >> bits) & 1u);
        const int32_t code = (int32_t)((mag + extra) >> bits);
#if GRAPH_Q28_MIXED_LUT
        const int32_t parity = filter->lookup_parity;
#else
        const int32_t parity = GRAPH_Q28_LUT_PARITY;
#endif

        /* 保持原有的饱和与就近偶数舍入。半表只存非负下标，奇函数再恢复符号。 */
        if (parity != 0) {
            const int8_t positive = filter->lookup[code];

            return parity < 0 && bounded < 0 ? (int8_t)-positive : positive;
        }

        return filter->lookup[GRAPH_Q28_RADIUS + (bounded < 0 ? -code : code)];
    }

#endif
    return graph_affine_code(value, filter->relu);
}

/* 将跳连输入换算到投影输出的 Q28 单位。两路相加后再统一舍入和限幅。 */
static inline void graph_q28_write(const graph_q28_filter_t *filter, graph_q28_target_t *target,
                                   int64_t value)
{
#if GRAPH_Q28_RESIDUAL
    if (target->skip != NULL) {
        value += target->skip_gain * (int64_t)(*target->skip);
        target->skip++;
    }

#endif
    *target->data++ = graph_q28_store(filter, value);
}

#if GRAPH_Q28_FUSED_MAX || GRAPH_PACK_CONV
/* 静态重定标对累加值单调。乘数为负时，较小的累加值产生较大的输出码。
 * 直接比较整数，避免对 INT32_MIN 取负。乘数为零时任意输入都映射到同一偏置。 */
static inline int32_t graph_q28_pick(int32_t a, int32_t b, int32_t is_reversed)
{
    return is_reversed ? (a < b ? a : b) : (a > b ? a : b);
}
#endif

#if GRAPH_Q28_FUSED_MAX
#if GRAPH_DIRECT_MAX && GRAPH_USE_ARM_DSP && (NN_GRAPH_M_CORE == 4 || NN_GRAPH_M_CORE == 7)        \
    && defined(GRAPH_DSP_WINDOW) && GRAPH_DSP_WINDOW
#define GRAPH_DIRECT_MAX_ACTIVE 1

/* 单批次、无填充、步幅与膨胀为一。直接从各输入平面读取相邻的四个窗口，
 * 两两池化后写入两个编码。无需保存扩展权重，也不分配输入打包数组。 */
static inline void graph_direct_max(const graph_conv_t *cfg, const int8_t *input,
                                    const graph_q28_filter_t *filter, int8_t *output)
{
    const int32_t columns = cfg->spatial.output_width / 2;
    const int32_t taps = cfg->spatial.kernel_width;
    const int32_t width = cfg->spatial.width;
    const int32_t channels = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;

    for (int32_t oc = 0; oc < cfg->outputs; oc++) {
        int64_t row[2];

        graph_load_constants(filter, oc, row);
        const int64_t gain = graph_affine_gain(row);
        const int8_t *data = input + (oc / outputs) * channels * width;
        const int8_t *weights = filter->weights + oc * channels * taps;
        int32_t x = 0;

        for (; x + 1 < columns; x += 2) {
            int32_t sums[4] = {0};

            for (int32_t c = 0; c < channels; c++) {
                graph_dsp_taps(data + 2 * x + c * width, weights + c * taps, taps, sums);
            }

            const int32_t a = graph_q28_pick(sums[0], sums[1], gain < 0);
            const int32_t b = graph_q28_pick(sums[2], sums[3], gain < 0);

            *output++ = graph_affine_code(a * gain + row[1], filter->relu);
            *output++ = graph_affine_code(b * gain + row[1], filter->relu);
        }

        /* 只剩一个池化输出时，读取两个有效窗口，不访问被池化丢弃的尾列。 */
        if (x < columns) {
            int32_t a = 0;
            int32_t b = 0;

            for (int32_t c = 0; c < channels; c++) {
                const int8_t *src = data + 2 * x + c * width;

                for (int32_t k = 0; k < taps; k++) {
                    a += src[k] * weights[c * taps + k];
                    b += src[k + 1] * weights[c * taps + k];
                }
            }

            const int32_t best = graph_q28_pick(a, b, gain < 0);

            *output++ = graph_affine_code(best * gain + row[1], filter->relu);
        }
    }
}
#else
#define GRAPH_DIRECT_MAX_ACTIVE 0
#endif

/* 无重叠最大池化。相邻两行共用卷积核，只对完整窗口的胜出值重定标。
 * 步幅、膨胀和补零仍由通用卷积窗口处理，池化窗口自身不补零。 */
static inline void graph_q28_conv_max(const graph_conv_t *cfg, const int8_t *input,
                                      const graph_q28_filter_t *filter, int32_t rows,
                                      int8_t *output)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t terms = inputs * s->kernel_height * s->kernel_width;
    const int32_t plane = graph_input_plane(cfg);
    const int32_t end_y = s->output_height / rows * rows;
    const int32_t end_x = s->output_width / 2 * 2;

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = (oc / outputs) * inputs;
            const int8_t *group = input + (batch * cfg->inputs + first) * plane;
            const int8_t *weights = filter->weights + oc * terms;
            int64_t row[2];

            graph_load_constants(filter, oc, row);
            const int64_t gain = graph_affine_gain(row);
            const int64_t bias = row[1];
            const int32_t is_reversed = gain < 0;

            for (int32_t y = 0; y < end_y; y += rows) {
                const int32_t top = y * s->stride_y - s->pad_y;
                int32_t previous = 0;

                for (int32_t x = 0; x < end_x;) {
                    const int32_t left = x * s->stride_x - s->pad_x;
                    graph_window_t win = {top, left, end_x - x};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};

                    win.outputs = graph_q28_scan(cfg, group, weights, win, sums);

                    if (rows == 2) {
                        const graph_window_t below = {top + s->stride_y, left, win.outputs};
                        int32_t other[GRAPH_TILE_WIDTH] = {0};

                        (void)graph_q28_scan(cfg, group, weights, below, other);

                        for (int32_t i = 0; i < win.outputs; i++) {
                            sums[i] = graph_q28_pick(sums[i], other[i], is_reversed);
                        }
                    }

                    /* 首列可能是单点边界。跨分块保留左列，按全局列号配对。 */
                    for (int32_t i = 0; i < win.outputs; i++) {
                        if (((x + i) & 1) == 0) {
                            previous = sums[i];
                            continue;
                        }

                        const int32_t best = graph_q28_pick(previous, sums[i], is_reversed);

                        *output++ = graph_affine_code(best * gain + bias, filter->relu);
                    }

                    x += win.outputs;
                }
            }
        }
    }
}
#endif

#if GRAPH_Q28_CONV
#if defined(GRAPH_NEON_POINTWISE4)
/* RSHRN 的立即数范围为 1..32。更宽的定点格式只走通用写回。 */
enum { GRAPH_NEON_SHIFT = GRAPH_AFFINE_BITS <= 32 ? GRAPH_AFFINE_BITS : 32 };

/**
 * @brief 四个点积分别乘同一通道的增益，加偏置后取最近偶数。
 * @param[in] sums 四个相邻位置的点积。
 * @param[in] gain 可由有符号 32 位表示的增益。
 * @param[in] bias 广播至两个通道的 64 位偏置。
 * @return 尚未限幅的四个整数编码。
 */
static inline int32x4_t graph_neon_affine4(int32x4_t sums, int32_t gain, int64x2_t bias)
{
    const int64x2_t one = vdupq_n_s64(1);
    int64x2_t lo = vmlal_n_s32(bias, vget_low_s32(sums), gain);
    int64x2_t hi = vmlal_high_n_s32(bias, sums, gain);

#if defined(__aarch64__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (GRAPH_AFFINE_BITS == 28u) {
        /* 两个向量的低字按原顺序组成四路。RSHRN 在中点向上舍入，
         * 仅当原商为偶数且余数正好为半个单位，才用全一掩码减一。 */
        const uint32x4_t low = vuzp1q_u32(vreinterpretq_u32_s64(lo), vreinterpretq_u32_s64(hi));
        const uint32x4_t part = vandq_u32(low, vdupq_n_u32(0x1fffffffu));
        const uint32x4_t ties = vceqq_u32(part, vdupq_n_u32(0x08000000u));
        const int32x4_t code = vrshrn_high_n_s64(vrshrn_n_s64(lo, 28), hi, 28);

        return vaddq_s32(code, vreinterpretq_s32_u32(ties));
    }

#endif
    /* RSHRN 默认向上处理半单位。向下取整的商为偶数时先减一，
     * 只改变正负中点的去向，其他值不会跨过舍入边界。 */
    lo = vsubq_s64(lo, vbicq_s64(one, vshrq_n_s64(lo, GRAPH_NEON_SHIFT)));
    hi = vsubq_s64(hi, vbicq_s64(one, vshrq_n_s64(hi, GRAPH_NEON_SHIFT)));

    return vrshrn_high_n_s64(vrshrn_n_s64(lo, GRAPH_NEON_SHIFT), hi, GRAPH_NEON_SHIFT);
}

/**
 * @brief 在窄化安全时一次处理八个位置。残差和压缩查表仍走通用路径。
 * @param[in] filter 投影和激活选项。
 * @param[in,out] target 当前块的首地址，不推进外层游标。
 * @param[in] row 当前输出行的增益和偏置。
 * @param[in] inputs 每个位置的点积项数。
 * @param[in] sums 八个相邻位置的累加值。
 * @return 已写入返回 1，否则不修改目标，交由通用路径处理。
 */
static inline int graph_neon_write8(const graph_q28_filter_t *filter, graph_q28_target_t target,
                                    const int64_t *row, int32_t inputs, const int32_t *sums)
{
    const int64_t limit = INT64_C(1) << (GRAPH_NEON_SHIFT + 29);
    const int32_t max_inputs = INT32_C(1) << (GRAPH_NEON_SHIFT - 16);

    /* 每项绝对值至多 2^14，增益至多 2^31。乘积和偏置各不超过
     * 2^(K+29)，因此修正前后均可用 INT64，舍入后可用 INT32。 */
    if (GRAPH_AFFINE_BITS > 32 || inputs > max_inputs || row[0] < INT32_MIN || row[0] > INT32_MAX
        || row[1] < -limit || row[1] > limit
#if GRAPH_Q28_RESIDUAL
        || target.skip != NULL
#endif
#if GRAPH_Q28_LUT && !(GRAPH_SPECIAL_A64 && !GRAPH_Q28_MIXED_LUT && GRAPH_Q28_LUT_PARITY == 0)
        || filter->lookup != NULL
#endif
    ) {
        return 0;
    }

    const int32_t gain = (int32_t)row[0];
    const int64x2_t bias = vdupq_n_s64(row[1]);
    const int32x4_t lo = graph_neon_affine4(vld1q_s32(sums), gain, bias);
    const int32x4_t hi = graph_neon_affine4(vld1q_s32(sums + 4), gain, bias);

#if GRAPH_Q28_LUT && GRAPH_SPECIAL_A64 && !GRAPH_Q28_MIXED_LUT && GRAPH_Q28_LUT_PARITY == 0
    /* 完整激活表的下标范围对称。先向量舍入并限幅，最后八次离散查表无需再次重定标。 */
    if (filter->lookup != NULL) {
        int32_t index[8];
        const int32x4_t left = vdupq_n_s32(-GRAPH_Q28_RADIUS);
        const int32x4_t right = vdupq_n_s32(GRAPH_Q28_RADIUS);

        vst1q_s32(index, vminq_s32(right, vmaxq_s32(left, lo)));
        vst1q_s32(index + 4, vminq_s32(right, vmaxq_s32(left, hi)));

        for (size_t k = 0; k < 8u; k++) {
            target.data[k] = filter->lookup[GRAPH_Q28_RADIUS + index[k]];
        }

        return 1;
    }

#endif
    const int32x4_t lower = vdupq_n_s32(filter->relu ? 0 : -127);
    const int32x4_t upper = vdupq_n_s32(127);
    const int32x4_t a = vminq_s32(vmaxq_s32(lo, lower), upper);
    const int32x4_t b = vminq_s32(vmaxq_s32(hi, lower), upper);

    vst1_s8(target.data, vmovn_s16(vmovn_high_s32(vmovn_s32(a), b)));

    return 1;
}
#endif

#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
/* GRAPH_POINTWISE_PANEL */

#if GRAPH_SPECIAL_A64 && defined(GRAPH_NEON_POINTWISE4)
/**
 * @brief 每四个输出通道只检查一次直写条件，在整个 1×1 输出平面复用系数。
 * @param[in] filter 逐通道重定标参数。
 * @param[in] first 首个输出通道，组内至少还剩四行。
 * @param[in] inputs 每个输出的点积长度。
 * @param[out] rows 四组倍率与偏置，仅在返回成功时使用。
 * @return 若每路舍入前后分别可用 INT64 和 INT32 表示，返回 1。
 */
static inline int graph_neon_direct_rows(const graph_q28_filter_t *filter, int32_t first,
                                         int32_t inputs, int64_t rows[4][2])
{
    const int64_t limit = INT64_C(1) << 57;

    /* 4096 × 128² × 2^31 = 2^57，偏置再占一份，移位后不超过 2^30。 */
    if (GRAPH_AFFINE_BITS != 28u || inputs > 4096
#if GRAPH_Q28_LUT
        || filter->lookup != NULL
#endif
    ) {
        return 0;
    }

    for (int32_t j = 0; j < 4; j++) {
        int64_t *row = rows[j];

        graph_load_constants(filter, first + j, row);
        if (row[0] < INT32_MIN || row[0] > INT32_MAX || row[1] < -limit || row[1] > limit) {
            return 0;
        }
    }

    return 1;
}
#endif

/* 1×1 卷积按空间平面扫描。相邻位置共用权重，省去逐元素窗口和边界检查。 */
static void graph_q28_pointwise(const graph_conv_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    enum { lanes = GRAPH_Q28_LANES };
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t plane = cfg->spatial.height * cfg->spatial.width;
    const int32_t full = plane - plane % lanes;

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
#if defined(GRAPH_NEON_POINTWISE4)
        const int32_t prefix = (int32_t)graph_neon_prefix(inputs, outputs, (size_t)plane);

        /* 四行共用点积内核。输出与残差地址均相对于本批起点。 */
        for (int32_t oc = 0; prefix != 0 && oc < cfg->outputs; oc += 4) {
            const int32_t first = batch * cfg->inputs + (oc / outputs) * inputs;
            const int8_t *group = input + (size_t)first * plane;
            const int8_t *weights = filter->weights + oc * inputs;
#if defined(GRAPH_NEON_TRIPLES)
            const int32_t merge = graph_can_merge(filter->weights, oc / 4);
#endif
#if GRAPH_SPECIAL_A64
            int64_t rows[4][2];
            const int direct =
#if GRAPH_Q28_RESIDUAL
                output.skip == NULL &&
#endif
                graph_neon_direct_rows(filter, oc, inputs, rows);
#endif

            for (int32_t pos = 0; pos < prefix; pos += 8) {
                int32_t sums[4][8];

#if defined(GRAPH_NEON_TRIPLES)
                if (merge) {
                    graph_neon_grouped4(group + pos, weights, (size_t)plane, inputs, sums);
                } else
#endif
                {
                    graph_neon_pointwise4(group + pos, weights, (size_t)plane, inputs, sums);
                }

#if GRAPH_SPECIAL_A64
                /* 广播四行系数。饱和窄化后还需将 -128 截到约定的 -127。 */
                if (direct) {
                    const int8x8_t lower = vdup_n_s8(filter->relu ? 0 : -127);

                    for (int32_t j = 0; j < 4; j++) {
                        const int32_t gain = (int32_t)rows[j][0];
                        const int64x2_t bias = vdupq_n_s64(rows[j][1]);
                        const int32x4_t lo = graph_neon_affine4(vld1q_s32(sums[j]), gain, bias);
                        const int32x4_t hi = graph_neon_affine4(vld1q_s32(sums[j] + 4), gain, bias);
                        const int16x8_t both = vqmovn_high_s32(vqmovn_s32(lo), hi);
                        int8_t *dst = output.data + (size_t)(oc + j) * plane + pos;

                        vst1_s8(dst, vmax_s8(vqmovn_s16(both), lower));
                    }

                    continue;
                }

#endif
                for (int32_t j = 0; j < 4; j++) {
                    int64_t row[2];

                    graph_load_constants(filter, oc + j, row);
                    const size_t index = (size_t)(oc + j) * plane + pos;
                    graph_q28_target_t block = output;

                    block.data += index;
#if GRAPH_Q28_RESIDUAL
                    if (block.skip != NULL) {
                        block.skip += index;
                    }

#endif
                    if (graph_neon_write8(filter, block, row, inputs, sums[j])) {
                        continue;
                    }

                    for (int32_t lane = 0; lane < 8; lane++) {
                        const int64_t value = sums[j][lane] * graph_affine_gain(row) + row[1];

                        graph_q28_write(filter, &block, value);
                    }
                }
            }
        }

#else
        const int32_t prefix = 0;
#endif

        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = batch * cfg->inputs + (oc / outputs) * inputs;
            const int8_t *group = input + first * plane;
            const int8_t *weights = filter->weights + oc * inputs;
            int64_t row[2];

            graph_load_constants(filter, oc, row);

#if defined(GRAPH_NEON_POINTWISE4)
            /* 前缀已写回。两个游标都必须跳过相同长度，才能处理非整块残差。 */
            output.data += prefix;
#if GRAPH_Q28_RESIDUAL
            if (output.skip != NULL) {
                output.skip += prefix;
            }

#endif
#endif
            /* 全局池化后的通道门控可直接复用连续向量点积。 */
            if (plane == 1) {
                const int32_t sum = graph_dot_s8(group, weights, (size_t)inputs);

                graph_q28_write(filter, &output, sum * graph_affine_gain(row) + row[1]);
                continue;
            }

            for (int32_t pos = prefix; pos < full; pos += lanes) {
                int32_t sums[lanes] = {0};

                graph_q28_pointwise_block(group + pos, weights, plane, inputs, sums);

                for (int32_t lane = 0; lane < lanes; lane++) {
                    const int64_t value = sums[lane] * graph_affine_gain(row) + row[1];

                    graph_q28_write(filter, &output, value);
                }
            }

            /* 从已知的整块边界开始。完整平面没有尾列，不形成越界的候选地址。 */
            for (int32_t pos = full; pos < plane; pos++) {
                int32_t sum = 0;

                for (int32_t ic = 0; ic < inputs; ic++) {
                    sum += group[ic * plane + pos] * weights[ic];
                }

                graph_q28_write(filter, &output, sum * graph_affine_gain(row) + row[1]);
            }
        }
    }
}
#endif

/* GRAPH_NEON_SPATIAL */

/* GRAPH_ARM_SPATIAL */

/* 普通窗口和逐点投影分别编译。标量路径只内联入口的形状判断，避免把
 * 两个卷积循环的临时量挤在同一栈帧里。内联决策仍由目标编译器完成。 */
#if defined(GRAPH_SCALAR_INT8)
#define GRAPH_SPATIAL_INLINE
#else
#define GRAPH_SPATIAL_INLINE inline
#endif
static GRAPH_SPATIAL_INLINE void graph_q28_windows(const graph_conv_t *cfg, const int8_t *input,
                                                   const graph_q28_filter_t *filter,
                                                   graph_q28_target_t output)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t plane = graph_input_plane(cfg);
    const int32_t kernel = s->kernel_height * s->kernel_width;

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int32_t first = (oc / outputs) * inputs;
            const int8_t *group = input + (batch * cfg->inputs + first) * plane;
            const int8_t *weights = filter->weights + oc * inputs * kernel;
            int64_t row[2];

            graph_load_constants(filter, oc, row);

            for (int32_t y = 0; y < s->output_height; y++) {
                const int32_t top = y * s->stride_y - s->pad_y;

                for (int32_t x = 0; x < s->output_width;) {
                    const int32_t left = x * s->stride_x - s->pad_x;
                    graph_window_t window = {top, left, s->output_width - x};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};

                    window.outputs = graph_q28_scan(cfg, group, weights, window, sums);

#if defined(GRAPH_NEON_POINTWISE4) && defined(GRAPH_NEON_WINDOW_WRITE)
                    /* 仅完整窗口可同时写八列。残差读指针只能由通用写回推进。 */
                    if (window.outputs == 8
                        && graph_neon_write8(filter, output, row, inputs * kernel, sums)) {
                        output.data += 8;
                        x += 8;
                        continue;
                    }

#endif
                    for (int32_t lane = 0; lane < window.outputs; lane++) {
                        const int32_t sum = sums[lane];
                        const int64_t value = sum * graph_affine_gain(row) + row[1];

                        graph_q28_write(filter, &output, value);
                    }

                    x += window.outputs;
                }
            }
        }
    }
}
#undef GRAPH_SPATIAL_INLINE

/* 静态卷积只分派一次。逐点投影无须计算空间窗口，也不暂存累加张量。 */
static inline void graph_q28_conv(const graph_conv_t *cfg, const int8_t *input,
                                  const graph_q28_filter_t *filter, graph_q28_target_t output)
{
#if defined(GRAPH_USE_INPUT_PATCH)
    if (graph_input_patches(cfg, input, filter, output)) {
        return;
    }

#endif
#if defined(GRAPH_USE_DEPTH_PATCH)
    if (graph_depth_patch_matches(cfg)) {
        graph_depth_patches(cfg, input, filter, output);
        return;
    }

#endif
#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
    const graph_spatial_t *s = &cfg->spatial;

    if (s->kernel_height == 1 && s->kernel_width == 1 && s->stride_x == 1 && s->stride_y == 1
        && s->pad_x == 0 && s->pad_y == 0) {
#if GRAPH_PANEL_ENABLED
        const int32_t inputs = cfg->inputs / cfg->groups;
        const int32_t plane = graph_input_plane(cfg);

        /* 规划后分块可能改变实际输出数，执行前再检查一次。 */
        if (cfg->batches == 1 && cfg->groups == 1 && inputs >= 8 && inputs % 4 == 0
            && cfg->outputs >= 8 && plane >= 4) {
            graph_panel_conv(cfg, input, filter, output);
            return;
        }

#endif
        graph_q28_pointwise(cfg, input, filter, output);
        return;
    }

#endif
    graph_q28_windows(cfg, input, filter, output);
}
#endif

#if GRAPH_Q28_LINEAR
/* 静态全连接按输出通道选择固定系数，多行输入重复使用同一组系数。 */
static void graph_q28_linear(const graph_dense_t *cfg, const int8_t *input,
                             const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    for (int32_t row = 0; row < cfg->rows; row++) {
        const int8_t *src = input + row * cfg->inputs;
        int32_t oc = 0;

#if defined(GRAPH_NEON_PANEL8)
        /* 仅权重按块交错。偏置、定点系数和激活依旧沿原通道顺序访问。 */
        for (; oc < cfg->panel_end; oc += 8) {
            const int8_t *weights = filter->weights + (size_t)oc * cfg->inputs;
            int32_t sums[8];

            graph_neon_panel8(src, weights, cfg->inputs, sums);
            for (int32_t j = 0; j < 8; j++) {
                int64_t coeff[2];

                graph_load_constants(filter, oc + j, coeff);

                graph_q28_write(filter, &output, sums[j] * graph_affine_gain(coeff) + coeff[1]);
            }
        }

#endif
#if GRAPH_USE_DUAL_ROW
        if (cfg->inputs >= 32 && cfg->outputs >= 4) {
            for (; oc + 1 < cfg->outputs; oc += 2) {
                int32_t sums[2];

                graph_dense_pair(src, filter->weights + oc * cfg->inputs, cfg->inputs, sums);

                for (int32_t j = 0; j < 2; j++) {
                    int64_t coeff[2];

                    graph_load_constants(filter, oc + j, coeff);

                    const int64_t value = sums[j] * graph_affine_gain(coeff) + coeff[1];

                    graph_q28_write(filter, &output, value);
                }
            }
        }

#endif
        for (; oc < cfg->outputs; oc++) {
            const int8_t *weights = filter->weights + oc * cfg->inputs;
            int64_t coeff[2];

            graph_load_constants(filter, oc, coeff);
            const int32_t sum = graph_dot_s8(src, weights, (size_t)cfg->inputs);

            graph_q28_write(filter, &output, sum * graph_affine_gain(coeff) + coeff[1]);
        }
    }
}
#endif

#endif

#if GRAPH_Q28_MEAN
/* 不重叠平均池化。除数已折入离线系数，先按窗口求和，最后只舍入一次。 */
static void graph_q28_mean(const graph_q28_mean_t *cfg, const int8_t *input, int64_t multiplier,
                           int8_t *output)
{
    const int32_t rows = cfg->height / cfg->kernel_height;
    const int32_t cols = cfg->width / cfg->kernel_width;

    for (int32_t plane = 0; plane < cfg->planes; plane++) {
        for (int32_t y = 0; y < rows; y++) {
            const int8_t *top = input + y * cfg->kernel_height * cfg->width;

            for (int32_t x = 0; x < cols; x++) {
                int32_t sum = 0;

                for (int32_t dy = 0; dy < cfg->kernel_height; dy++) {
                    const int8_t *row = top + dy * cfg->width + x * cfg->kernel_width;

                    for (int32_t dx = 0; dx < cfg->kernel_width; dx++) {
                        sum += row[dx];
                    }
                }

                *output++ = graph_q28_code(multiplier * sum, cfg->relu);
            }
        }

        input += cfg->height * cfg->width;
    }
}
#endif

#if GRAPH_Q28_POOL
/* 同一量程的最大池化只比较编码。转换器已检查窗口、步幅、填充和尾部。 */
static void graph_q28_pool(const graph_pool_t *cfg, const int8_t *input, int8_t *output)
{
    const graph_spatial_t *s = &cfg->spatial;

#if GRAPH_Q28_STATIC
    for (int32_t channel = 0; channel < cfg->planes; channel++) {
        for (int32_t y = 0; y < s->output_height; y++) {
            const int8_t *top = input + y * s->kernel_height * s->width;
            const int8_t *bottom = top + (s->kernel_height - 1) * s->width;

            for (int32_t x = 0; x < s->output_width; x++) {
                const int32_t i = x * 2;
                const int8_t a = top[i] > top[i + 1] ? top[i] : top[i + 1];
                const int8_t b = bottom[i] > bottom[i + 1] ? bottom[i] : bottom[i + 1];

                *output++ = a > b ? a : b;
            }
        }

        input += s->height * s->width;
    }
#else
    /* 动态卷积已在累加域完成池化。此处只转移压缩后的字节。 */
    if (input != output) {
        memcpy(output, input, (size_t)cfg->planes * s->output_height * s->output_width);
    }
#endif
}
#endif

#endif
