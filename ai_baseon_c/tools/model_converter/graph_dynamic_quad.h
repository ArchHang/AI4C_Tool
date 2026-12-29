/**
 * @file graph_dynamic_quad.h
 * @brief 动态 1×1 投影。二至四行共用输入，点积与范围均按输出通道独立计算。
 */
#if defined(GRAPH_USE_DYNAMIC_QUAD)
/* 独立字段允许编译器自由分配寄存器，避免整组连续寄存器的额外搬移。 */
typedef struct graph_project_sum {
    int32x4_t val[4]; /*!< 连续十六列的 INT32 点积，每组四列。 */
} graph_project_sum_t;

enum { GRAPH_QUAD_WIDTH = 16 };

/**
 * @brief 同一对输入平面参与多行点积。
 * @pre 两个通道均有十六个实际输入，权重绝对值不超过 127。
 * @param[in,out] sums 一个输出通道的十六列部分和。
 * @param[in] x 第一个输入通道的十六列。
 * @param[in] y 第二个输入通道的相同列。
 * @param[in] weights 当前输出通道的两个相邻系数。
 */
static inline void graph_quad_accumulate(graph_project_sum_t *sums, int8x16_t x, int8x16_t y,
                                         const int8_t *weights)
{
    const int8x16_t a = vld1q_dup_s8(weights);
    const int8x16_t b = vld1q_dup_s8(weights + 1);
    int16x8_t first = vmull_s8(vget_low_s8(x), vget_low_s8(a));
    int16x8_t second = vmull_high_s8(x, a);

    /* 转换器已检查权重上界。两个乘积之和至多 2 × 128 × 127。 */
    first = vmlal_s8(first, vget_low_s8(y), vget_low_s8(b));
    second = vmlal_high_s8(second, y, b);

    sums->val[0] = vaddw_s16(sums->val[0], vget_low_s16(first));
    sums->val[1] = vaddw_high_s16(sums->val[1], first);
    sums->val[2] = vaddw_s16(sums->val[2], vget_low_s16(second));
    sums->val[3] = vaddw_high_s16(sums->val[3], second);
}

/**
 * @brief 复用两对交错输入，让两次窄乘法共享一次成对扩展累加。
 * @pre 按小端读取两对权重，转换器已证明每项绝对值不超过 127。
 * @param[in,out] sums 一个输出通道的十六列点积。
 * @param[in] x 前两输入通道交错后的前八列。
 * @param[in] y 前两输入通道交错后的后八列。
 * @param[in] u 后两输入通道交错后的前八列。
 * @param[in] v 后两输入通道交错后的后八列。
 * @param[in] weights 本输出通道的连续四个权重。
 */
static inline void graph_quad_four(graph_project_sum_t *sums, int8x16_t x, int8x16_t y, int8x16_t u,
                                   int8x16_t v, const int8_t *weights)
{
    uint16_t first;
    uint16_t second;
    int8x16_t a;
    int8x16_t b;

    memcpy(&first, weights, sizeof(first));
    memcpy(&second, weights + 2, sizeof(second));
    a = vreinterpretq_s8_u16(vdupq_n_u16(first));
    b = vreinterpretq_s8_u16(vdupq_n_u16(second));

    /* 偶、奇通道各自最多累加两个乘积，绝对值不超过 32512。
     * 相邻半字先扩展再相加，四项总和只在 INT32 中出现。 */
    const int16x8_t p = vmull_s8(vget_low_s8(x), vget_low_s8(a));
    const int16x8_t q = vmull_high_s8(x, a);
    const int16x8_t r = vmull_s8(vget_low_s8(y), vget_low_s8(a));
    const int16x8_t s = vmull_high_s8(y, a);

    sums->val[0] = vpadalq_s16(sums->val[0], vmlal_s8(p, vget_low_s8(u), vget_low_s8(b)));
    sums->val[1] = vpadalq_s16(sums->val[1], vmlal_high_s8(q, u, b));
    sums->val[2] = vpadalq_s16(sums->val[2], vmlal_s8(r, vget_low_s8(v), vget_low_s8(b)));
    sums->val[3] = vpadalq_s16(sums->val[3], vmlal_high_s8(s, v, b));
}

/* 将极值保留在寄存器中，扫描完平面再作最后一次横向归约。 */
static inline void graph_quad_reduce(const graph_project_sum_t *sums, int32x4_t *low,
                                     int32x4_t *high, int8_t *destination)
{
    const int32x4_t min0 = vminq_s32(sums->val[0], sums->val[1]);
    const int32x4_t min1 = vminq_s32(sums->val[2], sums->val[3]);
    const int32x4_t max0 = vmaxq_s32(sums->val[0], sums->val[1]);
    const int32x4_t max1 = vmaxq_s32(sums->val[2], sums->val[3]);

    *low = vminq_s32(*low, vminq_s32(min0, min1));
    *high = vmaxq_s32(*high, vmaxq_s32(max0, max1));

    for (int32_t i = 0; i < 4; i++) {
        memcpy(destination + i * sizeof(int32x4_t), &sums->val[i], sizeof(int32x4_t));
    }
}

/**
 * @brief 对四列的尾块计算两个交错通道对。最后两路仍用原有的扩展乘加。
 * @pre 每个向量只取当前平面内的四个真实字节。相邻乘积之和可由 INT16 表示。
 * @param[in] sum 四列的整数部分和。
 * @param[in] first 前两输入通道交错的四列。
 * @param[in] second 后两输入通道交错的四列。
 * @param[in] weights 四个连续权重。
 * @return 合入四个输入通道后的点积。
 */
static inline int32x4_t graph_quad_tail4(int32x4_t sum, int8x8_t first, int8x8_t second,
                                         const int8_t *weights)
{
    uint16_t lo;
    uint16_t hi;

    memcpy(&lo, weights, sizeof(lo));
    memcpy(&hi, weights + 2, sizeof(hi));
    const int8x8_t a = vreinterpret_s8_u16(vdup_n_u16(lo));
    const int8x8_t b = vreinterpret_s8_u16(vdup_n_u16(hi));
    const int16x8_t value = vmull_s8(first, a);

    return vpadalq_s16(sum, vmlal_s8(value, second, b));
}

/** @brief 只读取每行四个有效字节，不要求按字对齐。 */
static inline int8x8_t graph_tail_zip(const int8_t *row, int32_t area)
{
    uint32_t a;
    uint32_t b;

    memcpy(&a, row, sizeof(a));
    memcpy(&b, row + area, sizeof(b));

    return vzip1_s8(vcreate_s8(a), vcreate_s8(b));
}

/**
 * @brief 每次只取当前平面内的四个有效位置，余下一至三列按标量处理。
 * @param[in,out] block 已完成十六列主循环的点积和极值。
 * @param[in] pos 尾部起始列。
 * @param[in] rows 本组有效输出行数，范围为 2 至 4。
 */
static void graph_panel_tail(graph_panel_t *block, int32_t pos, int32_t rows)
{
    const int32_t area = block->area;
    const int32_t terms = block->terms;

    for (; pos <= area - 4; pos += 4) {
        int32x4_t a = vdupq_n_s32(0);
        int32x4_t b = vdupq_n_s32(0);
        int32x4_t c = vdupq_n_s32(0);
        int32x4_t d = vdupq_n_s32(0);
        int32x4_t result[4];
        int32_t k = 0;

        for (; k <= terms - 4; k += 4) {
            const int8_t *w = block->weights + k;
            const int8_t *src = block->input + (size_t)k * area + pos;
            const int8x8_t x = graph_tail_zip(src, area);
            const int8x8_t y = graph_tail_zip(src + (size_t)2 * area, area);

            a = graph_quad_tail4(a, x, y, w);
            b = graph_quad_tail4(b, x, y, w + terms);

            if (rows >= 3) {
                c = graph_quad_tail4(c, x, y, w + 2 * terms);
            }

            if (rows == 4) {
                d = graph_quad_tail4(d, x, y, w + 3 * terms);
            }
        }

        /* 偶数输入通道最多剩下两路，此处不能再取四个权重。 */
        for (; k < terms; k++) {
            const int8_t *w = block->weights + k;
            const int8_t *src = block->input + (size_t)k * area + pos;
            uint32_t word;
            int16x4_t x;

            memcpy(&word, src, sizeof(word));
            x = vget_low_s16(vmovl_s8(vcreate_s8(word)));

            a = vmlal_n_s16(a, x, w[0]);
            b = vmlal_n_s16(b, x, w[terms]);

            if (rows >= 3) {
                c = vmlal_n_s16(c, x, w[2 * terms]);
            }

            if (rows == 4) {
                d = vmlal_n_s16(d, x, w[3 * terms]);
            }
        }

        result[0] = a;
        result[1] = b;
        result[2] = c;
        result[3] = d;

        for (int32_t j = 0; j < rows; j++) {
            const int32_t low = vminvq_s32(result[j]);
            const int32_t high = vmaxvq_s32(result[j]);
            const size_t at = ((size_t)j * area + pos) * sizeof(int32_t);

            memcpy(block->destination + at, &result[j], sizeof(result[j]));
            block->low[j] = low < block->low[j] ? low : block->low[j];
            block->high[j] = high > block->high[j] ? high : block->high[j];
        }
    }

    for (; pos < area; pos++) {
        int32_t totals[4] = {0};

        for (int32_t k = 0; k < terms; k++) {
            const int32_t value = block->input[(size_t)k * area + pos];

            for (int32_t j = 0; j < rows; j++) {
                totals[j] += value * block->weights[j * terms + k];
            }
        }

        for (int32_t j = 0; j < rows; j++) {
            const int32_t value = totals[j];
            const size_t at = ((size_t)j * area + pos) * sizeof(int32_t);

            memcpy(block->destination + at, &value, sizeof(value));
            block->low[j] = value < block->low[j] ? value : block->low[j];
            block->high[j] = value > block->high[j] ? value : block->high[j];
        }
    }
}

/**
 * @brief 按编译期行数展开内核。只保留当前行数需要的输入和累加器。
 * @param[in,out] block 共享输入、原始权重和已有的连续点积空间。
 * @param[in] rows 由调用点固定为 2、3 或 4，循环内不再动态判断宽度。
 * @param[in] paired 零为平面，一为分离交错，二为四通道连续块。
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline void graph_neon_panel(graph_panel_t *block, int32_t rows, int32_t paired)
{
    const int32_t terms = block->terms;
    const int32_t area = block->area;
    const size_t stride = (size_t)area * sizeof(int32_t);
    const int32x4_t upper = vdupq_n_s32(INT32_MAX);
    const int32x4_t lower = vdupq_n_s32(INT32_MIN);
    int32x4_t low[GRAPH_PANEL_ROWS] = {upper, upper, upper, upper};
    int32x4_t high[GRAPH_PANEL_ROWS] = {lower, lower, lower, lower};
    int32_t pos = 0;

    for (; pos <= area - GRAPH_QUAD_WIDTH; pos += GRAPH_QUAD_WIDTH) {
        graph_project_sum_t a = {0};
        graph_project_sum_t b = {0};
        graph_project_sum_t c = {0};
        graph_project_sum_t d = {0};
        int8_t *base = block->destination + (size_t)pos * sizeof(int32_t);
        int32_t k = 0;

        /* 交错结果在寄存器中被所有输出通道共享，不生成转置张量。 */
        for (; k <= terms - 4; k += 4) {
#if defined(GRAPH_DYNAMIC_GROUPED_INPUT)
            const size_t half = paired == 2 ? 16u : (size_t)area;
            const size_t column = paired == 2 ? 4 * (size_t)pos : (size_t)pos;
            const int8_t *row = block->input + (size_t)k * area + column;
            const int8_t *weights = block->weights + k;
            const int8x16_t i0 = vld1q_s8(row);
            const int8x16_t i1 = vld1q_s8(row + half);
            const int8x16_t i2 = vld1q_s8(row + 2 * half);
            const int8x16_t i3 = vld1q_s8(row + 3 * half);
#else
            const int8_t *row = block->input + (size_t)k * area + pos;
            const int8_t *weights = block->weights + k;
            const int8x16_t i0 = vld1q_s8(row);
            const int8x16_t i1 = vld1q_s8(row + area);
            const int8x16_t i2 = vld1q_s8(row + 2 * area);
            const int8x16_t i3 = vld1q_s8(row + 3 * area);
#endif
            const int8x16_t x = paired ? i0 : vzip1q_s8(i0, i1);
            const int8x16_t y = paired ? i1 : vzip2q_s8(i0, i1);
            const int8x16_t u = paired ? i2 : vzip1q_s8(i2, i3);
            const int8x16_t v = paired ? i3 : vzip2q_s8(i2, i3);

            graph_quad_four(&a, x, y, u, v, weights);
            graph_quad_four(&b, x, y, u, v, weights + terms);
            if (rows >= 3) {
                graph_quad_four(&c, x, y, u, v, weights + 2 * terms);
            }

            if (rows == 4) {
                graph_quad_four(&d, x, y, u, v, weights + 3 * terms);
            }
        }

        /* 输入通道数已经验证为偶数，余数只能是两个通道。 */
        if (k < terms) {
            const int8_t *row = block->input + (size_t)k * area + pos;
            const int8_t *weights = block->weights + k;
            const int8x16_t x = vld1q_s8(row);
            const int8x16_t y = vld1q_s8(row + area);

            graph_quad_accumulate(&a, x, y, weights);
            graph_quad_accumulate(&b, x, y, weights + terms);

            if (rows >= 3) {
                graph_quad_accumulate(&c, x, y, weights + 2 * terms);
            }

            if (rows == 4) {
                graph_quad_accumulate(&d, x, y, weights + 3 * terms);
            }
        }

        graph_quad_reduce(&a, &low[0], &high[0], base);
        graph_quad_reduce(&b, &low[1], &high[1], base + stride);

        if (rows >= 3) {
            graph_quad_reduce(&c, &low[2], &high[2], base + 2 * stride);
        }

        if (rows == 4) {
            graph_quad_reduce(&d, &low[3], &high[3], base + 3 * stride);
        }
    }

    for (int32_t j = 0; j < rows; j++) {
        block->low[j] = vminvq_s32(low[j]);
        block->high[j] = vmaxvq_s32(high[j]);
    }

    if (pos < area) {
        graph_panel_tail(block, pos, rows);
    }
}

/* 开关只影响是否尝试复用。具体形状和容量仍由调用方逐组检查。 */
#ifndef NN_GRAPH_USE_INPUT_PANEL
#define NN_GRAPH_USE_INPUT_PANEL GRAPH_INPUT_REUSE
#endif

#if NN_GRAPH_USE_INPUT_PANEL && defined(NN_GRAPH_COST_PANEL)
/**
 * @brief 预排输入先付出一次读写。完整输出组太少或短尾占比高时直接读取。
 * @param[in] plane 单通道位置数。
 * @param[in] spare 扣除输入面板后剩余的输出平面数。
 * @param[in] units 每个保留平面占一或四个字节平面。
 * @return 本层是否值得尝试预排。实际写入仍须通过逐组容量检查。
 */
static inline int32_t graph_panel_reuses(int32_t plane, int32_t spare, int32_t units)
{
    const int32_t groups = plane < 64 && plane % 16 != 0 ? 8 : 4;

    return plane >= 16 && spare >= 16 / units + 4 * (groups - 1);
}
#else
#define graph_panel_reuses(plane, spare, units) 1
#endif

#if NN_GRAPH_USE_INPUT_PANEL || (defined(GRAPH_DIRECT_LAYOUT) && defined(GRAPH_DYNAMIC_PAIRED_GATE))
/**
 * @brief 将完整十六列按四通道一组交错，缩短后续连续输出组的取数路径。
 * @pre 通道数是四的倍数。目标与所有未读输入、当前点积和记录区不相交。
 * @param[in] input 通道优先输入。
 * @param[in] area 每个平面的空间位置数。
 * @param[in] terms 输入通道数。
 * @param[out] pack 仅使用 floor(area / 16) × 16 × terms 字节。
 */
static void graph_panel_interleave(const int8_t *input, int32_t area, int32_t terms, int8_t *pack)
{
    for (int32_t pos = 0; pos <= area - 16; pos += 16) {
        for (int32_t k = 0; k < terms; k += 4) {
            const int8_t *row = input + (size_t)k * area + pos;
            const int8x16_t a = vld1q_s8(row);
            const int8x16_t b = vld1q_s8(row + area);
            const int8x16_t c = vld1q_s8(row + 2 * area);
            const int8x16_t d = vld1q_s8(row + 3 * area);

            vst1q_s8(pack, vzip1q_s8(a, b));
            vst1q_s8(pack + 16, vzip2q_s8(a, b));
            vst1q_s8(pack + 32, vzip1q_s8(c, d));
            vst1q_s8(pack + 48, vzip2q_s8(c, d));
            pack += 64;
        }
    }
}

/**
 * @brief 从连续输入片读取一组四行投影。只为通道对齐的完整输出块调用。
 * @pre 交错片在本组四个输出全部计算完成之前不会被覆盖。
 * @param[in,out] block 四路输入与输出，端点按输出通道独立保存。
 * @param[in] pack 已按空间块及通道交错的只读区。
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void graph_panel_packed(graph_panel_t *block, const int8_t *pack)
{
    const int32_t terms = block->terms;
    const int32_t area = block->area;
    const size_t stride = (size_t)area * sizeof(int32_t);
    const int32x4_t upper = vdupq_n_s32(INT32_MAX);
    const int32x4_t lower = vdupq_n_s32(INT32_MIN);
    int32x4_t low[GRAPH_PANEL_ROWS] = {upper, upper, upper, upper};
    int32x4_t high[GRAPH_PANEL_ROWS] = {lower, lower, lower, lower};
    int32_t pos = 0;

    for (; pos <= area - GRAPH_QUAD_WIDTH; pos += GRAPH_QUAD_WIDTH) {
        graph_project_sum_t a = {0};
        graph_project_sum_t b = {0};
        graph_project_sum_t c = {0};
        graph_project_sum_t d = {0};
        int8_t *base = block->destination + (size_t)pos * sizeof(int32_t);

        /* 一次顺序读取供四个输出通道共享，极值直接从累加寄存器归约。 */
        for (int32_t k = 0; k < terms; k += 4) {
            const int8_t *weights = block->weights + k;
            const int8x16_t x = vld1q_s8(pack);
            const int8x16_t y = vld1q_s8(pack + 16);
            const int8x16_t u = vld1q_s8(pack + 32);
            const int8x16_t v = vld1q_s8(pack + 48);

            pack += 64;
            graph_quad_four(&a, x, y, u, v, weights);
            graph_quad_four(&b, x, y, u, v, weights + terms);
            graph_quad_four(&c, x, y, u, v, weights + 2 * terms);
            graph_quad_four(&d, x, y, u, v, weights + 3 * terms);
        }
        graph_quad_reduce(&a, &low[0], &high[0], base);
        graph_quad_reduce(&b, &low[1], &high[1], base + stride);
        graph_quad_reduce(&c, &low[2], &high[2], base + 2 * stride);
        graph_quad_reduce(&d, &low[3], &high[3], base + 3 * stride);
    }

    for (int32_t j = 0; j < GRAPH_PANEL_ROWS; j++) {
        block->low[j] = vminvq_s32(low[j]);
        block->high[j] = vmaxvq_s32(high[j]);
    }

    if (pos < area) {
        graph_panel_tail(block, pos, GRAPH_PANEL_ROWS);
    }
}
#endif

#if defined(GRAPH_DIRECT_LAYOUT)
/**
 * @brief 直接读取上游交错的通道对，保留原有的极值归约和尾列逻辑。
 * @pre 输入通道数为四的倍数，当前四行点积全部可保存。
 * @param[in,out] block 输入、权重、连续点积区和四路极值。
 * @note 内联到整层循环时，编译器可能把循环不变量溢出至栈。
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void graph_panel_ready(graph_panel_t *block)
{
#if defined(GRAPH_DYNAMIC_GROUPED_INPUT) && !defined(GRAPH_DYNAMIC_PAIRED_GATE)
    graph_neon_panel(block, 4, 2);
#else
    graph_neon_panel(block, 4, 1);
#endif
}
#endif

#if defined(GRAPH_DIRECT_LAYOUT) && defined(GRAPH_DYNAMIC_PAIRED_GATE)                             \
    && defined(GRAPH_DYNAMIC_GROUPED_INPUT)
/** @brief 同一图内存在两种布局时，在进入点积前分开。 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void graph_panel_adjacent(graph_panel_t *block)
{
    graph_neon_panel(block, 4, 2);
}
#endif

/** @brief 只在整组输出的边界选择宽度，保持乘加内循环固定。 */
static void graph_neon_project(graph_panel_t *block, int32_t rows)
{
    if (rows == 4) {
        graph_neon_panel(block, 4, 0);
    } else if (rows == 3) {
        graph_neon_panel(block, 3, 0);
    } else {
        graph_neon_panel(block, 2, 0);
    }
}
#endif
