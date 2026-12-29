/**
 * @file lite_kernels.h
 * @brief 已量化 INT8 图的 C99 内核。形状、通道上界和工作区偏移由转换器验证。
 */
#ifndef AI4C_LITE_KERNELS_H_
#define AI4C_LITE_KERNELS_H_

#include <string.h>

typedef struct lite_scale {
    int32_t multiplier;
    int32_t shift;
} lite_scale_t;

typedef struct lite_channel {
    int32_t bias;
    lite_scale_t scale;
} lite_channel_t;

typedef struct lite_factors {
    int32_t bias;
    int32_t multiplier;
} lite_factors_t;

typedef struct lite_range {
    int32_t zero;
    int32_t low;
    int32_t high;
} lite_range_t;

typedef struct lite_filter {
    const int8_t *weights;
    const lite_factors_t *params;
    const int8_t *shifts;
    int32_t input_h;
    int32_t input_w;
    int32_t input_c;
    int32_t input_zero;
    int32_t output_h;
    int32_t output_w;
    int32_t output_c;
    int32_t kernel;
    int32_t kernel_h;
    int32_t stride;
    int32_t top;
    int32_t left;
    int32_t terms;
    int32_t pitch;
    int32_t plane_size;
    lite_range_t range;
} lite_filter_t;

typedef struct lite_add {
    lite_scale_t first;
    lite_scale_t second;
    lite_scale_t output;
    int32_t zero_a;
    int32_t zero_b;
    lite_range_t range;
} lite_add_t;

/** @brief 位移另存为字节，消除每个通道三个无效的对齐字节。只在寄存器内还原。 */
static inline lite_channel_t lite_channel(const lite_filter_t *f, int32_t channel)
{
    const lite_factors_t pair = f->params[channel];
    const lite_channel_t value = {pair.bias, {pair.multiplier, f->shifts[channel]}};

    return value;
}

/**
 * @brief 先按 Q31 高位乘法向正方向处理半格，再按二次幂除法向远离零处理半格。
 * @pre 转换器已验证左移后的有符号范围。对负值用无符号幅度除法，避免依赖右移实现。
 */
static inline int32_t lite_rescale(int32_t value, lite_scale_t scale)
{
    const int32_t left = scale.shift > 0 ? scale.shift : 0;
    const int32_t right = scale.shift < 0 ? -scale.shift : 0;
    const int32_t expanded = value * (INT32_C(1) << left);
    const int64_t rounded = (int64_t)expanded * scale.multiplier + (INT64_C(1) << 30);

    /* 使用偏置将有符号向下取整变为无符号移位，结果在 INT32 范围内。 */
    const int64_t offset = INT64_C(1) << 62;
    const uint32_t upper = (uint32_t)((uint64_t)(rounded + offset) >> 31);
    const int32_t high = (int32_t)((int64_t)upper - (INT64_C(1) << 31));
    const uint32_t magnitude = high < 0 ? 0u - (uint32_t)high : (uint32_t)high;
    const uint32_t half = (UINT32_C(1) << right) >> 1;
    const int32_t result = (int32_t)((magnitude + half) >> right);

    return high < 0 ? -result : result;
}

/** @brief 在输出零点平移前截断，防止大倍率的加法溢出。 */
static inline int8_t lite_clip(int32_t value, lite_range_t range)
{
    const int32_t low = range.low - range.zero;
    const int32_t high = range.high - range.zero;
    const int32_t bounded = value < low ? low : (value > high ? high : value);

    return (int8_t)(bounded + range.zero);
}

/**
 * @brief 对已证明只需右移的卷积，使用算术右移修正负半格，保持两次独立舍入。
 * @pre 快路径已经证明 |sum| 小于 2^30，右移位数在 [1, 31]。
 */
static inline int8_t lite_quantize(int32_t sum, lite_scale_t scale, lite_range_t range)
{
#if LITE_RIGHT_ONLY && ((-1 >> 1) == -1) && ((-1LL >> 1) == -1)
#if GRAPH_ARM_DSP
    /* |sum| < 2^30，先倍增仍可用 INT32。高字恰好是原 Q31 第一次舍入的结果。 */
    const int64_t product = (int64_t)(sum * 2) * scale.multiplier + (INT64_C(1) << 31);
    const int32_t high = (int32_t)(product >> 32);
#else
    const int64_t product = (int64_t)sum * scale.multiplier + (INT64_C(1) << 30);
    const int32_t high = (int32_t)(product >> 31);
#endif
    const int32_t half = INT32_C(1) << (-scale.shift - 1);
    const int32_t value = (high + (high >> 31) + half) >> -scale.shift;

#if GRAPH_ARM_DSP && LITE_FULL_RANGE
    return (int8_t)__ssat(value + range.zero, 8);
#else
    return lite_clip(value, range);
#endif
#else
    return lite_clip(lite_rescale(sum, scale), range);
#endif
}

#if GRAPH_ARM_DSP
/** @brief 用半字面板喂给双乘加。只展开活跃输入，四个位置共享同一行权重。 */
static inline void lite_expand(const int8_t *src, int8_t *panel, int32_t terms)
{
    for (int32_t k = 0; k < terms; k += 4) {
        uint32_t bytes;

        (void)memcpy(&bytes, src + k, sizeof(bytes));
        const int16x2_t even = __sxtb16((int8x4_t)bytes);
        const int16x2_t odd = __sxtb16((int8x4_t)(bytes >> 8));

        (void)memcpy(panel + k * 8, &even, sizeof(even));
        (void)memcpy(panel + k * 8 + 16, &odd, sizeof(odd));
    }
}
#endif

/** @brief 将一个空间窗口写成一行。边界用输入零点补齐，补到整字的权重恒为零。 */
static void lite_window(const lite_filter_t *f, const int8_t *src, int32_t pos, int8_t *row)
{
    const int32_t y0 = (pos / f->output_w) * f->stride - f->top;
    const int32_t x0 = (pos % f->output_w) * f->stride - f->left;
    const int32_t begin = x0 < 0 ? -x0 : 0;
    const int32_t end = x0 + f->kernel > f->input_w ? f->input_w - x0 : f->kernel;

    (void)memset(row, f->input_zero, (size_t)f->terms);
    if (begin >= end) {
        return;
    }

    for (int32_t dy = 0; dy < f->kernel_h; dy++) {
        const int32_t y = y0 + dy;

        if ((uint32_t)y < (uint32_t)f->input_h) {
            const int32_t offset = (y * f->input_w + x0 + begin) * f->input_c;

            (void)memcpy(row + (dy * f->kernel + begin) * f->input_c, src + offset,
                         (size_t)(end - begin) * (size_t)f->input_c);
        }
    }
}

/** @brief 按输入通道对交织四个位置；尾部复制最后一个有效位置，写回时跳过。 */
static const int8_t *lite_pack(const lite_filter_t *f, const int8_t *src, int32_t pos,
                               int8_t *restrict panel)
{
    const int32_t count = f->output_h * f->output_w;
    const int32_t direct = f->kernel == 1 && f->kernel_h == 1 && f->stride == 1
        && f->top == 0 && f->left == 0
        && f->input_c == f->terms && f->input_w == f->output_w && f->input_h == f->output_h;

#if GRAPH_ARM_DSP
    int8_t *row = panel + 8 * f->terms;
#else
    /* 整组连续且无需补齐时，直接读取四个相邻像素。尾组不能越过输入末端。 */
    if (direct && pos <= count - 4) {
        return src + pos * f->terms;
    }

#endif
    for (int32_t lane = 0; lane < 4; lane++) {
        const int32_t at = pos + lane < count ? pos + lane : count - 1;

#if GRAPH_ARM_DSP
        const int8_t *pixels = row;

        if (direct) {
            pixels = src + at * f->input_c;
        } else {
            lite_window(f, src, at, row);
        }

        lite_expand(pixels, panel + lane * 4, f->terms);
#else
        lite_window(f, src, at, panel + lane * f->terms);
#endif
    }

    return panel;
}

#if GRAPH_ARM_DSP
/** @brief 通过定长拷贝读取两个半字，允许调用者提供字节对齐的工作区。 */
static inline int16x2_t lite_pair(const int8_t *src)
{
    int16x2_t value;

    (void)memcpy(&value, src, sizeof(value));

    return value;
}
#endif

#if defined(GRAPH_ARM_WIDE)
/** @brief 每条累加链处理 16 个字节。含 -128 权重时先分别拓宽，避免正溢出。 */
static inline int32x4_t lite_accumulate(int32x4_t acc, const int8_t *src, int8x16_t weights)
{
    const int8x16_t bytes = vld1q_s8(src);
    const int16x8_t low = vmull_s8(vget_low_s8(bytes), vget_low_s8(weights));

#if LITE_PAIR_SAFE
    /* 两个乘积的绝对值之和至多 2 × 128 × 127 = 32512。 */
    const int16x8_t pair = vmlal_s8(low, vget_high_s8(bytes), vget_high_s8(weights));

    return vpadalq_s16(acc, pair);
#else
    const int16x8_t high = vmull_s8(vget_high_s8(bytes), vget_high_s8(weights));

    return vpadalq_s16(vpadalq_s16(acc, low), high);
#endif
}
#endif

/**
 * @brief 四个位置独立累加。DSP 消费交织半字，NEON 和标量直接消费连续字节。
 * @pre terms 为四的倍数，最后不足四个的通道已填零。所有部分和均满足 INT32 上界。
 */
static inline void lite_dot(const int8_t *panel, const int8_t *weights, int32_t terms,
                            int32_t sums[4])
{
#if GRAPH_ARM_DSP
    int32_t a = sums[0];
    int32_t b = a;
    int32_t c = a;
    int32_t d = a;

    for (int32_t k = 0; k < terms; k += 4) {
        uint32_t word;

        (void)memcpy(&word, weights + k, sizeof(word));
        const int16x2_t even = __sxtb16((int8x4_t)word);
        const int16x2_t odd = __sxtb16((int8x4_t)(word >> 8));

        a = __smlad(lite_pair(panel), even, a);
        b = __smlad(lite_pair(panel + 4), even, b);
        c = __smlad(lite_pair(panel + 8), even, c);
        d = __smlad(lite_pair(panel + 12), even, d);
        a = __smlad(lite_pair(panel + 16), odd, a);
        b = __smlad(lite_pair(panel + 20), odd, b);
        c = __smlad(lite_pair(panel + 24), odd, c);
        d = __smlad(lite_pair(panel + 28), odd, d);
        panel += 32;
    }

    sums[0] = a;
    sums[1] = b;
    sums[2] = c;
    sums[3] = d;
#else
    const int8_t *p1 = panel + terms;
    const int8_t *p2 = p1 + terms;
    const int8_t *p3 = p2 + terms;
    int32_t k = 0;

#if defined(GRAPH_ARM_WIDE)
    int32x4_t a = vdupq_n_s32(0);
    int32x4_t b = a;
    int32x4_t c = a;
    int32x4_t d = a;

    for (; k <= terms - 16; k += 16) {
        const int8x16_t w = vld1q_s8(weights + k);

        a = lite_accumulate(a, panel + k, w);
        b = lite_accumulate(b, p1 + k, w);
        c = lite_accumulate(c, p2 + k, w);
        d = lite_accumulate(d, p3 + k, w);
    }

    const int32x2_t ab = vpadd_s32(vadd_s32(vget_low_s32(a), vget_high_s32(a)),
                                  vadd_s32(vget_low_s32(b), vget_high_s32(b)));
    const int32x2_t cd = vpadd_s32(vadd_s32(vget_low_s32(c), vget_high_s32(c)),
                                  vadd_s32(vget_low_s32(d), vget_high_s32(d)));

    vst1q_s32(sums, vaddq_s32(vld1q_s32(sums), vcombine_s32(ab, cd)));
#endif

    /* 余下的通道与标量后端共享同一个精确点积。 */
    for (; k < terms; k++) {
        const int32_t w = weights[k];

        sums[0] += panel[k] * w;
        sums[1] += p1[k] * w;
        sums[2] += p2[k] * w;
        sums[3] += p3[k] * w;
    }
#endif
}

/** @brief 同一通道内一行四个采样的乘加，卷积核尾部由转换器补零。 */
static inline int32_t lite_taps(const int8_t *x, const int8_t *w, int32_t sum)
{
#if GRAPH_ARM_DSP
    uint32_t v;
    uint32_t k;

    (void)memcpy(&v, x, sizeof(v));
    (void)memcpy(&k, w, sizeof(k));
    sum = __smlad(__sxtb16((int8x4_t)v), __sxtb16((int8x4_t)k), sum);

    return __smlad(__sxtb16((int8x4_t)(v >> 8)), __sxtb16((int8x4_t)(k >> 8)), sum);
#else
    for (int32_t j = 0; j < 4; j++) {
        sum += x[j] * w[j];
    }

    return sum;
#endif
}

/**
 * @brief 全连接直接读取一个输入向量，按 Q31 乘积单次舍入，无四列暂存。
 * @pre 左移上界已检查，移位量在 [1, 62]。负半格按向正方向的约定处理。
 */
static inline void lite_dense(const lite_filter_t *f, const int8_t *src, int8_t *dst)
{
    for (int32_t c = 0; c < f->output_c; c++) {
        const int8_t *weights = f->weights + c * f->terms;
        const lite_channel_t param = lite_channel(f, c);
        int32_t sum = param.bias;
        int32_t i = 0;

        for (; i <= f->input_c - 4; i += 4) {
            sum = lite_taps(src + i, weights + i, sum);
        }

        for (; i < f->input_c; i++) {
            sum += src[i] * weights[i];
        }

        const int32_t shift = 31 - param.scale.shift;
        const int64_t product = (int64_t)sum * param.scale.multiplier;
        const uint64_t half = UINT64_C(1) << (shift - 1);
        const uint64_t magnitude = product < 0 ? (uint64_t)(-product) : (uint64_t)product;
        const int32_t value = (int32_t)((magnitude + half - (uint64_t)(product < 0)) >> shift);

        dst[c] = lite_clip(product < 0 ? -value : value, f->range);
    }
}

/** @brief 从补好边界的单通道平面计算深度卷积。固定核宽交给编译器展开。 */
static inline void lite_depth_row(const lite_filter_t *f, const int8_t *plane, int8_t *restrict out,
                                  int32_t channel, int32_t kernel)
{
    const int32_t width = (kernel + 3) & ~3;
    const int8_t *weights = f->weights + channel * kernel * width;
    const lite_channel_t param = lite_channel(f, channel);
    const int32_t pitch = f->pitch;

    for (int32_t y = 0; y < f->output_h; y++) {
        int32_t x = 0;

#if GRAPH_ARM_DSP && !defined(__OPTIMIZE_SIZE__)
        /* 三列窗口右移一列后重新使用同四个字节。偶数列与奇数列互换角色，
         * 中间系数分别乘第 1、2 列。只在两个窗口都完整时读取四字节。 */
        if (kernel == 3 && f->stride == 1) {
            for (; x < f->output_w - 1; x += 2) {
                const int8_t *row = plane + y * pitch + x;
                const int32_t pos = (y * f->output_w + x) * f->output_c + channel;
                int32_t a = param.bias;
                int32_t b = param.bias;

                for (int32_t ky = 0; ky < 3; ky++) {
                    uint32_t v;
                    uint32_t k;

                    (void)memcpy(&v, row + ky * pitch, sizeof(v));
                    (void)memcpy(&k, weights + ky * 4, sizeof(k));

                    const int16x2_t even = __sxtb16((int8x4_t)v);
                    const int16x2_t odd = __sxtb16((int8x4_t)(v >> 8));
                    const int16x2_t outer = __sxtb16((int8x4_t)k);
                    const int32_t center = weights[ky * 4 + 1];

                    a = __smlad(even, outer, a);
                    b = __smlad(odd, outer, b);
                    a = __smlabb(odd, center, a);
                    b = __smlatb(even, center, b);
                }

                out[pos] = lite_quantize(a, param.scale, f->range);
                out[pos + f->output_c] = lite_quantize(b, param.scale, f->range);
            }
        }

#endif
        for (; x < f->output_w; x++) {
            const int8_t *row = plane + (y * pitch + x) * f->stride;
            int32_t sum = param.bias;

            for (int32_t ky = 0; ky < kernel; ky++) {
                for (int32_t kx = 0; kx < width; kx += 4) {
                    sum = lite_taps(row + ky * pitch + kx, weights + ky * width + kx, sum);
                }
            }

            const int32_t pos = (y * f->output_w + x) * f->output_c + channel;

            out[pos] = lite_quantize(sum, param.scale, f->range);
        }
    }
}

/** @brief 常见卷积核按宽度分派，其余合法宽度仍使用同一套数值规则。 */
static void lite_depth(const lite_filter_t *f, const int8_t *plane, int8_t *restrict out,
                       int32_t channel)
{
    switch (f->kernel) {
        case 3:
            lite_depth_row(f, plane, out, channel, 3);
            break;
        case 5:
            lite_depth_row(f, plane, out, channel, 5);
            break;
        case 7:
            lite_depth_row(f, plane, out, channel, 7);
            break;
        default:
            lite_depth_row(f, plane, out, channel, f->kernel);
            break;
    }
}

/** @brief 无法配对的深度卷积逐通道复制输入。原输入仍能供其它分支使用。 */
static inline void lite_separate(const lite_filter_t *f, const int8_t *src, int8_t *restrict out,
                                 int8_t *plane)
{
    (void)memset(plane, f->input_zero, (size_t)f->plane_size);
    for (int32_t c = 0; c < f->input_c; c++) {
        for (int32_t y = 0; y < f->input_h; y++) {
            int8_t *row = plane + (y + f->top) * f->pitch + f->left;

            for (int32_t x = 0; x < f->input_w; x++) {
                row[x] = src[(y * f->input_w + x) * f->input_c + c];
            }
        }

        lite_depth(f, plane, out, c);
    }
}

/** @brief 通道块描述符。只有深度卷积为中间张量的唯一消费者时才能复用平面。 */
typedef struct lite_block {
    const lite_filter_t *producer;
    const lite_filter_t *depth;
    int32_t channels;
} lite_block_t;

/** @brief 计算四个相邻位置，直接量化到最终输出或下一层使用的平面。 */
static inline void lite_project(const lite_filter_t *f, const int8_t *panel, int32_t channel,
                                int8_t *restrict dst, int32_t step, int32_t count)
{
    const lite_channel_t param = lite_channel(f, channel);
    int32_t sums[4] = {param.bias, param.bias, param.bias, param.bias};

    lite_dot(panel, f->weights + channel * f->terms, f->terms, sums);
    for (int32_t i = 0; i < count; i++) {
        dst[i * step] = lite_quantize(sums[i], param.scale, f->range);
    }
}

/* 多个调用点共享卷积实现，避免编译器将各层描述符复制到入口栈帧。 */
#if LITE_SHARE_CONV && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#define LITE_CONV_IMPL __attribute__((noinline, noclone))
#elif LITE_SHARE_CONV && defined(__clang__)
#define LITE_CONV_IMPL __attribute__((noinline))
#else
#define LITE_CONV_IMPL inline
#endif

/**
 * @brief 以独立通道为界缩短临时平面寿命，保留生产者完整的逐通道舍入和激活。
 * @pre 输入、输出、面板和工作平面互不重叠，分组数大于零。
 */
static LITE_CONV_IMPL void lite_convolve(const lite_block_t *block, const int8_t *src,
                                        int8_t *restrict out, int8_t *restrict panel)
{
    const lite_filter_t *f = block->producer;
    const lite_filter_t *depth = block->depth;
    const int32_t group = block->channels;
    int8_t *planes = panel + f->terms * 9;
    const int32_t area = f->output_h * f->output_w;
    const int32_t channels = f->output_c;
    const int32_t step = depth == NULL ? channels : 1;

    if (depth != NULL) {
        (void)memset(planes, depth->input_zero, (size_t)depth->plane_size * (size_t)group);
    }

    for (int32_t base = 0; base < channels; base += group) {
        const int32_t remain = channels - base;
        const int32_t count = group < remain ? group : remain;

        /* 平面内按行推进。行宽不是四的倍数时，最后一组不能写到右侧补边。 */
        for (int32_t pos = 0; pos < area;) {
            const int32_t x = pos % f->output_w;
            const int32_t y = pos / f->output_w;
            const int32_t left = depth == NULL ? area - pos : f->output_w - x;
            const int32_t lanes = left < 4 ? left : 4;
            const int32_t offset = depth == NULL ? pos * channels + base
                : (y + depth->top) * depth->pitch + x + depth->left;
            const int32_t pitch = depth == NULL ? 1 : depth->plane_size;
            int8_t *dst = (depth == NULL ? out : planes) + offset;

            const int8_t *patch = lite_pack(f, src, pos, panel);

            for (int32_t j = 0; j < count; j++) {
                lite_project(f, patch, base + j, dst + j * pitch, step, lanes);
            }

            pos += lanes;
        }

        /* 深度卷积不读取其他通道。消费完本组即可覆写中间平面。 */
        if (depth != NULL) {
            for (int32_t j = 0; j < count; j++) {
                lite_depth(depth, planes + j * depth->plane_size, out, base + j);
            }
        }
    }
}

#if LITE_HAS_ADD
/** @brief 多处残差共享一个核，限制内联导致的栈帧和指令增长。输入对齐后再相加。 */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
__attribute__((noinline, noclone))
#elif defined(__clang__)
__attribute__((noinline))
#endif
static void lite_residual(const lite_add_t *cfg, const int8_t *a, const int8_t *b,
                          int8_t *restrict out, int32_t count)
{
    for (int32_t i = 0; i < count; i++) {
        const int32_t x = lite_rescale(((int32_t)a[i] - cfg->zero_a) * 1048576, cfg->first);
        const int32_t y = lite_rescale(((int32_t)b[i] - cfg->zero_b) * 1048576, cfg->second);

        out[i] = lite_clip(lite_rescale(x + y, cfg->output), cfg->range);
    }
}

#endif

/** @brief 输入输出共享编码和零点。只扫描完整窗口，不访问尾部被截弃的位置。 */
static inline void lite_maximum(const int8_t *src, int8_t *dst, int32_t width, int32_t channels,
                                int32_t rows, int32_t kh, int32_t kw, lite_range_t range)
{
    for (int32_t y = 0; y < rows; y++) {
        for (int32_t x = 0; x < width / kw; x++) {
            const int8_t *start = src + (y * kh * width + x * kw) * channels;

            for (int32_t c = 0; c < channels; c++) {
                int32_t high = range.low;

                for (int32_t i = 0; i < kh; i++) {
                    for (int32_t j = 0; j < kw; j++) {
                        const int32_t value = start[(i * width + j) * channels + c];

                        high = value > high ? value : high;
                    }
                }

                *dst++ = (int8_t)(high < range.high ? high : range.high);
            }
        }
    }
}

/** @brief 全局平均池化在输入编码域完成，正负半格均向远离零舍入。 */
static inline void lite_average(const int8_t *src, int8_t *restrict dst, int32_t area,
                                int32_t channels, lite_range_t range)
{
    for (int32_t c = 0; c < channels; c++) {
        int32_t sum = 0;

        for (int32_t i = 0; i < area; i++) {
            sum += src[i * channels + c];
        }

        const int32_t mean = (sum + (sum < 0 ? -(area / 2) : area / 2)) / area;

        dst[c] = lite_clip(mean - range.zero, range);
    }
}

#endif
