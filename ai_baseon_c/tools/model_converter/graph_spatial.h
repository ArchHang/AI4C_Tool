/**
 * @file graph_spatial.h
 * @brief 随模型导出的空间算子。张量按 NCHW 顺序连续存放。
 * 转换器在生成配置前检查有符号索引的乘积范围。
 */

#ifndef AI4C_GRAPH_SPATIAL_H_
#define AI4C_GRAPH_SPATIAL_H_

#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* 仅在权重来自慢速不可缓存存储时，由应用为一次卷积显式预留栈空间。
 * 容量不足以容纳当前滤波器时直接读取常量，不截断也不申请堆内存。 */
#ifndef NN_GRAPH_FILTER_CACHE_BYTES
#define NN_GRAPH_FILTER_CACHE_BYTES 0
#endif
#if NN_GRAPH_FILTER_CACHE_BYTES < 0 || NN_GRAPH_FILTER_CACHE_BYTES % 4 != 0
#error "NN_GRAPH_FILTER_CACHE_BYTES must be a nonnegative multiple of four"
#endif

typedef struct graph_spatial {
    int32_t height, width, output_height, output_width;
    int32_t kernel_height, kernel_width, stride_y, stride_x;
    int32_t pad_y, pad_x, dilation_y, dilation_x;
} graph_spatial_t;

typedef enum graph_activation {
    GRAPH_ACT_NONE,
    GRAPH_ACT_RELU,
    GRAPH_ACT_RELU6,
    GRAPH_ACT_HARDSWISH,
    GRAPH_ACT_HARDSIGMOID
} graph_activation_t;

typedef struct graph_post {
    const float *scale;
    const float *offset;
    graph_activation_t activation;
} graph_post_t;

#if GRAPH_CONV
/* 仅为显式指定的 Q28 窗口生成逐层选择。节点编号来自导出的计算图。
 * 未指定的层仍使用形状规则，默认构建不增加配置字段或运行时分支。 */
#if defined(GRAPH_LAYER_SCHEDULE) && GRAPH_LAYER_SCHEDULE && !defined(__OPTIMIZE_SIZE__) \
    && (defined(NN_GRAPH_PLAIN_LAYER) || defined(NN_GRAPH_DSP_LAYER)) \
    && defined(GRAPH_PACK_WINDOW) && GRAPH_PACK_WINDOW
#ifndef NN_GRAPH_PLAIN_LAYER
#define NN_GRAPH_PLAIN_LAYER (-1)
#endif
#ifndef NN_GRAPH_DSP_LAYER
#define NN_GRAPH_DSP_LAYER (-1)
#endif
#if NN_GRAPH_PLAIN_LAYER == NN_GRAPH_DSP_LAYER
#error "Conflicting selections for the same convolution"
#endif
#define GRAPH_LAYER_AUTO(i) ((i) != NN_GRAPH_PLAIN_LAYER && (i) != NN_GRAPH_DSP_LAYER)
#define GRAPH_LAYER_DSP_ALLOWED(i) ((i) != NN_GRAPH_PLAIN_LAYER)
#define GRAPH_LAYER_MIX GRAPH_USE_ARM_DSP
#else
#define GRAPH_LAYER_AUTO(i) 1
#define GRAPH_LAYER_DSP_ALLOWED(i) 1
#define GRAPH_LAYER_MIX 0
#endif

#if GRAPH_LAYER_MIX
/* 选择在常量初始化时完成。每层至多增加一个只读字，窗口内不查表。 */
#define GRAPH_LAYER_INIT(i, h, w, n) \
    ((i) == NN_GRAPH_DSP_LAYER || ((i) != NN_GRAPH_PLAIN_LAYER && GRAPH_PREFER_TAPS(h, w, n)))
#else
#define GRAPH_LAYER_INIT(i, h, w, n)
#endif

typedef struct graph_conv {
    graph_spatial_t spatial;
    int32_t batches, inputs, outputs, groups;
#if GRAPH_RESIZE_WINDOW
    /* 非零时，窗口坐标属于逻辑大图，行距和通道跨度属于实际小图。 */
    int32_t source_width, source_plane, shift_y, shift_x;
#endif
#if GRAPH_LAYER_MIX
    int32_t use_dsp_taps;
#endif
} graph_conv_t;

/* 卷积的分组、批次和逐通道量化都必须使用真实存储跨度。 */
static inline int32_t graph_input_plane(const graph_conv_t *cfg)
{
#if GRAPH_RESIZE_WINDOW
    if (cfg->source_width != 0) {
        return cfg->source_plane;
    }

#endif
    return cfg->spatial.height * cfg->spatial.width;
}

/* 按目标选择完整窗口的列数。编译器优先优化体积时仍逐列计算。 */
#ifdef __OPTIMIZE_SIZE__
enum { GRAPH_TILE_WIDTH = 1 };
#elif (defined(GRAPH_USE_NEON) && GRAPH_USE_NEON && !GRAPH_INT16) \
    || (defined(GRAPH_USE_RVV) && GRAPH_USE_RVV && !GRAPH_INT16)
enum { GRAPH_TILE_WIDTH = 8 };
#else
enum { GRAPH_TILE_WIDTH = 4 };
#endif

typedef struct graph_window {
    int32_t y;
    int32_t x;
    int32_t outputs;
} graph_window_t;

/* 卷积写回前按原顺序执行 BN 与激活，保留中间的浮点舍入。
 * 若乘加溢出，交给输出检查处理，不能让饱和激活掩盖这个错误。 */
static inline float graph_postprocess(float value, const graph_post_t *post, int32_t channel)
{
#if GRAPH_POST
    if (post == NULL) {
        return value;
    }

    if (post->scale != NULL) {
        value = value * post->scale[channel] + post->offset[channel];
    }

    if (!isfinite(value)) {
        return value;
    }

    switch (post->activation) {
        case GRAPH_ACT_RELU:
            return value > 0.0f ? value : 0.0f;
        case GRAPH_ACT_RELU6:
            return value <= 0.0f ? 0.0f : (value >= 6.0f ? 6.0f : value);
#if GRAPH_HARDSWISH
        case GRAPH_ACT_HARDSWISH:
            return nn_math_hardswish(value);
#endif
#if GRAPH_HARDSIGMOID
        case GRAPH_ACT_HARDSIGMOID:
            return nn_math_hardsigmoid(value);
#endif
        default:
            break;
    }
#else
    (void)post;
    (void)channel;
#endif

    return value;
}
#endif

#if GRAPH_LINEAR
#if defined(NN_GRAPH_NARROW_LAYER) && defined(GRAPH_Q28_LINEAR) && GRAPH_Q28_LINEAR                \
    && !GRAPH_Q28_STATIC
#define GRAPH_DENSE_TRIAL 1
#endif
typedef struct graph_dense {
    int32_t rows, inputs, outputs;
#if defined(GRAPH_NEON_PANEL8)
    int32_t panel_end; /* 完整的八行块覆盖的输出数。零表示按行存储。 */
#endif
#if defined(GRAPH_DENSE_DISPATCH) || defined(GRAPH_DENSE_TRIAL)
    int32_t wide;
#endif
#if defined(GRAPH_SPARSE_FC)
    int32_t sparse_bytes; /* 0 表示该矩阵维持稠密行序。 */
#endif
} graph_dense_t;

/* 混合图的 M7 提示由转换器按层生成。实测候选可在一个指定层降低并行度，
 * 其他层仍使用自动策略。常规单一策略没有第四个字段。 */
#if defined(GRAPH_DENSE_DISPATCH)
#define GRAPH_DENSE_DEFAULT(pair) (pair)
#else
#define GRAPH_DENSE_DEFAULT(pair) 1
#endif
#if defined(GRAPH_DENSE_TRIAL)
#define GRAPH_DENSE_HINT(layer, pair)                                                              \
    , ((layer) != NN_GRAPH_NARROW_LAYER && GRAPH_DENSE_DEFAULT(pair))
#elif defined(GRAPH_DENSE_DISPATCH)
#define GRAPH_DENSE_HINT(layer, pair) , (pair)
#else
#define GRAPH_DENSE_HINT(layer, pair)
#endif

#if defined(GRAPH_DENSE_TRIAL) && GRAPH_USE_NEON
#define GRAPH_DENSE_FOUR(cfg) ((cfg)->wide)
#else
#define GRAPH_DENSE_FOUR(cfg) 1
#endif
#if defined(GRAPH_DENSE_DISPATCH) || (defined(GRAPH_DENSE_TRIAL) && GRAPH_USE_ARM_DSP)
#define GRAPH_DENSE_PAIR(cfg) ((cfg)->wide)
#else
#define GRAPH_DENSE_PAIR(cfg) 1
#endif
#endif

#if GRAPH_POOL
typedef struct graph_pool {
    graph_spatial_t spatial;
    int32_t planes;
    int32_t average, include_pad;
    float divisor;
} graph_pool_t;

#ifndef GRAPH_Q28_ONLY_POOL
typedef struct graph_pool_span {
    int32_t first, last;
    int32_t count;
} graph_pool_span_t;

/* 只累加真实输入。计入补零时也要裁掉向上取整产生的越界部分。
 * 末端采用闭区间，避免把已校验的最大坐标再加一。 */
static inline graph_pool_span_t graph_average_span(int32_t start, int32_t kernel, int32_t size,
                                                   int32_t padding, int32_t include_pad)
{
    const int32_t end = start + (kernel - 1);
    const int32_t first = start < 0 ? 0 : start;
    const int32_t last = end < size ? end : size - 1;
    const int32_t padded_last = end < size + padding ? end : size + padding - 1;
    const int32_t count = include_pad ? padded_last - start + 1 : last - first + 1;
    const graph_pool_span_t span = {first, last, count};

    return span;
}

/* 平均池化的核内步长恒为 1。先确定有效行列再顺序求和，使连续窗口内
 * 不再逐元素判断边界，同时保留 PyTorch 的逐行累加次序。 */
static void graph_average_pool(const graph_pool_t *cfg, const float *input, float *output)
{
    const graph_spatial_t *s = &cfg->spatial;

    for (int32_t plane = 0; plane < cfg->planes; plane++) {
        const float *source = input + plane * s->height * s->width;

        for (int32_t oy = 0; oy < s->output_height; oy++) {
            const int32_t top = oy * s->stride_y - s->pad_y;
            const graph_pool_span_t rows =
                graph_average_span(top, s->kernel_height, s->height, s->pad_y, cfg->include_pad);

            for (int32_t ox = 0; ox < s->output_width; ox++) {
                const int32_t left = ox * s->stride_x - s->pad_x;
                const graph_pool_span_t cols =
                    graph_average_span(left, s->kernel_width, s->width, s->pad_x, cfg->include_pad);
                float sum = 0.0f;

                for (int32_t y = rows.first; y <= rows.last; y++) {
                    const float *row = source + y * s->width;

                    for (int32_t x = cols.first; x <= cols.last; x++) {
                        sum += row[x];
                    }
                }

                const float divisor =
                    cfg->divisor != 0.0f ? cfg->divisor : (float)(rows.count * cols.count);

                *output++ = sum / divisor;
            }
        }
    }
}

/* GCC 对 FPv4 和 FPv5 单精度配置可能给出相同的特征宏。按常规配置选择，
 * 在 M7 上运行 FPv4 目标文件时，可显式使用比较以避免逐项调用 fmaxf。 */
#ifndef NN_GRAPH_POOL_COMPARE
#if (GRAPH_ARM_M_FPU && !defined(__ARM_FPV5__) && !(__ARM_FP & 8)                                 \
     && !defined(__ARM_FEATURE_NUMERIC_MAXMIN)                                                    \
     && (!defined(NN_GRAPH_M_CORE) || NN_GRAPH_M_CORE == 4)                                        \
     && (!defined(__CORTEX_M) || __CORTEX_M == 4))                                                 \
    || (defined(__arm__) && defined(__ARM_ARCH_7A__) && defined(__ARM_FP) && (__ARM_FP & 4))
#define NN_GRAPH_POOL_COMPARE 1
#else
#define NN_GRAPH_POOL_COMPARE 0
#endif
#endif

#if NN_GRAPH_POOL_COMPARE != 0 && NN_GRAPH_POOL_COMPARE != 1
#error "NN_GRAPH_POOL_COMPARE must be 0 or 1"
#endif

/* 最大池化从负无穷开始，直接比较路径只接收已经检查过的有限输入。 */
static inline float graph_pool_max(float peak, float sample)
{
#if NN_GRAPH_POOL_COMPARE
    /* 相等时保留首次命中的样本。 */
    return sample > peak ? sample : peak;
#else
    return fmaxf(peak, sample);
#endif
}

/* 最大池化支持膨胀窗口，仅在有效采样点之间比较。 */
static void graph_pool(const graph_pool_t *cfg, const float *input, float *output)
{
    const graph_spatial_t *s = &cfg->spatial;

    if (cfg->average) {
        graph_average_pool(cfg, input, output);
        return;
    }

    /* 规划器证明读取不会落到已写区域后，才复用输入前缀。先读完整窗口，再正序写入。 */
    for (int32_t plane = 0; plane < cfg->planes; plane++) {
        const float *source = input + plane * s->height * s->width;

        for (int32_t oy = 0; oy < s->output_height; oy++) {
            for (int32_t ox = 0; ox < s->output_width; ox++) {
                float value = -INFINITY;

                for (int32_t y = 0; y < s->kernel_height; y++) {
                    const int32_t iy = oy * s->stride_y - s->pad_y + y * s->dilation_y;

                    if ((uint32_t)iy >= (uint32_t)s->height) {
                        continue;
                    }

                    for (int32_t x = 0; x < s->kernel_width; x++) {
                        const int32_t ix = ox * s->stride_x - s->pad_x + x * s->dilation_x;

                        if ((uint32_t)ix < (uint32_t)s->width) {
                            value = graph_pool_max(value, source[iy * s->width + ix]);
                        }
                    }
                }

                *output++ = value;
            }
        }
    }
}
#endif

#endif

#if GRAPH_ADAPTIVE
/* 导出时检查每个轴的输入长度与输出长度之积。通常只需 32 位无符号乘除。
 * 长序列可能两个轴长都合法，但计算窗口端点时乘积超过 32 位。 */
#if GRAPH_ADAPTIVE_32
typedef uint32_t graph_pool_index_t;
#else
typedef uint64_t graph_pool_index_t;
#endif

/* 自适应池化与 PyTorch 一致，起点向下取整，终点向上取整。尺寸不能整除时窗口可重叠。 */
static void graph_adaptive(const graph_spatial_t *s, int32_t planes, const float *input,
                           float *output)
{
    for (int32_t plane = 0; plane < planes; plane++) {
        const float *source = input + plane * s->height * s->width;

        for (int32_t oy = 0; oy < s->output_height; oy++) {
            const int32_t y0 = (int32_t)((graph_pool_index_t)oy * s->height / s->output_height);
            const int32_t y1 =
                1 + (int32_t)(((graph_pool_index_t)(oy + 1) * s->height - 1) / s->output_height);

            for (int32_t ox = 0; ox < s->output_width; ox++) {
                const int32_t x0 = (int32_t)((graph_pool_index_t)ox * s->width / s->output_width);
                const int32_t x1 =
                    1 + (int32_t)(((graph_pool_index_t)(ox + 1) * s->width - 1) / s->output_width);
                float sum = 0.0f;

                for (int32_t y = y0; y < y1; y++) {
                    for (int32_t x = x0; x < x1; x++) {
                        sum += source[y * s->width + x];
                    }
                }

                *output++ = sum / (float)((x1 - x0) * (y1 - y0));
            }
        }
    }
}
#endif

#endif /* AI4C_GRAPH_SPATIAL_H_ */
