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
typedef struct graph_conv {
    graph_spatial_t spatial;
    int32_t batches, inputs, outputs, groups;
#if GRAPH_RESIZE_WINDOW
    /* 非零时，窗口坐标属于逻辑大图，行距和通道跨度属于实际小图。 */
    int32_t source_width, source_plane, shift_y, shift_x;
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
typedef struct graph_dense {
    int32_t rows, inputs, outputs;
} graph_dense_t;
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

/* 最大池化支持膨胀窗口，仅在有效采样点之间比较。 */
static void graph_pool(const graph_pool_t *cfg, const float *input, float *output)
{
    const graph_spatial_t *s = &cfg->spatial;

    if (cfg->average) {
        graph_average_pool(cfg, input, output);
        return;
    }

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
                            value = fmaxf(value, source[iy * s->width + ix]);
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
/* 自适应池化与 PyTorch 一致，起点向下取整，终点向上取整。尺寸不能整除时窗口可重叠。 */
static void graph_adaptive(const graph_spatial_t *s, int32_t planes, const float *input,
                           float *output)
{
    for (int32_t plane = 0; plane < planes; plane++) {
        const float *source = input + plane * s->height * s->width;

        for (int32_t oy = 0; oy < s->output_height; oy++) {
            const int32_t y0 = (int32_t)((int64_t)oy * s->height / s->output_height);
            const int32_t y1 =
                1 + (int32_t)(((int64_t)(oy + 1) * s->height - 1) / s->output_height);

            for (int32_t ox = 0; ox < s->output_width; ox++) {
                const int32_t x0 = (int32_t)((int64_t)ox * s->width / s->output_width);
                const int32_t x1 =
                    1 + (int32_t)(((int64_t)(ox + 1) * s->width - 1) / s->output_width);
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
