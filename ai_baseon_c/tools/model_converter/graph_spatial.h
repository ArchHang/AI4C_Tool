/**
 * @file graph_spatial.h
 * @brief Scalar spatial operators embedded in the generated model translation unit.
 * Tensors are contiguous in NCHW order. The exporter bounds all signed index
 * products before emitting a configuration.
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

#if GRAPH_CONV
typedef struct graph_conv {
    graph_spatial_t spatial;
    int32_t batches, inputs, outputs, groups;
} graph_conv_t;

/* With a size-optimized GCC/Clang build, omit the four-lane convolution path. */
#ifdef __OPTIMIZE_SIZE__
enum { GRAPH_TILE_WIDTH = 1 };
#else
enum { GRAPH_TILE_WIDTH = 4 };
#endif

typedef struct graph_window {
    int32_t y;
    int32_t x;
    int32_t outputs;
} graph_window_t;
#endif

#if GRAPH_LINEAR
typedef struct graph_dense {
    int32_t rows, inputs, outputs;
} graph_dense_t;
#endif

#if GRAPH_QUANTIZE
static inline float graph_rescale(int32_t sum, float weight_scale, float input_scale)
{
    const float weighted = (float)sum * weight_scale;
#if GRAPH_WIDE_RESCALE
    /* A very large weight and small input can still give a finite result. */
    if (!isfinite(weighted)) {
        return ((float)sum * input_scale) * weight_scale;
    }
#endif
    return weighted * input_scale;
}

/* The graph entry and producer both reject nonfinite values. With this contract
 * ordinary comparisons suffice for the maximum and clamp. Divide before rounding
 * so a reciprocal approximation cannot move a half-way input to the next code. */
static float graph_quantize(const float *input, size_t count, int8_t *codes)
{
    float maximum = 0.0f;
    for (size_t i = 0; i < count; i++) {
        const float magnitude = fabsf(input[i]);
        if (magnitude > maximum) {
            maximum = magnitude;
        }
    }
    const float scale = fmaxf(maximum / 127.0f, 1e-12f);
    for (size_t i = 0; i < count; i++) {
        float value = input[i] / scale;
        if (value > 127.0f) {
            value = 127.0f;
        } else if (value < -127.0f) {
            value = -127.0f;
        }
        codes[i] = (int8_t)lrintf(value);
    }
    return scale;
}
#endif

#if GRAPH_POOL
typedef struct graph_pool {
    graph_spatial_t spatial;
    int32_t planes;
    int32_t average, include_pad;
    float divisor;
} graph_pool_t;

/* Padding contributes zeros to average pooling when requested. Ceil-mode
 * windows may extend past even the padded boundary; these cells never count. */
static void graph_pool(const graph_pool_t *cfg, const float *input, float *output)
{
    const graph_spatial_t *s = &cfg->spatial;
    for (int32_t plane = 0; plane < cfg->planes; plane++) {
        const float *source = input + plane * s->height * s->width;
        for (int32_t oy = 0; oy < s->output_height; oy++) {
            for (int32_t ox = 0; ox < s->output_width; ox++) {
                float value = cfg->average ? 0.0f : -INFINITY;
                int32_t count = 0;
                for (int32_t y = 0; y < s->kernel_height; y++) {
                    const int32_t iy = oy * s->stride_y - s->pad_y + y * s->dilation_y;
                    for (int32_t x = 0; x < s->kernel_width; x++) {
                        const int32_t ix = ox * s->stride_x - s->pad_x + x * s->dilation_x;
                        if ((uint32_t)iy < (uint32_t)s->height
                            && (uint32_t)ix < (uint32_t)s->width) {
                            const float sample = source[iy * s->width + ix];
                            value = cfg->average ? value + sample : fmaxf(value, sample);
                            count++;
                        } else if (cfg->include_pad && iy < s->height + s->pad_y
                                   && ix < s->width + s->pad_x) {
                            count++;
                        }
                    }
                }
                const float divisor = cfg->divisor != 0.0f ? cfg->divisor : (float)count;
                *output++ = cfg->average ? value / divisor : value;
            }
        }
    }
}
#endif

#if GRAPH_ADAPTIVE
/* PyTorch adaptive pooling regions can overlap for non-divisible axes. */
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
