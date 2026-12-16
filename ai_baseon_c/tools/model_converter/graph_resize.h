/**
 * @file graph_resize.h
 * @brief 固定形状的 NCL / NCHW 上采样。仅访问调用方的工作区及只读坐标表。
 */

#ifndef AI4C_GRAPH_RESIZE_H_
#define AI4C_GRAPH_RESIZE_H_

#include <stdint.h>
#include <string.h>

typedef struct graph_resize {
    int32_t planes, height, width;
    int32_t rows, cols;
} graph_resize_t;

typedef struct graph_coords {
    const int32_t *y, *x;
    const float *fy, *fx;
} graph_coords_t;

/* 最近邻整倍扩展。高地址行先写，行内也自右向左，允许原地扩展低分辨率前缀。
 * 先将当前元素完整读入局部变量，避免同址 memcpy 以及不同类型的别名访问。 */
static inline void graph_repeat(const graph_resize_t *cfg, const void *input,
                                void *output, size_t bytes)
{
    const unsigned char *src = input;
    unsigned char *dst = output;
    const int32_t sy = cfg->rows / cfg->height;
    const int32_t sx = cfg->cols / cfg->width;
    const size_t pitch = (size_t)cfg->cols * bytes;

    for (int32_t r = cfg->planes * cfg->height; r-- > 0;) {
        const unsigned char *row = src + (size_t)r * cfg->width * bytes;
        unsigned char *line = dst + (size_t)r * sy * pitch;

        if (bytes == 1u && sx == 2) {
            /* 两个字节内容相同，大小端结果一致。memcpy 不要求半字对齐。 */
            for (int32_t x = cfg->width; x-- > 0;) {
                const uint16_t pair = (uint16_t)(row[x] * 257u);

                memcpy(line + 2 * x, &pair, sizeof(pair));
            }
        } else {
            for (int32_t x = cfg->width; x-- > 0;) {
                unsigned char value[sizeof(float)];

                memcpy(value, row + (size_t)x * bytes, bytes);

                for (int32_t k = 0; k < sx; k++) {
                    memcpy(line + (size_t)(x * sx + k) * bytes, value, bytes);
                }
            }
        }

        /* 垂直重复整行，利用连续地址读写。 */
        for (int32_t k = 1; k < sy; k++) {
            memcpy(line + (size_t)k * pitch, line, pitch);
        }
    }
}

/* 非整倍最近邻。转换时确定每个输出点的源索引，运行时只搬运原始字节。 */
static inline void graph_gather(const graph_resize_t *cfg, const graph_coords_t *coords,
                                const void *input, void *output, size_t bytes)
{
    const unsigned char *src = input;
    unsigned char *dst = output;

    for (int32_t c = 0; c < cfg->planes; c++) {
        for (int32_t y = 0; y < cfg->rows; y++) {
            const unsigned char *row = src + (size_t)coords->y[y] * cfg->width * bytes;

            for (int32_t x = 0; x < cfg->cols; x++) {
                memcpy(dst, row + (size_t)coords->x[x] * bytes, bytes);
                dst += bytes;
            }
        }

        src += (size_t)cfg->height * cfg->width * bytes;
    }
}

/* 权重为零时只读端点，单像素轴和最右、最下边界也能安全访问。 */
static inline float graph_lerp(float a, float b, float fraction)
{
    return fraction == 0.0f ? a : (1.0f - fraction) * a + fraction * b;
}

/* 高度为 1 时自然退化为一维线性插值。坐标和权重按两条轴共享。 */
static inline void graph_resize_linear(const graph_resize_t *cfg, const graph_coords_t *coords,
                                       const float *input, float *output)
{
    for (int32_t c = 0; c < cfg->planes; c++) {
        for (int32_t y = 0; y < cfg->rows; y++) {
            const int32_t iy = coords->y[y];
            const float *top = input + iy * cfg->width;
            const float *bottom = iy + 1 < cfg->height ? top + cfg->width : top;
            const float fy = coords->fy[y];

            for (int32_t x = 0; x < cfg->cols; x++) {
                const int32_t ix = coords->x[x];
                const int32_t next = ix + 1 < cfg->width ? ix + 1 : ix;
                const float fx = coords->fx[x];
                const float a = graph_lerp(top[ix], top[next], fx);
                const float b = graph_lerp(bottom[ix], bottom[next], fx);

                *output++ = graph_lerp(a, b, fy);
            }
        }

        input += cfg->height * cfg->width;
    }
}

/* 半像素坐标 ((i + 0.5) / scale - 0.5)。仅用于 scale 整除 512 的放大。
 * 转换器限制轴长，坐标和最后的加权和都在有符号 32 位范围内。 */
static inline int32_t graph_half_pixel(int32_t i, int32_t step, int32_t length)
{
    const int32_t position = (2 * i + 1) * step - 512;
    const int32_t last = (length - 1) * 1024;

    if (position < 0) {
        return 0;
    }

    return position > last ? last : position;
}

/* 两次插值后再一次性舍入到最近偶数，避免沿两个方向分别舍入的偏差。
 * 最大绝对值为 127 * 1024 * 1024，保持输入的 INT8 步长和零点。 */
static inline void graph_resize_linear_s8(const graph_resize_t *cfg,
                                          const int8_t *input, int8_t *output)
{
    const int32_t step_y = 512 / (cfg->rows / cfg->height);
    const int32_t step_x = 512 / (cfg->cols / cfg->width);

    for (int32_t c = 0; c < cfg->planes; c++) {
        for (int32_t y = 0; y < cfg->rows; y++) {
            const int32_t py = graph_half_pixel(y, step_y, cfg->height);
            const int32_t iy = py >> 10;
            const int32_t fy = py & 1023;
            const int8_t *top = input + iy * cfg->width;
            const int8_t *bottom = iy + 1 < cfg->height ? top + cfg->width : top;

            for (int32_t x = 0; x < cfg->cols; x++) {
                const int32_t px = graph_half_pixel(x, step_x, cfg->width);
                const int32_t ix = px >> 10;
                const int32_t next = ix + 1 < cfg->width ? ix + 1 : ix;
                const int32_t fx = px & 1023;
                const int32_t a = (1024 - fx) * top[ix] + fx * top[next];
                const int32_t b = (1024 - fx) * bottom[ix] + fx * bottom[next];
                const int32_t value = (1024 - fy) * a + fy * b;
                const int32_t magnitude = value < 0 ? -value : value;
                const int32_t code = (magnitude + 524287 + ((magnitude >> 20) & 1)) >> 20;

                *output++ = (int8_t)(value < 0 ? -code : code);
            }
        }

        input += cfg->height * cfg->width;
    }
}

#endif
