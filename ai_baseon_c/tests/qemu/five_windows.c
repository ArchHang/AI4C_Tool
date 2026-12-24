/**
 * @file five_windows.c
 * @brief 用独立的带边界判断卷积核逐项核对导出器的五行窗口及尾部写入范围。
 */
#include <stdint.h>

/* 此独立探针只调用点积和窗口。整图验收另行编译，沿用导出的真实编码。 */
#define GRAPH_U8_HEAD 1
#include "model.c"

#if !defined(GRAPH_USE_FIVE) || GRAPH_FIVE_STEP == 2
#error "This probe requires the mixed-stride or the unit-stride window"
#endif

extern void qemu_write(const char *text);

/* 输入基址故意偏移一字节，权重包含两个对称极值。 */
enum { MAX_WIDTH = 41, HEIGHT = 6, PLANES = 3 };
static int8_t pixels[PLANES * MAX_WIDTH * HEIGHT + 1];
static int8_t kernel[PLANES * 25 + 1];

static int32_t reference(const graph_conv_t *cfg, int32_t y, int32_t x)
{
    const graph_spatial_t *s = &cfg->spatial;
    int32_t sum = 0;

    for (int32_t ic = 0; ic < cfg->inputs / cfg->groups; ic++) {
        for (int32_t k = 0; k < 25; k++) {
            const int32_t iy = y * s->stride_y + k / 5 - 2;
            const int32_t ix = x * s->stride_x + k % 5 - 2;

            if (iy >= 0 && iy < s->height && ix >= 0 && ix < s->width) {
                sum += pixels[1 + (ic * s->height + iy) * s->width + ix] * kernel[1 + 25 * ic + k];
            }
        }
    }

    return sum;
}

/* 池化裁去的奇数末列仍能作为前一个窗口的输入，不能缩短真实行宽。 */
static int check_width(int32_t width, int32_t stride, int32_t height, int32_t groups)
{
    const int32_t cols = (width + stride - 1) / stride;
    const int32_t rows = (height + stride - 1) / stride;
    const graph_conv_t cfg = {
        .spatial = {height, width, rows, cols, 5, 5, stride, stride, 2, 2, 1, 1},
        .inputs = groups == 2 ? 2 * PLANES : PLANES, .groups = groups
    };

#if defined(GRAPH_NEON_WINDOWS)
    const int32_t selected = 1;
#elif GRAPH_FIVE_STEP == 1
    const int32_t selected = cfg.inputs > cfg.groups;
#else
    const int32_t selected = stride == 2 && cols % 4 == 0;
#endif

    if (graph_five_matches(&cfg) != selected) {
        return 1;
    }

    for (int32_t y = 0; y < rows; y++) {
        const int32_t end = cols - ((y & 1) && (cols & 1));

        for (int32_t x = 0; x < end;) {
            const graph_window_t win = {y * stride - 2, x * stride - 2, end - x};
            int32_t sums[GRAPH_TILE_WIDTH + 1];

            for (int32_t i = 0; i <= GRAPH_TILE_WIDTH; i++) {
                sums[i] = INT32_MIN;
            }

#if defined(GRAPH_NEON_WINDOWS) || GRAPH_FIVE_STEP == 1
            /* 单平面也直接核对内核，自动调度的选择在上方独立检查。 */
            const int32_t n = graph_five_scan(&cfg, pixels + 1, kernel + 1, win, sums);
#else
            const int32_t n = stride == 2
                ? graph_five_scan(&cfg, pixels + 1, kernel + 1, win, sums)
                : graph_quad_int8(&cfg, pixels + 1, kernel + 1, win, sums);
#endif

            if (n <= 0 || n > GRAPH_TILE_WIDTH || n > end - x || sums[n] != INT32_MIN) {
                return 2;
            }

            for (int32_t i = 0; i < n; i++) {
                if (sums[i] != reference(&cfg, y, x + i)) {
                    return 3;
                }
            }

            x += n;
        }
    }

    return 0;
}

int run_models(void)
{
    for (size_t i = 0; i < sizeof(pixels); i++) {
        pixels[i] = i < 64 ? INT8_MIN : (int8_t)((int32_t)((i * 79) % 256) - 128);
    }

    for (size_t i = 0; i < sizeof(kernel); i++) {
        kernel[i] = (i / 5) % 2 ? 127 : -127;
    }

    const int32_t max_stride = GRAPH_FIVE_STEP == 1 ? 1 : 2;

    for (int32_t stride = 1; stride <= max_stride; stride++) {
        for (int32_t w = stride == 1 ? 4 : 16; w <= MAX_WIDTH; w++) {
            if (check_width(w, stride, HEIGHT, 1) || check_width(w, stride, 1, PLANES)
                || check_width(w, stride, HEIGHT - 1, 2)) {
                return 1;
            }
        }
    }

    /* 无符号头把有符号编码平移 128。核对满幅、非对齐起点和所有短尾。 */
    int32_t expected = 0;

    for (size_t i = 1; i < sizeof(kernel); i++) {
        pixels[i] = i % 3u == 0u ? INT8_MAX : (int8_t)((int32_t)i - 128);
        expected += ((int32_t)pixels[i] + 128) * kernel[i];

        if (graph_head_dot(pixels + 1, kernel + 1, i) != expected) {
            return 2;
        }
    }

    qemu_write("FIVE_OK\n");

    return 0;
}
