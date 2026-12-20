/**
 * @file graph_pool3.h
 * @brief 动态 Q28 的 3×3 卷积与 2×2 最大池化。按池化输出复用 4×4 输入。
 */
#ifndef AI4C_GRAPH_POOL3_H_
#define AI4C_GRAPH_POOL3_H_

/* 仅对单批次、单位步幅和膨胀、完整保留累加值的层生成入口。 */
#if GRAPH_LAYER_SCHEDULE && GRAPH_PACK_WINDOW && !defined(__OPTIMIZE_SIZE__) \
    && defined(NN_GRAPH_POOL3_LAYER)
#define GRAPH_POOL3_SELECTED(i) (NN_GRAPH_POOL3_LAYER == -1 || NN_GRAPH_POOL3_LAYER == (i))

typedef struct graph_pool3_io {
    const int8_t *input;
    int8_t *output;
    float *step;
} graph_pool3_io_t;

typedef struct graph_pool3_kernel {
    const int8_t *weights;
    int32_t inputs;
    int32_t plane;
    int32_t reverse;
} graph_pool3_kernel_t;

/* 内部的四个卷积窗口共用同一核行。每个通道读三个权重行，
 * 四个累加器只在通道计算结束后比较，避免保存整张卷积特征图。 */
static inline int32_t graph_pool3_inner(const graph_pool3_kernel_t *kernel,
                                        const int8_t *input, int32_t stride)
{
    const int8_t *weights = kernel->weights;
    int32_t a = 0;
    int32_t b = 0;
    int32_t c = 0;
    int32_t d = 0;

    for (int32_t i = 0; i < kernel->inputs; i++) {
        const int8_t *row = input + i * kernel->plane;

        for (int32_t y = 0; y < 3; y++) {
            const int8_t *next = row + stride;

            for (int32_t x = 0; x < 3; x++) {
                const int32_t w = weights[x];

                a += row[x] * w;
                b += row[x + 1] * w;
                c += next[x] * w;
                d += next[x + 1] * w;
            }

            weights += 3;
            row = next;
        }
    }

    a = graph_q28_pair(a, b, kernel->reverse);
    c = graph_q28_pair(c, d, kernel->reverse);

    return graph_q28_pair(a, c, kernel->reverse);
}

/* 外圈逐点裁剪。先验证坐标再取地址，不生成指向补零区域的指针。 */
static int32_t graph_pool3_border(const graph_pool3_kernel_t *kernel, const int8_t *input,
                                  const graph_spatial_t *s, graph_window_t win)
{
    int32_t best = kernel->reverse ? INT32_MAX : INT32_MIN;

    for (int32_t lane = 0; lane < 4; lane++) {
        const int32_t top = win.y + lane / 2;
        const int32_t left = win.x + lane % 2;
        int32_t sum = 0;

        for (int32_t i = 0; i < kernel->inputs; i++) {
            const int8_t *weights = kernel->weights + 9 * i;

            for (int32_t y = 0; y < 3; y++) {
                if ((uint32_t)(top + y) >= (uint32_t)s->height) {
                    continue;
                }

                const int8_t *row = input + i * kernel->plane + (top + y) * s->width;

                for (int32_t x = 0; x < 3; x++) {
                    if ((uint32_t)(left + x) < (uint32_t)s->width) {
                        sum += row[left + x] * weights[3 * y + x];
                    }
                }
            }
        }

        best = graph_q28_pair(best, sum, kernel->reverse);
    }

    return best;
}

/* 与通用 Q28 共用端点定标和原位压缩，分组时只移动输入平面起点。 */
static inline int32_t graph_pool3_run(const graph_conv_t *cfg,
                                      const graph_q28_filter_t *filter,
                                      const graph_pool3_io_t *io)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t plane = s->height * s->width;
    const int32_t area = (s->output_height / 2) * (s->output_width / 2);
    const graph_q28_layout_t layout = {1, cfg->outputs, area};
    graph_q28_scale_t scale = {.input = *io->step, .terms = 9 * inputs};
    int8_t *cursor = io->output;
    float peak = graph_q28_initial(filter);

    for (int32_t oc = 0; oc < cfg->outputs; oc++) {
        const int8_t *group = io->input + (oc / outputs) * inputs * plane;
        const graph_pool3_kernel_t kernel = {
            filter->weights + oc * scale.terms, inputs, plane,
            filter->bn_scale != NULL && filter->bn_scale[oc] < 0.0f
        };
        int32_t low = INT32_MAX;
        int32_t high = INT32_MIN;

        /* 奇数尾部不进入池化。仅完整的内部窗口可按固定跨度直接取数。 */
        for (int32_t y = 0; y < s->output_height / 2; y++) {
            const int32_t top = 2 * y - s->pad_y;

            for (int32_t x = 0; x < s->output_width / 2; x++) {
                const int32_t left = 2 * x - s->pad_x;
                int32_t value;

                if (top >= 0 && top <= s->height - 4 && left >= 0 && left <= s->width - 4) {
                    value = graph_pool3_inner(&kernel, group + top * s->width + left, s->width);
                } else {
                    const graph_window_t win = {top, left, 2};

                    value = graph_pool3_border(&kernel, group, s, win);
                }

                low = value < low ? value : low;
                high = value > high ? value : high;
                memcpy(cursor, &value, sizeof(value));
                cursor += sizeof(value);
            }
        }

        /* 负 BN 系数会交换两个端点的顺序，两端都要参与量程统计。 */
        const float a = graph_q28_real(filter, oc, low, scale.input);
        const float b = graph_q28_real(filter, oc, high, scale.input);

        graph_track_limit(&scale, low, high);
        if (graph_q28_peak(filter, a, &peak) != CNN_NORMAL
                || graph_q28_peak(filter, b, &peak) != CNN_NORMAL) {
            return CNN_DATA_EXCEPTION;
        }
    }

    graph_q28_scale(&scale, peak, filter);
    *io->step = scale.output;
    graph_q28_pack(filter, &scale, io->output, layout, peak);

    return CNN_NORMAL;
}
#else
#define GRAPH_POOL3_SELECTED(i) 0
#endif
#endif
