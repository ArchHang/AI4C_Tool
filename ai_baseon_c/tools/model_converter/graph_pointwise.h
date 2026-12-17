/**
 * @file graph_pointwise.h
 * @brief 将四个相邻位置的 INT8 输入扩展一次，在多个静态 Q28 输出通道间复用。
 *        只读原权重，不改通道排列。面板和累加器共占 512 字节局部存储。
 */
#ifndef NN_GRAPH_DSP_PANEL
#define NN_GRAPH_DSP_PANEL 2
#endif

#if NN_GRAPH_DSP_PANEL < 0 || NN_GRAPH_DSP_PANEL > 2
#error "NN_GRAPH_DSP_PANEL must be 0, 1 or 2"
#endif

/* 内核型号只选择调度策略，使用 DSP 仍须通过指令集与后端检查。 */
#define GRAPH_PANEL_AUTO (NN_GRAPH_M_CORE == 4 || NN_GRAPH_M_CORE == 7)
#define GRAPH_PANEL_ENABLED (GRAPH_DSP_POINTWISE && (NN_GRAPH_DSP_PANEL == 1 || \
                              (NN_GRAPH_DSP_PANEL == 2 && GRAPH_PANEL_AUTO)))

#if GRAPH_PANEL_ENABLED
enum { GRAPH_PANEL_INPUTS = 32, GRAPH_PANEL_OUTPUTS = 16 };

typedef struct graph_panel {
    int16x2_t pairs[GRAPH_PANEL_INPUTS / 2][4];
} graph_panel_t;

/* 每四个通道与权重字节的排列配对，将扩展成本分摊到整个输出块。 */
static inline void graph_panel_fill(graph_panel_t *panel, const int8_t *input,
                                    int32_t plane, int32_t count)
{
    for (int32_t i = 0; i < count; i += 4) {
        for (int32_t j = 0; j < 2; j++) {
            const int8_t *x = input + (i + j) * plane;
            const uint32_t a = graph_load_four(x);
            const uint32_t b = graph_load_four(x + 2 * plane);
            const uint32_t lo = (a & 65535u) | (b << 16);
            const uint32_t hi = (a >> 16) | (b & 0xffff0000u);
            int16x2_t *p = panel->pairs[i / 2 + j];

            p[0] = __sxtb16((int8x4_t)lo);
            p[1] = graph_extend_odd(lo);
            p[2] = __sxtb16((int8x4_t)hi);
            p[3] = graph_extend_odd(hi);
        }
    }
}

/* 两次双半字乘加覆盖四通道。生成器已检查整行的 INT32 累加界。 */
static inline void graph_panel_dot(const graph_panel_t *panel, const int8_t *weights,
                                   int32_t count, int32_t sums[4])
{
    int32_t a = sums[0], b = sums[1], c = sums[2], d = sums[3];

    for (int32_t i = 0; i < count; i += 4) {
        const uint32_t w = graph_load_four(weights + i);
        const int16x2_t even = __sxtb16((int8x4_t)w);
        const int16x2_t odd = graph_extend_odd(w);
        const int16x2_t *x = panel->pairs[i / 2];
        const int16x2_t *y = panel->pairs[i / 2 + 1];

        a = __smlad(x[0], even, a);
        b = __smlad(x[1], even, b);
        c = __smlad(x[2], even, c);
        d = __smlad(x[3], even, d);
        a = __smlad(y[0], odd, a);
        b = __smlad(y[1], odd, b);
        c = __smlad(y[2], odd, c);
        d = __smlad(y[3], odd, d);
    }

    sums[0] = a;
    sums[1] = b;
    sums[2] = c;
    sums[3] = d;
}

/* 单独定位当前输出行及残差行。不得推进调用方持有的原始指针。 */
static inline graph_q28_target_t graph_panel_target(graph_q28_target_t dst, int32_t index)
{
    dst.data += index;

#if GRAPH_Q28_RESIDUAL
    if (dst.skip != NULL) {
        dst.skip += index;
    }

#endif
    return dst;
}

/* 输入和输出均为完整的连续平面，输入通道为 4 的倍数。
 * 外循环固定一组输出，限制权重访问范围并控制局部数组大小。 */
static void graph_panel_conv(const graph_conv_t *cfg, const int8_t *input,
                             const graph_q28_filter_t *filter, graph_q28_target_t output)
{
    const int32_t plane = graph_input_plane(cfg);
    const int32_t inputs = cfg->inputs;
    graph_panel_t panel;

    for (int32_t first = 0; first < cfg->outputs;) {
        const int32_t remaining = cfg->outputs - first;
        const int32_t rows = remaining < GRAPH_PANEL_OUTPUTS ? remaining : GRAPH_PANEL_OUTPUTS;
        int32_t pos = 0;

        for (; plane - pos >= 4; pos += 4) {
            int32_t sums[GRAPH_PANEL_OUTPUTS][4] = {0};

            /* 所有输入块都累加到同一组 INT32 中间量，只在最后舍入一次。 */
            for (int32_t ic = 0; ic < inputs;) {
                const int32_t left = inputs - ic;
                const int32_t count = left < GRAPH_PANEL_INPUTS ? left : GRAPH_PANEL_INPUTS;

                graph_panel_fill(&panel, input + ic * plane + pos, plane, count);

                for (int32_t oc = 0; oc < rows; oc++) {
                    const int8_t *weights = filter->weights + (first + oc) * inputs + ic;

                    graph_panel_dot(&panel, weights, count, sums[oc]);
                }

                ic += count;
            }

            /* 复用原定点路径，保留每行独立的乘数、偏置、查表和残差。 */
            for (int32_t oc = 0; oc < rows; oc++) {
                const int64_t *row = filter->rows + 2 * (first + oc);
                const int32_t index = (first + oc) * plane + pos;
                graph_q28_target_t dst = graph_panel_target(output, index);

                for (int32_t j = 0; j < 4; j++) {
                    const int64_t value = sums[oc][j] * graph_affine_gain(row) + row[1];

                    graph_q28_write(filter, &dst, value);
                }
            }
        }

        /* 剩余一到三列走标量路径，任何读写都不越过当前平面。 */
        for (int32_t oc = first; oc < first + rows && pos < plane; oc++) {
            const int64_t *row = filter->rows + 2 * oc;
            graph_q28_target_t dst = graph_panel_target(output, oc * plane + pos);

            for (int32_t j = pos; j < plane; j++) {
                int32_t sum = 0;

                for (int32_t ic = 0; ic < inputs; ic++) {
                    sum += input[ic * plane + j] * filter->weights[oc * inputs + ic];
                }

                graph_q28_write(filter, &dst, sum * graph_affine_gain(row) + row[1]);
            }
        }

        first += rows;
    }
}
#endif
