/**
 * @file graph_packed.h
 * @brief 动态 Q28 的局部卷积窗口。临时区仅借用本节点的空闲字节。
 */
#ifndef AI4C_GRAPH_PACKED_H_
#define AI4C_GRAPH_PACKED_H_

typedef struct graph_block {
    const int8_t *input;
    int8_t *output;
    int8_t *scratch;
    float *step;
} graph_block_t;

#if GRAPH_PACK_WINDOW
/* 用两个有符号半字表示一对通道，不更改源数组的布局和对齐要求。 */
static inline uint32_t graph_pack_pair(int8_t first, int8_t second)
{
    return (uint16_t)(int16_t)first | ((uint32_t)(uint16_t)(int16_t)second << 16);
}

static inline uint32_t graph_read_pair(const int8_t *bytes)
{
    uint32_t value;

    memcpy(&value, bytes, sizeof(value));

    return value;
}

/* 点积长度在导出时已按每项绝对值不超过 127² 校验。 */
static inline int32_t graph_mac_pair(uint32_t x, uint32_t w, int32_t sum)
{
#if GRAPH_USE_ARM_DSP
    return __smlad((int16x2_t)x, (int16x2_t)w, sum);
#else
    return sum + (int16_t)x * (int16_t)w + (int16_t)(x >> 16) * (int16_t)(w >> 16);
#endif
}
#endif

#if GRAPH_PACK_CONV && GRAPH_PACK_WINDOW
/* 与转换器 _packed_bytes 的上限一致。只保留一个输出通道块的权重和范围。 */
enum { GRAPH_BLOCK_CHANNELS = 16, GRAPH_STRIP = 8 };

typedef struct graph_strip {
    int32_t columns;
    int32_t pairs;
    int32_t width;
    int32_t pool;
} graph_strip_t;

/* 对每对通道沿宽度连续读写。奇数通道与零配对，不跨分组。 */
static inline void graph_pack_span(int8_t *dst, const int8_t *a, const int8_t *b, int32_t size)
{
    for (int32_t i = 0; i < size; i++) {
        const uint32_t value = graph_pack_pair(a[i], b == NULL ? 0 : b[i]);

        memcpy(dst + 4 * i, &value, sizeof(value));
    }
}

/* 权重按输出通道、输入通道对、核行、核列依次排放。每块只扩展一次。 */
static void graph_pack_filters(const graph_conv_t *cfg, const int8_t *source, int8_t *target,
                               int32_t count)
{
    const int32_t channels = cfg->inputs / cfg->groups;
    const int32_t size = cfg->spatial.kernel_width * cfg->spatial.kernel_height;

    for (int32_t oc = 0; oc < count; oc++) {
        for (int32_t ic = 0; ic < channels; ic += 2) {
            const int8_t *first = source + ic * size;
            const int8_t *second = ic + 1 < channels ? first + size : NULL;

            graph_pack_span(target, first, second, size);
            target += 4 * size;
        }

        source += channels * size;
    }
}

/* 内部块的相邻窗口共享重叠区。末块仅从输入读有效字节，其余清零。 */
static void graph_pack_strip(const graph_conv_t *cfg, const int8_t *input, int8_t *target,
                             int32_t count)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t plane = s->height * s->width;
    const int32_t channels = cfg->inputs / cfg->groups;
    const int32_t valid = count + s->kernel_width - 1;
    const int32_t stride = GRAPH_STRIP + s->kernel_width - 1;

    for (int32_t ic = 0; ic < channels; ic += 2) {
        for (int32_t y = 0; y < s->kernel_height; y++) {
            const int8_t *first = input + ic * plane + y * s->width;
            const int8_t *second = ic + 1 < channels ? first + plane : NULL;

            graph_pack_span(target, first, second, valid);
            if (count < GRAPH_STRIP) {
                memset(target + 4 * valid, 0, (size_t)(stride - valid) * 4u);
            }

            target += 4 * stride;
        }
    }
}

/* 每个核系数同时更新四个相邻输出。末块无效位置不会参与统计或写回。 */
static inline void graph_dot_window(const graph_strip_t *shape, const int8_t *window,
                                    const int8_t *kernel, int32_t sum[4])
{
    int32_t a = 0, b = 0, c = 0, d = 0;

    for (int32_t j = 0; j < shape->pairs; j++) {
        const int8_t *row = window + 4 * j * (GRAPH_STRIP + shape->width - 1);

        for (int32_t tap = 0; tap < shape->width; tap++) {
            const uint32_t weight = graph_read_pair(kernel + 4 * tap);
            const int8_t *v = row + 4 * tap;

            a = graph_mac_pair(graph_read_pair(v), weight, a);
            b = graph_mac_pair(graph_read_pair(v + 4), weight, b);
            c = graph_mac_pair(graph_read_pair(v + 8), weight, c);
            d = graph_mac_pair(graph_read_pair(v + 12), weight, d);
        }

        kernel += 4 * shape->width;
    }

    sum[0] = a;
    sum[1] = b;
    sum[2] = c;
    sum[3] = d;
}

typedef struct graph_limits {
    int32_t low;
    int32_t high;
    int32_t reverse;
} graph_limits_t;

/* 一次写入同一输出通道的连续片段。负 BN 使最大池化取较小累加值。 */
static inline void graph_write_strip(const graph_strip_t *shape, const int8_t *window,
                                     const int8_t *kernel, int8_t *output, graph_limits_t *limits)
{
    int32_t low = limits->low;
    int32_t high = limits->high;

    for (int32_t x = 0; x < shape->columns; x += 4) {
        int32_t sums[4];

        graph_dot_window(shape, window + 4 * x, kernel, sums);

        for (int32_t i = 0; i < 4 && x + i < shape->columns; i += shape->pool) {
            int32_t value = sums[i];

            if (shape->pool == 2) {
                const int32_t next = sums[i + 1];

                if (limits->reverse ? next < value : next > value) {
                    value = next;
                }
            }

            low = value < low ? value : low;
            high = value > high ? value : high;
            memcpy(output, &value, sizeof(value));
            output += sizeof(value);
        }
    }

    limits->low = low;
    limits->high = high;
}

/* 仅对步幅和膨胀为 1、无填充、单批次且保留累加值的卷积生成此调用。
 * 二维卷积逐输出行展开，二维池化仍由通用内核同步处理两行。 */
static inline int32_t graph_packed_conv(const graph_conv_t *cfg,
                                        const graph_q28_filter_t *filter,
                                        const graph_block_t *block)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t pairs = ((inputs + 1) / 2) * s->kernel_height;
    const int32_t terms = inputs * s->kernel_height * s->kernel_width;
    const int32_t packed = 4 * pairs * s->kernel_width;
    const int32_t pool = filter->pool_height == 1 ? 2 : 1;
    const int32_t width = s->output_width / pool;
    const int32_t area = s->output_height * width;
    const int32_t block_size = outputs < GRAPH_BLOCK_CHANNELS ? outputs : GRAPH_BLOCK_CHANNELS;
    int8_t *window = block->scratch + packed * block_size;
    graph_q28_scale_t scale = {.input = *block->step, .terms = terms};
    float peak = 0.0f;

    for (int32_t group = 0; group < cfg->groups; group++) {
        const int8_t *input = block->input + group * inputs * s->width * s->height;

        for (int32_t start = 0; start < outputs; start += block_size) {
            const int32_t first = group * outputs + start;
            const int32_t count = outputs - start < block_size ? outputs - start : block_size;
            graph_limits_t limits[GRAPH_BLOCK_CHANNELS];

            graph_pack_filters(cfg, filter->weights + first * terms, block->scratch, count);
            for (int32_t i = 0; i < count; i++) {
                const int32_t reverse = filter->bn_scale != NULL
                                        && filter->bn_scale[first + i] < 0.0f;

                limits[i] = (graph_limits_t){INT32_MAX, INT32_MIN, reverse};
            }

            for (int32_t y = 0; y < s->output_height; y++) {
                for (int32_t x = 0; x < width * pool; x += GRAPH_STRIP) {
                    const int32_t left = width * pool - x;
                    const int32_t valid = left < GRAPH_STRIP ? left : GRAPH_STRIP;
                    const graph_strip_t shape = {valid, pairs, s->kernel_width, pool};

                    graph_pack_strip(cfg, input + y * s->width + x, window, valid);

                    for (int32_t i = 0; i < count; i++) {
                        const int32_t index = (first + i) * area + y * width + x / pool;

                        graph_write_strip(&shape, window, block->scratch + i * packed,
                                          block->output + 4 * index, &limits[i]);
                    }
                }
            }

            /* 仍按每通道的真实步长合并量程，避免直接比较不同通道的累加值。 */
            for (int32_t i = 0; i < count; i++) {
                const float a = graph_q28_real(filter, first + i, limits[i].low, scale.input);
                const float b = graph_q28_real(filter, first + i, limits[i].high, scale.input);

                if (graph_q28_peak(filter, a, &peak) != CNN_NORMAL
                        || graph_q28_peak(filter, b, &peak) != CNN_NORMAL) {
                    return CNN_DATA_EXCEPTION;
                }
            }
        }
    }

    graph_q28_scale(&scale, peak);
    *block->step = scale.output;

    const graph_q28_layout_t layout = {1, cfg->outputs, area};

    graph_q28_pack(filter, &scale, block->output, layout);

    return CNN_NORMAL;
}
#endif

#endif
