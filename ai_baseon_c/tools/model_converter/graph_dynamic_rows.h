/**
 * @file graph_dynamic_rows.h
 * @brief Cortex-M7 动态深度卷积。缓存纵向重叠的输入行，完整保留每个通道的累加范围。
 */
#if defined(GRAPH_DYNAMIC_ROWS) && GRAPH_SPECIAL_M7 && NN_GRAPH_USE_WINDOW
#define GRAPH_USE_DYNAMIC_ROWS 1

/* 三点和五点核用 76 字节行距，七点核用 56 字节。复用同一个 392 字节行区。 */
enum { GRAPH_ROW_PITCH = 56, GRAPH_ROW_COUNT = 7, GRAPH_SHORT_PITCH = 76 };

/** @brief 仅接收无膨胀、同宽高核、居中补零的原始有符号平面。 */
static inline int32_t graph_dynamic_rows_match(const graph_conv_t *cfg)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t k = s->kernel_width;

    return cfg->groups == cfg->inputs && cfg->groups == cfg->outputs && cfg->inputs > 1
        && s->kernel_height == k && (k == 3 || k == 5 || k == 7)
        && s->stride_x == s->stride_y && (s->stride_x == 1 || s->stride_x == 2)
        && s->pad_x == k / 2 && s->pad_y == k / 2
        && s->dilation_x == 1 && s->dilation_y == 1 && s->width <= (k == 7 ? 40 : 64)
        && s->output_width >= 3 && s->output_height >= 3;
}

/**
 * @brief 在同一行内计算两个相邻的输出窗口。
 * @pre k 为 3 或 5，步幅为 1 或 2。缓冲区从 x 起至少保留 k + step 字节。
 * @param[in] x 首窗口的第一个输入。
 * @param[in] w 补齐到八字节的权重行。
 * @param[in] k 有效抽头数。
 * @param[in] step 两个窗口的列间距。
 * @param[in,out] pair 两个位置的 INT32 部分和。
 */
static inline void graph_row_pair(const int8_t *x, const int8_t *w, int32_t k, int32_t step,
                                  int32_t pair[2])
{
    const uint32_t a = graph_load_four(w);
    const uint32_t u = graph_load_four(x);
    const int16x2_t even = __sxtb16((int8x4_t)a);
    const int16x2_t at = __sxtb16((int8x4_t)u);
    const int16x2_t next = graph_extend_odd(u);
    int16x2_t shift = next;

    /* 步幅一的第二个窗口直接使用奇数列。步幅二改取第 2、4 列。 */
    if (step == 2) {
        shift = graph_extend_odd(graph_load_four(x + 1));
    }

    pair[0] = __smlad(even, at, pair[0]);
    pair[1] = __smlad(even, shift, pair[1]);

    if (k == 3) {
        pair[0] += x[1] * w[1];
        pair[1] += x[1 + step] * w[1];
    } else {
        const int16x2_t odd = graph_extend_odd(a);
        const int16x2_t right = __sxtb16((int8x4_t)graph_load_four(x + step + 1));

        pair[0] = __smlad(odd, next, pair[0]) + x[4] * w[4];
        pair[1] = __smlad(odd, right, pair[1]) + x[4 + step] * w[4];
    }
}

/** @brief 每次输入四个相邻输出共享一对扩展后的权重，补齐的系数恒为零。 */
static inline void graph_dynamic_taps(const int8_t *row, const int8_t *weights,
                                       int32_t stride, int32_t sums[4])
{
    const uint32_t w = graph_load_four(weights);
    const int16x2_t even = __sxtb16((int8x4_t)w);
    const int16x2_t odd = graph_extend_odd(w);

    for (int32_t i = 0; i < 4; i++) {
        const uint32_t v = graph_load_four(row + i * stride);
        const int32_t part = __smlad(__sxtb16((int8x4_t)v), even, sums[i]);

        sums[i] = __smlad(graph_extend_odd(v), odd, part);
    }
}

/**
 * @brief 仅在首遍调用。按步幅轮换行，尾块无效列既不写回，也不参与峰值归约。
 * @note 将行缓存限制在本函数的栈帧，防止挤占逐点卷积的寄存器和栈寻址范围。
 * @pre 已通过 graph_dynamic_rows_match。输入不与待写区重叠。
 * @param[in] s 方核、同向步幅、居中补零的几何信息。
 * @param[in] input 当前输入平面。
 * @param[in] weights 当前通道的连续卷积核。
 * @param[out] output 独占 INT32 空间，空指针表示只统计量程。
 * @param[out] range 本平面所有有效点积的最小值和最大值。
 */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static void graph_dynamic_rows(const graph_spatial_t *s, const int8_t *input,
                               const int8_t *weights, int8_t *output, int32_t range[2])
{
    const int32_t k = s->kernel_width;
    const int32_t step = s->stride_x;
    const int32_t pad = k / 2;
    const int32_t pitch = k == 7 ? GRAPH_ROW_PITCH : GRAPH_SHORT_PITCH;
    int8_t data[GRAPH_ROW_COUNT * GRAPH_ROW_PITCH] = {0};
    int8_t coeff[GRAPH_ROW_COUNT][8] = {{0}};
    const int8_t *lines[GRAPH_ROW_COUNT];
    int32_t next = 0;
    int32_t slot = 0;
    int32_t low = INT32_MAX;
    int32_t high = INT32_MIN;

    for (int32_t i = 0; i < k; i++) {
        (void)memcpy(coeff[i], weights + i * k, (size_t)k);
    }

    for (int32_t y = 0; y < s->output_height; y++) {
        /* 只替换已被上个窗口消费完的行，底边必须清掉旧数据。 */
        while (next < y * step + k) {
            const int32_t src_y = next - pad;

            if ((uint32_t)src_y < (uint32_t)s->height) {
                (void)memcpy(data + slot * pitch + pad, input + src_y * s->width, (size_t)s->width);
            } else if (src_y >= s->height) {
                (void)memset(data + slot * pitch + pad, 0, (size_t)s->width);
            }

            slot = slot + 1 == k ? 0 : slot + 1;
            next++;
        }

        for (int32_t i = 0; i < k; i++) {
            lines[i] = data + (slot + i < k ? slot + i : slot + i - k) * pitch;
        }

        if (k == 3 || k == 5) {
            /* 尾端奇列回退一个位置。重复部分写入相同点积，不影响极值。 */
            for (int32_t x = 0; x < s->output_width; x += 2) {
                const int32_t pos = x < s->output_width - 1 ? x : x - 1;
                int32_t pair[2] = {0};

                if (k == 3) {
                    for (int32_t i = 0; i < 3; i++) {
                        graph_row_pair(lines[i] + pos * step, coeff[i], 3, step, pair);
                    }
                } else {
                    for (int32_t i = 0; i < 5; i++) {
                        graph_row_pair(lines[i] + pos * step, coeff[i], 5, step, pair);
                    }
                }

                /* 只有两个窗口均完成后才能更新本平面的真实范围。 */
                low = pair[0] < low ? pair[0] : low;
                high = pair[0] > high ? pair[0] : high;
                low = pair[1] < low ? pair[1] : low;
                high = pair[1] > high ? pair[1] : high;

                if (output != NULL) {
                    const size_t offset = (size_t)y * s->output_width + pos;

                    memcpy(output + offset * sizeof(int32_t), pair, sizeof(pair));
                }
            }

            continue;
        }

        /* 七点核的四列尾块可能多读三步。最远字节下标为 39 + 3×2 + 7 = 52。 */
        for (int32_t x = 0; x < s->output_width; x += 4) {
            const int32_t count = s->output_width - x < 4 ? s->output_width - x : 4;
            int32_t sums[4] = {0};

            for (int32_t i = 0; i < k; i++) {
                const int8_t *row = lines[i] + x * step;

                graph_dynamic_taps(row, coeff[i], step, sums);
                if (k > 4) {
                    graph_dynamic_taps(row + 4, coeff[i] + 4, step, sums);
                }
            }

            for (int32_t j = 0; j < count; j++) {
                low = sums[j] < low ? sums[j] : low;
                high = sums[j] > high ? sums[j] : high;
            }

            if (output != NULL) {
                const size_t bytes = (size_t)count * sizeof(int32_t);

                (void)memcpy(output, sums, bytes);
                output += bytes;
            }
        }
    }

    range[0] = low;
    range[1] = high;
}
#endif
