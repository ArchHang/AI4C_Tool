/**
 * @file graph_feedback.h
 * @brief 复用全连接点积的 INT8 循环投影。输入和隐藏态分别编码并合并门值。
 */

#ifndef AI4C_GRAPH_FEEDBACK_H_
#define AI4C_GRAPH_FEEDBACK_H_

#if GRAPH_RECURRENT_S8
#if GRAPH_HIDDEN_LIMIT < 1 || GRAPH_HIDDEN_LIMIT > 127
#error "Invalid hidden state INT8 limit"
#endif

/* 两步投影只保存输入的点积与步长。反馈始终使用上一步的实际输出。 */
typedef struct graph_feedback {
    const graph_direction_t *cfg;
    const int8_t *input;
    const int8_t *hidden;
    float input_scale;
    float hidden_scale;
#if defined(GRAPH_HAS_GRU)
    const float *gates;
#endif
} graph_feedback_t;

static inline float graph_encode_step(const graph_recurrent_input_t *src, int8_t *codes,
                                      const graph_direction_t *cfg)
{
    const size_t offset = src->index * src->width;

#if defined(GRAPH_MIXED_INPUT)
    if (cfg->wide_input) {
        if (src->values != NULL) {
            return graph_encode_mixed(src->values + offset, src->width, codes);
        }

        return graph_mixed_bytes(src->chunk->bytes + offset, src->width, codes, src->chunk->scale,
                                 src->chunk->zero_point);
    }

#else
    (void)cfg;
#endif
    if (src->values != NULL) {
        return graph_quantize(src->values + offset, src->width, codes);
    }

    return graph_encode_bytes(src->chunk->bytes + offset, src->width, codes, src->chunk->scale,
                              src->chunk->zero_point);
}

/* 输入与反馈的权重逐行定标。分别恢复量纲再相加，保留两个偏置的原始加法顺序。 */
static inline float graph_merge_feedback(const graph_feedback_t *frame, size_t row,
                                         int32_t input_sum, int32_t hidden_sum)
{
    const graph_projection_t *x = &frame->cfg->input;
    const graph_projection_t *h = &frame->cfg->recurrent;
    const float bx = x->bias == NULL ? 0.0f : x->bias[row];
    const float bh = h->bias == NULL ? 0.0f : h->bias[row];

#if defined(GRAPH_HAS_GRU)
    /* 重置门在当前步已经写回。直接读取门区，避免另存一份候选反馈。
     * 这里有数据相关的乘法，不能套用其余门的线性定点合并。 */
    if (frame->cfg->gates == 3u && row >= 2u * frame->cfg->hidden) {
        const size_t index = row - 2u * frame->cfg->hidden;
        const float reset = graph_gru_sigmoid(frame->cfg, frame->gates[index]);
        const float input = graph_rescale(input_sum, x->scales[row], frame->input_scale) + bx;
        const float feedback = graph_rescale(hidden_sum, h->scales[row], frame->hidden_scale) + bh;

        return input + reset * feedback;
    }

#endif
    const float input = graph_rescale(input_sum, x->scales[row], frame->input_scale) + bx;
    const float feedback = graph_rescale(hidden_sum, h->scales[row], frame->hidden_scale) + bh;

    return input + feedback;
}

#if GRAPH_RECURRENT_PAIR
/* 点积交换两个操作数后，连续的两个时间步就成为双行内核的两行。
 * 暂存区按 float 槽计数，使用 memcpy 传递位模式，避免类型别名冲突。 */
static GRAPH_PROJECT_INLINE void graph_project_steps(const graph_direction_t *cfg,
                                                     const int8_t *codes, float *gates, size_t rows)
{
    size_t row = 0u;

#if defined(GRAPH_MIXED_INPUT)
    /* 两步的编码连续存储。读取同一行权重后，分别保存两个时间步的点积。 */
    if (cfg->wide_input) {
        const int8_t *second = codes + cfg->inputs * sizeof(int16_t);

        for (; row < rows; ++row) {
            const int8_t *weights = cfg->input.codes + row * cfg->inputs;
            const int32_t first_sum = graph_dot_mixed(codes, weights, cfg->inputs);
            const int32_t next_sum = graph_dot_mixed(second, weights, cfg->inputs);

            memcpy(gates + row, &first_sum, sizeof(first_sum));
            memcpy(gates + rows + row, &next_sum, sizeof(next_sum));
        }

        return;
    }

#endif
#if GRAPH_USE_ARM_DSP && !defined(__OPTIMIZE_SIZE__)
    for (; rows - row >= 2u; row += 2u) {
        int32_t sums[4];

        graph_dot_tile_s8(codes, cfg->input.codes + row * cfg->inputs, cfg->inputs, sums);
        memcpy(gates + row, sums, 2u * sizeof(int32_t));
        memcpy(gates + rows + row, sums + 2, 2u * sizeof(int32_t));
    }

#endif
    for (; row < rows; ++row) {
        const int8_t *weights = cfg->input.codes + row * cfg->inputs;
        int32_t sums[2];

        graph_dense_pair(weights, codes, (int32_t)cfg->inputs, sums);
        memcpy(gates + row, sums, sizeof(int32_t));
        memcpy(gates + rows + row, sums + 1, sizeof(int32_t));
    }
}
#endif

/* 编码宽度由导出时的矩阵描述符决定。普通路径仍使用目标平台的 INT8 内核。 */
static inline int32_t graph_projection_dot(const int8_t *codes, const int8_t *weights, size_t width,
                                           int32_t wide)
{
#if defined(GRAPH_MIXED)
    if (wide) {
        return graph_dot_mixed(codes, weights, width);
    }

#else
    (void)wide;
#endif
    return graph_dot_codes(codes, weights, width);
}

#if GRAPH_USE_DUAL_ROW
static inline void graph_projection_pair(const int8_t *codes, const int8_t *weights, size_t width,
                                         int32_t wide, int32_t sums[2])
{
#if defined(GRAPH_MIXED)
    if (wide) {
#if GRAPH_USE_ARM_DSP && GRAPH_INLINE_DIRECTIONS
        /* 相邻两行共享同一组已编码的激活，交错更新两个独立累加器。
         * 宽投影的行宽上限同 graph_dot_mixed，尾部仍按原序读取。 */
        int32_t a = 0, b = 0;
        size_t i = 0u;

#if NN_GRAPH_M_CORE == 7 && !defined(GRAPH_HAS_GRU) && !defined(__OPTIMIZE_SIZE__)                 \
    && defined(__GNUC__) && __GNUC__ >= 8 && !defined(__clang__)
        /* M7 上连续处理两组权重，交错发射加载与双乘加。保留标量尾部。 */
#pragma GCC unroll 2
#endif
        for (; width - i >= 4u; i += 4u) {
            const uint32_t x = graph_load_four(weights + i);
            const uint32_t y = graph_load_four(weights + width + i);
            const int16x2_t even = (int16x2_t)graph_load_four(codes + 2u * i);
            const int16x2_t odd = (int16x2_t)graph_load_four(codes + 2u * i + 4u);

            a = __smlad(even, __sxtb16((int8x4_t)x), a);
            b = __smlad(even, __sxtb16((int8x4_t)y), b);
            a = __smlad(odd, graph_extend_odd(x), a);
            b = __smlad(odd, graph_extend_odd(y), b);
        }

        for (; i < width; ++i) {
            int16_t value;

            memcpy(&value, codes + i * sizeof(value), sizeof(value));
            a += (int32_t)value * weights[i];
            b += (int32_t)value * weights[width + i];
        }

        sums[0] = a;
        sums[1] = b;
#else
        sums[0] = graph_dot_mixed(codes, weights, width);
        sums[1] = graph_dot_mixed(codes, weights + width, width);
#endif

        return;
    }

#else
    (void)wide;
#endif
    graph_dense_pair(codes, weights, (int32_t)width, sums);
}

/* 两个投影都写回后再检查，避免在两个独立乘加之间插入浮点比较。 */
static inline int32_t graph_gate_pair_finite(const float *pair)
{
#if NN_GRAPH_FAST_DYNAMIC
    uint32_t first, second;

    /* binary32 去掉符号位后，指数全为 1 表示无穷大或 NaN。 */
    memcpy(&first, pair, sizeof(first));
    memcpy(&second, pair + 1, sizeof(second));

    return (first << 1) < UINT32_C(0xff000000) && (second << 1) < UINT32_C(0xff000000);
#else
    return isfinite(pair[0]) && isfinite(pair[1]);
#endif
}
#endif

#if defined(GRAPH_NEON_A64) && defined(GRAPH_NEON_SHORT_ROWS) && GRAPH_USE_DUAL_ROW                \
    && !GRAPH_USE_DOTPROD && !GRAPH_WIDE_RESCALE
#define GRAPH_NEON_FEEDBACK4 1

/* 短行只读一次输入，复用到四个相邻输出。先扩展再相加，两个 -128 × -128
 * 的乘积之和也能表示。两次成对归约后，每个元素对应一个独立的门值。 */
static inline int32x4_t graph_neon_dot4(const int8_t *input, const int8_t *weights, size_t width)
{
    const int8x8_t x = vld1_s8(input);
    int32x4_t part[4];

    for (size_t i = 0; i < 4u; i++) {
        const int8x8_t w = vld1_s8(weights + i * width);

        part[i] = vpaddlq_s16(vmull_s8(x, w));
    }

    if (width == 16u) {
        const int8x8_t tail = vld1_s8(input + 8);

        for (size_t i = 0; i < 4u; i++) {
            const int8x8_t w = vld1_s8(weights + i * width + 8);

            part[i] = vpadalq_s16(part[i], vmull_s8(tail, w));
        }
    }

    return vpaddq_s32(vpaddq_s32(part[0], part[1]), vpaddq_s32(part[2], part[3]));
}

/* 保持 graph_rescale 和 graph_merge_feedback 的乘法、偏置相加顺序。 */
static inline float32x4_t graph_neon_rescale4(const graph_projection_t *matrix, size_t row,
                                             int32x4_t sums, float step)
{
    const float32x4_t bias = matrix->bias ? vld1q_f32(matrix->bias + row) : vdupq_n_f32(0.0f);
    const float32x4_t weighted = vmulq_f32(vcvtq_f32_s32(sums), vld1q_f32(matrix->scales + row));

    return vaddq_f32(vmulq_n_f32(weighted, step), bias);
}
#endif

/* 所有门都必须读完同一份旧状态，才能原地写入下一步状态。 */
static GRAPH_PROJECT_INLINE int32_t graph_project_feedback(const graph_feedback_t *frame,
                                                           float *gates, const float *saved)
{
    const graph_direction_t *cfg = frame->cfg;
    const size_t width = graph_hidden_width(cfg);
    const size_t rows = graph_gate_rows(cfg);
#if defined(GRAPH_MIXED)
    const int32_t wide_x = cfg->wide_input;
    const int32_t wide_h = cfg->wide_hidden;
#else
    const int32_t wide_x = 0;
    const int32_t wide_h = 0;
#endif
    size_t row = 0u;

#if defined(GRAPH_NEON_FEEDBACK4)
    /* GRU 的候选状态依赖刚写回的重置门，保留原有门控乘法与计算顺序。 */
    if (!wide_x && !wide_h && (cfg->inputs == 8u || cfg->inputs == 16u)
        && (width == 8u || width == 16u)) {
#if defined(GRAPH_HAS_GRU)
#if NN_GRAPH_FIXED_GATES
        const int32_t scalar_reset = cfg->gates == 3u && !graph_uses_fixed_gates(cfg);
#else
        const int32_t scalar_reset = cfg->gates == 3u;
#endif
        const size_t stop = scalar_reset ? 2u * width : rows;
#else
        const size_t stop = rows;
#endif

        for (; row + 4u <= stop; row += 4u) {
            int32x4_t x;
            int32x4_t h = vdupq_n_s32(0);

            if (saved != NULL) {
                memcpy(&x, saved + row, sizeof(x));
            } else {
                x = graph_neon_dot4(frame->input, cfg->input.codes + row * cfg->inputs,
                                    cfg->inputs);
            }

            if (frame->hidden != NULL) {
                h = graph_neon_dot4(frame->hidden, cfg->recurrent.codes + row * width, width);
            }

            const float32x4_t a = graph_neon_rescale4(&cfg->input, row, x, frame->input_scale);
            float32x4_t b = graph_neon_rescale4(&cfg->recurrent, row, h, frame->hidden_scale);

#if defined(GRAPH_HAS_GRU) && NN_GRAPH_FIXED_GATES
            /* 前两组门已写完。候选值按 r × (Wh + b) 计算，偏置也受重置门控制。 */
            if (cfg->gates == 3u && row >= 2u * width) {
                const float32x4_t reset = vld1q_f32(frame->gates + (row - 2u * width));

                b = vmulq_f32(graph_neon_sigmoid4(reset), b);
            }

#endif
            const float32x4_t values = vaddq_f32(a, b);
            const uint32x4_t bits = vreinterpretq_u32_f32(vabsq_f32(values));

            if (vmaxvq_u32(bits) >= UINT32_C(0x7f800000)) {
                return CNN_DATA_EXCEPTION;
            }

            vst1q_f32(gates + row, values);
        }
    }

#endif
#if GRAPH_USE_DUAL_ROW
    /* 用最后一个完整行对的边界约束循环。门数为偶数时没有单行尾部。 */
    const size_t paired_rows = rows - rows % 2u;

    for (; row < paired_rows; row += 2u) {
        int32_t input[2];
        int32_t hidden[2] = {0};

        if (saved != NULL) {
            memcpy(input, saved + row, sizeof(input));
        } else {
            graph_projection_pair(frame->input, cfg->input.codes + row * cfg->inputs, cfg->inputs,
                                  wide_x, input);
        }

        if (frame->hidden != NULL) {
            graph_projection_pair(frame->hidden, cfg->recurrent.codes + row * width, width, wide_h,
                                  hidden);
        }

        gates[row] = graph_merge_feedback(frame, row, input[0], hidden[0]);
        gates[row + 1u] = graph_merge_feedback(frame, row + 1u, input[1], hidden[1]);
        if (!graph_gate_pair_finite(gates + row)) {
            return CNN_DATA_EXCEPTION;
        }
    }

#endif
    for (; row < rows; ++row) {
        const int8_t *weights = cfg->recurrent.codes + row * width;
        const int32_t hidden =
            frame->hidden == NULL ? 0 : graph_projection_dot(frame->hidden, weights, width, wide_h);
        int32_t input;

        if (saved != NULL) {
            memcpy(&input, saved + row, sizeof(input));
        } else {
            input = graph_projection_dot(frame->input, cfg->input.codes + row * cfg->inputs,
                                         cfg->inputs, wide_x);
        }

        gates[row] = graph_merge_feedback(frame, row, input, hidden);
        if (!isfinite(gates[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

#if !GRAPH_RECURRENT_BOUNDED
/* 仅在反馈点积前临时升位。跨步保存的隐藏状态仍为 FP32。 */
static inline float graph_encode_hidden(const graph_direction_t *cfg, const float *values,
                                        int8_t *codes)
{
    const size_t width = graph_hidden_width(cfg);

#if defined(GRAPH_MIXED_FEEDBACK)
    if (cfg->wide_hidden) {
        return graph_encode_mixed(values, width, codes);
    }

#endif
    return graph_quantize_limit(values, width, codes, (float)GRAPH_HIDDEN_LIMIT);
}
#endif

/* 同一个流分块内配对。奇数末步不预读下一帧，反向层按执行次序编码。 */
static GRAPH_DIRECTION_INLINE int32_t graph_recurrent_step(const graph_direction_t *cfg,
                                                           graph_state_t state,
                                                           graph_recurrent_input_t src, size_t step,
                                                           float *next_scale)
{
    const size_t rows = graph_gate_rows(cfg);
    const size_t first = src.chunk == NULL ? 0u : src.chunk->first;
    const int32_t zero = step == first && (src.chunk == NULL || src.chunk->fresh);
    const float *saved = NULL;
    int8_t *codes = (int8_t *)(void *)(state.gates + rows * (1u + GRAPH_RECURRENT_PAIR));
#if defined(GRAPH_MIXED_INPUT)
    const size_t input_bytes = cfg->inputs * (cfg->wide_input ? sizeof(int16_t) : 1u);
#else
    const size_t input_bytes = cfg->inputs;
#endif
    graph_feedback_t frame = {
        .cfg = cfg,
        .input = codes,
        .input_scale = 1.0f,
        .hidden_scale = 1.0f,
#if defined(GRAPH_HAS_GRU)
        .gates = state.gates,
#endif
    };

#if GRAPH_RECURRENT_PAIR
    if ((step - first) % 2u != 0u) {
        frame.input_scale = *next_scale;
        saved = state.gates + rows;
    } else {
        frame.input_scale = graph_encode_step(&src, codes, cfg);
        if (cfg->steps - step >= 2u) {
            src.index = cfg->reverse ? src.index - 1u : src.index + 1u;
            *next_scale = graph_encode_step(&src, codes + input_bytes, cfg);
            if (*next_scale == 0.0f || frame.input_scale == 0.0f) {
                return CNN_DATA_EXCEPTION;
            }

            graph_project_steps(cfg, codes, state.gates, rows);
            saved = state.gates;
        }
    }
#else
    (void)next_scale;
    frame.input_scale = graph_encode_step(&src, codes, cfg);
#endif

    if (frame.input_scale == 0.0f) {
        return CNN_DATA_EXCEPTION;
    }

    if (!zero) {
#if GRAPH_RECURRENT_PAIR && GRAPH_SPECIAL_M7
        /* M7 的双步点积已经用完两份编码。奇数尾步仍读取第一份，改用
         * 空闲的第二组门。每单元至少有四字节，足够容纳 INT16 反馈。 */
        int8_t *hidden = saved != NULL ? codes : (int8_t *)(void *)(state.gates + rows);
#else
        /* 双步投影已经消耗第二份输入编码，可在原址写入反馈。单步或奇数
         * 尾步还会读取第一份编码，因此两种路径都保留前 input_bytes 字节。 */
        int8_t *hidden = codes + input_bytes;
#endif

        frame.hidden = hidden;
#if GRAPH_RECURRENT_BOUNDED
        /* tanh 与标准 LSTM 的隐藏输出在 [-1,1]，细胞状态仍保留浮点。 */
        const size_t width = graph_hidden_width(cfg);

        frame.hidden_scale = 1.0f / 127.0f;
        for (size_t i = 0; i < width; ++i) {
            const float value = state.hidden[i];

            if (!(fabsf(value) <= 1.0f)) {
                return CNN_DATA_EXCEPTION;
            }

            hidden[i] = (int8_t)nn_round_bounded_i32(value * 127.0f);
        }
#else
        frame.hidden_scale = graph_encode_hidden(cfg, state.hidden, hidden);
#endif
    }

    return graph_project_feedback(&frame, state.gates, saved);
}
#endif
#endif
