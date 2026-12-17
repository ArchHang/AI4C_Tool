/**
 * @file graph_feedback.h
 * @brief 复用全连接点积的 INT8 循环投影。输入和隐藏态分别编码并合并门值。
 */

#ifndef AI4C_GRAPH_FEEDBACK_H_
#define AI4C_GRAPH_FEEDBACK_H_

#if GRAPH_RECURRENT_S8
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

static inline float graph_encode_step(const graph_recurrent_input_t *src, int8_t *codes)
{
    const size_t offset = src->index * src->width;

    if (src->values != NULL) {
        return graph_quantize(src->values + offset, src->width, codes);
    }

    return graph_encode_bytes(src->chunk->bytes + offset, src->width, codes,
                              src->chunk->scale, src->chunk->zero_point);
}

/* 输入与反馈的权重逐行定标。浮点路径保留两个偏置的原始加法顺序。 */
static inline float graph_merge_feedback(const graph_feedback_t *frame, size_t row,
                                         int32_t input_sum, int32_t hidden_sum)
{
    const graph_projection_t *x = &frame->cfg->input;
    const graph_projection_t *h = &frame->cfg->recurrent;
    const float bx = x->bias == NULL ? 0.0f : x->bias[row];
    const float bh = h->bias == NULL ? 0.0f : h->bias[row];

#if defined(GRAPH_HAS_GRU)
    /* 重置门在当前步已经写回。直接读取门区，避免另存一份候选反馈。
     * 这里有数据相关的乘法，不能套用其余门的线性 Q28 合并。 */
    if (frame->cfg->gates == 3u && row >= 2u * frame->cfg->hidden) {
        const size_t index = row - 2u * frame->cfg->hidden;
        const float reset = graph_gru_sigmoid(frame->cfg, frame->gates[index]);
        const float input = graph_rescale(input_sum, x->scales[row], frame->input_scale) + bx;
        const float feedback = graph_rescale(hidden_sum, h->scales[row], frame->hidden_scale) + bh;

        return input + reset * feedback;
    }

#endif
#if GRAPH_RECURRENT_Q28
    /* 两个乘数使用相同的 Q28 单位。限制到 2^30 以内，两个 INT32 点积
     * 的乘积和再加 INT32 偏置仍小于 2^63。过小的增益不能舍为零。 */
    const float unit = 268435456.0f;
    const float mx = (frame->input_scale * x->scales[row]) * unit;
    const float mh = (frame->hidden_scale * h->scales[row]) * unit;
    const float bias = (bx + bh) * unit;

    if (mx >= 1.0f && mx <= 1073741824.0f && mh >= 1.0f && mh <= 1073741824.0f
            && fabsf(bias) < 2147483648.0f) {
        const int64_t a = (int64_t)input_sum * nn_round_bounded_i32(mx);
        const int64_t b = (int64_t)hidden_sum * nn_round_bounded_i32(mh);
        const int64_t value = a + b + nn_round_bounded_i32(bias);

        return graph_s16_to_float(value) * (1.0f / 268435456.0f);
    }

#endif
    const float input = graph_rescale(input_sum, x->scales[row], frame->input_scale) + bx;
    const float feedback = graph_rescale(hidden_sum, h->scales[row], frame->hidden_scale) + bh;

    return input + feedback;
}

#if GRAPH_RECURRENT_PAIR
/* 点积交换两个操作数后，连续的两个时间步就成为双行内核的两行。
 * 暂存区按 float 槽计数，使用 memcpy 传递位模式，避免类型别名冲突。 */
static GRAPH_PROJECT_INLINE void graph_project_steps(
    const graph_direction_t *cfg, const int8_t *codes, float *gates, size_t rows)
{
    size_t row = 0u;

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

/* 所有门都必须读完同一份旧状态，才能原地写入下一步状态。 */
static GRAPH_PROJECT_INLINE int32_t graph_project_feedback(
    const graph_feedback_t *frame, float *gates, const float *saved)
{
    const graph_direction_t *cfg = frame->cfg;
    const size_t width = graph_hidden_width(cfg);
    const size_t rows = graph_gate_rows(cfg);
    size_t row = 0u;

#if GRAPH_USE_DUAL_ROW
    for (; rows - row >= 2u; row += 2u) {
        int32_t input[2];
        int32_t hidden[2] = {0};

        if (saved != NULL) {
            memcpy(input, saved + row, sizeof(input));
        } else {
            graph_dense_pair(frame->input, cfg->input.codes + row * cfg->inputs,
                             (int32_t)cfg->inputs, input);
        }

        if (frame->hidden != NULL) {
            graph_dense_pair(frame->hidden, cfg->recurrent.codes + row * width,
                             (int32_t)width, hidden);
        }

        gates[row] = graph_merge_feedback(frame, row, input[0], hidden[0]);
        gates[row + 1u] = graph_merge_feedback(frame, row + 1u, input[1], hidden[1]);
        if (!isfinite(gates[row]) || !isfinite(gates[row + 1u])) {
            return CNN_DATA_EXCEPTION;
        }
    }

#endif
    for (; row < rows; ++row) {
        const int8_t *weights = cfg->recurrent.codes + row * width;
        const int32_t hidden = frame->hidden == NULL ? 0
            : graph_dot_codes(frame->hidden, weights, width);
        int32_t input;

        if (saved != NULL) {
            memcpy(&input, saved + row, sizeof(input));
        } else {
            input = graph_dot_codes(frame->input, cfg->input.codes + row * cfg->inputs,
                                    cfg->inputs);
        }

        gates[row] = graph_merge_feedback(frame, row, input, hidden);
        if (!isfinite(gates[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

/* 同一个流分块内配对。奇数末步不预读下一帧，反向层按执行次序编码。 */
static GRAPH_DIRECTION_INLINE int32_t graph_recurrent_step(
    const graph_direction_t *cfg, graph_state_t state, graph_recurrent_input_t src,
    size_t step, float *next_scale)
{
    const size_t rows = graph_gate_rows(cfg);
    const size_t width = graph_hidden_width(cfg);
    const size_t first = src.chunk == NULL ? 0u : src.chunk->first;
    const int32_t zero = step == first && (src.chunk == NULL || src.chunk->fresh);
    const float *saved = NULL;
    int8_t *codes = (int8_t *)(void *)(state.gates + rows * (1u + GRAPH_RECURRENT_PAIR));
    int8_t *hidden = codes + cfg->inputs * (1u + GRAPH_RECURRENT_PAIR);
    graph_feedback_t frame = {
        .cfg = cfg, .input = codes, .input_scale = 1.0f, .hidden_scale = 1.0f,
#if defined(GRAPH_HAS_GRU)
        .gates = state.gates,
#endif
    };

#if GRAPH_RECURRENT_PAIR
    if ((step - first) % 2u != 0u) {
        frame.input_scale = *next_scale;
        saved = state.gates + rows;
    } else {
        frame.input_scale = graph_encode_step(&src, codes);
        if (cfg->steps - step >= 2u) {
            src.index = cfg->reverse ? src.index - 1u : src.index + 1u;
            *next_scale = graph_encode_step(&src, codes + cfg->inputs);
            if (*next_scale == 0.0f || frame.input_scale == 0.0f) {
                return CNN_DATA_EXCEPTION;
            }

            graph_project_steps(cfg, codes, state.gates, rows);
            saved = state.gates;
        }
    }
#else
    (void)next_scale;
    frame.input_scale = graph_encode_step(&src, codes);
#endif

    if (frame.input_scale == 0.0f) {
        return CNN_DATA_EXCEPTION;
    }

    if (!zero) {
        frame.hidden = hidden;
#if GRAPH_RECURRENT_BOUNDED
        /* tanh 与标准 LSTM 的隐藏输出在 [-1,1]，细胞状态仍保留浮点。 */
        frame.hidden_scale = 1.0f / 127.0f;
        for (size_t i = 0; i < width; ++i) {
            const float value = state.hidden[i];

            if (!(fabsf(value) <= 1.0f)) {
                return CNN_DATA_EXCEPTION;
            }

            hidden[i] = (int8_t)nn_round_bounded_i32(value * 127.0f);
        }
#else
        frame.hidden_scale = graph_quantize(state.hidden, width, hidden);
#endif
    }

    return graph_project_feedback(&frame, state.gates, saved);
}
#endif
#endif
