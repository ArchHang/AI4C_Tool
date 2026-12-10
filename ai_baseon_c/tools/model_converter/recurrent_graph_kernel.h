/**
 * @file recurrent_graph_kernel.h
 * @brief 固定形状算子图中的循环层计算。
 * 转换器检查矩阵尺寸乘积，并为各方向的最终状态和下一层使用的序列分别分配空间。
 */

#ifndef AI4C_GRAPH_RECURRENT_KERNEL_H_
#define AI4C_GRAPH_RECURRENT_KERNEL_H_

typedef struct graph_projection {
    const float *weights;
    const int8_t *codes;
    const float *scales;
    const float *bias;
} graph_projection_t;

typedef struct graph_direction {
    graph_projection_t input;
    graph_projection_t recurrent;
    size_t steps, inputs, hidden, directions, reverse, gates;
    int32_t relu;
} graph_direction_t;

typedef struct graph_vector {
    const float *values;
    const int8_t *codes;
    float scale;
    size_t count;
} graph_vector_t;

typedef struct graph_state {
    float *hidden;
    float *cell;  /* RNN 传 NULL，LSTM 每个隐藏单元占一个 float。 */
    float *gates; /* INT8 模式下，后面紧接本帧输入和上一帧隐藏状态的量化数组。 */
} graph_state_t;

static float graph_project(const graph_projection_t *matrix, size_t row, graph_vector_t vector)
{
    const size_t start = row * vector.count;
    const float bias = matrix->bias == NULL ? 0.0f : matrix->bias[row];

#if GRAPH_QUANTIZE
    if (matrix->codes != NULL) {
        int32_t sum = 0;

        for (size_t i = 0; i < vector.count; ++i) {
            sum += (int32_t)matrix->codes[start + i] * vector.codes[i];
        }

        return graph_rescale(sum, matrix->scales[row], vector.scale) + bias;
    }
#endif

    float sum = 0.0f;

    for (size_t i = 0; i < vector.count; ++i) {
        sum += matrix->weights[start + i] * vector.values[i];
    }

    return sum + bias;
}

static float graph_gate_sigmoid(float value)
{
    const float term = expf(-fabsf(value));

    return value >= 0.0f ? 1.0f / (1.0f + term) : term / (1.0f + term);
}

/* 默认调用平台数学库。跨平台需要统一 tanh 实现时，可定义 AI_MODEL_PORTABLE_RNN_TANH=1。
 * 此时使用 binary32 和就近舍入，编译时禁用浮点运算收缩及 fast-math。 */
static float graph_rnn_tanh(float value)
{
#if defined(AI_MODEL_PORTABLE_RNN_TANH) && AI_MODEL_PORTABLE_RNN_TANH
    float x = fabsf(value);

    if (x >= 9.125f) {
        return copysignf(1.0f, value); /* 此时单精度舍入后的绝对值为 1。 */
    }

    unsigned reductions = 0u;

    while (x > 2.0f) {
        x *= 0.5f;
        ++reductions;
    }

    /* 在 [0, 2] 上用七次分子和六次分母作帕德近似，整数系数均可精确表示。
     * 每将输入减半一次，后面就用一次双角公式恢复原输入对应的结果。 */
    const float square = x * x;
    const float numerator = 135135.0f + square * (17325.0f + square * (378.0f + square));
    const float denominator = 135135.0f + square * (62370.0f + square * (3150.0f + 28.0f * square));
    float result = x * (numerator / denominator);

    while (reductions != 0u) {
        const float tail = 1.0f - result;

        result = 1.0f - (tail * tail) / (1.0f + result * result);
        --reductions;
    }

    return copysignf(result, value);
#else
    return tanhf(value);
#endif
}

/* 先用上一帧隐藏状态算完所有投影，再原地更新。各方向独立保存状态，
 * 写入输出序列时只更新当前方向对应的列。 */
static int32_t graph_run_direction(const graph_direction_t *cfg, const float *input,
                                   float *sequence, graph_state_t state)
{
    float *hidden = state.hidden;
    float *cell = state.cell;
    float *gates = state.gates;
    const size_t h = cfg->hidden;
    const size_t rows = cfg->gates * h;

    memset(hidden, 0, h * sizeof(*hidden));
    if (cell != NULL) {
        memset(cell, 0, h * sizeof(*cell));
    }

    for (size_t step = 0; step < cfg->steps; ++step) {
        const size_t t = cfg->reverse ? cfg->steps - 1u - step : step;
        graph_vector_t x = {input + t * cfg->inputs, NULL, 1.0f, cfg->inputs};
        graph_vector_t previous = {hidden, NULL, 1.0f, h};

#if GRAPH_QUANTIZE
        if (cfg->input.codes != NULL) {
            int8_t *codes = (int8_t *)(void *)(gates + rows);

            x.codes = codes;
            x.scale = graph_quantize(x.values, x.count, codes);
            previous.codes = codes + x.count;
            previous.scale = graph_quantize(hidden, h, codes + x.count);
        }
#endif

        for (size_t row = 0; row < rows; ++row) {
            gates[row] =
                graph_project(&cfg->input, row, x) + graph_project(&cfg->recurrent, row, previous);
            if (!isfinite(gates[row])) {
                return CNN_DATA_EXCEPTION;
            }
        }

        for (size_t i = 0; i < h; ++i) {
            if (cell == NULL) {
                hidden[i] = cfg->relu ? fmaxf(gates[i], 0.0f) : graph_rnn_tanh(gates[i]);
            } else {
                /* PyTorch 按输入门、遗忘门、候选细胞值、输出门的顺序存放四组结果。 */
                cell[i] = graph_gate_sigmoid(gates[h + i]) * cell[i]
                          + graph_gate_sigmoid(gates[i]) * tanhf(gates[2u * h + i]);
                hidden[i] = graph_gate_sigmoid(gates[3u * h + i]) * tanhf(cell[i]);
            }
        }

        memcpy(sequence + (t * cfg->directions + cfg->reverse) * h, hidden, h * sizeof(*hidden));
    }

    return CNN_NORMAL;
}
#endif
