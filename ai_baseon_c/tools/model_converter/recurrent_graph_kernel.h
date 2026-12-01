/**
 * @file recurrent_graph_kernel.h
 * @brief Recurrent projections for generated fixed-shape PyTorch graphs.
 * The exporter bounds matrix products and reserves separate storage for each
 * direction's final state and the sequence consumed by the next layer.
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
    float *cell;  /* NULL for a vanilla RNN, one float per hidden unit for LSTM. */
    float *gates; /* Followed by the two byte-code vectors in INT8 graphs. */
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

/* Define AI_MODEL_PORTABLE_RNN_TANH=1 when compiling the same tanh RNN for
 * different C libraries. Use binary32, round-to-nearest and compile without
 * FP contraction or fast-math. Keep the platform libm path by default. */
static float graph_rnn_tanh(float value)
{
#if defined(AI_MODEL_PORTABLE_RNN_TANH) && AI_MODEL_PORTABLE_RNN_TANH
    float x = fabsf(value);
    if (x >= 9.125f) {
        return copysignf(1.0f, value); /* tanh rounds to 1 at this magnitude. */
    }
    unsigned reductions = 0u;
    while (x > 2.0f) {
        x *= 0.5f;
        ++reductions;
    }
    /* [7/6] Pade approximant to tanh on [0,2]; integer coefficients are
     * exactly representable. Restore the range with the double-angle identity. */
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

/* Compute all projections against the previous hidden state before changing
 * it. Each direction owns its state and writes only its part of each time row. */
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
                /* PyTorch stores the four gate rows in input, forget, cell, output order. */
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
