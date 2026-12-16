/**
 * @file recurrent_graph_kernel.h
 * @brief 固定形状算子图中的循环层计算。
 * 转换器检查矩阵尺寸乘积，并为各方向的最终状态和下一层使用的序列分别分配空间。
 */

#ifndef AI4C_GRAPH_RECURRENT_KERNEL_H_
#define AI4C_GRAPH_RECURRENT_KERNEL_H_

typedef struct graph_projection {
    const float *weights;
    const graph_code_t *codes;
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
    const graph_code_t *codes;
    float scale;
    size_t count;
} graph_vector_t;

/* 一个外部序列只提供一种数据指针。短分块的首样本在调用方数组下标 0，
 * 在内部序列中位于 first，避免构造指向数组起点之前的指针。 */
typedef struct graph_chunk {
    const float *values;
    const uint8_t *bytes;
    size_t first;
    float scale;
    int32_t zero_point;
    int32_t fresh;
} graph_chunk_t;

typedef struct graph_state {
    float *hidden;
    float *cell;  /* RNN 传 NULL，LSTM 每个隐藏单元占一个 float。 */
    float *gates;
#if GRAPH_INT16
    graph_code_t *codes; /* 半字使用独立的对齐数组，不能覆盖 float 对象。 */
#endif
} graph_state_t;

static float graph_project(const graph_projection_t *matrix, size_t row, graph_vector_t vector)
{
    const size_t start = row * vector.count;
    const float bias = matrix->bias == NULL ? 0.0f : matrix->bias[row];

#if GRAPH_QUANTIZE
    if (matrix->codes != NULL) {
        const graph_acc_t sum = graph_dot_codes(vector.codes, matrix->codes + start, vector.count);

        return graph_rescale(sum, matrix->scales[row], vector.scale) + bias;
    }
#endif

    float sum = 0.0f;

    for (size_t i = 0; i < vector.count; ++i) {
        sum += matrix->weights[start + i] * vector.values[i];
    }

    return sum + bias;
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
    return nn_math_tanh(value);
#endif
}

#ifndef NN_GRAPH_FIXED_GATES
#define NN_GRAPH_FIXED_GATES 0
#endif
#if NN_GRAPH_FIXED_GATES != 0 && NN_GRAPH_FIXED_GATES != 1
#error "NN_GRAPH_FIXED_GATES must be 0 or 1"
#endif
#if GRAPH_QUANTIZE && NN_GRAPH_FIXED_GATES
/* 正半轴按曲率分配 256 段，表中的函数值为 Q20。分段线性插值保持单调。 */
static inline int32_t graph_tanh_q20(float input)
{
    static const uint32_t samples[257] = {
/* GRAPH_TANH_SAMPLES */
    };
    const float magnitude = fabsf(input);

    if (!(magnitude < 8.0f)) {
        return input < 0.0f ? -1048576 : 1048576;
    }

    /* [0, 2)、[2, 4)、[4, 8) 的间距分别为 1/64、1/32 和 1/16。
     * 先截断坐标再选段，最后一个区间只会读取第 255 和 256 号节点。 */
    const uint32_t pos = (uint32_t)(magnitude * 1048576.0f);
    const uint32_t band = pos < (2u << 20) ? 0u : (pos < (4u << 20) ? 1u : 2u);
    const uint32_t shift = 14u + band;
    const uint32_t index = (pos >> shift) + band * 64u;
    const uint32_t width = 1u << shift;
    const uint32_t fraction = pos & (width - 1u);
    const uint32_t delta = samples[index + 1u] - samples[index];

    /* 相邻差值不超过 16384，段内偏移小于 65536，乘加不超过 32 位。 */
    const uint32_t offset = (delta * fraction + width / 2u) >> shift;
    const int32_t code = (int32_t)(samples[index] + offset);

    return input < 0.0f ? -code : code;
}

static inline float graph_gate_tanh(float value)
{
    return (float)graph_tanh_q20(value) * (1.0f / 1048576.0f);
}

static inline float graph_gate_sigmoid(float value)
{
    return (float)(1048576 + graph_tanh_q20(value * 0.5f)) * (1.0f / 2097152.0f);
}
#endif

/* 两个精度共用投影和状态区。只对量化权重启用可选的定点门函数。 */
static inline void graph_update_state(const graph_direction_t *cfg, graph_state_t state)
{
    const size_t h = cfg->hidden;
    float *hidden = state.hidden;
    float *cell = state.cell;
    const float *gates = state.gates;

#if GRAPH_QUANTIZE && NN_GRAPH_FIXED_GATES
    if (cfg->input.codes != NULL) {
        /* 仅量化路径选择定点门函数，双模式包中的 FP32 参考值保持不变。 */
        for (size_t i = 0; i < h; ++i) {
            if (cell == NULL) {
                hidden[i] = cfg->relu ? fmaxf(gates[i], 0.0f) : graph_gate_tanh(gates[i]);
            } else {
                cell[i] = graph_gate_sigmoid(gates[h + i]) * cell[i]
                          + graph_gate_sigmoid(gates[i]) * graph_gate_tanh(gates[2u * h + i]);
                hidden[i] = graph_gate_sigmoid(gates[3u * h + i]) * graph_gate_tanh(cell[i]);
            }
        }

        return;
    }
#endif

    for (size_t i = 0; i < h; ++i) {
        if (cell == NULL) {
            hidden[i] = cfg->relu ? fmaxf(gates[i], 0.0f) : graph_rnn_tanh(gates[i]);
        } else {
            /* PyTorch 按输入门、遗忘门、候选细胞值、输出门的顺序存放四组结果。 */
            cell[i] = nn_math_sigmoid_stable(gates[h + i]) * cell[i]
                      + nn_math_sigmoid_stable(gates[i]) * nn_math_tanh(gates[2u * h + i]);
            hidden[i] = nn_math_sigmoid_stable(gates[3u * h + i]) * nn_math_tanh(cell[i]);
        }
    }
}

/* 调用方已清零或恢复各层状态。流式输入从 first 开始，跳过未使用的序列前缀。
 * 每一步先用上一帧隐藏状态算完所有投影，再原地更新当前方向对应的列。 */
static int32_t graph_run_direction(const graph_direction_t *cfg, const float *input,
                                   float *sequence, graph_state_t state, const graph_chunk_t *chunk)
{
    float *hidden = state.hidden;
    float *gates = state.gates;
    const size_t h = cfg->hidden;
    const size_t rows = cfg->gates * h;
    const size_t first = chunk == NULL ? 0u : chunk->first;

    for (size_t step = first; step < cfg->steps; ++step) {
        const size_t t = cfg->reverse ? cfg->steps - 1u - step : step;
        const size_t index = input == NULL ? t - first : t;
        const float *values = input == NULL ? chunk->values : input;
        const int32_t zero_state = step == first && (chunk == NULL || chunk->fresh);
        graph_vector_t x = {NULL, NULL, 1.0f, cfg->inputs};
        graph_vector_t previous = {hidden, NULL, 1.0f, h};

        if (values != NULL) {
            x.values = values + index * cfg->inputs;
        }

#if GRAPH_QUANTIZE
        if (cfg->input.codes != NULL) {
#if GRAPH_INT16
            graph_code_t *codes = state.codes;
#else
            /* 字节编码区紧跟门值，先存当前输入，再存上一步的隐藏状态。 */
            graph_code_t *codes = (graph_code_t *)(void *)(gates + rows);
#endif

            x.codes = codes;
            /* 每步独立定标。后续层仍读取完整浮点序列，绝不复用首层的字节步长。 */
            if (x.values == NULL) {
                const uint8_t *bytes = chunk->bytes + index * cfg->inputs;

                x.scale = graph_encode_bytes(bytes, x.count, codes,
                                             chunk->scale, chunk->zero_point);
                if (x.scale == 0.0f) {
                    return CNN_DATA_EXCEPTION;
                }
            } else {
                x.scale = graph_quantize(x.values, x.count, codes);
            }

            if (!zero_state) {
                previous.codes = codes + x.count;
                previous.scale = graph_quantize(hidden, h, codes + x.count);
            }
        }
#endif

        /* 每层每方向的初始隐藏状态都已清零，只需保留循环投影的偏置。
         * 延续上一个分块时，即使此次从第 0 行开始，也要计算完整投影。 */
        for (size_t row = 0; row < rows; ++row) {
            const float bias = cfg->recurrent.bias == NULL ? 0.0f : cfg->recurrent.bias[row];
            const float feedback = zero_state ? bias + 0.0f
                                               : graph_project(&cfg->recurrent, row, previous);

            gates[row] = graph_project(&cfg->input, row, x) + feedback;
            if (!isfinite(gates[row])) {
                return CNN_DATA_EXCEPTION;
            }
        }

        graph_update_state(cfg, state);

        /* 分类头仅读取末步时，末层的 hidden 已是结果。中间单向层在所有门
         * 都读取完当前行后才可覆盖该行，双向层保持独立的输入输出。 */
        if (sequence != NULL) {
            memcpy(sequence + (t * cfg->directions + cfg->reverse) * h, hidden,
                   h * sizeof(*hidden));
        }
    }

    return CNN_NORMAL;
}
#endif
