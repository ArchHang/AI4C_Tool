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
#if defined(GRAPH_MIXED)
    int32_t wide_input, wide_hidden;
#endif
} graph_direction_t;

/* 只清除各方向的初始状态。调用方传入浮点元素数，工作区其他张量保持原值。 */
static inline void graph_clear_state(float *state, size_t elements)
{
    memset(state, 0, elements * sizeof(*state));
}

/* 多层或双向共用同一规格时，把循环上界直接交给编译器。输入宽度逐层读取。 */
static inline size_t graph_hidden_width(const graph_direction_t *cfg)
{
#if defined(GRAPH_CELL_HIDDEN)
    (void)cfg;

    return GRAPH_CELL_HIDDEN;
#else
    return cfg->hidden;
#endif
}

static inline size_t graph_gate_rows(const graph_direction_t *cfg)
{
#if defined(GRAPH_CELL_HIDDEN)
    (void)cfg;

    return (size_t)GRAPH_CELL_GATES * GRAPH_CELL_HIDDEN;
#else
    return cfg->gates * cfg->hidden;
#endif
}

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

/* 外部短分块从下标零读取，内部序列沿用计算图中的绝对时间位置。 */
typedef struct graph_recurrent_input {
    const float *values;
    const graph_chunk_t *chunk;
    size_t index;
    size_t width;
} graph_recurrent_input_t;

#if !GRAPH_RECURRENT_INT8_ONLY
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
#endif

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
/* 每个节点的低 21 位保存 Q20 函数值，高 11 位保存右侧区间的曲率系数。
 * 正半轴使用 128 段，负半轴利用奇对称性恢复符号。 */
static const uint32_t graph_tanh_samples[129] = {
/* GRAPH_TANH_SAMPLES */
};

static inline int32_t graph_tanh_q20(float input)
{
    const float magnitude = fabsf(input);

    if (!(magnitude < 8.0f)) {
        return input < 0.0f ? -1048576 : 1048576;
    }

    /* 三段网格的步长分别为 1/32、1/16 和 1/8。
     * 原始坐标小于 2^24。段内使用 16 位小数，最后一段最多读取下标 128。 */
    const uint32_t pos = (uint32_t)(magnitude * 2097152.0f);
    const uint32_t band = pos < (2u << 21) ? 0u : (pos < (4u << 21) ? 1u : 2u);
    const uint32_t coord = pos >> band;
    const uint32_t index = (coord >> 16) + band * 32u;
    const uint32_t fraction = coord & 65535u;

    /* 无符号差的低 21 位等于相邻函数值之差，不受高位系数影响。 */
    const uint32_t value = graph_tanh_samples[index];
    const uint32_t delta = (graph_tanh_samples[index + 1u] - value) & 2097151u;
    const uint32_t bend = value >> 21;

    /* 补入 bend*t*(1-t)。曲率系数不超过 delta，增量单调且不越过右端点。
     * fraction 与补数之积至多 2^30，total 至多 32768*65536，舍入后仍不溢出。 */
    const uint32_t arch = (fraction * (65536u - fraction)) >> 16;
    const uint32_t total = delta * fraction + bend * arch;
    const uint32_t offset = (total + 32768u) >> 16;
    const int32_t code = (int32_t)((value & 2097151u) + offset);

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

#if defined(GRAPH_NEON_A64)
/* 四个门共用原有的 Q20 表。先清除饱和位置，保证所有索引都在 0～127，
 * 最后一次两点读取刚好到第 128 个节点，不依赖表后的内存。 */
static inline float32x4_t graph_neon_tanh4(float32x4_t input)
{
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t mag = vabsq_f32(input);
    const uint32x4_t inside = vcltq_f32(mag, vdupq_n_f32(8.0f));
    const float32x4_t bounded = vbslq_f32(inside, mag, zero);
    const uint32x4_t pos = vcvtq_n_u32_f32(bounded, 21);
    const uint32x4_t band = vminq_u32(vshrq_n_u32(pos, 22), vdupq_n_u32(2u));
    const uint32x4_t coord = vshlq_u32(pos, vnegq_s32(vreinterpretq_s32_u32(band)));
    const uint32x4_t index = vaddq_u32(vshrq_n_u32(coord, 16), vshlq_n_u32(band, 5));

    /* NEON 没有离散读取指令。每个地址取相邻两个节点，再拆成左端点和右端点。 */
    const uint32x2_t a = vld1_u32(graph_tanh_samples + vgetq_lane_u32(index, 0));
    const uint32x2_t b = vld1_u32(graph_tanh_samples + vgetq_lane_u32(index, 1));
    const uint32x2_t c = vld1_u32(graph_tanh_samples + vgetq_lane_u32(index, 2));
    const uint32x2_t d = vld1_u32(graph_tanh_samples + vgetq_lane_u32(index, 3));
    const uint32x4x2_t ends = vuzpq_u32(vcombine_u32(a, b), vcombine_u32(c, d));
    const uint32x4_t mask = vdupq_n_u32(2097151u);
    const uint32x4_t left = ends.val[0];
    const uint32x4_t delta = vandq_u32(vsubq_u32(ends.val[1], left), mask);
    const uint32x4_t frac = vandq_u32(coord, vdupq_n_u32(65535u));

    /* 保持标量插值的截断点。在整数域恢复符号，极小负数舍入到零时也得到正零。 */
    const uint32x4_t arch = vmulq_u32(frac, vsubq_u32(vdupq_n_u32(65536u), frac));
    const uint32x4_t total = vmlaq_u32(vmulq_u32(delta, frac), vshrq_n_u32(left, 21),
                                       vshrq_n_u32(arch, 16));
    const uint32x4_t code = vrsraq_n_u32(vandq_u32(left, mask), total, 16);
    const int32x4_t value = vreinterpretq_s32_u32(vbslq_u32(inside, code, vdupq_n_u32(1048576u)));
    const int32x4_t result = vbslq_s32(vcltq_f32(input, zero), vnegq_s32(value), value);

    return vcvtq_n_f32_s32(result, 20);
}

/* Q20 的值加一后仍可精确表示，除以二得到与标量门相同的 Q21 结果。 */
static inline float32x4_t graph_neon_sigmoid4(float32x4_t x)
{
    const float32x4_t y = graph_neon_tanh4(vmulq_n_f32(x, 0.5f));

    return vmulq_n_f32(vaddq_f32(y, vdupq_n_f32(1.0f)), 0.5f);
}
#endif

/* 纯 INT8 包的每个方向均使用整数投影。直接返回常量，避免通用循环函数
 * 仍为不可达的浮点门保留 expf、tanhf 和运行库数据。双模式包按方向判断。 */
static inline int32_t graph_uses_fixed_gates(const graph_direction_t *cfg)
{
#if GRAPH_RECURRENT_INT8_ONLY
    (void)cfg;

    return 1;
#else
    return cfg->input.codes != NULL;
#endif
}
#endif

#if defined(GRAPH_HAS_GRU)
/* GRU 按重置门、更新门、候选值排列。第三组必须先计算完整的反馈投影，
 * 再乘第一组的重置门。第一步的反馈偏置同样参与运算。 */
static inline float graph_gru_sigmoid(const graph_direction_t *cfg, float value)
{
#if GRAPH_QUANTIZE && NN_GRAPH_FIXED_GATES
    if (graph_uses_fixed_gates(cfg)) {
        return graph_gate_sigmoid(value);
    }

#else
    (void)cfg;
#endif

    return nn_math_sigmoid_stable(value);
}

static inline void graph_update_gru(const graph_direction_t *cfg, graph_state_t state)
{
    const size_t width = graph_hidden_width(cfg);
    size_t i = 0u;

#if defined(GRAPH_NEON_A64) && GRAPH_QUANTIZE && NN_GRAPH_FIXED_GATES
    if (graph_uses_fixed_gates(cfg)) {
        const size_t end = width - width % 4u;

        for (; i < end; i += 4u) {
            const float32x4_t z = graph_neon_sigmoid4(vld1q_f32(state.gates + width + i));
            const float32x4_t n = graph_neon_tanh4(vld1q_f32(state.gates + 2u * width + i));
            const float32x4_t h = vld1q_f32(state.hidden + i);

            vst1q_f32(state.hidden + i, vaddq_f32(n, vmulq_f32(z, vsubq_f32(h, n))));
        }
    }

#endif
    for (; i < width; ++i) {
        const float update = graph_gru_sigmoid(cfg, state.gates[width + i]);
        const float value = state.gates[2u * width + i];
#if GRAPH_QUANTIZE && NN_GRAPH_FIXED_GATES
        const float candidate = graph_uses_fixed_gates(cfg) ? graph_gate_tanh(value)
                                                            : nn_math_tanh(value);
#else
        const float candidate = nn_math_tanh(value);
#endif

        state.hidden[i] = candidate + update * (state.hidden[i] - candidate);
    }
}
#endif

/* 各精度共用投影和状态区。只对量化权重启用可选的定点门函数。 */
static inline void graph_update_state(const graph_direction_t *cfg, graph_state_t state)
{
    const size_t h = graph_hidden_width(cfg);
    float *hidden = state.hidden;
    const float *gates = state.gates;
#if defined(GRAPH_CELL_HIDDEN)
    const int32_t relu = GRAPH_CELL_RELU;
    float *cell = GRAPH_CELL_GATES == 1 ? NULL : state.cell;
#else
    const int32_t relu = cfg->relu;
    float *cell = state.cell;
#endif

#if defined(GRAPH_HAS_GRU)
    if (cfg->gates == 3u) {
        graph_update_gru(cfg, state);
        return;
    }

#endif
#if GRAPH_QUANTIZE && NN_GRAPH_FIXED_GATES
    if (graph_uses_fixed_gates(cfg)) {
        size_t i = 0u;

#if defined(GRAPH_NEON_A64)
        const size_t end = h - h % 4u;

        /* 同一时刻不同隐藏单元相互独立。先写细胞状态，再由新状态计算隐藏输出。 */
        if (cell != NULL) {
            for (; i < end; i += 4u) {
                const float32x4_t f = graph_neon_sigmoid4(vld1q_f32(gates + h + i));
                const float32x4_t x = graph_neon_sigmoid4(vld1q_f32(gates + i));
                const float32x4_t g = graph_neon_tanh4(vld1q_f32(gates + 2u * h + i));
                const float32x4_t o = graph_neon_sigmoid4(vld1q_f32(gates + 3u * h + i));
                const float32x4_t prev = vmulq_f32(f, vld1q_f32(cell + i));
                const float32x4_t next = vaddq_f32(prev, vmulq_f32(x, g));

                vst1q_f32(cell + i, next);
                vst1q_f32(hidden + i, vmulq_f32(o, graph_neon_tanh4(next)));
            }
        } else if (!relu) {
            for (; i < end; i += 4u) {
                vst1q_f32(hidden + i, graph_neon_tanh4(vld1q_f32(gates + i)));
            }
        }

#endif
        /* 仅量化路径选择定点门函数，双模式包中的 FP32 参考值保持不变。 */
        for (; i < h; ++i) {
            if (cell == NULL) {
                hidden[i] = relu ? fmaxf(gates[i], 0.0f) : graph_gate_tanh(gates[i]);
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
            hidden[i] = relu ? fmaxf(gates[i], 0.0f) : graph_rnn_tanh(gates[i]);
        } else {
            /* PyTorch 按输入门、遗忘门、候选细胞值、输出门的顺序存放四组结果。 */
            cell[i] = nn_math_sigmoid_stable(gates[h + i]) * cell[i]
                      + nn_math_sigmoid_stable(gates[i]) * nn_math_tanh(gates[2u * h + i]);
            hidden[i] = nn_math_sigmoid_stable(gates[3u * h + i]) * nn_math_tanh(cell[i]);
        }
    }
}

/* 导出器限制展开的层数。隐藏宽度相同的堆叠层也可能使用不同宽度的输入矩阵。 */
#if (defined(GRAPH_INLINE_DIRECTIONS) && GRAPH_INLINE_DIRECTIONS) \
    || (defined(GRAPH_DISTINCT_CELLS) && GRAPH_USE_ARM_DSP && defined(__GNUC__) \
    && !defined(__clang__) && defined(__OPTIMIZE__) && !defined(__OPTIMIZE_SIZE__) \
    && (!defined(NN_GRAPH_INLINE_RECURRENT) || NN_GRAPH_INLINE_RECURRENT))
#define GRAPH_DIRECTION_INLINE inline __attribute__((always_inline))
#define GRAPH_PROJECT_INLINE GRAPH_DIRECTION_INLINE
#else
#define GRAPH_DIRECTION_INLINE
#define GRAPH_PROJECT_INLINE inline
#endif

/* GRAPH_FEEDBACK */

#if !GRAPH_RECURRENT_INT8_ONLY
/* FP32 和 INT16 均逐步读取。首步跳过零隐藏状态点积，仍保留对应偏置。 */
static int32_t graph_reference_step(const graph_direction_t *cfg, graph_state_t state,
                                    graph_recurrent_input_t src, size_t step)
{
    const size_t first = src.chunk == NULL ? 0u : src.chunk->first;
    const int32_t zero = step == first && (src.chunk == NULL || src.chunk->fresh);
    const size_t rows = graph_gate_rows(cfg);
    graph_vector_t x = {NULL, NULL, 1.0f, src.width};
    graph_vector_t previous = {state.hidden, NULL, 1.0f, cfg->hidden};

    if (src.values != NULL) {
        x.values = src.values + src.index * src.width;
    }

#if GRAPH_INT16
    /* 只有引用原始字节输入的首层使用入口步长，后续层重新定标。 */
    x.codes = state.codes;
    if (x.values == NULL) {
        const uint8_t *bytes = src.chunk->bytes + src.index * src.width;

        x.scale = graph_encode_bytes(bytes, x.count, state.codes,
                                     src.chunk->scale, src.chunk->zero_point);
        if (x.scale == 0.0f) {
            return CNN_DATA_EXCEPTION;
        }
    } else {
        x.scale = graph_quantize(x.values, x.count, state.codes);
    }

    if (!zero) {
        graph_code_t *codes = state.codes + x.count;

        previous.codes = codes;
        previous.scale = graph_quantize(state.hidden, cfg->hidden, codes);
    }

#endif
    for (size_t row = 0; row < rows; ++row) {
        const float bias = cfg->recurrent.bias == NULL ? 0.0f : cfg->recurrent.bias[row];
        float feedback = zero ? bias + 0.0f : graph_project(&cfg->recurrent, row, previous);

#if defined(GRAPH_HAS_GRU)
        if (cfg->gates == 3u && row >= 2u * cfg->hidden) {
            const size_t index = row - 2u * cfg->hidden;

            feedback *= graph_gru_sigmoid(cfg, state.gates[index]);
        }

#endif
        state.gates[row] = graph_project(&cfg->input, row, x) + feedback;
        if (!isfinite(state.gates[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}
#endif

/* 调用方已清零或恢复各层状态。流式输入从 first 开始，跳过未使用的序列前缀。
 * 每一步先用上一帧隐藏状态算完所有投影，再原地更新当前方向对应的列。 */
static GRAPH_DIRECTION_INLINE int32_t graph_run_direction(
    const graph_direction_t *cfg, const float *input, float *sequence,
    graph_state_t state, const graph_chunk_t *chunk)
{
    const size_t h = graph_hidden_width(cfg);
    const size_t first = chunk == NULL ? 0u : chunk->first;
    const float *values = input == NULL ? chunk->values : input;
#if GRAPH_RECURRENT_S8
    float next_scale = 1.0f;
#endif

    for (size_t step = first; step < cfg->steps; ++step) {
        const size_t t = cfg->reverse ? cfg->steps - 1u - step : step;
        const size_t index = input == NULL ? t - first : t;
        const graph_recurrent_input_t src = {values, chunk, index, cfg->inputs};

#if GRAPH_RECURRENT_INT8_ONLY
        const int32_t result = graph_recurrent_step(cfg, state, src, step, &next_scale);
#elif GRAPH_RECURRENT_S8
        const int32_t result = cfg->input.codes == NULL
            ? graph_reference_step(cfg, state, src, step)
            : graph_recurrent_step(cfg, state, src, step, &next_scale);
#else
        const int32_t result = graph_reference_step(cfg, state, src, step);
#endif

        if (result != CNN_NORMAL) {
            return CNN_DATA_EXCEPTION;
        }

        graph_update_state(cfg, state);

        /* 分类头仅读取末步时，末层的 hidden 已是结果。中间单向层在所有门
         * 都读取完当前行后才可覆盖该行，双向层保持独立的输入输出。 */
        if (sequence != NULL) {
            memcpy(sequence + (t * cfg->directions + cfg->reverse) * h, state.hidden,
                   h * sizeof(*state.hidden));
        }
    }

    return CNN_NORMAL;
}
#endif
