/**
 * @file graph_dynamic.h
 * @brief 动态 INT8 整数重定标。按本次输入确定量程，按层选择保存或重算点积。
 */
#ifndef AI4C_GRAPH_DYNAMIC_H_
#define AI4C_GRAPH_DYNAMIC_H_

/* 保留通用循环会改变编译器的内联和寄存器分配。实际重算量始终由导出时的
 * replay_channels 决定。已规划重算的模型不能通过编译开关移除必要的第二遍。 */
#ifndef NN_GRAPH_KEEP_REPLAY
#define NN_GRAPH_KEEP_REPLAY 0
#endif

#if NN_GRAPH_KEEP_REPLAY != 0 && NN_GRAPH_KEEP_REPLAY != 1
#error "NN_GRAPH_KEEP_REPLAY must be 0 or 1"
#endif

#define GRAPH_REPLAY_LOOP (GRAPH_Q28_REPLAY || NN_GRAPH_KEEP_REPLAY)

/* 窄图已证明每次扫描四列。让 GCC 在调用处看到卷积尺寸，同时只保留
 * 一份通道重编码代码，避免每个卷积都展开宽位运算及异常回退。 */
#if (defined(GRAPH_U8_HEAD) || (defined(GRAPH_M4_DYNAMIC) && defined(GRAPH_M4_INLINE_ROWS)))       \
    && defined(GRAPH_INLINE_POOL_ROWS) && GRAPH_USE_ARM_DSP && __GNUC__ >= 8                       \
    && !defined(__clang__) && !defined(__OPTIMIZE_SIZE__)                                          \
    && (NN_GRAPH_M_CORE == 4 || NN_GRAPH_M_CORE == 7)
#define GRAPH_DYNAMIC_COLUMNS 1
#define GRAPH_DYNAMIC_CONV inline __attribute__((always_inline))
#define GRAPH_DYNAMIC_PACK __attribute__((noinline))
#else
#define GRAPH_DYNAMIC_CONV GRAPH_Q28_INLINE
#define GRAPH_DYNAMIC_PACK inline
#endif

enum graph_dynamic_activation {
    GRAPH_DYN_IDENTITY,
    GRAPH_DYN_RELU,
    GRAPH_DYN_RELU_U8,
    GRAPH_DYN_RELU6,
    GRAPH_DYN_ABS,
    GRAPH_DYN_SILU,
    GRAPH_DYN_HARDSIGMOID,
    GRAPH_DYN_HARDSWISH,
    GRAPH_DYN_SIGMOID,
    GRAPH_DYN_TANH
};

typedef struct graph_q28_scale {
    float input;
    float output;
    float unit;
    int32_t terms;
    int32_t sum_limit;
#if GRAPH_Q28_GATES
    int32_t gate_gain;
#if GRAPH_Q28_SIGMOID
    int32_t tail_peak;
    int32_t tail_code;
    int64_t tail_origin;
#endif
#endif
#if GRAPH_Q28_CHANNELS
    const float *input_steps;
    int32_t outputs_per_input;
#endif
#if GRAPH_Q28_SILU
    uint64_t silu_key;
#endif
#if GRAPH_Q28_HARDSWISH
    int64_t slope;
#endif
} graph_q28_scale_t;

typedef nn_affine_t graph_q28_row_t;

/* 首遍已求出整数端点。整层复用一个绝对界，不增加按通道分配的 RAM。
 * 点积长度受导出器约束，累加值不可能等于 INT32_MIN。 */
static inline void graph_track_limit(graph_q28_scale_t *scale, int32_t low, int32_t high)
{
    const int32_t peak = high > -low ? high : -low;

    scale->sum_limit = peak > scale->sum_limit ? peak : scale->sum_limit;
}

/* 动态量程取自实际累加值。BN 系数为负时两个端点的大小关系会反转。 */
static inline float graph_q28_real(const graph_q28_filter_t *filter, int32_t channel, int32_t sum,
                                   float step)
{
    float value = graph_rescale(sum, filter->scales[channel], step);

    if (filter->bias != NULL) {
        value += filter->bias[channel];
    }

    if (filter->bn_scale != NULL) {
        value = value * filter->bn_scale[channel] + filter->bn_offset[channel];
    }

    return value;
}

/* 调用方已检查绝对值小于 2^63。常见系数用单条有符号舍入指令。 */
static inline int64_t graph_q28_round(float value)
{
    return nn_affine_round(value);
}

/* 单调激活可先在端点上限幅。SiLU 和 Hardswish 保留门控前的有符号尺度。 */
static inline float graph_q28_range(const graph_q28_filter_t *filter, float value)
{
    (void)filter;

#if GRAPH_Q28_RELU6
    if (filter->activation == GRAPH_DYN_RELU6 && value > 6.0f) {
        return 6.0f;
    }

#endif
#if GRAPH_Q28_HARDSIGMOID
    if (filter->activation == GRAPH_DYN_HARDSIGMOID) {
        value = value * (1.0f / 6.0f) + 0.5f;

        return value > 1.0f ? 1.0f : value;
    }

#endif
    return value;
}

/* Sigmoid 单调且输出为正。输入全为负数时，最大值也必须从负数开始找。 */
static inline float graph_q28_initial(const graph_q28_filter_t *filter)
{
    (void)filter;

#if GRAPH_Q28_SIGMOID
    if (filter->activation == GRAPH_DYN_SIGMOID) {
        return -FLT_MAX;
    }

#endif
    return 0.0f;
}

/* 首遍只需比较通道边界的实值。偏置、负 BN 和不同权重步长均参与比较。 */
static inline int32_t graph_q28_peak(const graph_q28_filter_t *filter, float value, float *peak)
{
    if (!isfinite(value)) {
        return CNN_DATA_EXCEPTION;
    }

    const float mapped = graph_q28_range(filter, value);
    const float magnitude = filter->relu ? mapped : fabsf(mapped);

    *peak = magnitude > *peak ? magnitude : *peak;

    return CNN_NORMAL;
}

#if GRAPH_Q28_GATES
#define GRAPH_GATE_Q40 1099511627776.0f

/* 仅在已确认是门函数时调用。单一门类型无需在逐点循环中分派。 */
static inline int32_t graph_gate_is_tanh(int32_t mode)
{
    return GRAPH_Q28_TANH && (!GRAPH_Q28_SIGMOID || mode == GRAPH_DYN_TANH);
}

/* 极小的 Tanh 使用线性重定标。Sigmoid 还需处理全负输入的远端尾部。 */
static inline int32_t graph_gate_uses_table(const graph_q28_filter_t *filter,
                                            const graph_q28_scale_t *scale)
{
    return (GRAPH_Q28_SIGMOID && filter->activation == GRAPH_DYN_SIGMOID)
           || (GRAPH_Q28_TANH && filter->activation == GRAPH_DYN_TANH && scale->gate_gain >= 0);
}

/* 共用负半轴的 Sigmoid 表。利用 tanh(x) = 1 - 2 sigmoid(-2x) 恢复正半轴。 */
static inline int32_t graph_q28_amplitude(int64_t value, int32_t is_tanh)
{
    const uint64_t magnitude = (uint64_t)(value < 0 ? -value : value);
    const uint64_t pos = is_tanh ? (magnitude + (1u << 22)) >> 23 : (magnitude + (1u << 23)) >> 24;
    int32_t tail = 0;
    int32_t amplitude;

    /* 位置用 Q16，间隔 1/16，余下 12 位用来线性插值。先检查宽整数再取下标。 */
    if (pos < 12u * 65536u) {
        const uint32_t index = (uint32_t)pos >> 12;
        const int32_t fraction = (int32_t)pos & 4095;
        const int32_t first = graph_gate_tail[index];
        const int32_t delta = first - graph_gate_tail[index + 1];

        tail = first - ((delta * fraction + 2048) >> 12);
    }

    if (is_tanh) {
        amplitude = 65536 - 2 * tail;
        amplitude = value < 0 ? -amplitude : amplitude;
    } else {
        amplitude = value < 0 ? tail : 65536 - tail;
    }

    return amplitude;
}

#if GRAPH_PACK_WINDOW && !defined(__OPTIMIZE_SIZE__) && ((-3 >> 1) == -2)
#define GRAPH_GATE_NARROW 1
#endif

/* Q16 幅度不超过 65536，故与任意 INT32 增益相乘、再除以 2^28 后可放入
 * INT32。算术右移得到向下取整的商，低 28 位是非负余数。中点仅对奇数商
 * 加一，负数也遵循最近偶数舍入。余数与修正项之和始终小于 2^29。 */
static inline int8_t graph_gate_code(int32_t amplitude, int32_t gain)
{
#if defined(GRAPH_GATE_NARROW)
    const int64_t product = (int64_t)amplitude * gain;
    const int32_t integer = (int32_t)(product >> 28);
    const uint32_t fraction = (uint32_t)product & 0x0fffffffu;
    const uint32_t half = 0x07ffffffu + ((uint32_t)integer & 1u);
    const int32_t code = integer + (int32_t)((fraction + half) >> 28);

    return (int8_t)(code > 127 ? 127 : (code < -127 ? -127 : code));
#else
    return graph_q28_code((int64_t)amplitude * gain, 0);
#endif
}

#if GRAPH_Q28_SIGMOID
/* 小信号 Sigmoid 使用相对峰值，避免将接近零的绝对幅度先舍入到表格。
 * 乘法因子均在 [0, 1] 附近，乘积及半步均可由有符号 32 位表示。 */
static inline int32_t graph_gate_mul(int32_t x, int32_t y)
{
    return (x * y + 16384) >> 15;
}

static inline int8_t graph_sigmoid_tail(const graph_q28_scale_t *scale, int64_t value)
{
    const int64_t origin = scale->tail_origin;

    /* 相差 6 以上时输出小于半码。先比较再减，防止极端负值下溢。 */
    if (value <= origin - (INT64_C(6) << 40)) {
        return 0;
    }

    /* t=(峰值-x)/16，范围 [0, 3/8]。四阶展开后平方四次得到 exp(x-峰值)。 */
    const int64_t gap = value < origin ? origin - value : 0;
    const int32_t t = (int32_t)((gap + (INT64_C(1) << 28)) >> 29);
    const int32_t cubic = 5461 - graph_gate_mul(t, 1365);
    const int32_t quad = 16384 - graph_gate_mul(t, cubic);
    int32_t ratio = 32768 - graph_gate_mul(t, 32768 - graph_gate_mul(t, quad));

    for (int32_t i = 0; i < 4; i++) {
        ratio = graph_gate_mul(ratio, ratio);
    }

    /* z=sigmoid(峰值)*(1-ratio)<1/32。用 1+z+z² 近似 1/(1-z)。 */
    const int32_t z = graph_gate_mul(scale->tail_peak, 32768 - ratio);
    const int32_t relative = graph_gate_mul(ratio, 32768 + z + graph_gate_mul(z, z));
    const int32_t code = (relative * scale->tail_code + (1 << 22)) >> 23;

    return (int8_t)(code > 127 ? 127 : code);
}
#endif

/* 只用于表中幅度低于 1/32 的区间。避免库函数末位差异改变下一层步长。 */
static inline float graph_gate_small_peak(float peak, int32_t is_tanh)
{
    if (is_tanh) {
        const float square = peak * peak;

        /* tanh 在原点的五阶展开，省去两个接近 1 的数相减。 */
        return peak * (1.0f - square * (1.0f / 3.0f - square * (2.0f / 15.0f)));
    }

    /* 负尾低于 -32 时，按最小输出步长 1e-12 编码也只有零。 */
    const float term = peak < -32.0f ? 0.0f : nn_math_exp_approx(peak);

    return term / (1.0f + term);
}

/* 每张量或每通道只计算一次峰值。小信号在进入逐点循环前选择近似方式。 */
static void graph_gate_scale(graph_q28_scale_t *scale, float peak, int32_t mode)
{
    const int32_t is_tanh = graph_gate_is_tanh(mode);
    const float bounded = peak < -12.0f ? -12.0f : (peak > 12.0f ? 12.0f : peak);
    const int64_t input = graph_q28_round(bounded * GRAPH_GATE_Q40);
    const int32_t top = graph_q28_amplitude(input, is_tanh);
    const float limit = top >= 2048 ? (float)top / 65536.0f : graph_gate_small_peak(peak, is_tanh);
    const float output = limit / 127.0f;

    /* 保留真实输出步长。很小的 Tanh 在原点附近近似线性，直接重定标。 */
    scale->unit = GRAPH_GATE_Q40;
    scale->output = output > 1e-12f ? output : 1e-12f;
    if (top >= 2048) {
        scale->gate_gain = nn_round_bounded_i32(4096.0f / scale->output);
    } else if (is_tanh) {
        scale->gate_gain = -1;
        scale->unit = 0x1p28f / scale->output;
#if GRAPH_Q28_SIGMOID
    } else {
        const float origin = peak < -32.0f ? -32.0f : peak;

        scale->gate_gain = 0;
        scale->tail_origin = graph_q28_round(origin * GRAPH_GATE_Q40);
        scale->tail_peak = nn_round_bounded_i32(limit * 32768.0f);
        scale->tail_code = nn_round_bounded_i32(256.0f * limit / scale->output);
#endif
    }
}
#endif

/* 整层共享一次除法。零张量及极小量程也必须向下一层提供正的步长。 */
static inline void graph_q28_scale(graph_q28_scale_t *scale, float peak,
                                   const graph_q28_filter_t *filter)
{
#if defined(GRAPH_U8_HEAD)
    const float step = peak / (filter->activation == GRAPH_DYN_RELU_U8 ? 255.0f : 127.0f);
#else
    const float step = peak / 127.0f;
#endif

    (void)filter;
#if GRAPH_Q28_GATES
    scale->gate_gain = 0;
    if ((GRAPH_Q28_SIGMOID && filter->activation == GRAPH_DYN_SIGMOID)
        || (GRAPH_Q28_TANH && filter->activation == GRAPH_DYN_TANH)) {
        graph_gate_scale(scale, peak, filter->activation);
        return;
    }

#endif
    scale->output = step > 1e-12f ? step : 1e-12f;
    scale->unit = 268435456.0f / scale->output;
#if GRAPH_Q28_SILU
    scale->silu_key = nn_silu_scale_q48(scale->output);
#endif
#if GRAPH_Q28_HARDSWISH
    /* 步长大于等于 3 时，非零输入的门已经饱和。 */
    const float bounded = scale->output < 3.0f ? scale->output : 3.0f;

    scale->slope = graph_q28_round(bounded * (268435456.0f / 6.0f));
#endif
}

/* 合并卷积、偏置、BN 和线性门控项，再选择每个通道的定点格式。 */
static inline graph_q28_row_t graph_q28_prepare(const graph_q28_filter_t *filter, int32_t channel,
                                                const graph_q28_scale_t *scale)
{
    float gain = filter->scales[channel] * scale->input;
    float bias = filter->bias == NULL ? 0.0f : filter->bias[channel];

    if (filter->bn_scale != NULL) {
        gain *= filter->bn_scale[channel];
        bias = bias * filter->bn_scale[channel] + filter->bn_offset[channel];
    }

#if GRAPH_Q28_HARDSIGMOID
    if (filter->activation == GRAPH_DYN_HARDSIGMOID) {
        gain *= 1.0f / 6.0f;
        bias = bias * (1.0f / 6.0f) + 0.5f;
    }

#endif
    const float multiplier = gain * scale->unit;
    const float offset = bias * scale->unit;
    /* 门函数输入是 Q40 查表坐标，不能套用仿射输出的小数位。 */
#if GRAPH_Q28_GATES
    if (graph_gate_uses_table(filter, scale)) {
        const float bound =
            (fabsf(multiplier) + 1.0f) * (float)scale->terms * 16129.0f + fabsf(offset) + 1.0f;

        if (!(bound < 8.0e18f)) {
            /* 大倍率先降低位数，查表时再恢复坐标。严重抵消留给异常保护。 */
            const graph_q28_row_t row = nn_affine_rescale(gain, bias, scale->unit);

            if (row.bits <= 0) {
                return (graph_q28_row_t){0, 0, NN_AFFINE_INVALID, 0};
            }

            return row;
        }

        return (graph_q28_row_t){graph_q28_round(multiplier), graph_q28_round(offset), 28, 0};
    }

#endif
    /* 在取整前对齐到导出器选择的 K，保留原始倍率用于越界通道。
     * 手动选位允许牺牲精度，但不能让非零斜率消失或使乘加溢出。 */
    const float factor = nn_affine_power(GRAPH_AFFINE_BITS - NN_AFFINE_BASE);
    const float m = multiplier * factor;
    const float b = offset * factor;
    const float minimum = GRAPH_MANUAL_SHIFT ? 1.0f : (float)NN_AFFINE_FAST_MIN;

    if (!GRAPH_NORMALIZE_ROWS && fabsf(m) < 0x1p31f && fabsf(b) < 0x1p62f
        && (fabsf(m) >= minimum || gain == 0.0f)) {
        return (graph_q28_row_t){graph_q28_round(m), graph_q28_round(b), GRAPH_AFFINE_BITS, 0};
    }

    return nn_affine_rescale(gain, bias, scale->unit);
}

/* 绝对值和非单调门控都在整数码上完成。未选中的激活在生成时裁掉。 */
static inline int8_t graph_q28_gate(const graph_q28_filter_t *filter,
                                    const graph_q28_scale_t *scale, int8_t code)
{
    (void)filter;
    (void)scale;

#if GRAPH_Q28_ABS
    if (filter->activation == GRAPH_DYN_ABS && code < 0) {
        return (int8_t)-code;
    }

#endif
#if GRAPH_Q28_SILU
    if (filter->activation == GRAPH_DYN_SILU) {
        return nn_silu_s8_code(code, scale->silu_key);
    }

#endif
#if GRAPH_Q28_HARDSWISH
    if (filter->activation == GRAPH_DYN_HARDSWISH) {
        const int64_t gate = (INT64_C(1) << 27) + code * scale->slope;

        if (gate < (INT64_C(1) << 28)) {
            return gate <= 0 ? 0 : graph_q28_code(code * gate, 0);
        }
    }

#endif
    return code;
}

#if defined(GRAPH_U8_HEAD)
/* 非负分类头使用全部 256 个码值。存储时平移至有符号字节，点积前还原。
 * 对负数和过量程值先饱和，避免极端偏置在补半步时发生溢出。 */
static inline int8_t graph_relu_u8(int64_t value)
{
    if (value <= 0) {
        return -128;
    }

    if (value >= (INT64_C(255) << 28)) {
        return 127;
    }

    const uint64_t raw = (uint64_t)value;
    const uint64_t rounded = raw + UINT32_C(0x07ffffff) + ((raw >> 28) & 1u);

    return (int8_t)((int32_t)(rounded >> 28) - 128);
}
#endif

/* 重算与保存路径共用同一套变移位规则。归一化后先饱和，再恢复存储零点。 */
static GRAPH_DYNAMIC_PACK int8_t graph_adaptive_code(const graph_q28_filter_t *filter,
                                                     const graph_q28_scale_t *scale,
                                                     const graph_q28_row_t *row, int32_t sum)
{
    const int32_t value = nn_affine_code(row, sum);

#if defined(GRAPH_U8_HEAD)
    if (filter->activation == GRAPH_DYN_RELU_U8) {
        return value <= 0 ? -128 : (int8_t)(value - 128);
    }

#endif
    const int32_t low = filter->relu ? 0 : -127;
    const int8_t code = (int8_t)(value < low ? low : (value > 127 ? 127 : value));

    return graph_q28_gate(filter, scale, code);
}

/* 常量移位和门控查表保留各自的快速实现。 */
static inline int8_t graph_q28_encode(const graph_q28_filter_t *filter,
                                      const graph_q28_scale_t *scale, const graph_q28_row_t *row,
                                      int32_t channel, int32_t sum)
{
    int8_t code;

#if GRAPH_Q28_GATES
    if (graph_gate_uses_table(filter, scale)) {
        const int32_t is_tanh = graph_gate_is_tanh(filter->activation);

        if (row->bits == NN_AFFINE_INVALID) {
            const float x = graph_q28_real(filter, channel, sum, scale->input);
            const float y = is_tanh ? nn_math_tanh(x) : nn_math_sigmoid_stable(x);

            return graph_symmetric_code(y, scale->output);
        }

        int64_t value = sum * row->multiplier + row->offset;

        /* 仅在门控倍率过大时调整坐标。先饱和再放大，避免对负数左移。 */
        if (row->bits < 28) {
            const int64_t factor = INT64_C(1) << (28 - row->bits);
            const int64_t limit = (INT64_C(32) << 40) / factor;

            value = (value < -limit ? -limit : (value > limit ? limit : value)) * factor;
        } else if (row->bits > 28) {
            value /= INT64_C(1) << (row->bits - 28);
        }

#if GRAPH_Q28_SIGMOID
        if (scale->gate_gain == 0) {
            return graph_sigmoid_tail(scale, value);
        }

#endif
        return graph_gate_code(graph_q28_amplitude(value, is_tanh), scale->gate_gain);
    }

#endif
    if (row->bits == GRAPH_AFFINE_BITS && GRAPH_AFFINE_BITS != 28
        && filter->activation != GRAPH_DYN_RELU_U8) {
        const int64_t value = sum * row->multiplier + row->offset;

        code = graph_fixed_code(value, filter->relu, GRAPH_AFFINE_BITS);
        return graph_q28_gate(filter, scale, code);
    }

    if (row->bits != 28 && row->bits != NN_AFFINE_INVALID) {
        return graph_adaptive_code(filter, scale, row, sum);
    }

#if defined(GRAPH_U8_HEAD)
    if (filter->activation == GRAPH_DYN_RELU_U8) {
        if (row->bits == 28) {
            return graph_relu_u8(sum * row->multiplier + row->offset);
        }

        const float value = graph_q28_real(filter, channel, sum, scale->input);
        const float scaled = value / scale->output;

        if (scaled <= 0.0f) {
            return -128;
        }

        return scaled >= 255.0f ? 127 : (int8_t)(nn_round_bounded_i32(scaled) - 128);
    }

#endif
    if (row->bits == 28) {
        code = graph_q28_code(sum * row->multiplier + row->offset, filter->relu);
    } else {
        const float value = graph_q28_real(filter, channel, sum, scale->input);
        const float mapped = graph_q28_range(filter, value);

        code = graph_symmetric_code(filter->relu && mapped < 0.0f ? 0.0f : mapped, scale->output);
    }

    return graph_q28_gate(filter, scale, code);
}

typedef struct graph_q28_layout {
    int32_t batches;
    int32_t channels;
    int32_t plane;
} graph_q28_layout_t;

/* 只使用第一遍得到的真实峰值。步长被下限截住并不表示输出全零。
 * 无符号读出层以 -128 存储实数零，普通有符号层以 0 存储。 */
static inline int32_t graph_zero_relu(const graph_q28_filter_t *filter, float peak, int8_t *output,
                                      size_t count)
{
    if (peak != 0.0f
        || (filter->activation != GRAPH_DYN_RELU && filter->activation != GRAPH_DYN_RELU_U8)) {
        return 0;
    }

    const int32_t zero = filter->activation == GRAPH_DYN_RELU_U8 ? -128 : 0;

    memset(output, zero, count);

    return 1;
}

#if GRAPH_PACK_WINDOW && ((-3 >> 1) == -2) && (!GRAPH_USE_ARM_DSP || NN_GRAPH_M_CORE != 4)
#define GRAPH_SPLIT_Q28 1

typedef struct graph_q28_split {
    int32_t gain_high;
    int32_t gain_low;
    int32_t bias_high;
    int32_t bias_low;
} graph_q28_split_t;

/* 以 1024 为基数拆出低十位。用首遍整数极值证明低部最多为
 * (2^21 - 1) × 1023 + 1023，小于 INT32_MAX。高部还要预留半步和进位。 */
static inline int32_t graph_q28_can_split(const graph_q28_row_t *row, int32_t limit)
{
    if (row->bits != 28 || limit <= 0 || limit > 2097151 || row->multiplier < INT32_MIN
        || row->multiplier > INT32_MAX || row->offset == INT64_MIN) {
        return 0;
    }

    /* 上面的范围检查保证取绝对值和下式的 64 位乘加安全。 */
    const int64_t gain = row->multiplier < 0 ? -row->multiplier : row->multiplier;
    const int64_t bias = row->offset < 0 ? -row->offset : row->offset;

    return (gain / 1024 + 1) * limit + bias / 1024 + 131074 < INT32_MAX;
}

/* 乘数按向零取整拆分，余数可以为负。偏置预加半步减一，再向下取整拆分。 */
static inline graph_q28_split_t graph_q28_split(const graph_q28_row_t *row)
{
    const int64_t bias = row->offset + INT32_C(0x07ffffff);

    return (graph_q28_split_t){(int32_t)(row->multiplier / 1024), (int32_t)(row->multiplier % 1024),
                               (int32_t)(bias >> 10), (int32_t)((uint64_t)bias & 1023u)};
}

/* 高部保留 18 位小数。只有低 28 位全为 1，且整数部分为奇数时才补进位。
 * 使用算术右移得到向下取整的商，负数最终由 ReLU 归零。 */
static inline int8_t graph_q28_split_relu(const graph_q28_split_t *parts, int32_t sum)
{
    const int32_t low = sum * parts->gain_low + parts->bias_low;
    const int32_t high = sum * parts->gain_high + parts->bias_high + (low >> 10);
    const int32_t carry = ((low & 1023) == 1023) && ((high & 524287) == 524287);
    const int32_t code = (high >> 18) + carry;

#if GRAPH_USE_ARM_DSP
    return (int8_t)__usat(code, 7);
#else
    return (int8_t)(code < 0 ? 0 : (code > 127 ? 127 : code));
#endif
}
#endif

#if GRAPH_USE_ARM_DSP && ((-3 >> 1) == -2)
/* K 至少为 32 时，乘加只做一次 32×32→64。商和移位都只需高字，
 * 低字仅参与判断是否正好在半码。将半步预加到通道偏置，避免逐点宽移位。 */
static inline void graph_pack_high(const graph_q28_row_t *row, const int8_t *source, int8_t *output,
                                   int32_t count, int32_t wide)
{
    const int32_t gain = (int32_t)row->multiplier;
    const uint32_t shift = (uint32_t)row->bits - 32u;
    const uint32_t mask = (UINT32_C(1) << shift) - 1u;
    const int64_t bias = row->offset + (INT64_C(1) << (row->bits - 1));

    for (int32_t i = 0; i < count; i++) {
        int32_t sum;
        int32_t high;

        memcpy(&sum, source, sizeof(sum));
        source += sizeof(sum);

        const uint64_t raw = (uint64_t)((int64_t)sum * gain + bias);
        const uint32_t upper = (uint32_t)(raw >> 32);
        const int32_t midpoint = ((uint32_t)raw | (upper & mask)) == 0u;

        memcpy(&high, &upper, sizeof(high));

        const int32_t nearest = high >> shift;
        const int32_t code = nearest - (midpoint & nearest);

        *output++ = wide ? (int8_t)((int32_t)__usat(code, 8) - 128) : (int8_t)__usat(code, 7);
    }
}
#endif

typedef struct graph_pack_span {
    const int8_t *source;
    int8_t *output;
    int32_t count;
} graph_pack_span_t;

/* 逐通道步长的深度卷积已有独立调度。普通卷积只展开短循环，
 * 无激活层也可直接取高字，但必须保留负数并按对称 INT8 限幅。 */
#if defined(GRAPH_M4_DYNAMIC) && !GRAPH_Q28_CHANNELS
#define GRAPH_M4_PACK 1
#if !GRAPH_Q28_RELU && !defined(GRAPH_U8_HEAD)
#define GRAPH_M4_SIGNED_PACK 1
#endif
#endif

/* 低字在前的布局允许一次解交织分出四个整数和四个余数。尺寸优先、
 * 非 NEON 或无法确认字节序时保留逐元素编码。 */
#if defined(GRAPH_NEON_SPATIAL_PACK) && defined(GRAPH_NEON_FAST) && defined(__BYTE_ORDER__)        \
    && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define GRAPH_NEON_PACK 1
#endif

#if GRAPH_USE_ARM_DSP || GRAPH_PACK_REFERENCE
/* 半步已经加进偏置。低字为零表示恰好在中点，只有高字为奇数
 * 时才减一，正负值都舍入到偶数。通过无符号移位提取高字。 */
static inline int32_t graph_nearest_high(uint64_t raw)
{
    const uint32_t bits = (uint32_t)(raw >> 32);
    int32_t high;

    memcpy(&high, &bits, sizeof(high));

#if defined(GRAPH_M4_PACK) || GRAPH_PACK_REFERENCE
    const int32_t midpoint = (uint32_t)raw == 0u;

    return high - (high & midpoint);
#else
    return high - ((uint32_t)raw == 0u && (high & 1));
#endif
}
#endif

#if defined(GRAPH_NEON_PACK) || (defined(GRAPH_NEON_A64) && GRAPH_Q28_JOIN)
/* 同一输出通道共用倍率和偏置。两条长乘加链各处理两个 INT32，
 * 低字为零时清除高字的最低位，负数中点也向偶数舍入。 */
static inline int32x4_t graph_neon_high4(int32x4_t sums, int32_t gain, int64x2_t bias)
{
#if defined(__aarch64__)
    const int64x2_t a = vmlal_n_s32(bias, vget_low_s32(sums), gain);
    const int64x2_t b = vmlal_high_n_s32(bias, sums, gain);
#else
    const int32x2_t gains = vdup_n_s32(gain);
    const int64x2_t a = vmlal_s32(bias, vget_low_s32(sums), gains);
    const int64x2_t b = vmlal_s32(bias, vget_high_s32(sums), gains);
#endif
    const int32x4x2_t words = vuzpq_s32(vreinterpretq_s32_s64(a), vreinterpretq_s32_s64(b));
    const uint32x4_t tie = vceqq_s32(words.val[0], vdupq_n_s32(0));

    return vbicq_s32(words.val[1], vreinterpretq_s32_u32(vshrq_n_u32(tie, 31)));
}
#endif

#if defined(GRAPH_NEON_PACK)
/* 按字节加载，不要求输入按字对齐，避免 AArch32 通过栈转存。 */
static inline int32x4_t graph_neon_round4(const int8_t *source, int32_t gain, int64x2_t bias)
{
    return graph_neon_high4(vreinterpretq_s32_s8(vld1q_s8(source)), gain, bias);
}

#if defined(__aarch64__)
#define GRAPH_PACK_INLINE inline
#else
#define GRAPH_PACK_INLINE __attribute__((noinline))
#endif

/* 允许在累加区原位压缩。读完八个点积再写八个字节，尾部交给通用编码。
 * 在收窄前显式限幅，避免改变处理器的累积饱和标志。 */
static GRAPH_PACK_INLINE void graph_neon_pack(const graph_pack_span_t *span,
                                               const graph_q28_filter_t *filter,
                                               int32_t gain, int64_t bias)
{
#if defined(GRAPH_U8_HEAD)
    const int32_t offset = filter->activation == GRAPH_DYN_RELU_U8 ? 128 : 0;
#else
    const int32_t offset = 0;
#endif
    const int32_t low = filter->relu || offset ? 0 : -127;
    const int32_t high = 127 + offset;
    const int64x2_t base = vdupq_n_s64(bias);
    const int32x4_t lower = vdupq_n_s32(low);
    const int32x4_t upper = vdupq_n_s32(high);
    const int8_t *source = span->source;
    int8_t *output = span->output;
    int32_t length = span->count;

    for (; length >= 8; length -= 8) {
        const int32x4_t a = graph_neon_round4(source, gain, base);
        const int32x4_t b = graph_neon_round4(source + 16, gain, base);
        const int32x4_t first = vminq_s32(vmaxq_s32(a, lower), upper);
        const int32x4_t second = vminq_s32(vmaxq_s32(b, lower), upper);
        const int16x8_t codes = vcombine_s16(vmovn_s32(first), vmovn_s32(second));
        int8x8_t packed = vmovn_s16(vsubq_s16(codes, vdupq_n_s16((int16_t)offset)));

#if defined(GRAPH_NEON_A64) && GRAPH_Q28_ABS
        /* 有符号编码已限制到 [-127,127]，绝对值可以直接在字节域中计算。 */
        if (filter->activation == GRAPH_DYN_ABS) {
            packed = vabs_s8(packed);
        }

#endif
        vst1_s8(output, packed);
        source += 32;
        output += 8;
    }
}
#undef GRAPH_PACK_INLINE
#endif

/* 每读一个 INT32 才写一个字节，允许原地压缩。通过只读指针传递区间，
 * 在 32 位 Arm 上四个参数可放入寄存器。循环只移动本地指针。 */
static GRAPH_DYNAMIC_PACK void graph_q28_pack_channel(const graph_q28_filter_t *filter,
                                                      const graph_q28_scale_t *scale, int32_t oc,
                                                      const graph_pack_span_t *span)
{
    const graph_q28_row_t row = graph_q28_prepare(filter, oc, scale);
    const int8_t *source = span->source;
    int8_t *buffer = span->output;
    int32_t area = span->count;

#if defined(GRAPH_GATE_NARROW)
    /* 每个通道只判一次增益范围。点积与增益做 32×32→64 乘加，偏置仍为
     * 64 位。超范围系数和小信号分别沿用完整定点与浮点回退。 */
    if (row.bits == 28 && scale->gate_gain > 0 && area >= 4 && row.multiplier >= INT32_MIN
        && row.multiplier <= INT32_MAX
        && (filter->activation == GRAPH_DYN_TANH || filter->activation == GRAPH_DYN_SIGMOID)) {
        const int32_t gain = (int32_t)row.multiplier;
        const int32_t is_tanh = graph_gate_is_tanh(filter->activation);

        for (int32_t i = 0; i < area; i++) {
            int32_t sum;

            memcpy(&sum, source, sizeof(sum));
            source += sizeof(sum);

            const int64_t value = (int64_t)sum * gain + row.offset;
            const int32_t amplitude = graph_q28_amplitude(value, is_tanh);

            *buffer++ = graph_gate_code(amplitude, scale->gate_gain);
        }

        return;
    }

#endif
#if defined(GRAPH_SPLIT_Q28)
    /* M4 的长乘加直接读高字更快，M7 可以并行计算两个 32 位部分积。 */
    if (filter->activation == GRAPH_DYN_RELU && area >= 16
        && graph_q28_can_split(&row, scale->sum_limit)) {
        const graph_q28_split_t parts = graph_q28_split(&row);

        for (int32_t i = 0; i < area; i++) {
            int32_t sum;

            memcpy(&sum, source, sizeof(sum));
            source += sizeof(sum);
            *buffer++ = graph_q28_split_relu(&parts, sum);
        }

        return;
    }

#endif
#if GRAPH_USE_ARM_DSP || defined(GRAPH_NEON_PACK)
    /* 把不超过 32 位小数的常量系数无损对齐到高字，低字用于判断半码。
     * 对齐后乘数至多 2^30，偏置小于 2^62，长乘加及半步均可表示。 */
    const int32_t shift = GRAPH_AFFINE_BITS <= 32 ? 32 - GRAPH_AFFINE_BITS : 0;
    const int32_t align = INT32_C(1) << shift;
    const int64_t gain_limit = INT64_C(1) << (30 - shift);
    const int64_t bias_limit = INT64_C(1) << (62 - shift);

    if (GRAPH_AFFINE_BITS <= 32 && row.bits == GRAPH_AFFINE_BITS
#if defined(GRAPH_NEON_PACK)
        && area >= 8
#endif
        && (filter->activation == GRAPH_DYN_RELU
#if defined(GRAPH_U8_HEAD)
            || filter->activation == GRAPH_DYN_RELU_U8
#endif
#if defined(GRAPH_M4_SIGNED_PACK) || (defined(GRAPH_NEON_PACK) && !GRAPH_Q28_RELU)
            || filter->activation == GRAPH_DYN_IDENTITY
#endif
#if defined(GRAPH_NEON_A64) && GRAPH_Q28_ABS && defined(GRAPH_NEON_PACK)
            || filter->activation == GRAPH_DYN_ABS
#endif
            )
        && row.multiplier >= -gain_limit && row.multiplier <= gain_limit && row.offset > -bias_limit
        && row.offset < bias_limit) {
        const int32_t gain = (int32_t)row.multiplier * align;
        const int64_t bias = row.offset * align + INT64_C(0x80000000);

#if defined(GRAPH_NEON_PACK)
        const int32_t packed = area - area % 8;

        graph_neon_pack(span, filter, gain, bias);
        if (packed == area) {
            return;
        }

        source += (size_t)packed * sizeof(int32_t);
        buffer += packed;
        area -= packed;
#else
#if defined(GRAPH_M4_PACK) && GRAPH_Q28_RELU
#pragma GCC unroll 4
#endif
        for (int32_t i = 0; i < area; i++) {
            int32_t sum;

            memcpy(&sum, source, sizeof(sum));
            source += sizeof(sum);

            const uint64_t raw = (uint64_t)((int64_t)sum * gain + bias);
            const int32_t code = graph_nearest_high(raw);

#if defined(GRAPH_U8_HEAD)
            *buffer++ = filter->activation == GRAPH_DYN_RELU_U8
                            ? (int8_t)((int32_t)__usat(code, 8) - 128)
                            : (int8_t)__usat(code, 7);
#elif defined(GRAPH_M4_SIGNED_PACK)
            *buffer++ = filter->relu ? (int8_t)__usat(code, 7)
                                     : (int8_t)__ssat(code < -127 ? -127 : code, 8);
#else
            *buffer++ = (int8_t)__usat(code, 7);
#endif
        }

        return;
#endif
    }

#if GRAPH_USE_ARM_DSP && ((-3 >> 1) == -2)
    if (row.bits >= 32 && row.offset < (INT64_C(1) << 61)
        && (filter->activation == GRAPH_DYN_RELU || filter->activation == GRAPH_DYN_RELU_U8)) {
        graph_pack_high(&row, source, buffer, area, filter->activation == GRAPH_DYN_RELU_U8);
        return;
    }

#endif
#endif
    for (int32_t i = 0; i < area; i++) {
        int32_t sum;

        memcpy(&sum, source, sizeof(sum));
        source += sizeof(sum);
        *buffer++ = graph_q28_encode(filter, scale, &row, oc, sum);
    }
}

#if defined(GRAPH_NEON_A64) && (GRAPH_Q28_SILU || GRAPH_Q28_HARDSWISH) && !GRAPH_Q28_DIRECT_POOL
#define GRAPH_DEFER_GATE 1

/* 每层仅建一次门控表。输入是该层已完成取整的有符号码，正负两侧都按原算法处理。 */
static inline void graph_neon_apply_gate(const graph_q28_filter_t *filter,
                                         const graph_q28_scale_t *scale, int8_t *codes,
                                         size_t count)
{
    int8_t *table = codes + count;

#if GRAPH_Q28_SILU
    if (filter->activation == GRAPH_DYN_SILU) {
        nn_build_silu_s8_table(scale->silu_key, table);
    }

#endif
#if GRAPH_Q28_HARDSWISH
    if (filter->activation == GRAPH_DYN_HARDSWISH) {
        for (int32_t k = -128; k <= 127; k++) {
            table[k + 128] = graph_q28_gate(filter, scale, (int8_t)k);
        }
    }

#endif
    for (size_t i = 0; i < count; i++) {
        codes[i] = table[128 + (int32_t)codes[i]];
    }
}
#endif

static void graph_q28_pack(const graph_q28_filter_t *filter, graph_q28_scale_t *scale,
                           int8_t *buffer, graph_q28_layout_t layout, float peak)
{
    const int8_t *source = buffer;

#if GRAPH_Q28_DIRECT_POOL
    /* 所有输入与打包条带都已读完。规划器保证新目标在累加区之前，
     * 或保持原位。读指针仍指向首个 INT32，不再搬运压缩后的字节。 */
    buffer -= filter->compact_back;

#endif
    if (graph_zero_relu(filter, peak, buffer,
                        (size_t)layout.batches * layout.channels * layout.plane)) {
        return;
    }

#if defined(GRAPH_DEFER_GATE)
    /* 大平面先生成有符号编码。等全部累加值都已消费后，再复用空出的
     * 3 × count 字节建表。表以本次输出步长生成，不跨层、跨帧共享。 */
    const size_t count = (size_t)layout.batches * layout.channels * layout.plane;
    const int32_t use_table = (filter->activation == GRAPH_DYN_SILU && count >= 256u)
                              || (filter->activation == GRAPH_DYN_HARDSWISH && count >= 512u);
    int8_t *codes = buffer;
    const graph_q28_filter_t *original = filter;
    graph_q28_filter_t linear;

    if (use_table) {
        linear = *filter;
        linear.activation = GRAPH_DYN_IDENTITY;
        filter = &linear;
    }

#endif
    for (int32_t batch = 0; batch < layout.batches; batch++) {
        for (int32_t oc = 0; oc < layout.channels; oc++) {
#if GRAPH_Q28_CHANNELS
            if (scale->input_steps != NULL) {
                scale->input = scale->input_steps[oc / scale->outputs_per_input];
            }

#endif
            const graph_pack_span_t span = {source, buffer, layout.plane};

            graph_q28_pack_channel(filter, scale, oc, &span);
            source += (size_t)layout.plane * sizeof(int32_t);
            buffer += layout.plane;
        }
    }

#if defined(GRAPH_DEFER_GATE)
    if (use_table) {
        graph_neon_apply_gate(original, scale, codes, count);
    }
#endif
}

#if GRAPH_Q28_JOIN
enum graph_join_kind { GRAPH_JOIN_ADD, GRAPH_JOIN_MUL, GRAPH_JOIN_MEAN };

typedef struct graph_q28_join {
    const int8_t *left;
    const int8_t *right;
    float left_step;
    float right_step;
    int32_t planes, height, width;
    int32_t kernel_height, kernel_width;
    int32_t left_gate, right_gate;
    int32_t kind, relu;
} graph_q28_join_t;

/* 两路加法先对齐到较大的步长。预留 22 位小数，双路最大和为
 * 2 × 127 × 2^22，仍能放入有符号 32 位整数。乘法和均值直接累加原码。 */
static inline int32_t graph_q28_combine(const graph_q28_join_t *cfg, const int8_t *left,
                                        const int8_t *right, int32_t left_gain, int32_t right_gain)
{
    if (cfg->kind == GRAPH_JOIN_MUL) {
        return (int32_t)*left * (int32_t)*right;
    }

    if (cfg->kind == GRAPH_JOIN_ADD) {
        return (int32_t)*left * left_gain + (int32_t)*right * right_gain;
    }

    /* 转换器保证窗口面积乘以 127 不超过 INT32_MAX。 */
    int32_t sum = 0;

#if defined(GRAPH_NEON_A64)
    /* 整行宽度的池化窗口在内存中连续。每 16 项先成对扩展，再累加到 32 位。 */
    if (cfg->kernel_width == cfg->width) {
        const int32_t count = cfg->kernel_height * cfg->width;
        int32x4_t acc = vdupq_n_s32(0);
        int32_t i = 0;

        for (; count - i >= 16; i += 16) {
            acc = vpadalq_s16(acc, vpaddlq_s8(vld1q_s8(left + i)));
        }

        sum = vaddvq_s32(acc);
        for (; i < count; i++) {
            sum += left[i];
        }

        return sum;
    }

#endif
    for (int32_t y = 0; y < cfg->kernel_height; y++) {
        for (int32_t x = 0; x < cfg->kernel_width; x++) {
            sum += left[y * cfg->width + x];
        }
    }

    return sum;
}

#if defined(GRAPH_NEON_A64)
/* 每次只读四个编码，广播分支只读单个通道值。与原地写入共用地址时也先读后写。 */
static inline int32x4_t graph_neon_load4(const int8_t *source, int32_t gate)
{
    uint32_t bytes;

    if (gate) {
        return vdupq_n_s32(*source);
    }

    memcpy(&bytes, source, sizeof(bytes));

    return vmovl_s16(vget_low_s16(vmovl_s8(vcreate_s8(bytes))));
}

/* 2×2 均值池化读取两行八列。加法或乘法读取两个输入各自的四个同位置编码。 */
static inline int32x4_t graph_neon_join4(const graph_q28_join_t *cfg, int32_t c, int32_t i,
                                         int32_t left_gain, int32_t right_gain)
{
    if (cfg->kind == GRAPH_JOIN_MEAN) {
        const int8_t *row = cfg->left + i;
        const int16x4_t first = vpaddl_s8(vld1_s8(row));

        return vmovl_s16(vpadal_s8(first, vld1_s8(row + cfg->width)));
    }

    const int32x4_t a = graph_neon_load4(cfg->left + (cfg->left_gate ? c : i), cfg->left_gate);
    const int32x4_t b = graph_neon_load4(cfg->right + (cfg->right_gate ? c : i), cfg->right_gate);

    if (cfg->kind == GRAPH_JOIN_MUL) {
        return vmulq_s32(a, b);
    }

    return vmlaq_n_s32(vmulq_n_s32(a, left_gain), b, right_gain);
}

/* Q28 增益左移四位后与卷积共用取偶数逻辑。一次写入四个字节，不触及尾部。 */
static inline void graph_neon_store_join(int8_t *output, int32x4_t value, int32_t gain)
{
    const int64x2_t half = vdupq_n_s64(INT64_C(0x80000000));
    const int32x4_t q = graph_neon_high4(value, gain * 16, half);
    const int32x4_t low = vmaxq_s32(q, vdupq_n_s32(-127));
    const int16x4_t codes = vmovn_s32(vminq_s32(low, vdupq_n_s32(127)));
    const int8x8_t bytes = vmovn_s16(vcombine_s16(codes, codes));

    memcpy(output, &bytes, 4);
}
#endif

/* 首遍读取整数范围，第二遍直接写出编码。输入步长按值保留，输出可接管
 * 最后一次读取的步长槽。同形状的输入允许原地覆盖，广播门值保持只读。 */
static int32_t graph_q28_join(const graph_q28_join_t *cfg, int8_t *output, float *step)
{
    const int32_t plane = cfg->height * cfg->width;
    const float larger = fmaxf(cfg->left_step, cfg->right_step);
    int32_t left_gain = 0;
    int32_t right_gain = 0;
    int32_t peak = 0;
    int64_t gain = 0;
    double unit;

    /* 每个节点只计算一次实值单位。两路步长相乘时防止中间量溢出。 */
    if (cfg->kind == GRAPH_JOIN_ADD) {
        left_gain = nn_round_bounded_i32((cfg->left_step / larger) * 4194304.0f);
        right_gain = nn_round_bounded_i32((cfg->right_step / larger) * 4194304.0f);
        unit = (double)larger / 4194304.0;
    } else if (cfg->kind == GRAPH_JOIN_MUL) {
        unit = (double)cfg->left_step * (double)cfg->right_step;
    } else {
        unit = (double)cfg->left_step / (cfg->kernel_height * cfg->kernel_width);
    }

    for (int32_t pass = 0; pass < 2; pass++) {
        for (int32_t c = 0; c < cfg->planes; c++) {
            for (int32_t y = 0; y <= cfg->height - cfg->kernel_height; y += cfg->kernel_height) {
                int32_t x = 0;

#if defined(GRAPH_NEON_A64)
                /* 过大的增益保留 64 位标量乘法。两遍可以分别选择不同的路径。 */
                if (gain <= INT32_MAX / 16
                    && (cfg->kind != GRAPH_JOIN_MEAN
                        || (cfg->kernel_width == 2 && cfg->kernel_height == 2))) {
                    const int32_t stride = cfg->kind == GRAPH_JOIN_MEAN ? 8 : 4;
                    const int32x4_t zero = vdupq_n_s32(0);
                    int32x4_t maxima = vdupq_n_s32(peak);

                    for (; cfg->width - x >= stride; x += stride) {
                        const int32_t i = c * plane + y * cfg->width + x;
                        const int32x4_t raw = graph_neon_join4(cfg, c, i, left_gain, right_gain);
                        const int32x4_t value = cfg->relu ? vmaxq_s32(raw, zero) : raw;

                        if (!pass) {
                            maxima = vmaxq_s32(maxima, vabsq_s32(value));
                        } else {
                            graph_neon_store_join(output, value, (int32_t)gain);
                            output += 4;
                        }
                    }

                    peak = vmaxvq_s32(maxima);
                }

#endif
                for (; x <= cfg->width - cfg->kernel_width; x += cfg->kernel_width) {
                    const int32_t i = c * plane + y * cfg->width + x;
                    const int8_t *a = cfg->left + (cfg->left_gate ? c : i);
                    const int8_t *b = cfg->right + (cfg->right_gate ? c : i);
                    const int32_t raw = graph_q28_combine(cfg, a, b, left_gain, right_gain);
                    const int32_t value = cfg->relu && raw < 0 ? 0 : raw;

                    if (pass == 0) {
                        const int32_t magnitude = value < 0 ? -value : value;

                        peak = magnitude > peak ? magnitude : peak;
                    } else {
                        *output++ = graph_q28_code((int64_t)value * gain, cfg->relu);
                    }
                }
            }
        }

        if (pass == 0) {
            const double bound = unit * (double)peak;

            if (!(bound <= (double)FLT_MAX)) {
                return CNN_DATA_EXCEPTION;
            }

            *step = fmaxf((float)(bound / 127.0), 1e-12f);
            /* 非零峰值下，乘积绝对值至多约 127 × 2^28 加上半个峰值。 */
            if (peak > 0) {
                gain = graph_q28_round((float)(unit / (double)*step * 268435456.0));
            }
        }
    }

    return CNN_NORMAL;
}
#endif

#if GRAPH_Q28_CONV
#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
typedef struct graph_q28_plane {
    const int8_t *input;
    const int8_t *weights;
    int8_t *output;
    int32_t elements;
    int32_t channel;
    int32_t second_pass;
} graph_q28_plane_t;

#if defined(GRAPH_NEON_A64)
/* 每个权重仅广播一次。INT8 权重绝对值至多 127，两个乘积之和不超过
 * 2 × 128 × 127，成对处理后再扩展到 INT32。奇数通道只读有效的一项。 */
static inline int32_t graph_neon_plane16(const graph_q28_plane_t *plane, int32_t terms,
                                         int32_t *low, int32_t *high)
{
    const int32_t size = plane->elements;
    const int32_t end = size - size % 16;
    int32x4_t lower = vdupq_n_s32(INT32_MAX);
    int32x4_t upper = vdupq_n_s32(INT32_MIN);

    for (int32_t pos = 0; pos < end; pos += 16) {
        int32x4x4_t sums = {0};

        for (int32_t ic = 0; ic < terms; ic += 2) {
            const int8_t *src = plane->input + ic * size + pos;
            const int8x16_t x = vld1q_s8(src);
            const int8x16_t w = vld1q_dup_s8(plane->weights + ic);
            int16x8_t a = vmull_s8(vget_low_s8(x), vget_low_s8(w));
            int16x8_t b = vmull_high_s8(x, w);

            if (ic + 1 < terms) {
                const int8x16_t y = vld1q_s8(src + size);
                const int8x16_t v = vld1q_dup_s8(plane->weights + ic + 1);

                a = vmlal_s8(a, vget_low_s8(y), vget_low_s8(v));
                b = vmlal_high_s8(b, y, v);
            }

            sums.val[0] = vaddw_s16(sums.val[0], vget_low_s16(a));
            sums.val[1] = vaddw_high_s16(sums.val[1], a);
            sums.val[2] = vaddw_s16(sums.val[2], vget_low_s16(b));
            sums.val[3] = vaddw_high_s16(sums.val[3], b);
        }

        for (int32_t i = 0; i < 4; i++) {
            lower = vminq_s32(lower, sums.val[i]);
            upper = vmaxq_s32(upper, sums.val[i]);
        }

        if (plane->output != NULL) {
            memcpy(plane->output + (size_t)pos * sizeof(int32_t), sums.val, sizeof(sums.val));
        }
    }

    *low = vminvq_s32(lower);
    *high = vmaxvq_s32(upper);

    return end;
}
#endif

/* 无补零、无下采样的 1×1 卷积沿连续平面取数。逐通道只还原两个端点，
 * 第二遍若需要重算则直接写最终编码，不分配额外的累加数组。 */
static inline int32_t graph_q28_plane_run(const graph_q28_plane_t *plane,
                                          const graph_q28_filter_t *filter,
                                          graph_q28_scale_t *scale, float *peak)
{
    const int32_t terms = scale->terms;
    const int32_t size = plane->elements;
    const int32_t channel = plane->channel;
    int32_t low = INT32_MAX;
    int32_t high = INT32_MIN;
    int32_t pos = 0;
    graph_q28_row_t row = {0};

    if (plane->second_pass) {
        row = graph_q28_prepare(filter, channel, scale);
    }

#if defined(GRAPH_NEON_A64)
    if (!plane->second_pass && size >= 16) {
        pos = graph_neon_plane16(plane, terms, &low, &high);
    }

#endif
    while (pos < size) {
        int32_t sums[GRAPH_Q28_LANES] = {0};
        const int32_t remaining = size - pos;
        const int32_t count = remaining < GRAPH_Q28_LANES ? remaining : GRAPH_Q28_LANES;

        if (count == GRAPH_Q28_LANES) {
            graph_q28_pointwise_block(plane->input + pos, plane->weights, size, terms, sums);
        } else if (size == 1) {
            sums[0] = graph_dot_s8(plane->input, plane->weights, (size_t)terms);
        } else if (remaining == 1) {
            /* 奇数边长的图像常剩最后一个位置，沿通道做一次标量归约。 */
            for (int32_t ic = 0; ic < terms; ic++) {
                sums[0] += plane->input[ic * size + pos] * plane->weights[ic];
            }
        } else {
            /* 短尾只读有效位置，避免跨入下一个通道。 */
            for (int32_t c = 0; c < terms; c++) {
                const int8_t *x = plane->input + c * size + pos;
                const int32_t weight = plane->weights[c];

                for (int32_t j = 0; j < count; j++) {
                    sums[j] += x[j] * weight;
                }
            }
        }

        if (plane->second_pass) {
            for (int32_t j = 0; j < count; j++) {
                plane->output[pos + j] = graph_q28_encode(filter, scale, &row, channel, sums[j]);
            }
        } else {
            for (int32_t j = 0; j < count; j++) {
                low = sums[j] < low ? sums[j] : low;
                high = sums[j] > high ? sums[j] : high;
            }

            if (plane->output != NULL) {
                memcpy(plane->output + (size_t)pos * sizeof(int32_t), sums,
                       (size_t)count * sizeof(int32_t));
            }
        }

        pos += count;
    }

    if (!plane->second_pass) {
        const float a = graph_q28_real(filter, channel, low, scale->input);
        const float b = graph_q28_real(filter, channel, high, scale->input);

        graph_track_limit(scale, low, high);
        if (graph_q28_peak(filter, a, peak) != CNN_NORMAL
            || graph_q28_peak(filter, b, peak) != CNN_NORMAL) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}
#endif

#if GRAPH_Q28_POOL
/* 负 BN 反转顺序。池化前的激活均单调，故可以直接比较累加值。 */
static inline int32_t graph_q28_pair(int32_t a, int32_t b, int32_t reverse)
{
    return reverse ? (a < b ? a : b) : (a > b ? a : b);
}
#endif

#if GRAPH_Q28_CHANNELS
/* 独立定标的通道可立刻压缩，下一平面从已编码的前缀之后开始写。 */
static inline int8_t *graph_q28_finish_channel(const graph_q28_filter_t *filter,
                                               graph_q28_scale_t *scale, int32_t oc, int32_t area,
                                               int8_t *data, float *limit)
{
    graph_q28_scale(scale, *limit, filter);
    if (!graph_zero_relu(filter, *limit, data, (size_t)area)) {
        const graph_pack_span_t span = {data, data, area};

        graph_q28_pack_channel(filter, scale, oc, &span);
    }

    *limit = scale->output;

    return data + area;
}
#endif

#if defined(GRAPH_NEON_POOL_PAIR)
/* 导出器已证明单批、八列和单位步幅。写回布局与逐通道扫描一致，
 * 后续继续共用整层定标和原位压缩。奇数高度的末行不进入池化。 */
static inline int32_t graph_neon_pool_planes(const graph_conv_t *cfg, const int8_t *input,
                                             const graph_q28_filter_t *filter, int8_t *output,
                                             graph_q28_scale_t *scale, float *peak)
{
    const int32_t height = cfg->spatial.height;
    const size_t stride = (size_t)(height / 2) * sizeof(int32x4_t);

    for (int32_t oc = 0; oc < cfg->outputs; oc += 2) {
        const int8_t *weights = filter->weights + oc * scale->terms;
        const int32_t rev0 = filter->bn_scale != NULL && filter->bn_scale[oc] < 0.0f;
        const int32_t rev1 = filter->bn_scale != NULL && filter->bn_scale[oc + 1] < 0.0f;
        const int32x4_t lower = vdupq_n_s32(INT32_MAX);
        const int32x4_t upper = vdupq_n_s32(INT32_MIN);
        int32x4_t low[2] = {lower, lower};
        int32x4_t high[2] = {upper, upper};
#if NN_GRAPH_FILTER_CACHE_BYTES > 0
        int8_t cache[NN_GRAPH_FILTER_CACHE_BYTES];

        /* 两通道联合扫描时只允许完整搬入两组滤波器。 */
        if (scale->terms <= NN_GRAPH_FILTER_CACHE_BYTES / 2) {
            memcpy(cache, weights, (size_t)scale->terms * 2);
            weights = cache;
        }

#endif

        for (int32_t y = 0; y + 1 < height; y += 2) {
            const int32x4x2_t pooled = graph_neon_pool_block(cfg, input, weights, y, rev0, rev1);
            const int32x4_t *sums = pooled.val;

            for (int32_t i = 0; i < 2; i++) {
                int8_t *dst = output + (oc + i) * stride + (y / 2) * sizeof(int32x4_t);

                memcpy(dst, &sums[i], sizeof(sums[i]));
                low[i] = vminq_s32(low[i], sums[i]);
                high[i] = vmaxq_s32(high[i], sums[i]);
            }
        }

        for (int32_t i = 0; i < 2; i++) {
#if defined(GRAPH_NEON_A64)
            const int32_t lo = vminvq_s32(low[i]);
            const int32_t hi = vmaxvq_s32(high[i]);
#else
            /* AArch32 没有整向量归约指令。每个平面只在所有池化行完成后归约一次。 */
            const int32x2_t a2 = vmin_s32(vget_low_s32(low[i]), vget_high_s32(low[i]));
            const int32x2_t b2 = vmax_s32(vget_low_s32(high[i]), vget_high_s32(high[i]));
            const int32_t lo = vget_lane_s32(vpmin_s32(a2, a2), 0);
            const int32_t hi = vget_lane_s32(vpmax_s32(b2, b2), 0);
#endif
            const float a = graph_q28_real(filter, oc + i, lo, scale->input);
            const float b = graph_q28_real(filter, oc + i, hi, scale->input);

            graph_track_limit(scale, lo, hi);
            if (graph_q28_peak(filter, a, peak) != CNN_NORMAL
                || graph_q28_peak(filter, b, peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    return CNN_NORMAL;
}
#endif

/* 同一池化窗口的两行按列同步扫描。跨块只需暂存左列，奇数尾部不参与定标。 */
static GRAPH_DYNAMIC_CONV int32_t graph_q28_conv(const graph_conv_t *cfg, const int8_t *input,
                                                 const graph_q28_filter_t *filter, int8_t *output,
#if GRAPH_Q28_CHANNELS
                                                 float *step, float *channel_steps)
#else
                                                 float *step)
#endif
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t inputs = cfg->inputs / cfg->groups;
    const int32_t outputs = cfg->outputs / cfg->groups;
    const int32_t terms = inputs * s->kernel_height * s->kernel_width;
    const int32_t plane = graph_input_plane(cfg);
    const int32_t height = filter->pool_height == 2 ? 2 : 1;
    const int32_t width = filter->pool_height == 0 ? 1 : 2;
    const int32_t end_x = s->output_width / width * width;
    const int32_t end_y = s->output_height / height * height;
    const int32_t replay = GRAPH_REPLAY_LOOP && filter->replay_channels;
    const int32_t saved = cfg->outputs - (replay ? filter->replay_channels : 0);
    const int32_t area = (end_y / height) * (end_x / width);
    const graph_q28_layout_t layout = {cfg->batches, saved, area};
    graph_q28_scale_t scale = {.input = *step, .terms = terms};
    float peak = graph_q28_initial(filter);
#if GRAPH_Q28_CHANNELS
    const int32_t write_steps = filter->write_steps >= 0;

    if (filter->read_steps >= 0) {
        scale.input_steps = channel_steps + filter->read_steps;
        scale.outputs_per_input = outputs;
    }

    /* 先固定只读地址，再移动写指针。两者在通道倍增及重算期间都保持有效。 */
    if (write_steps) {
        channel_steps += filter->write_steps;
    }

#endif

    for (int32_t run = 0; run <= replay; run++) {
        /* 仅单批卷积允许部分重算。第二遍跳过已压缩的前缀，直接追加编码。 */
        const int32_t begin = run ? saved : 0;
        int8_t *cursor = output + (size_t)begin * area;

        for (int32_t batch = 0; batch < cfg->batches; batch++) {
#if defined(GRAPH_NEON_POOL_PAIR)
            if (!replay && height == 2 && cfg->groups == 1 && cfg->outputs % 2 == 0
#if GRAPH_Q28_CHANNELS
                && !write_steps && scale.input_steps == NULL
#endif
            ) {
                if (graph_neon_pool_planes(cfg, input, filter, output, &scale, &peak)
                    != CNN_NORMAL) {
                    return CNN_DATA_EXCEPTION;
                }

                continue;
            }

#endif
            for (int32_t oc = begin; oc < cfg->outputs; oc++) {
                const int32_t keep = !replay || oc < saved;
                const int32_t first = (oc / outputs) * inputs;
                const int8_t *group = input + (batch * cfg->inputs + first) * plane;
                const int8_t *weights = filter->weights + oc * terms;
#if GRAPH_Q28_POOL
                const int32_t reverse = filter->bn_scale != NULL && filter->bn_scale[oc] < 0.0f;
#endif
                int32_t low = INT32_MAX;
                int32_t high = INT32_MIN;
#if NN_GRAPH_FILTER_CACHE_BYTES > 0
                int8_t cache[NN_GRAPH_FILTER_CACHE_BYTES];

                if (s->kernel_width > 1 && terms <= NN_GRAPH_FILTER_CACHE_BYTES) {
                    memcpy(cache, weights, (size_t)terms);
                    weights = cache;
                }

#endif
#if GRAPH_Q28_CHANNELS
                int8_t *start = cursor;

                /* 每个深度卷积输出只使用一个输入通道，通道倍增时复用同一步长。 */
                if (scale.input_steps != NULL) {
                    scale.input = scale.input_steps[first];
                }

                if (write_steps) {
                    peak = graph_q28_initial(filter);
                    scale.sum_limit = 0;

                    if (run) {
                        const float limit = channel_steps[oc];

                        graph_q28_scale(&scale, limit, filter);
                        channel_steps[oc] = scale.output;
                        if (graph_zero_relu(filter, limit, cursor, (size_t)area)) {
                            cursor += area;
                            continue;
                        }
                    }
                }

#endif
#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
                if (s->kernel_width == 1 && s->kernel_height == 1 && width == 1 && s->stride_x == 1
                    && s->stride_y == 1 && !s->pad_x && !s->pad_y) {
                    const graph_q28_plane_t block = {group, weights, (keep || run) ? cursor : NULL,
                                                     plane, oc,      run};

                    if (graph_q28_plane_run(&block, filter, &scale, &peak) != CNN_NORMAL) {
                        return CNN_DATA_EXCEPTION;
                    }

#if GRAPH_Q28_CHANNELS
                    if (write_steps && !run) {
                        channel_steps[oc] = peak;
                        if (keep) {
                            cursor = graph_q28_finish_channel(filter, &scale, oc, area, start,
                                                              &channel_steps[oc]);
                        }

                        continue;
                    }

#endif
                    if (keep || run) {
                        cursor += (size_t)plane * (run ? 1u : sizeof(int32_t));
                    }

                    continue;
                }

#endif
#if GRAPH_REPLAY_LOOP
                graph_q28_row_t row = {0};

                if (run) {
                    row = graph_q28_prepare(filter, oc, &scale);
                }

#endif
                for (int32_t y = 0; y < end_y; y += height) {
                    const int32_t top = y * s->stride_y - s->pad_y;
#if GRAPH_Q28_POOL
                    int32_t previous = 0;
#endif

#if defined(GRAPH_DYNAMIC_COLUMNS)
                    /* 展开两组相邻窗口，复用权重和行地址。尾部仍由窗口函数裁剪。 */
#pragma GCC unroll 2
#endif
                    for (int32_t x = 0; x < end_x;) {
                        const int32_t left = x * s->stride_x - s->pad_x;
                        graph_window_t win = {top, left, end_x - x};
                        int32_t sums[GRAPH_TILE_WIDTH] = {0};

                        win.outputs = graph_q28_scan(cfg, group, weights, win, sums);
#if defined(GRAPH_NEON_A64) && defined(GRAPH_USE_VECTOR_ROWS)
                        /* 无池化的完整块只需两个向量归约。先消费点积再连续写入已分配的区域。 */
                        if (!run && width == 1) {
                            const int32x4_t a = vld1q_s32(sums);
                            const int32x4_t b = vld1q_s32(sums + 4);
                            const int32_t minimum = vminvq_s32(vminq_s32(a, b));
                            const int32_t maximum = vmaxvq_s32(vmaxq_s32(a, b));

                            low = minimum < low ? minimum : low;
                            high = maximum > high ? maximum : high;
                            if (keep) {
                                memcpy(cursor, sums, sizeof(sums));
                                cursor += sizeof(sums);
                            }

                            x += 8;
                            continue;
                        }

#endif
#if GRAPH_Q28_POOL
                        if (height == 2) {
                            const graph_window_t below = {top + s->stride_y, left, win.outputs};
                            int32_t other[GRAPH_TILE_WIDTH] = {0};

                            (void)graph_q28_scan(cfg, group, weights, below, other);

                            for (int32_t i = 0; i < win.outputs; i++) {
                                sums[i] = graph_q28_pair(sums[i], other[i], reverse);
                            }
                        }

#endif
                        for (int32_t i = 0; i < win.outputs; i++) {
                            int32_t sum = sums[i];

#if GRAPH_Q28_POOL
                            if (width == 2) {
                                if (!((x + i) & 1)) {
                                    previous = sum;
                                    continue;
                                }

                                sum = graph_q28_pair(previous, sum, reverse);
                            }

#endif
#if GRAPH_REPLAY_LOOP
                            if (run) {
                                *cursor++ = graph_q28_encode(filter, &scale, &row, oc, sum);
                                continue;
                            }

#endif
                            low = sum < low ? sum : low;
                            high = sum > high ? sum : high;

                            if (keep) {
                                memcpy(cursor, &sum, sizeof(sum));
                                cursor += sizeof(sum);
                            }
                        }

                        x += win.outputs;
                    }
                }

                /* 各通道的权重尺度不同，必须将端点换算为实值后再合并。 */
                if (!run) {
                    const float a = graph_q28_real(filter, oc, low, scale.input);
                    const float b = graph_q28_real(filter, oc, high, scale.input);

                    graph_track_limit(&scale, low, high);
                    if (graph_q28_peak(filter, a, &peak) != CNN_NORMAL
                        || graph_q28_peak(filter, b, &peak) != CNN_NORMAL) {
                        return CNN_DATA_EXCEPTION;
                    }

#if GRAPH_Q28_CHANNELS
                    if (write_steps) {
                        channel_steps[oc] = peak;
                        if (keep) {
                            cursor = graph_q28_finish_channel(filter, &scale, oc, area, start,
                                                              &channel_steps[oc]);
                        }
                    }

#endif
                }
            }
        }

#if GRAPH_Q28_CHANNELS
        if (write_steps) {
            continue;
        }

#endif
        if (!run) {
            graph_q28_scale(&scale, peak, filter);
            *step = scale.output;

            /* 整层的范围已经确定。先压缩保存的连续平面，再复用其余空间。 */
            if (saved) {
                graph_q28_pack(filter, &scale, output, layout, peak);
            }

            /* 未保存的后缀与前缀共用同一量程。零峰值时无需再次卷积。 */
            if (replay
                && graph_zero_relu(filter, peak, output + (size_t)saved * area,
                                   (size_t)(cfg->outputs - saved) * area)) {
                break;
            }
        }
    }

    return CNN_NORMAL;
}
#endif

#if GRAPH_Q28_LINEAR
#ifndef NN_GRAPH_NEON_FOUR
#define NN_GRAPH_NEON_FOUR 1
#endif
#if NN_GRAPH_NEON_FOUR != 0 && NN_GRAPH_NEON_FOUR != 1
#error "NN_GRAPH_NEON_FOUR must be 0 or 1"
#endif

#if defined(GRAPH_NEON_WINDOWS) && GRAPH_USE_DUAL_ROW && !GRAPH_USE_DOTPROD && NN_GRAPH_NEON_FOUR
#define GRAPH_NEON_DENSE4 1
/* 动态 INT8 权重在 [-127,127]。即使输入取到 -128，两项绝对值之和也至多
 * 32512。先合并高低半的两个乘积，第三次累加前必须扩展到 INT32。 */
static inline int32x4_t graph_neon_acc16(int32x4_t sum, int8x16_t input, const int8_t *weights)
{
    const int8x16_t w = vld1q_s8(weights);
    const int16x8_t low = vmull_s8(vget_low_s8(input), vget_low_s8(w));

#if defined(__aarch64__)
    return vpadalq_s16(sum, vmlal_high_s8(low, input, w));
#else
    return vpadalq_s16(sum, vmlal_s8(low, vget_high_s8(input), vget_high_s8(w)));
#endif
}

/* 四个输出共用一次输入读取，四条独立累加链让乘加与访存交错执行。
 * 调用方已验证输入宽度是 16 的倍数，输出尾行仍由通用点积处理。 */
static inline int32x4_t graph_neon_dense4(const int8_t *src, const int8_t *weights, int32_t size)
{
    int32x4_t a = vdupq_n_s32(0);
    int32x4_t b = vdupq_n_s32(0);
    int32x4_t c = vdupq_n_s32(0);
    int32x4_t d = vdupq_n_s32(0);

    for (int32_t i = 0; i < size; i += 16) {
        const int8x16_t x = vld1q_s8(src + i);

        a = graph_neon_acc16(a, x, weights + i);
        b = graph_neon_acc16(b, x, weights + i + size);
        c = graph_neon_acc16(c, x, weights + i + size * 2);
        d = graph_neon_acc16(d, x, weights + i + size * 3);
    }

#if defined(__aarch64__)
    return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
#else
    const int32x2_t sa = vadd_s32(vget_low_s32(a), vget_high_s32(a));
    const int32x2_t sb = vadd_s32(vget_low_s32(b), vget_high_s32(b));
    const int32x2_t sc = vadd_s32(vget_low_s32(c), vget_high_s32(c));
    const int32x2_t sd = vadd_s32(vget_low_s32(d), vget_high_s32(d));

    return vcombine_s32(vpadd_s32(sa, sb), vpadd_s32(sc, sd));
#endif
}
#endif

/* 全连接共享整张量步长。窄图已在调用处展开卷积，将全连接留在独立函数中，
 * 让寄存器分配器分别处理卷积窗口和双行点积的临时值。 */
static GRAPH_DYNAMIC_PACK int32_t graph_q28_linear(const graph_dense_t *cfg, const int8_t *input,
                                                   const graph_q28_filter_t *filter, int8_t *output,
                                                   float *step)
{
    const int32_t replay = GRAPH_REPLAY_LOOP && filter->replay_channels;
    graph_q28_scale_t scale = {.input = *step, .terms = cfg->inputs};
    int8_t *cursor = output;
    float peak = graph_q28_initial(filter);

    for (int32_t i = 0; i < cfg->rows; i++) {
        const int8_t *src = input + i * cfg->inputs;
        int32_t oc = 0;

#if defined(GRAPH_NEON_DENSE4)
        if (!replay && GRAPH_DENSE_FOUR(cfg) && cfg->inputs >= 32 && cfg->inputs % 16 == 0) {
            for (; cfg->outputs - oc >= 4; oc += 4) {
                const int8_t *weights = filter->weights + oc * cfg->inputs;
                int32_t sums[4];

                vst1q_s32(sums, graph_neon_dense4(src, weights, cfg->inputs));
                for (int32_t j = 0; j < 4; j++) {
                    const float value = graph_q28_real(filter, oc + j, sums[j], scale.input);

                    if (graph_q28_peak(filter, value, &peak) != CNN_NORMAL) {
                        return CNN_DATA_EXCEPTION;
                    }
                }

                memcpy(cursor, sums, sizeof(sums));
                cursor += sizeof(sums);
            }
        }

#endif
#if GRAPH_USE_DUAL_ROW
        /* 保留累加值时，每次复用同一个输入寄存器计算两行，奇数尾行单独处理。 */
        if (!replay && GRAPH_DENSE_PAIR(cfg) && cfg->inputs >= 32 && cfg->outputs >= 4) {
            for (; oc + 1 < cfg->outputs; oc += 2) {
                const int8_t *weights = filter->weights + oc * cfg->inputs;
                int32_t sums[2];

                graph_dense_pair(src, weights, cfg->inputs, sums);

                for (int32_t j = 0; j < 2; j++) {
                    const float value = graph_q28_real(filter, oc + j, sums[j], scale.input);

                    if (graph_q28_peak(filter, value, &peak) != CNN_NORMAL) {
                        return CNN_DATA_EXCEPTION;
                    }
                }

                memcpy(cursor, sums, sizeof(sums));
                cursor += sizeof(sums);
            }
        }

#endif
        for (; oc < cfg->outputs; oc++) {
            const int8_t *weights = filter->weights + oc * cfg->inputs;
            const int32_t sum = graph_dot_s8(src, weights, (size_t)cfg->inputs);
            const float value = graph_q28_real(filter, oc, sum, scale.input);

            if (graph_q28_peak(filter, value, &peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

            if (!replay) {
                memcpy(cursor, &sum, sizeof(sum));
                cursor += sizeof(sum);
            }
        }
    }

    graph_q28_scale(&scale, peak, filter);
    *step = scale.output;

    if (!replay) {
        const graph_q28_layout_t layout = {cfg->rows, cfg->outputs, 1};

        graph_q28_pack(filter, &scale, output, layout, peak);
        return CNN_NORMAL;
    }

    if (graph_zero_relu(filter, peak, output, (size_t)cfg->rows * cfg->outputs)) {
        return CNN_NORMAL;
    }

    /* 只读输入编码和权重，未分配的累加区不会被访问。 */
    for (int32_t i = 0; i < cfg->rows; i++) {
        const int8_t *src = input + i * cfg->inputs;

        for (int32_t oc = 0; oc < cfg->outputs; oc++) {
            const int8_t *weights = filter->weights + oc * cfg->inputs;
            const int32_t sum = graph_dot_s8(src, weights, (size_t)cfg->inputs);
            const graph_q28_row_t row = graph_q28_prepare(filter, oc, &scale);

            *cursor++ = graph_q28_encode(filter, &scale, &row, oc, sum);
        }
    }

    return CNN_NORMAL;
}
#endif

#endif
