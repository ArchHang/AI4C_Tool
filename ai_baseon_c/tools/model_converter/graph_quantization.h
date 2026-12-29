/**
 * @file graph_quantization.h
 * @brief 有符号对称量化。权重逐行定标，混合精度路径可单独提高激活编码位宽。
 */

#ifndef AI4C_GRAPH_QUANTIZATION_H_
#define AI4C_GRAPH_QUANTIZATION_H_

/* 是否可按位比较、是否能执行浮点指令和是否有整数 DSP 是三个独立条件。 */
#if GRAPH_ALLOW_M_CORE                                                                             \
    && (defined(__ARM_ARCH_7EM__) || defined(__ARM_ARCH_7M__) || defined(__ARM_ARCH_8M_MAIN__)     \
        || defined(__ARM_ARCH_8_1M_MAIN__))                                                        \
    && (!defined(NN_FORCE_PORTABLE) || !NN_FORCE_PORTABLE)                                         \
    && (!defined(NN_FORCE_SCALAR) || !NN_FORCE_SCALAR)
#define GRAPH_ARM_M_TARGET 1
#else
#define GRAPH_ARM_M_TARGET 0
#endif

#if GRAPH_ARM_M_TARGET && defined(__ARM_FP) && (__ARM_FP & 4)
#define GRAPH_ARM_M_FPU 1
#else
#define GRAPH_ARM_M_FPU 0
#endif

#if GRAPH_INT16
typedef int16_t graph_code_t;
typedef int64_t graph_acc_t;
#define GRAPH_CODE_LIMIT 32767.0f
#else
typedef int8_t graph_code_t;
typedef int32_t graph_acc_t;
#define GRAPH_CODE_LIMIT 127.0f
#endif

#if GRAPH_QUANTIZE
/* AArch64 的有界舍入可以内联。限制 GCC 的展开宽度，避免为每个短向量
 * 复制整段除法和编码。少用的字节回退路径只保留一个循环体。 */
#if defined(__aarch64__) && defined(__GNUC__) && __GNUC__ >= 8 && !defined(__clang__)              \
    && defined(GRAPH_NEON_CANDIDATE) && !defined(__OPTIMIZE_SIZE__) && NN_USE_ARM_HW_RNE
#define GRAPH_LIMIT_ENCODING_UNROLL 1
#endif

/* 大输入只在已确认的 AArch64 NEON 目标使用向量除法和就近取偶。 */
#if defined(GRAPH_NEON_INPUT) && defined(GRAPH_LIMIT_ENCODING_UNROLL) && GRAPH_ARM_NEON            \
    && (!defined(NN_GRAPH_NEON_TUNE) || NN_GRAPH_NEON_TUNE) && !GRAPH_INT16
#define GRAPH_VECTOR_INPUT 1
#endif

/* M 核和 AArch32 共用无符号峰值扫描。前者可以省去软件浮点比较，后者允许 GCC 向量化。
 * 显式开启时要求 binary32 和整数的存储顺序相同，舍入模式为就近取偶。 */
#ifndef NN_GRAPH_FAST_DYNAMIC
#if (GRAPH_ARM_M_TARGET || (defined(GRAPH_ARM_WIDE) && !defined(__aarch64__))                      \
     || defined(GRAPH_VECTOR_INPUT))                                                               \
    && defined(__SIZEOF_FLOAT__) && __SIZEOF_FLOAT__ == 4 && defined(__FLT_MANT_DIG__)             \
    && __FLT_MANT_DIG__ == 24 && defined(__FLT_MAX_EXP__) && __FLT_MAX_EXP__ == 128                \
    && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__                        \
    && (!defined(__FLOAT_WORD_ORDER__) || __FLOAT_WORD_ORDER__ == __BYTE_ORDER__)
#define NN_GRAPH_FAST_DYNAMIC 1
#else
#define NN_GRAPH_FAST_DYNAMIC 0
#endif
#endif

#if NN_GRAPH_FAST_DYNAMIC != 0 && NN_GRAPH_FAST_DYNAMIC != 1
#error "NN_GRAPH_FAST_DYNAMIC must be 0 or 1"
#endif

#if NN_GRAPH_FAST_DYNAMIC
typedef char graph_binary32_required_t[(sizeof(float) == sizeof(uint32_t)) ? 1 : -1];

/* binary32 清除符号位后按无符号整数排序。无穷和所有 NaN 都排在最大有限值之后。 */
static inline uint32_t graph_abs_peak_bits(const float *values, size_t count)
{
    uint32_t peak = 0u;

#if defined(GRAPH_VECTOR_INPUT)
    uint32x4_t first = vdupq_n_u32(0);
    uint32x4_t second = first;

    /* 左移一位移出符号，再分别归约两组四项。用整数比较保留 NaN 的全部尾数位。 */
    for (; count >= 8u; count -= 8u) {
        const uint32x4_t a = vreinterpretq_u32_f32(vld1q_f32(values));
        const uint32x4_t b = vreinterpretq_u32_f32(vld1q_f32(values + 4));

        first = vmaxq_u32(first, vshlq_n_u32(a, 1));
        second = vmaxq_u32(second, vshlq_n_u32(b, 1));
        values += 8;
    }

    peak = vmaxvq_u32(vmaxq_u32(first, second)) >> 1;

#endif
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;

        memcpy(&bits, values + i, sizeof(bits));
        bits &= UINT32_C(0x7fffffff);
        if (bits > peak) {
            peak = bits;
        }
    }

    return peak;
}
#endif

/* 生产者在检查结果时同时计算下一个算子的步长，只遍历一次浮点张量。 */
static inline int32_t graph_check_scale(const float *values, size_t count, float *step)
{
#if NN_GRAPH_FAST_DYNAMIC
    const uint32_t bits = graph_abs_peak_bits(values, count);
    float peak;

    /* 扫描结束后只检查一次，异常时保持调用者的步长不变。 */
    if (bits >= UINT32_C(0x7f800000)) {
        return CNN_DATA_EXCEPTION;
    }

    memcpy(&peak, &bits, sizeof(peak));
#else
    float peak = 0.0f;

    for (size_t i = 0; i < count; i++) {
        const float magnitude = fabsf(values[i]);

        if (!isfinite(magnitude)) {
            return CNN_DATA_EXCEPTION;
        }

        if (magnitude > peak) {
            peak = magnitude;
        }
    }

#endif
    const float scale = peak / GRAPH_CODE_LIMIT;

    *step = scale > 1e-12f ? scale : 1e-12f;

    return CNN_NORMAL;
}

#if GRAPH_INT16
/* 保留 64 位累加。常见区间只在最后一次转换时使用 32 位浮点转换指令。 */
static inline float graph_s16_to_float(int64_t sum)
{
    if (sum >= INT32_MIN && sum <= INT32_MAX) {
        return (float)(int32_t)sum;
    }

    /* 超出 INT32 时绝对值至少为 2^31。右移六位后仍有至少 26 个有效位。
     * binary32 只保留前 24 位。把丢弃的非零位并入最低位，保留中点的方向。 */
#if (-1 >> 1) == -1
    if (sum >= -INT64_C(137438953472) && sum < INT64_C(137438953472)) {
        const int32_t keep = (int32_t)(sum >> 6);
        const int32_t sticky = (int32_t)(((uint64_t)sum & 63u) != 0u);

        return (float)(keep | sticky) * 64.0f;
    }

#endif
    return (float)sum;
}
#endif

static inline float graph_rescale(graph_acc_t sum, float weight_scale, float input_scale)
{
#if GRAPH_INT16 && GRAPH_ARM_M_FPU && !defined(__OPTIMIZE_SIZE__) && ((-1 >> 1) == -1)
    const float value = graph_s16_to_float(sum);
#else
    const float value = (float)sum;
#endif
    const float weighted = value * weight_scale;

#if GRAPH_WIDE_RESCALE
    /* 权重步长很大时，第一次乘法可能溢出。先乘较小的输入步长仍可能得到有限结果。 */
    if (!isfinite(weighted)) {
        return (value * input_scale) * weight_scale;
    }
#endif

    return weighted * input_scale;
}

/* limit 是导出时选定的峰值编码。改变反馈投影的量程不影响输入和其他算子。 */
static inline float graph_scale_for_limit(const float *input, size_t count, float limit)
{
#if NN_GRAPH_FAST_DYNAMIC
    const uint32_t peak = graph_abs_peak_bits(input, count);
    float maximum;

    memcpy(&maximum, &peak, sizeof(maximum));
#else
    float maximum = 0.0f;

    for (size_t i = 0; i < count; i++) {
        const float magnitude = fabsf(input[i]);

        if (magnitude > maximum) {
            maximum = magnitude;
        }
    }

#endif
    const float scale = maximum / limit;

    return scale > 1e-12f ? scale : 1e-12f;
}

static inline float graph_symmetric_scale(const float *input, size_t count)
{
    return graph_scale_for_limit(input, count, GRAPH_CODE_LIMIT);
}

/* 中点按最近偶数舍入。乘近似倒数可能把中点错分到相邻编码。 */
static inline graph_code_t graph_symmetric_code(float input, float scale)
{
    float value = input / scale;

    if (value > GRAPH_CODE_LIMIT) {
        value = GRAPH_CODE_LIMIT;
    } else if (value < -GRAPH_CODE_LIMIT) {
        value = -GRAPH_CODE_LIMIT;
    }

    return (graph_code_t)nn_round_bounded_i32(value);
}

static inline void graph_encode(const float *input, size_t count, graph_code_t *codes, float scale)
{
#if defined(GRAPH_VECTOR_INPUT)                                                                   \
    || (defined(GRAPH_LIMIT_ENCODING_UNROLL) && defined(GRAPH_ARM_NEON) && GRAPH_ARM_NEON          \
        && defined(GRAPH_Q28_STATIC) && GRAPH_Q28_STATIC && !GRAPH_INT16                           \
        && (!defined(NN_GRAPH_NEON_TUNE) || NN_GRAPH_NEON_TUNE))
    const float32x4_t upper = vdupq_n_f32(GRAPH_CODE_LIMIT);
    const float32x4_t lower = vnegq_f32(upper);
    const float32x4_t step = vdupq_n_f32(scale);

    /* 浮点边界保留逐元素除法、限幅和就近取偶。只对完整块执行向量读写。 */
    while (count >= 8u) {
        const float32x4_t a = vdivq_f32(vld1q_f32(input), step);
        const float32x4_t b = vdivq_f32(vld1q_f32(input + 4), step);
        const int32x4_t x = vcvtnq_s32_f32(vmaxq_f32(lower, vminq_f32(upper, a)));
        const int32x4_t y = vcvtnq_s32_f32(vmaxq_f32(lower, vminq_f32(upper, b)));

        vst1_s8(codes, vmovn_s16(vmovn_high_s32(vmovn_s32(x), y)));
        input += 8;
        codes += 8;
        count -= 8u;
    }

#endif
#if defined(GRAPH_LIMIT_ENCODING_UNROLL)
#pragma GCC unroll 2
#endif
    for (size_t i = 0; i < count; i++) {
        codes[i] = graph_symmetric_code(input[i], scale);
    }
}

/* 仅供使用同一平面实测峰值的动态编码调用。输入已检查，步长有正下限。 */
static inline void graph_encode_dynamic(const float *input, size_t count, graph_code_t *codes,
                                        float scale)
{
#if NN_GRAPH_FAST_DYNAMIC
    /* 步长来自同一向量且有正下限。两次除法的最坏舍入偏差远低于半个码，
     * 所以无需逐项限幅。静态步长和其他来源的步长仍由 graph_encode 限幅。 */
#if defined(GRAPH_LIMIT_ENCODING_UNROLL)
#pragma GCC unroll 2
#endif
    for (size_t i = 0; i < count; ++i) {
        codes[i] = (graph_code_t)nn_round_bounded_i32(input[i] / scale);
    }

#else
    graph_encode(input, count, codes, scale);
#endif
}

static inline float graph_quantize_limit(const float *input, size_t count, graph_code_t *codes,
                                         float limit)
{
    const float scale = graph_scale_for_limit(input, count, limit);

    graph_encode_dynamic(input, count, codes, scale);

    return scale;
}

static inline float graph_quantize(const float *input, size_t count, graph_code_t *codes)
{
    return graph_quantize_limit(input, count, codes, GRAPH_CODE_LIMIT);
}

#if GRAPH_INT16
/* 字节入口和浮点入口共用整张输入的步长。分行只改变编码的存活范围。 */
typedef struct graph_s16_input {
    const float *values;
    const uint8_t *bytes;
    float step;
    float byte_scale;
    int32_t zero_point;
    int32_t full_range;
} graph_s16_input_t;

/* 转换器已核对满量程时全部 256 个编码。其他情况保持原有浮点运算次序。 */
static inline void graph_encode_s16(const graph_s16_input_t *src, size_t start, size_t count,
                                    int16_t *codes)
{
    if (src->values != NULL) {
        graph_encode(src->values + start, count, codes, src->step);
        return;
    }

    const uint8_t *bytes = src->bytes + start;

    if (src->full_range) {
        for (size_t i = 0; i < count; i++) {
            const int32_t x = bytes[i];

            codes[i] = (int16_t)(x * 128 + (x >> 1));
        }

        return;
    }

    for (size_t i = 0; i < count; i++) {
        const float value = (float)(bytes[i] - src->zero_point) * src->byte_scale;

        codes[i] = graph_symmetric_code(value, src->step);
    }
}
#endif

#if !GRAPH_INT16
/* 满量程无符号输入恒有 round(127*x/255) = x/2 向下取整。每个字节
 * 的最高位都被清除，因而字节序和输入地址对齐都不影响连续四项的结果。 */
static inline void graph_encode_full(const uint8_t *input, size_t count, int8_t *codes)
{
    size_t i = 0;

    for (; count - i >= 4u; i += 4u) {
        uint32_t bytes;

        memcpy(&bytes, input + i, sizeof(bytes));
        bytes = (bytes >> 1) & UINT32_C(0x7f7f7f7f);
        memcpy(codes + i, &bytes, sizeof(bytes));
    }

    for (; i < count; i++) {
        codes[i] = (int8_t)(input[i] >> 1);
    }
}

typedef struct graph_byte_ratio {
    int32_t zero_point;
    uint32_t peak;
    uint32_t rounding;
} graph_byte_ratio_t;

/* 令 d 为峰值码距。非中点到半码至少相隔 1/(2d)，Q16 乘数的误差
 * 至多 d/131072。偶数 d 的非中点间隔至少为 1/d，可再留 128 个低位
 * 调节中点方向。除 d=254 外，偶数 d 只有 d/2 这一个正中点。 */
static inline void graph_encode_ratio(const uint8_t *input, size_t count, int8_t *codes,
                                      const graph_byte_ratio_t *ratio)
{
    const uint32_t peak = ratio->peak;
    const uint32_t gain = ((127u << 16) + peak / 2u) / peak;

    for (size_t i = 0; i < count; i++) {
        const int32_t diff = (int32_t)input[i] - ratio->zero_point;
        const uint32_t distance = (uint32_t)(diff < 0 ? -diff : diff);
        const int32_t code = (int32_t)((distance * gain + ratio->rounding) >> 16);

        codes[i] = (int8_t)(diff < 0 ? -code : code);
    }
}
#endif

/* 输入范围只有 256 种距离。找到可能的最大值后即可结束扫描。 */
static inline int32_t graph_byte_peak(const uint8_t *input, size_t count, int32_t zero_point)
{
    const int32_t limit = zero_point > 127 ? zero_point : 255 - zero_point;
    int32_t peak = 0;

    for (size_t i = 0; i < count; i++) {
        const int32_t delta = (int32_t)input[i] - zero_point;
        const int32_t distance = delta < 0 ? -delta : delta;

        peak = distance > peak ? distance : peak;
        if (peak == limit) {
            break;
        }
    }

    return peak;
}

/* 步长沿用浮点参考的运算顺序。INT16、量程下限和多中点情形保留逐项编码。 */
static inline float graph_encode_bytes(const uint8_t *input, size_t count, graph_code_t *codes,
                                       float input_scale, int32_t zero_point)
{
    const int32_t distance = graph_byte_peak(input, count, zero_point);
    const float peak = (float)distance * input_scale;

    if (!isfinite(peak)) {
        return 0.0f;
    }

    const float step = peak / GRAPH_CODE_LIMIT;
    const float scale = step > 1e-12f ? step : 1e-12f;

#if !GRAPH_INT16
    if (distance == 0) {
        memset(codes, 0, count);
        return scale;
    }

    if (step >= 1e-12f && distance != 254) {
        if (distance == 255 && zero_point == 0) {
            graph_encode_full(input, count, codes);
            return scale;
        }

        /* 复现 binary32 在半码处的实际舍入方向，负值使用相反数。 */
        uint32_t rounding = 32768u;

        if ((distance & 1) == 0) {
            const float middle = (float)(distance / 2) * input_scale;

            rounding = graph_symmetric_code(middle, scale) == 64 ? 32896u : 32640u;
        }

        const graph_byte_ratio_t ratio = {zero_point, (uint32_t)distance, rounding};

        graph_encode_ratio(input, count, codes, &ratio);
        return scale;
    }

#endif
#if defined(GRAPH_LIMIT_ENCODING_UNROLL)
#pragma GCC unroll 1
#endif
    for (size_t i = 0; i < count; i++) {
        const float value = (float)(input[i] - zero_point) * input_scale;

        codes[i] = graph_symmetric_code(value, scale);
    }

    return scale;
}
#endif

#endif
