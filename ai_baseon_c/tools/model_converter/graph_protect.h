/**
 * @file graph_protect.h
 * @brief 动态 INT8 图中单独提升的激活边界，保留 INT8 权重和 FP32 图接口。
 */

#ifndef AI4C_GRAPH_PROTECT_H_
#define AI4C_GRAPH_PROTECT_H_

/**
 * @brief 将一个有限值按最近偶数舍入至对称 INT16 编码。
 *
 * @param input [in] 当前元素的浮点值
 * @param step  [in] 本次输入的量化步长
 * @pre input 有限，step 不小于 1e-12。
 * @return 限幅到 [-32767, 32767] 的有符号编码。
 */
static inline int16_t graph_activation16(float input, float step)
{
    float value = input / step;

    if (value > 32767.0f) {
        value = 32767.0f;
    } else if (value < -32767.0f) {
        value = -32767.0f;
    }

    return (int16_t)nn_round_bounded_i32(value);
}

/* 只保存正半轴的衰减项。相邻表项插值，正负输入共用一张表。 */
static const uint16_t code_sigmoid_tail[] = {
@TAIL@
};

/* 输入码的绝对值至多为 32767，衰减项不超过它，因此结果仍能无损存为半字。 */
static inline int16_t graph_silu16_code(float input, float step, float factor)
{
    const int32_t code = graph_activation16(input, step);
    const uint32_t mag = (uint32_t)(code < 0 ? -code : code);
    const uint32_t pos = (uint32_t)((float)mag * factor);
    uint32_t tail = 0;

    /* Q8 表坐标上界 32767 × 98304 小于 UINT32_MAX。区间外尾项舍入为零。 */
    if (pos < 98304u) {
        const uint32_t slot = pos >> 8;
        const uint32_t left = code_sigmoid_tail[slot];
        const uint32_t delta = left - code_sigmoid_tail[slot + 1u];
        const uint32_t ratio = left - ((delta * (pos & 255u) + 128u) >> 8);

        tail = (mag * ratio + 16384u) >> 15;
    }

    return (int16_t)((code > 0 ? code : 0) - (int32_t)tail);
}

/* 最大有限正值在步长舍入后可能略微超界。保留原重建顺序与饱和规则。 */
static inline float graph_silu16_value(int32_t code, float step)
{
    const float value = (float)code * step;

    return value > FLT_MAX ? FLT_MAX : value;
}

/**
 * @brief 先确定张量步长，再逐点在同一 INT16 网格上计算 SiLU。
 *
 * @param input  [in]  已检查的有限浮点输入
 * @param output [out] 还原至浮点图的输出，可与 input 同址
 * @param count  [in]  元素总数
 * @pre 两个缓冲区各含 count 个元素，完全相同或互不重叠。
 * @return 无。
 */
static inline void graph_silu16(const float *input, float *output, size_t count)
{
    const float step = graph_scale_for_limit(input, count, 32767.0f);
    const float factor = step >= 12.0f ? 98304.0f : step * 8192.0f;

    for (size_t i = 0; i < count; i++) {
        output[i] = graph_silu16_value(graph_silu16_code(input[i], step, factor), step);
    }
}

#if defined(GRAPH_SILU_PLANES)
/**
 * @brief 保存一个通道的宽码，写入时归约整数峰值，返回深度卷积的输入步长。
 * @param[in] input 当前浮点平面，可与目标起址相同。
 * @param[out] bytes 原平面的可写字节，按前向次序从四字节缩为两字节。
 * @param[in] plane 平面元素数。
 * @param[in] step 整张 SiLU 输入的步长。
 */
static inline float graph_silu16_store(const float *input, int8_t *bytes, size_t plane, float step)
{
    const float factor = step >= 12.0f ? 98304.0f : step * 8192.0f;
    int32_t peak = 0;

    for (size_t i = 0; i < plane; i++) {
        const int16_t code = graph_silu16_code(input[i], step, factor);
        const int32_t magnitude = code < 0 ? -(int32_t)code : (int32_t)code;

        memcpy(bytes + 2u * i, &code, sizeof(code));
        peak = magnitude > peak ? magnitude : peak;
    }

    /* 正步长乘法单调。先重建峰值再除以 127，保留原来的两次浮点舍入。 */
    const float scale = graph_silu16_value(peak, step) / 127.0f;

    return scale > 1e-12f ? scale : 1e-12f;
}

/**
 * @brief 在已知平面峰值后缩窄宽码，保留中点附近的除法舍入顺序。
 * @param[in,out] bytes 读半字写字节，始终先读后写。
 * @param[in] plane 当前平面的元素数。
 * @param[in] step SiLU 网格步长。
 * @param[in] scale 深度卷积步长。
 */
static inline void graph_silu16_encode(int8_t *bytes, size_t plane, float step, float scale)
{
    size_t i = 0u;

#if defined(GRAPH_VECTOR_INPUT) && !defined(__FAST_MATH__)
    const float32x4_t upper = vdupq_n_f32(FLT_MAX);
    const float32x4_t divisor = vdupq_n_f32(scale);
    const float32x4_t reciprocal = vdupq_n_f32(1.0f / scale);

    /* |商| <= 128。两次乘法与参考除法之间的误差小于 2^-15。
     * 只要有一路可能跨半码，就让整个块改用直接除法。 */
    const size_t full = plane & ~(size_t)7u;

    for (; i < full; i += 8u) {
        int16x8_t raw;

        memcpy(&raw, bytes + 2u * i, sizeof(raw));
        const float32x4_t a = vcvtq_f32_s32(vmovl_s16(vget_low_s16(raw)));
        const float32x4_t b = vcvtq_f32_s32(vmovl_s16(vget_high_s16(raw)));
        const float32x4_t x = vminq_f32(vmulq_n_f32(a, step), upper);
        const float32x4_t y = vminq_f32(vmulq_n_f32(b, step), upper);
        float32x4_t u = vmulq_f32(x, reciprocal);
        float32x4_t v = vmulq_f32(y, reciprocal);
        const float32x4_t du = vabdq_f32(u, vrndnq_f32(u));
        const float32x4_t dv = vabdq_f32(v, vrndnq_f32(v));

        if (vmaxvq_f32(vmaxq_f32(du, dv)) >= 0.499969482421875f) {
            u = vdivq_f32(x, divisor);
            v = vdivq_f32(y, divisor);
        }

        const int16x4_t low = vmovn_s32(vcvtnq_s32_f32(u));
        const int16x8_t both = vmovn_high_s32(low, vcvtnq_s32_f32(v));

        vst1_s8(bytes + i, vmovn_s16(both));
    }

#endif
    for (; i < plane; i++) {
        int16_t code;

        memcpy(&code, bytes + 2u * i, sizeof(code));
        const float real = graph_silu16_value(code, step);

#if GRAPH_ARM_M_FPU && NN_GRAPH_FAST_DYNAMIC && !defined(__FAST_MATH__)
        const float estimate = real * (1.0f / scale);
        const int32_t rounded = nn_round_bounded_i32(estimate);

        if (fabsf(estimate - (float)rounded) < 0.499969482421875f) {
            bytes[i] = (int8_t)rounded;
            continue;
        }

#endif
        bytes[i] = graph_symmetric_code(real, scale);
    }
}

/* 存储优先时全图只编译一份编码循环，避免每个固定平面尺寸生成一个副本。 */
#if defined(GRAPH_SILU_SHARED) && defined(__GNUC__) && __GNUC__ >= 8 && !defined(__clang__)
#define GRAPH_SILU_ENTRY __attribute__((noinline, noclone))
#elif defined(GRAPH_SILU_SHARED) && defined(__clang__)
#define GRAPH_SILU_ENTRY __attribute__((noinline))
#else
#define GRAPH_SILU_ENTRY inline
#endif

/**
 * @brief 仅用于单读者的 SiLU 到深度卷积连接，逐平面原位缩窄。
 * @param[in] input 已验证的有限浮点张量。
 * @param[out] output 原浮点输出区，每平面首部为编码，末个浮点位置为步长。
 * @param[in] channels 通道数。
 * @param[in] plane 每通道至少四个元素，输入输出同址或完全不重叠。
 */
static GRAPH_SILU_ENTRY void graph_silu16_planes(const float *input, float *output,
                                                 size_t channels, size_t plane)
{
    const float step = graph_scale_for_limit(input, channels * plane, 32767.0f);

    for (size_t c = 0; c < channels; c++) {
        float *dst = output + c * plane;
        int8_t *bytes = (int8_t *)(void *)dst;
        const float scale = graph_silu16_store(input + c * plane, bytes, plane, step);

        graph_silu16_encode(bytes, plane, step, scale);
        dst[plane - 1u] = scale;
    }
}
#undef GRAPH_SILU_ENTRY
#endif /* GRAPH_SILU_PLANES */

#endif /* AI4C_GRAPH_PROTECT_H_ */
