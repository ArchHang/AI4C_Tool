/**
 * @file graph_mixed.h
 * @brief 逐矩阵选择的 INT16 激活与 INT8 权重。权重布局和持久状态不变。
 */

#ifndef AI4C_GRAPH_MIXED_H_
#define AI4C_GRAPH_MIXED_H_

/* 临时区可能紧跟奇数个输入字节。通过 memcpy 读写，避免未对齐访问和类型别名。 */
static inline void graph_store_s16(int8_t *bytes, size_t index, float normalized)
{
    const int16_t code = (int16_t)nn_round_bounded_i32(normalized);

    memcpy(bytes + index * sizeof(code), &code, sizeof(code));
}

#if GRAPH_USE_ARM_DSP && defined(GRAPH_COMPACT_DIRECTIONS) && !defined(__OPTIMIZE_SIZE__)
#define GRAPH_MIXED_PACK_ON_WRITE 1
#else
#define GRAPH_MIXED_PACK_ON_WRITE 0
#endif

#if defined(GRAPH_MIXED_INPUT) || !GRAPH_MIXED_PACK_ON_WRITE
/* DSP 每次扩展权重的第 0、2 或 1、3 字节。只交换临时编码中间的两个半字，
 * 让同一行所有输出复用配对结果。尾部保留原顺序，由标量内核读取。 */
static inline void graph_pack_mixed(int8_t *bytes, size_t count)
{
#if GRAPH_USE_ARM_DSP
    for (size_t i = 0u; count - i >= 4u; i += 4u) {
        int8_t *middle = bytes + 2u * i + 2u;
        const uint32_t pair = graph_load_four(middle);
        const uint32_t swapped = (pair << 16) | (pair >> 16);

        (void)memcpy(middle, &swapped, sizeof(swapped));
    }
#else
    (void)bytes;
    (void)count;
#endif
}
#endif

/* 全连接的多行共用同一激活步长。逐行打包，避免奇数宽度时跨行配对。 */
static inline float graph_encode_mixed_rows(const float *values, size_t count,
                                           size_t width, int8_t *bytes)
{
    const float scale = graph_scale_for_limit(values, count, 32767.0f);

#if GRAPH_MIXED_PACK_ON_WRITE
    /* 编码时按 0、2、1、3 的顺序写入，省去第二次遍历和原地交换。
     * 标量和向量后端必须保持原序，否则与各自的点积读法不一致。 */
    for (size_t row = 0u; row < count; row += width) {
        size_t i = row;
        const size_t end = row + width;

        for (; end - i >= 4u; i += 4u) {
            graph_store_s16(bytes, i, values[i] / scale);
            graph_store_s16(bytes, i + 1u, values[i + 2u] / scale);
            graph_store_s16(bytes, i + 2u, values[i + 1u] / scale);
            graph_store_s16(bytes, i + 3u, values[i + 3u] / scale);
        }

        for (; i < end; ++i) {
            graph_store_s16(bytes, i, values[i] / scale);
        }
    }
#else
    for (size_t i = 0u; i < count; ++i) {
        graph_store_s16(bytes, i, values[i] / scale);
    }

    for (size_t row = 0u; row < count; row += width) {
        graph_pack_mixed(bytes + row * sizeof(int16_t), width);
    }
#endif

    return scale;
}

static inline float graph_encode_mixed(const float *values, size_t count, int8_t *bytes)
{
    return graph_encode_mixed_rows(values, count, count, bytes);
}

/* 转换器限制行宽不超过 512。即使权重为 -128，绝对值之和也小于 2^31。 */
static inline int32_t graph_dot_mixed(const int8_t *bytes, const int8_t *weights, size_t count)
{
    int32_t sum = 0;
    size_t i = 0u;

#if GRAPH_USE_ARM_DSP
    /* 每组四项使用两个双乘加，权重仍以原始 INT8 顺序连续读取。 */
    for (; count - i >= 4u; i += 4u) {
        const uint32_t w = graph_load_four(weights + i);
        const uint32_t even = graph_load_four(bytes + 2u * i);
        const uint32_t odd = graph_load_four(bytes + 2u * i + 4u);

        sum = __smlad((int16x2_t)even, __sxtb16((int8x4_t)w), sum);
        sum = __smlad((int16x2_t)odd, graph_extend_odd(w), sum);
    }

#endif
    for (; i < count; ++i) {
        int16_t value;

        memcpy(&value, bytes + i * sizeof(value), sizeof(value));
        sum += (int32_t)value * weights[i];
    }

    return sum;
}

#if defined(GRAPH_MIXED_INPUT)
/* 字节流与浮点入口采用相同的解码顺序。遇到不可表示的峰值交还上层报错。 */
static inline float graph_mixed_bytes(const uint8_t *input, size_t count, int8_t *codes,
                                      float scale, int32_t zero)
{
    const float peak = (float)graph_byte_peak(input, count, zero) * scale;
    const float step = peak / 32767.0f;
    const float unit = step > 1e-12f ? step : 1e-12f;

    if (!isfinite(peak)) {
        return 0.0f;
    }

    for (size_t i = 0u; i < count; ++i) {
        const float value = (float)((int32_t)input[i] - zero) * scale;

        graph_store_s16(codes, i, value / unit);
    }

    graph_pack_mixed(codes, count);

    return unit;
}
#endif
#endif
