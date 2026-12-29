/**
 * @file weight_stream.h
 * @brief AI4C 实验用有符号字节流。只接收生成器验证过的静态常量。
 *
 * 5 字节头之后依次为可选位图、紧凑码和例外值。行间不补齐。
 * 本实现没有全局可写状态，也不分配整行临时数组。
 */
#ifndef AI4C_WEIGHT_STREAM_H
#define AI4C_WEIGHT_STREAM_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t *mask;
    const int8_t *codes;
    const int8_t *extra;
    size_t column;
    uint32_t pool;
    uint32_t remaining;
    uint32_t bits;
} ai4c_reader_t;

/** @pre data 的布局和元素数已由生成器逐字节验证，count 为完整数组长度。 */
static inline ai4c_reader_t ai4c_begin(const int8_t *data, size_t count)
{
    const uint8_t *header = (const uint8_t *)(const void *)data;
    const size_t span = (size_t)header[1] | ((size_t)header[2] << 8u)
                        | ((size_t)header[3] << 16u) | ((size_t)header[4] << 24u);
    const size_t flags = (header[0] & 16u) ? (count + 7u) / 8u : 0u;
    const int8_t *first = data + 5u + flags;
    const ai4c_reader_t reader = {
        flags ? header + 5u : NULL, first, first + span, 0u, 0u, 0u, header[0] & 15u
    };

    return reader;
}

/** @pre 位图当前位置被占用。池中至多 14 位，尾部按字节读。 */
static inline int32_t ai4c_value(ai4c_reader_t *reader)
{
    const uint32_t width = reader->bits;
    const uint32_t mid = 1u << (width - 1u);
    uint32_t raw;

    if (width == 8u) {
        return *reader->codes++;
    }

    if (reader->remaining < width) {
        reader->pool |= (uint32_t)(uint8_t)*reader->codes++ << reader->remaining;
        reader->remaining += 8u;
    }

    raw = reader->pool & (2u * mid - 1u);
    reader->pool >>= width;
    reader->remaining -= width;

    if (raw == mid) {
        return *reader->extra++;
    }

    return (int32_t)raw - (raw > mid ? (int32_t)(2u * mid) : 0);
}

static inline int ai4c_present(const ai4c_reader_t *reader, size_t i)
{
    return reader->mask == NULL || (reader->mask[i >> 3u] & (1u << (i & 7u))) != 0u;
}

#if defined(AI4C_STARTUP_CACHE)
/** 一次性展开至该实例持有的缓存。推理过程仍使用原始计算内核。 */
static void ai4c_restore(int8_t *output, const int8_t *data, size_t count)
{
    ai4c_reader_t reader = ai4c_begin(data, count);

    for (size_t i = 0u; i < count; ++i) {
        output[i] = ai4c_present(&reader, i) ? (int8_t)ai4c_value(&reader) : 0;
    }
}
#endif

#if defined(AI4C_EXACT_DOT)
typedef ai4c_reader_t graph_sparse_cursor_t;

static inline graph_sparse_cursor_t graph_sparse_begin(const int8_t *data, const graph_dense_t *cfg)
{
    return ai4c_begin(data, (size_t)cfg->inputs * (size_t)cfg->outputs);
}

/** @pre 原计划已证明乘加界。按行顺序消费，不跨行预取。 */
static inline int32_t graph_sparse_dot(graph_sparse_cursor_t *reader, const int8_t *x,
                                       int32_t width)
{
    int32_t sum = 0;
    const size_t start = reader->column;

    for (int32_t i = 0; i < width; ++i) {
        if (ai4c_present(reader, start + (size_t)i)) {
            sum += (int32_t)x[i] * ai4c_value(reader);
        }
    }

    reader->column = start + (size_t)width;

    return sum;
}
#endif
#endif
