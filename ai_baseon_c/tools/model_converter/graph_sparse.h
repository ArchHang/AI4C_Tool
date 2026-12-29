/**
 * @file graph_sparse.h
 * @brief INT8 全连接层的分块位图解码与点积。每块紧邻存放位置和非零权重。
 */

#ifndef AI4C_GRAPH_SPARSE_H_
#define AI4C_GRAPH_SPARSE_H_

#include <limits.h>

/* 仅在导出时证明双乘积不会溢出、编译时允许 AArch64 NEON 时启用批量解码。 */
#if GRAPH_USE_NEON && defined(__aarch64__) && defined(GRAPH_DOT_PAIR_SAFE)                         \
    && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__                      \
    && !defined(__OPTIMIZE_SIZE__) && (!defined(NN_GRAPH_NEON_TUNE) || NN_GRAPH_NEON_TUNE)
#define GRAPH_SPARSE_NEON 1
#else
#define GRAPH_SPARSE_NEON 0
#endif

typedef struct graph_sparse_cursor {
    const int8_t *next; /*!< 下一块的首个掩码字节。 */
    const int8_t *end;  /*!< 编码数组的尾后指针，仅用于长度检查。 */
#if GRAPH_SPARSE_NEON
    int32_t batch;      /*!< 非零比例及行宽允许批量解码。 */
#endif
} graph_sparse_cursor_t;

/**
 * @brief 从首行开始读取。极稀疏矩阵直接跳过零项，避免对大片零值做向量乘加。
 * @param [in] data 按行分块的只读权重流。
 * @param [in] cfg 与权重流一同生成的层配置。
 * @return 可独立推进的游标。
 * @pre data 指向恰好包含 cfg->sparse_bytes 个字节的有效编码。
 */
static inline graph_sparse_cursor_t graph_sparse_begin(const int8_t *data, const graph_dense_t *cfg)
{
    graph_sparse_cursor_t cursor;

#if GRAPH_SPARSE_NEON
    /* 每 8 列含一字节位图。平均不足一个非零值时，逐项跳零更合适。 */
    const size_t masks = (size_t)cfg->outputs * ((size_t)cfg->inputs / 8u);

    cursor.batch = cfg->inputs % 32 == 0 && (size_t)cfg->sparse_bytes >= 2u * masks;
#endif

    cursor.next = data;
    cursor.end = data + cfg->sparse_bytes;

    return cursor;
}

#if GRAPH_SPARSE_NEON
/* 表中的通道序号对应块内已打包的非零权重。-1 作为越界索引，查表结果为零。 */
/* GRAPH_SPARSE_TABLES */

/**
 * @brief 按八列掩码将连续存放的权重还原到寄存器，指针只前进实际消耗的字节数。
 * @param [in,out] values 当前非零权重的地址，调用后指向下一组。
 * @param [in] mask 低位对应较小的列号。
 * @return 已为缺失列补零的八个权重。
 * @pre 从 *values 开始至少有 8 个可读字节。跨块读入的多余字节不会被选中。
 */
static inline int8x8_t graph_sparse_expand(const int8_t **values, uint8_t mask)
{
    const int8_t *source = *values;

    *values += graph_sparse_count[mask];

    return vtbl1_s8(vld1_s8(source), vld1_s8(graph_sparse_rank[mask]));
}

/**
 * @brief 每块读取四个掩码，将两组八列乘积合并，再成对扩展至 INT32。
 * @param [in,out] cursor 当前行的首块，调用后推进至下一行。
 * @param [in] input 有符号输入码。
 * @param [in] width 每行的列数。
 * @return 未缩放的整数点积。
 * @pre width 是 32 的正倍数。调用方已检查本行最坏读取范围。
 */
static inline int32_t graph_sparse_vector(graph_sparse_cursor_t *cursor, const int8_t *input,
                                          int32_t width)
{
    const int8_t *stream = cursor->next;
    int32x4_t sum = vdupq_n_s32(0);

    for (int32_t i = 0; i < width; i += 32) {
        const uint8_t *map = (const uint8_t *)stream;

        stream += 4;
        for (int32_t j = 0; j < 32; j += 16) {
            const int8x8_t low = graph_sparse_expand(&stream, *map++);
            const int8x8_t high = graph_sparse_expand(&stream, *map++);
            const int16x8_t products = vmull_s8(vld1_s8(input + i + j), low);

            sum = vpadalq_s16(sum, vmlal_s8(products, vld1_s8(input + i + j + 8), high));
        }
    }

    cursor->next = stream;

    return vaddvq_s32(sum);
}
#endif

/**
 * @brief 找到首个非零位置。编译器的计数指令不能覆盖 32 位时逐位查找。
 * @param [in] bits 当前块尚未处理的位图。
 * @return 从零开始的列偏移。
 * @pre bits 非零。
 */
static inline uint32_t graph_first_set(uint32_t bits)
{
#if (defined(__GNUC__) || defined(__clang__)) && UINT_MAX >= UINT32_MAX
    return (uint32_t)__builtin_ctz(bits);
#else
    uint32_t index = 0u;

    while ((bits & 1u) == 0u) {
        bits >>= 1u;
        ++index;
    }

    return index;
#endif
}

/**
 * @brief 计算一行精确点积。块宽由行宽唯一决定，不需要额外索引或解压工作区。
 * @param [in,out] cursor 当前行的首块，调用后推进至下一行。
 * @param [in] input 有符号输入码。
 * @param [in] width 每行的列数。
 * @return 未缩放的整数点积。
 * @pre width 是 16 的正倍数。转换器已按完整权重检查 INT32 累加范围。
 */
static inline int32_t graph_sparse_dot(graph_sparse_cursor_t *cursor, const int8_t *input,
                                      int32_t width)
{
    const int32_t block = width % 32 == 0 ? 32 : 16;
    const int8_t *stream = cursor->next;
    int32_t sum = 0;

#if GRAPH_SPARSE_NEON
    /* 以全非零行加八字节作保守界。靠近数组末尾的行严格按置位数读取。 */
    if (cursor->batch
        && (size_t)(cursor->end - stream) >= (size_t)width + (size_t)width / 8u + 8u) {
        return graph_sparse_vector(cursor, input, width);
    }
#endif

    for (int32_t i = 0; i < width; i += block) {
        const uint8_t *map = (const uint8_t *)stream;
        uint32_t bits = map[0] | ((uint32_t)map[1] << 8u);

        if (block == 32) {
            bits |= ((uint32_t)map[2] << 16u) | ((uint32_t)map[3] << 24u);
        }

        stream += block / 8;
#if GRAPH_USE_ARM_DSP && NN_GRAPH_M_CORE == 7 && defined(__GNUC__) && !defined(__OPTIMIZE_SIZE__)
        /* M7 在计算当前块时预取后续权重。先检查剩余长度，避免构造越界地址。 */
        if (cursor->end - stream > 64) {
            __builtin_prefetch(stream + 64, 0, 0);
        }
#endif

        while (bits != 0u) {
            const uint32_t offset = graph_first_set(bits);

            sum += (int32_t)input[(size_t)i + offset] * *stream++;
            bits &= bits - 1u;
        }
    }

    cursor->next = stream;

    return sum;
}

#endif /* AI4C_GRAPH_SPARSE_H_ */
