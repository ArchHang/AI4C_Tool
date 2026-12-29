/**
 * @file graph_prefix_codec.h
 * @brief 动态矩阵点积的可选定宽存储。仅在选择了离线调度时生成。
 */
#define GRAPH_PREFIX_PLAN 1

typedef enum graph_matrix_codec {
    GRAPH_MATRIX_TAGGED,
    GRAPH_MATRIX_S24,
    GRAPH_MATRIX_S32
} graph_matrix_codec_t;

/**
 * @brief 按离线选择的格式写入一个完整点积。空间不足时不写任何字节。
 * @param dst [out] 输出区中尚未使用的字节。
 * @param left [in] 剩余字节数。
 * @param sum [in] 未加偏置的原始点积。
 * @param codec [in] 离线选定的记录格式。
 * @pre 转换器已证明点积在有符号 31 位内。
 * @return 占用的字节数，零表示停止写入。
 */
static inline size_t graph_prefix_store(unsigned char *dst, size_t left, int32_t sum,
                                        graph_matrix_codec_t codec)
{
    const uint32_t bits = (uint32_t)sum;

    if (codec == GRAPH_MATRIX_S24) {
        if (left < 3u) {
            return 0;
        }

        /* 三个字节按低位在前存放，避免未对齐访问和主机字节序依赖。 */
        dst[0] = (unsigned char)bits;
        dst[1] = (unsigned char)(bits >> 8);
        dst[2] = (unsigned char)(bits >> 16);

        return 3u;
    }

    if (codec == GRAPH_MATRIX_S32) {
        if (left < sizeof(sum)) {
            return 0;
        }

        memcpy(dst, &sum, sizeof(sum));

        return sizeof(sum);
    }

    return graph_matrix_store(dst, left, sum);
}

/**
 * @brief 消费一条已提交记录。每次消费至少两字节，最终只写一字节。
 * @param cursor [in,out] 指向下一条记录的指针。
 * @param codec [in] 与首遍一致的记录格式。
 * @pre 当前记录已完整写入，读写两遍遍历顺序相同。
 * @return 未经舍入的 INT32 点积。
 */
static inline int32_t graph_prefix_load(const unsigned char **cursor,
                                         graph_matrix_codec_t codec)
{
    uint32_t bits;

    if (codec == GRAPH_MATRIX_S24) {
        const unsigned char *src = *cursor;

        bits = src[0] | ((uint32_t)src[1] << 8) | ((uint32_t)src[2] << 16);
        *cursor += 3;

        return (int32_t)(bits ^ UINT32_C(0x800000)) - INT32_C(0x800000);
    }

    if (codec == GRAPH_MATRIX_S32) {
        int32_t sum;

        memcpy(&sum, *cursor, sizeof(sum));
        *cursor += sizeof(sum);

        return sum;
    }

    return graph_matrix_load(cursor);
}
