/**
 * @file graph_matrix.h
 * @brief 为需要重算的线性层借用最终 INT8 输出区，无损保留行主序点积前缀。
 */
#ifndef AI4C_GRAPH_MATRIX_H_
#define AI4C_GRAPH_MATRIX_H_

/**
 * @brief 首个半字的最高位标记长度。空间不足时不提交半条记录。
 * @param dst [out] 输出区中尚未使用的字节。
 * @param left [in] 剩余字节数。
 * @param sum [in] 未加偏置的原始点积。
 * @pre 转换器已证明点积在有符号 31 位内。
 * @return 占用的字节数，零表示停止写入。
 */
static inline size_t graph_matrix_store(unsigned char *dst, size_t left, int32_t sum)
{
    const uint32_t bits = (uint32_t)sum;
    const uint16_t low = (uint16_t)bits;

    if (sum >= -16384 && sum <= 16383) {
        const uint16_t code = (uint16_t)(sum + 16384);

        if (left < 2u) {
            return 0;
        }

        memcpy(dst, &code, sizeof(code));
        return 2u;
    }

    if (left < 4u) {
        return 0;
    }

    /* 长记录不使用原符号位。解码时由第 30 位恢复符号。 */
    const uint16_t head = (uint16_t)((bits >> 16) | 0x8000u);

    memcpy(dst, &head, sizeof(head));
    memcpy(dst + 2, &low, sizeof(low));

    return 4u;
}

/**
 * @brief 消费一条已提交记录。每次消费至少两字节，最终只写一字节。
 * @param cursor [in,out] 指向下一条记录的指针。
 * @pre 当前记录已完整写入，读写两遍遍历顺序相同。
 * @return 未经舍入的 INT32 点积。
 */
static inline int32_t graph_matrix_load(const unsigned char **cursor)
{
    uint16_t head;
    uint16_t low;
    uint32_t bits;

    memcpy(&head, *cursor, sizeof(head));
    *cursor += 2;
    if (head < 0x8000u) {
        return (int32_t)head - 16384;
    }

    memcpy(&low, *cursor, sizeof(low));
    *cursor += 2;
    bits = ((uint32_t)(head & 0x7fffu) << 16) | low;

    return (int32_t)(bits ^ UINT32_C(0x40000000)) - INT32_C(0x40000000);
}

/* GRAPH_PREFIX_CODEC */

/**
 * @brief 首遍求全矩阵峰值，第二遍只对没有暂存的行列位置重新做点积。
 * @param cfg [in] 矩阵形状及权重行宽。
 * @param input [in] 按行连续存储的有符号 INT8 编码。
 * @param filter [in] 各输出通道的权重和量化参数。
 * @param output [out] 保留行主序点积前缀，消费后原地覆盖为 INT8。
 * @param step [in,out] 输入步长，成功时替换为输出步长。
 * @note 仅启用离线调度时传入写区字节数 capacity 和记录格式 codec。
 *       三字节模式须证明点积幅度小于 2^23。默认只写 rows × outputs 字节。
 * @pre 输入和输出不重叠，所有行共用输出步长。
 * @return 成功返回 CNN_NORMAL，非有限量程返回 CNN_DATA_EXCEPTION。
 */
#if defined(GRAPH_PREFIX_PLAN)
static int32_t graph_q28_matrix(const graph_dense_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, int8_t *output, float *step,
                                size_t capacity, graph_matrix_codec_t codec)
#else
static int32_t graph_q28_matrix(const graph_dense_t *cfg, const int8_t *input,
                                const graph_q28_filter_t *filter, int8_t *output, float *step)
#endif
{
    const size_t count = (size_t)cfg->rows * cfg->outputs;
    graph_q28_scale_t scale = {.input = *step, .terms = cfg->inputs};
    float peak = graph_q28_initial(filter);
    unsigned char *end = (unsigned char *)output;
    const unsigned char *src = end;
#if defined(GRAPH_PREFIX_PLAN)
    size_t left = capacity;
#else
    size_t left = count;
#endif

    for (int32_t i = 0; i < cfg->rows; i++) {
        const int8_t *x = input + i * cfg->inputs;

        for (int32_t c = 0; c < cfg->outputs; c++) {
            const int8_t *w = filter->weights + c * cfg->inputs;
            const int32_t sum = graph_dot_s8(x, w, (size_t)cfg->inputs);
            const float value = graph_q28_real(filter, c, sum, scale.input);

            if (graph_q28_peak(filter, value, &peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

            if (left) {
#if defined(GRAPH_PREFIX_PLAN)
                const size_t used = graph_prefix_store(end, left, sum, codec);
#else
                const size_t used = graph_matrix_store(end, left, sum);
#endif

                end += used;
                left = used ? left - used : 0;
            }
        }
    }

    graph_q28_scale(&scale, peak, filter);
    *step = scale.output;
    if (graph_zero_relu(filter, peak, output, count)) {
        return CNN_NORMAL;
    }

    /* 前缀可在任意行的中间结束。一次读取完整记录后才允许覆盖其首字节。 */
    for (int32_t i = 0; i < cfg->rows; i++) {
        const int8_t *x = input + i * cfg->inputs;

        for (int32_t c = 0; c < cfg->outputs; c++) {
            const int8_t *w = filter->weights + c * cfg->inputs;
#if defined(GRAPH_PREFIX_PLAN)
            const int32_t sum = src != end ? graph_prefix_load(&src, codec)
#else
            const int32_t sum = src != end ? graph_matrix_load(&src)
#endif
                                          : graph_dot_s8(x, w, (size_t)cfg->inputs);
            const graph_q28_row_t row = graph_q28_prepare(filter, c, &scale);

            *output++ = graph_q28_encode(filter, &scale, &row, c, sum);
        }
    }

    return CNN_NORMAL;
}
#endif
