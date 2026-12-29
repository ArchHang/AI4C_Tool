/**
 * @file graph_dynamic_dsp.h
 * @brief Cortex-M7 动态 1×1 卷积。两行输出共享交织后的输入，沿用原权重布局。
 */
#if defined(GRAPH_USE_DYNAMIC_DSP)

/** @brief 将相邻两个有符号字节扩展为 SMLAD 所需的两个半字。 */
static inline int16x2_t graph_panel_weights(const int8_t *weights)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    /* 允许奇地址。一次半字读后将第二个字节放到高半字的低八位。 */
    uint16_t source;

    memcpy(&source, weights, sizeof(source));

    const uint32_t packed = (source & 255u) | ((uint32_t)source << 8u);
#else
    const uint32_t packed = (uint8_t)weights[0] | ((uint32_t)(uint8_t)weights[1] << 16);
#endif

    return __sxtb16((int8x4_t)packed);
}

/**
 * @brief 一次计算两行、四列。只在通道数为偶数且整行可暂存时调用。
 * @param[in,out] block 通道优先输入、行主序权重、两行点积及其极值。
 */
static void graph_dsp_project_pair(graph_panel_t *block)
{
    const int32_t terms = block->terms;
    const int32_t area = block->area;
    int32_t pos = 0;

    for (int32_t j = 0; j < 2; j++) {
        block->low[j] = INT32_MAX;
        block->high[j] = INT32_MIN;
    }

    for (; pos <= area - 4; pos += 4) {
        int32_t sums[2][4] = {{0}};

        /* 偶、奇位置分别扩展。两路权重共用四个输入对，避免二次访存和拆包。 */
        for (int32_t k = 0; k < terms; k += 2) {
            const int8_t *x = block->input + (size_t)k * area + pos;
            const uint32_t first = graph_load_four(x);
            const uint32_t second = graph_load_four(x + area);
            const uint32_t lo = (first & 65535u) | (second << 16);
            const uint32_t hi = (first >> 16) | (second & 0xffff0000u);
            const int16x2_t t0 = __sxtb16((int8x4_t)lo);
            const int16x2_t t1 = __sxtb16((int8x4_t)(lo >> 8));
            const int16x2_t t2 = __sxtb16((int8x4_t)hi);
            const int16x2_t t3 = __sxtb16((int8x4_t)(hi >> 8));
            const int16x2_t a = graph_panel_weights(block->weights + k);
            const int16x2_t b = graph_panel_weights(block->weights + terms + k);

            sums[0][0] = __smlad(t0, a, sums[0][0]);
            sums[0][1] = __smlad(t1, a, sums[0][1]);
            sums[0][2] = __smlad(t2, a, sums[0][2]);
            sums[0][3] = __smlad(t3, a, sums[0][3]);
            sums[1][0] = __smlad(t0, b, sums[1][0]);
            sums[1][1] = __smlad(t1, b, sums[1][1]);
            sums[1][2] = __smlad(t2, b, sums[1][2]);
            sums[1][3] = __smlad(t3, b, sums[1][3]);
        }

        for (int32_t j = 0; j < 2; j++) {
            const size_t at = ((size_t)j * area + pos) * sizeof(int32_t);

            memcpy(block->destination + at, sums[j], sizeof(sums[j]));

            for (int32_t lane = 0; lane < 4; lane++) {
                const int32_t value = sums[j][lane];

                block->low[j] = value < block->low[j] ? value : block->low[j];
                block->high[j] = value > block->high[j] ? value : block->high[j];
            }
        }
    }

    /* 尾列只读当前平面内的字节，不要求输入尾部填充。 */
    for (; pos < area; pos++) {
        for (int32_t j = 0; j < 2; j++) {
            const size_t at = ((size_t)j * area + pos) * sizeof(int32_t);
            int32_t value = 0;

            for (int32_t k = 0; k < terms; k++) {
                value += block->input[(size_t)k * area + pos] * block->weights[j * terms + k];
            }

            memcpy(block->destination + at, &value, sizeof(value));
            block->low[j] = value < block->low[j] ? value : block->low[j];
            block->high[j] = value > block->high[j] ? value : block->high[j];
        }
    }
}
#endif
