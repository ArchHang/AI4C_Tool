/**
 * @file graph_gate_table.h
 * @brief 对已重定标的有符号码执行逐层动态门控。表存储在已消费的累加区。
 */

#if defined(GRAPH_DEFER_GATE)
#if GRAPH_Q28_HARDSWISH
/* 门控未饱和时，正负两个输入的未舍入结果相差 n。共用一次乘法，
 * 但半码时必须分别取偶，不能直接从已舍入的正值减去奇数 n。 */
static inline void graph_hardswish_table(int8_t *table, uint64_t slope)
{
    const uint32_t half = UINT32_C(1) << 27;
    uint32_t n = 1u;

    table[128] = 0;
    for (; n <= 128u && n * slope < half; ++n) {
        const uint64_t biased = n * (half + n * slope) + half;
        const int32_t upper = (int32_t)(biased >> 28);
        const int32_t lower = upper - (int32_t)n;
        const int32_t tie = (biased & ((UINT64_C(1) << 28) - 1u)) == 0u;
        const int32_t odd = (int32_t)((uint32_t)lower & 1u);

        table[128u - n] = (int8_t)(lower - (odd & tie));
        if (n < 128u) {
            table[128u + n] = (int8_t)(upper - (upper & tie));
        }
    }

    /* 超出线性门区间，负半轴全为零，正半轴直接输出原码。 */
    for (; n <= 128u; ++n) {
        table[128u - n] = 0;
        if (n < 128u) {
            table[128u + n] = (int8_t)n;
        }
    }
}
#endif

/* 每层仅建一次门控表。输入是该层已完成取整的有符号码，正负两侧都按原算法处理。 */
static inline void graph_apply_gate(const graph_q28_filter_t *filter,
                                    const graph_q28_scale_t *scale, int8_t *codes, size_t count)
{
    int8_t *table = codes + count;

#if GRAPH_Q28_SILU
    if (filter->activation == GRAPH_DYN_SILU) {
        nn_build_silu_s8_table(scale->silu_key, table);
    }

#endif
#if GRAPH_Q28_HARDSWISH
    if (filter->activation == GRAPH_DYN_HARDSWISH) {
        graph_hardswish_table(table, (uint64_t)scale->slope);
    }

#endif
    size_t i = 0u;

#if defined(GRAPH_NEON_A64) && defined(__GNUC__) && __GNUC__ >= 12 && !defined(__clang__)          \
    && !defined(__OPTIMIZE_SIZE__)
    /* 整组装载避免编译器在栈上拼接向量。每组覆盖 64 个编码，越界索引
     * 返回零，四次查表只命中一组。其他工具链及不足一组的尾部逐项查表。 */
    const int8x16x4_t t0 = vld1q_s8_x4(table);
    const int8x16x4_t t1 = vld1q_s8_x4(table + 64);
    const int8x16x4_t t2 = vld1q_s8_x4(table + 128);
    const int8x16x4_t t3 = vld1q_s8_x4(table + 192);

    for (; count - i >= 16u; i += 16u) {
        const uint8x16_t key = vreinterpretq_u8_s8(vld1q_s8(codes + i));
        const int8x16_t a = vqtbl4q_s8(t0, veorq_u8(key, vdupq_n_u8(128)));
        const int8x16_t b = vqtbl4q_s8(t1, vaddq_u8(key, vdupq_n_u8(64)));
        const int8x16_t c = vqtbl4q_s8(t2, key);
        const int8x16_t d = vqtbl4q_s8(t3, vsubq_u8(key, vdupq_n_u8(64)));

        vst1q_s8(codes + i, vorrq_s8(vorrq_s8(a, b), vorrq_s8(c, d)));
    }

#endif
    for (; i < count; i++) {
        codes[i] = table[128 + (int32_t)codes[i]];
    }
}
#endif
