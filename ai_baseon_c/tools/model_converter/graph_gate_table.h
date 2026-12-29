/**
 * @file graph_gate_table.h
 * @brief 对已重定标的有符号码执行逐层动态门控。复用已释放的工作区。
 */

#if defined(GRAPH_DEFER_GATE) || defined(GRAPH_POST_SILU) || defined(GRAPH_POST_HARDSWISH)
#if GRAPH_Q28_HARDSWISH || defined(GRAPH_POST_HARDSWISH)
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

#if defined(GRAPH_POST_SILU) || defined(GRAPH_POST_HARDSWISH)
/* 查表时，输入码和表占用两个互不重叠的字节区间。 */
static inline void graph_lookup_gate(int8_t *codes, size_t count, const int8_t *table)
{
    /* GRAPH_GATE_LOOKUP */
}
#endif

#if defined(GRAPH_DEFER_GATE)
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
    /* GRAPH_GATE_LOOKUP */
}
#endif

#if defined(GRAPH_POST_SILU) || defined(GRAPH_POST_HARDSWISH)
/* 小信号区的最终码为 ceil(q/2)。偏移到无符号域后四个字节各自运算，
 * 每个中间值均小于 256，字节之间没有进位。允许非对齐地址和奇数尾部。 */
static inline void graph_gate_half(int8_t *codes, size_t count)
{
    size_t i = 0u;

#if defined(GRAPH_NEON_A64)
    for (; count - i >= 16u; i += 16u) {
        vst1q_s8(codes + i, vrshrq_n_s8(vld1q_s8(codes + i), 1));
    }

#else
    for (; count - i >= 4u; i += 4u) {
        uint32_t bytes;

        memcpy(&bytes, codes + i, sizeof(bytes));
        bytes ^= UINT32_C(0x80808080);
        bytes = ((bytes >> 1) & UINT32_C(0x7f7f7f7f)) + (bytes & UINT32_C(0x01010101));
        bytes = (bytes + UINT32_C(0x40404040)) ^ UINT32_C(0x80808080);
        memcpy(codes + i, &bytes, sizeof(bytes));
    }

#endif
    for (; i < count; ++i) {
        codes[i] = (int8_t)(((int32_t)codes[i] + 129) / 2 - 64);
    }
}
#endif

#if defined(GRAPH_POST_SILU)
/* GRAPH_SILU_INTERP */

#ifndef AI4C_COMPACT_SILU
#if defined(GRAPH_M7_GATE_PACK) || defined(GRAPH_NEON_A64)
#define AI4C_COMPACT_SILU 1
#else
#define AI4C_COMPACT_SILU 0
#endif
#endif

#if AI4C_COMPACT_SILU && FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && \
    (!defined(AI4C_APPROX_SILU) || !AI4C_APPROX_SILU)
#define GRAPH_SILU_COMPACT 1
/* GRAPH_SILU_COMPACT_KERNEL */
#endif

/* 规划器已证明此段至少有 256 码，table 独占 256 字节且与 codes 不重叠。
 * AArch64 共用一份内核。GCC 保留显式 NEON 查表，避免自动展开尾部生成冗长的向量循环。 */
#if defined(GRAPH_SILU_COMPACT) && defined(GRAPH_NEON_A64)
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
__attribute__((noinline, noclone, optimize("no-tree-vectorize")))
#elif defined(__clang__)
__attribute__((noinline))
#endif
#endif
static void graph_post_silu(int8_t *codes, size_t count, float step, int8_t *table)
{
    const uint64_t key = nn_silu_scale_q48(step);

#if defined(GRAPH_SILU_COMPACT)
    /* 在两个极限区间内直接得到精确输出。中间区域的 binary32 键低 12 位均为零。 */
    if (key < UINT64_C(34360437445)) {
        graph_gate_half(codes, count);
        return;
    }

    if (key >= UINT64_C(154615934183449)) {
        graph_silu_relu(codes, count);
        return;
    }

    graph_silu_build36(key >> 12, table);
#else
    if (key <= (UINT64_C(1) << 35)) {
        graph_gate_half(codes, count);
        return;
    }

#if defined(AI4C_APPROX_SILU) && AI4C_APPROX_SILU
    if (step <= 8.0f) {
        graph_silu_interpolate(step, table);
    } else {
        nn_build_silu_s8_table(key, table);
    }
#else
    nn_build_silu_s8_table(key, table);
#endif
#endif

    graph_lookup_gate(codes, count, table);
}
#endif

#if defined(GRAPH_POST_HARDSWISH)
/* q² × slope / 2^28 最多为半码，等号仅在 -128 处成立且取偶得到 -64。
 * 斜率为零时所有奇数都处于中点，必须走原来的取偶路径。 */
static void graph_post_hardswish(int8_t *codes, size_t count, float step, int8_t *table)
{
    const float bounded = step < 3.0f ? step : 3.0f;
    const uint64_t slope = (uint64_t)graph_q28_round(bounded * (268435456.0f / 6.0f));

    if (slope > 0u && slope <= 8192u) {
        graph_gate_half(codes, count);
        return;
    }

    graph_hardswish_table(table, slope);
    graph_lookup_gate(codes, count, table);
}
#endif
#endif
