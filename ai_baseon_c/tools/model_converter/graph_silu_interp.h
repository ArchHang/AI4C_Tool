/**
 * @file graph_silu_interp.h
 * @brief 可选的 SiLU 八码插值。只改变动态重定标后的查表值，默认关闭。
 */
#if defined(AI4C_APPROX_SILU) && AI4C_APPROX_SILU

/**
 * @brief 计算 n / (1 + exp(n * step)) 的 Q16 近似值。
 * @param n [in] 绝对码值，范围 0 到 128。
 * @param scale [in] Q20 步长，最大为 8 × 2^20。
 * @return 负半轴对应的非负幅度。正半轴可从 n 减去同一幅度。
 */
static inline int32_t graph_silu_tail(uint32_t n, uint32_t scale)
{
    /* 每个半单位区间用左、中、右三点拟合。低 13 位为首点差值，
     * 中间 11 位为端点落差，高 8 位为曲率。尾部在最后一段饱和。 */
    static const uint32_t segments[16] = {
        0x20fac000u, 0x50de87d6u, 0x61b12ecau, 0x5a819453u,
        0x4858d85fu, 0x343a5b25u, 0x21253cf7u, 0x17173e20u,
        0x0f0e7ed9u, 0x0808df4cu, 0x05057f92u, 0x04035fbdu,
        0x02021fd7u, 0x02015fe7u, 0x0000dff1u, 0x00009ff7u
    };
    const uint32_t pos = (n * scale + 256u) >> 9;
    const uint32_t x = pos < 16384u ? pos : 16383u;
    const uint32_t row = segments[x >> 10];
    const uint32_t u = x & 1023u;
    const uint32_t height = 8192u - (row & 8191u);
    const uint32_t drop = (row >> 13) & 2047u;
    const uint32_t bend = (row >> 24) * 2u;
    const uint32_t fall = u * ((drop << 10) + (1024u - u) * bend);
    const uint32_t tail = (height << 2) - ((fall + (1u << 17)) >> 18);

    return (int32_t)(n * tail);
}

/**
 * @brief 每段只求中点和下一个端点，连续八个码用二阶差分生成。
 * @param step [in] 有限正步长且不超过 8。大于 1/8 时逐点求值。
 * @param table [out] 256 字节的有符号码表，索引为输入码加 128。
 * @return 无。
 */
static inline void graph_silu_interpolate(float step, int8_t *table)
{
    const uint32_t scale = (uint32_t)(step * 1048576.0f + 0.5f);
    int32_t a = 0;

    if (step > 0.125f) {
        uint32_t n = 0;

        /* n × step 达到 6 时尾部小于半码。-128 也在饱和区。 */
        for (; n * scale < (6u << 20); n++) {
            const int32_t d = (graph_silu_tail(n, scale) + 32767) >> 16;

            table[128 - n] = (int8_t)-d;
            table[128 + n] = (int8_t)((int32_t)n - d);
        }

        for (; n < 128; n++) {
            table[128 - n] = 0;
            table[128 + n] = (int8_t)n;
        }

        table[0] = 0;
        return;
    }

    /* h=4，分母 2h²=32。统一放大后取整，半码向较小幅度舍入。 */
    for (int32_t base = 0; base < 128; base += 8) {
        const int32_t mid = graph_silu_tail((uint32_t)(base + 4), scale);
        const int32_t b = graph_silu_tail((uint32_t)(base + 8), scale);
        const int32_t curve = a + b - 2 * mid;
        int32_t inc = 4 * (b - a - 2 * curve) + curve;
        int32_t value = 32 * (a + 32768) - 1;

        for (int32_t j = 0; j < 8; j++) {
            const int32_t n = base + j;
            const int32_t d = value > 0 ? value >> 21 : 0;
            const int32_t clipped = d > n / 2 ? n / 2 : d;

            table[128 - n] = (int8_t)-clipped;
            table[128 + n] = (int8_t)(n - clipped);
            value += inc;
            inc += 2 * curve;
        }

        a = b;
    }

    table[0] = (int8_t)-((a + 32767) >> 16);
}
#endif
