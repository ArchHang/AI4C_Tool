/**
 * @file graph_channel_gate.h
 * @brief 静态 INT8 逐通道门控。一个门值对应一个连续平面，乘后只舍入一次。
 */
#if (GRAPH_SPECIAL_M7 || (GRAPH_SPECIAL_A64 && GRAPH_Q28_CONV && defined(GRAPH_NEON_POINTWISE4))) \
    && ((-3 >> 1) == -2)
#define GRAPH_CHANNEL_GATE 1

typedef struct graph_gate {
    size_t planes; /* 批次数乘以通道数。 */
    size_t area;   /* 一个通道的连续元素数。 */
    int32_t gain;  /* 两个输入步长之积除以输出步长，小数位固定为 28。 */
} graph_gate_t;

/**
 * @brief 每个平面只读取一次门值，避免逐元素计算广播下标。
 * @param[in] cfg 形状和已验证可用 INT32 表示的倍率。
 * @param[in] gates 每个平面一个有符号门值。
 * @param[in] input 按批次、通道、空间顺序排列的有符号输入。
 * @param[out] dst 与输入形状相同的结果，可与完整输入原位复用。
 */
GRAPH_SHARED_CONV
static void graph_channel_gate(const graph_gate_t *cfg, const int8_t *gates,
                               const int8_t *input, int8_t *dst)
{
    for (size_t c = 0; c < cfg->planes; c++) {
        const int32_t code = gates[c];
        size_t i = 0;

#if GRAPH_SPECIAL_A64 && defined(GRAPH_NEON_POINTWISE4)
        /* 门控的倍率固定为 Q28。卷积使用其他小数位时不能借用其移位常量。 */
        if (GRAPH_AFFINE_BITS == 28u) {
            const int8x8_t gate = vdup_n_s8((int8_t)code);
            const int64x2_t zero = vdupq_n_s64(0);

            for (; cfg->area - i >= 8u; i += 8u) {
                const int16x8_t pair = vmull_s8(vld1_s8(input + i), gate);
                const int32x4_t lo = graph_neon_affine4(vmovl_s16(vget_low_s16(pair)),
                                                         cfg->gain, zero);
                const int32x4_t hi = graph_neon_affine4(vmovl_high_s16(pair), cfg->gain, zero);
                const int16x8_t both = vqmovn_high_s32(vqmovn_s32(lo), hi);

                vst1_s8(dst + i, vmax_s8(vqmovn_s16(both), vdup_n_s8(-127)));
            }
        }

#endif
        /* 乘积绝对值不超过 2^45，移位后可安全转成 INT32。算术右移后
         * 用低字的余数和商的奇偶位补进位，负数中点也向偶数舍入。 */
        for (; i < cfg->area; i++) {
            const int64_t value = (int64_t)cfg->gain * (input[i] * code);
            const uint32_t low = (uint32_t)value;
            const uint32_t fraction = low & 0x0fffffffu;
            const uint32_t carry = (fraction + 0x07ffffffu + ((low >> 28) & 1u)) >> 28;
            const int32_t q = (int32_t)(value >> 28) + (int32_t)carry;

            dst[i] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
        }

        input += cfg->area;
        dst += cfg->area;
    }
}
#endif
