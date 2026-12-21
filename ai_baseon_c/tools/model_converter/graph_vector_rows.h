/**
 * @file graph_vector_rows.h
 * @brief 计算宽度为 8 的整行输出，在寄存器中补齐 3×3 卷积的左右边界。
 * 导出器已验证单组卷积、步幅及膨胀率均为 1、四边补 1，输入按 NCHW 排列。
 */
#ifndef AI4C_GRAPH_VECTOR_ROWS_H_
#define AI4C_GRAPH_VECTOR_ROWS_H_

#if ((GRAPH_USE_NEON && (defined(GRAPH_VECTOR_ROWS) || defined(GRAPH_NEON_FAST)))                  \
     || (GRAPH_USE_RVV && defined(GRAPH_VECTOR_ROWS)))                                             \
    && !defined(__OPTIMIZE_SIZE__) && (!defined(NN_GRAPH_USE_WINDOW) || NN_GRAPH_USE_WINDOW == 2)  \
    && !defined(NN_GRAPH_POOL3_LAYER) && !defined(NN_GRAPH_PLAIN_LAYER)                            \
    && !defined(NN_GRAPH_DSP_LAYER)
#define GRAPH_USE_VECTOR_ROWS 1

typedef char graph_vector_requires_eight_columns_t[GRAPH_TILE_WIDTH == 8 ? 1 : -1];

/* 一个向量的各个元素对应不同输出列，不做水平归约。输入只读取有效行。
 * 先扩展到 16 位再乘加到 32 位，累加上限与标量路径相同。 */
static inline void graph_eight_columns(const graph_conv_t *cfg, const int8_t *input,
                                       const int8_t *weights, int32_t top, int32_t sums[8])
{
    const int32_t height = cfg->spatial.height;
    const int32_t begin = top < 0 ? 1 : 0;
    const int32_t end = top + 3 > height ? 2 : 3;

#if GRAPH_USE_NEON
    const int16x8_t zero = vdupq_n_s16(0);
    int32x4_t low = vdupq_n_s32(0);
    int32x4_t high = vdupq_n_s32(0);

    for (int32_t ic = 0; ic < cfg->inputs; ic++) {
        for (int32_t y = begin; y < end; y++) {
            const int8_t *row = input + (ic * height + top + y) * 8;
            const int8_t *kernel = weights + ic * 9 + y * 3;
            const int16x8_t mid = vmovl_s8(vld1_s8(row));
            const int16x8_t left = vextq_s16(zero, mid, 7);
            const int16x8_t right = vextq_s16(mid, zero, 1);

            low = vmlal_n_s16(low, vget_low_s16(left), kernel[0]);
            high = vmlal_n_s16(high, vget_high_s16(left), kernel[0]);
            low = vmlal_n_s16(low, vget_low_s16(mid), kernel[1]);
            high = vmlal_n_s16(high, vget_high_s16(mid), kernel[1]);
            low = vmlal_n_s16(low, vget_low_s16(right), kernel[2]);
            high = vmlal_n_s16(high, vget_high_s16(right), kernel[2]);
        }
    }

    vst1q_s32(sums, low);
    vst1q_s32(sums + 4, high);
#else
    size_t pos = 0u;

    /* Zve32x 的向量可能装不下一整行。只有平面边界补零，块边界取真实相邻列。 */
    while (pos < 8u) {
        const size_t vl = __riscv_vsetvl_e8m1(8u - pos);
        vint32m4_t sum = __riscv_vmv_v_x_i32m4(0, vl);

        for (int32_t ic = 0; ic < cfg->inputs; ic++) {
            for (int32_t y = begin; y < end; y++) {
                const int8_t *row = input + (ic * height + top + y) * 8;
                const int8_t *kernel = weights + ic * 9 + y * 3;
                const int8_t first = pos == 0u ? 0 : row[pos - 1u];
                const int8_t last = pos + vl == 8u ? 0 : row[pos + vl];
                const vint8m1_t mid = __riscv_vle8_v_i8m1(row + pos, vl);
                const vint8m1_t left = __riscv_vslide1up_vx_i8m1(mid, first, vl);
                const vint8m1_t right = __riscv_vslide1down_vx_i8m1(mid, last, vl);

                sum =
                    __riscv_vwmacc_vx_i32m4(sum, kernel[0], __riscv_vsext_vf2_i16m2(left, vl), vl);
                sum = __riscv_vwmacc_vx_i32m4(sum, kernel[1], __riscv_vsext_vf2_i16m2(mid, vl), vl);
                sum =
                    __riscv_vwmacc_vx_i32m4(sum, kernel[2], __riscv_vsext_vf2_i16m2(right, vl), vl);
            }
        }

        __riscv_vse32_v_i32m4(sums + pos, sum, vl);
        pos += vl;
    }
#endif
}
#endif
#endif
