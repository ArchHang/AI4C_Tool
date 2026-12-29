/**
 * @file graph_dynamic_micro.h
 * @brief AArch64 短平面投影。点积只遍历一次，独立通道就地确定量程并输出编码。
 */
#if GRAPH_SPECIAL_A64 && GRAPH_Q28_CHANNELS && defined(GRAPH_NEON_PACK) && defined(GRAPH_NEON_A64)
#define GRAPH_MICRO_ENABLED 1

/**
 * @brief 将两个向量直接重定标为八个有符号 ReLU 码。
 * @param dst [out] 已保留的八字节输出。
 * @param a [in] 前四列累加值。
 * @param b [in] 后四列累加值。
 * @param row [in] 与通用编码共用的逐通道定点系数。
 * @return 成功返回非零。系数不能安全对齐时返回零，调用方沿用通用编码。
 */
static inline int32_t graph_micro_relu(int8_t *dst, int32x4_t a, int32x4_t b,
                                        const graph_q28_row_t *row)
{
    /* 小数点由 28 位移至 32 位。对齐后乘数不超过 2^30，偏置小于 2^62，
     * 乘加和半步修正可用有符号 64 位表示。其他格式不改变小数位。 */
    if (row->bits != 28 || row->multiplier < -67108864 || row->multiplier > 67108864
        || row->offset <= -(INT64_C(1) << 58) || row->offset >= (INT64_C(1) << 58)) {
        return 0;
    }

    const int64x2_t bias = vdupq_n_s64(row->offset * 16 + INT64_C(0x80000000));
    const int32_t gain = (int32_t)row->multiplier * 16;
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t top = vdupq_n_s32(127);
    const int32x4_t lo = vminq_s32(vmaxq_s32(graph_neon_high4(a, gain, bias), zero), top);
    const int32x4_t hi = vminq_s32(vmaxq_s32(graph_neon_high4(b, gain, bias), zero), top);

    vst1_s8(dst, vmovn_s16(vcombine_s16(vmovn_s32(lo), vmovn_s32(hi))));

    return 1;
}

/**
 * @brief 融合一个输出通道的点积、极值归约和可立即完成的重定标。
 * @param plane [in] 八列或九列的连续平面。每个输入通道在本平面只读取一次。
 * @param filter [in] 仿射参数。独立步长只接收有符号 ReLU 或 ReLU6。
 * @param scale [in,out] 当前输入步长、累加界和定点参数。
 * @param peak [in,out] 当前有效量程。共享步长时保留此前通道的极值。
 * @param step [out] 独立输出步长。空指针表示共享步长，必须保留完整点积。
 * @return 成功返回 CNN_NORMAL，实值端点非有限时返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_micro_plane(const graph_q28_plane_t *plane, const graph_q28_filter_t *filter,
                                graph_q28_scale_t *scale, float *peak, float *step)
{
    const int32_t channel = plane->channel;
    const int32_t area = plane->elements;
    int8_t *dst = plane->output;
    int32x4_t a = vdupq_n_s32(0);
    int32x4_t b = a;
    int32_t last = 0;

    /* 第九列随本通道权重一起累加。八列路径不会越过输入平面。 */
    for (int32_t k = 0; k < scale->terms; k++) {
        const int8_t *x = plane->input + k * area;
        const int16x8_t v = vmovl_s8(vld1_s8(x));
        const int16_t w = plane->weights[k];

        a = vmlal_n_s16(a, vget_low_s16(v), w);
        b = vmlal_high_n_s16(b, v, w);
        if (area == 9) {
            last += w * x[8];
        }
    }

    int32_t low = vminvq_s32(vminq_s32(a, b));
    int32_t high = vmaxvq_s32(vmaxq_s32(a, b));

    if (area == 9) {
        low = last < low ? last : low;
        high = last > high ? last : high;
    }

    graph_track_limit(scale, low, high);
    if (graph_q28_peak(filter, graph_q28_real(filter, channel, low, scale->input), peak)
            != CNN_NORMAL
        || graph_q28_peak(filter, graph_q28_real(filter, channel, high, scale->input), peak)
            != CNN_NORMAL) {
        return CNN_DATA_EXCEPTION;
    }

    if (step == NULL) {
        vst1q_s8(dst, vreinterpretq_s8_s32(a));
        vst1q_s8(dst + 16, vreinterpretq_s8_s32(b));
        if (area == 9) {
            memcpy(dst + 32, &last, sizeof(last));
        }

        return CNN_NORMAL;
    }

    /* 到此才知道当前帧的精确步长。零峰值、特殊小数位都沿用原有语义。 */
    graph_q28_scale(scale, *peak, filter);
    *step = scale->output;
    if (graph_zero_relu(filter, *peak, dst, (size_t)area)) {
        return CNN_NORMAL;
    }

    const graph_q28_row_t row = graph_q28_prepare(filter, channel, scale);

    if (!graph_micro_relu(dst, a, b, &row)) {
        int32_t spill[8];

        vst1q_s32(spill, a);
        vst1q_s32(spill + 4, b);
        for (int32_t k = 0; k < 8; k++) {
            dst[k] = graph_q28_encode(filter, scale, &row, channel, spill[k]);
        }
    }

    if (area == 9) {
        dst[8] = graph_q28_encode(filter, scale, &row, channel, last);
    }

    return CNN_NORMAL;
}
#endif
