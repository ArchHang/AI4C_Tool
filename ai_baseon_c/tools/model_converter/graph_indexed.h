/**
 * @file graph_indexed.h
 * @brief 四个输出行共享列号，直接在原 NCHW 输入上计算稀疏 1×1 投影。
 *
 * 导出时检查行数为四的倍数，保留列数为偶数，平面长度为 16 的倍数或 49。
 * 只移除整组均为零的项，不改变原始通道尺度和 INT32 暂存区。
 */
/* 无尾部、全为单像素尾部、两者混用。仅最后一种保留运行时判定。 */
#if GRAPH_INDEXED_TAIL
#define GRAPH_INDEXED_REST(lanes) ((lanes) - 1)
#else
#define GRAPH_INDEXED_REST(lanes) 0
#endif

typedef struct graph_column_group {
    const int8_t *input;
    const int8_t *weights;
    const int8_t *indices;
    int8_t *output;
    int32_t kept;
    int32_t area;
    int32_t low[4];
    int32_t high[4];
} graph_column_group_t;

#if GRAPH_USE_NEON && defined(__aarch64__)
/**
 * @brief 两次平面读取服务四个输出行，成对合并有符号乘积。
 * @param[in,out] group 同一索引表对应的四行点积和独立极值。
 * @pre 权重绝对值不超过 127，两个乘积的绝对值和至多 32512。
 */
static void graph_columns_run(graph_column_group_t *group)
{
    const int32_t width = group->kept;
    const int32_t area = group->area;

    for (int32_t pos = 0; pos < area - GRAPH_INDEXED_REST(16); pos += 16) {
        int32x4x4_t sums[4] = {0};

        for (int32_t k = 0; k < width; k += 2) {
            const int8_t *input = group->input + pos;
            const int8x16_t x = vld1q_s8(input + group->indices[k] * area);
            const int8x16_t y = vld1q_s8(input + group->indices[k + 1] * area);

            for (int32_t j = 0; j < 4; j++) {
                const int8_t *pair = group->weights + j * width + k;
                const int8x16_t a = vld1q_dup_s8(pair);
                const int8x16_t b = vld1q_dup_s8(pair + 1);
                int16x8_t lo = vmull_s8(vget_low_s8(x), vget_low_s8(a));
                int16x8_t hi = vmull_high_s8(x, a);

                lo = vmlal_s8(lo, vget_low_s8(y), vget_low_s8(b));
                hi = vmlal_high_s8(hi, y, b);
                sums[j].val[0] = vaddw_s16(sums[j].val[0], vget_low_s16(lo));
                sums[j].val[1] = vaddw_high_s16(sums[j].val[1], lo);
                sums[j].val[2] = vaddw_s16(sums[j].val[2], vget_low_s16(hi));
                sums[j].val[3] = vaddw_high_s16(sums[j].val[3], hi);
            }
        }

        /* 在写回 INT32 平面前完成局部归约，避免额外扫描。 */
        for (int32_t j = 0; j < 4; j++) {
            const int32x4_t *v = sums[j].val;
            const int32_t lo = vminvq_s32(vminq_s32(vminq_s32(v[0], v[1]), vminq_s32(v[2], v[3])));
            const int32_t hi = vmaxvq_s32(vmaxq_s32(vmaxq_s32(v[0], v[1]), vmaxq_s32(v[2], v[3])));
            const size_t at = ((size_t)j * area + pos) * sizeof(int32_t);

            memcpy(group->output + at, v, sizeof(sums[j].val));
            group->low[j] = lo < group->low[j] ? lo : group->low[j];
            group->high[j] = hi > group->high[j] ? hi : group->high[j];
        }
    }
}
#else
/**
 * @brief 每次处理两个输出行。DSP 复用四列输入，标量路径使用同一索引。
 * @param[in,out] group 四行完整输出及重定标需要的极值。
 */
static void graph_columns_run(graph_column_group_t *group)
{
    const int32_t width = group->kept;
    const int32_t area = group->area;

    for (int32_t row = 0; row < 4; row += 2) {
        for (int32_t pos = 0; pos < area - GRAPH_INDEXED_REST(4); pos += 4) {
            int32_t sums[2][4] = {{0}};

            for (int32_t k = 0; k < width; k += 2) {
                const int8_t *x = group->input + group->indices[k] * area + pos;
                const int8_t *y = group->input + group->indices[k + 1] * area + pos;
#if GRAPH_DSP_POINTWISE
                const uint32_t a = graph_load_four(x);
                const uint32_t b = graph_load_four(y);
                const uint32_t lo = (a & 65535u) | (b << 16);
                const uint32_t hi = (a >> 16) | (b & 0xffff0000u);
                const int16x2_t p = __sxtb16((int8x4_t)lo);
                const int16x2_t q = __sxtb16((int8x4_t)(lo >> 8));
                const int16x2_t r = __sxtb16((int8x4_t)hi);
                const int16x2_t s = __sxtb16((int8x4_t)(hi >> 8));
#endif

                for (int32_t j = 0; j < 2; j++) {
                    const int8_t *pair = group->weights + (row + j) * width + k;
#if GRAPH_DSP_POINTWISE
                    const uint32_t packed = (uint8_t)pair[0] | ((uint32_t)(uint8_t)pair[1] << 16);
                    const int16x2_t w = __sxtb16((int8x4_t)packed);

                    sums[j][0] = __smlad(p, w, sums[j][0]);
                    sums[j][1] = __smlad(q, w, sums[j][1]);
                    sums[j][2] = __smlad(r, w, sums[j][2]);
                    sums[j][3] = __smlad(s, w, sums[j][3]);
#else
                    for (int32_t i = 0; i < 4; i++) {
                        sums[j][i] += x[i] * pair[0] + y[i] * pair[1];
                    }
#endif
                }
            }

            /* 每行分别跟踪上下界，负的归一化系数也可正确处理。 */
            for (int32_t j = 0; j < 2; j++) {
                const int32_t channel = row + j;
                const size_t at = ((size_t)channel * area + pos) * sizeof(int32_t);

                memcpy(group->output + at, sums[j], sizeof(sums[j]));

                for (int32_t i = 0; i < 4; i++) {
                    const int32_t value = sums[j][i];

                    if (value < group->low[channel]) {
                        group->low[channel] = value;
                    }

                    if (value > group->high[channel]) {
                        group->high[channel] = value;
                    }
                }
            }
        }
    }
}
#endif

/**
 * @brief 执行单批次稀疏投影，后处理沿用完整权重对应的定点系数。
 * @param[in] cfg 原始通道数和空间尺寸。
 * @param[in] input 连续的 INT8 输入平面。
 * @param[in] filter 压紧的权重行与原通道量化参数。
 * @param[out] output 规划器已保留的 INT32 区，最后原地压紧为 INT8。
 * @param[in,out] step 输入步长，成功后更新为全层输出步长。
 * @param[in] indices 每四行一组的列号，范围 0 至 127。
 * @param[in] kept 每个输出行存储的权重个数。
 * @return 成功返回 CNN_NORMAL，中间值超出有效范围时返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_q28_indexed(const graph_conv_t *cfg, const int8_t *input,
                                 const graph_q28_filter_t *filter, int8_t *output,
                                 float *step, const int8_t *indices, int32_t kept)
{
    const int32_t area = graph_input_plane(cfg);
    const graph_q28_layout_t layout = {1, cfg->outputs, area};
    graph_q28_scale_t scale = {.input = *step, .terms = cfg->inputs};
    float peak = graph_q28_initial(filter);

    for (int32_t row = 0; row < cfg->outputs; row += 4) {
        graph_column_group_t group = {
            input, filter->weights + row * kept, indices + (row / 4) * kept,
            output + (size_t)row * area * sizeof(int32_t), kept, area,
            {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX},
            {INT32_MIN, INT32_MIN, INT32_MIN, INT32_MIN}
        };

        graph_columns_run(&group);

#if GRAPH_INDEXED_TAIL
        if (GRAPH_INDEXED_TAIL == 1 || area == 49) {
            /* 7×7 平面的最后一个像素不能跨到下一通道。 */
            for (int32_t j = 0; j < 4; j++) {
                const size_t at = ((size_t)j * area + area - 1u) * sizeof(int32_t);
                int32_t value = 0;

                for (int32_t k = 0; k < kept; k++) {
                    const size_t offset = (size_t)group.indices[k] * area + area - 1u;

                    value += input[offset] * group.weights[j * kept + k];
                }

                memcpy(group.output + at, &value, sizeof(value));
                group.low[j] = value < group.low[j] ? value : group.low[j];
                group.high[j] = value > group.high[j] ? value : group.high[j];
            }
        }

#endif
        for (int32_t j = 0; j < 4; j++) {
            const float a = graph_q28_real(filter, row + j, group.low[j], scale.input);
            const float b = graph_q28_real(filter, row + j, group.high[j], scale.input);

            graph_track_limit(&scale, group.low[j], group.high[j]);
            if (graph_q28_peak(filter, a, &peak) != CNN_NORMAL
                || graph_q28_peak(filter, b, &peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    graph_q28_scale(&scale, peak, filter);
    *step = scale.output;
    graph_q28_pack(filter, &scale, output, layout, peak);

    return CNN_NORMAL;
}

#undef GRAPH_INDEXED_REST
