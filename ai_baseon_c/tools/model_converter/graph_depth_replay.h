/**
 * @file graph_depth_replay.h
 * @brief 独立重算单批 3×3 深度卷积，其他卷积仍使用单遍内核。
 */
#ifndef AI4C_GRAPH_DEPTH_REPLAY_H_
#define AI4C_GRAPH_DEPTH_REPLAY_H_

/**
 * @brief 先扫描点积范围，再用统一的输出步长直接写入编码。
 * @param cfg [in] 通道倍数为一的深度卷积，输入、输出通道数相同。
 * @param input [in] 连续的逐通道 INT8 输入，次遍结束前保持有效。
 * @param filter [in] 固定权重、偏置及可选的批归一化系数。
 * @param output [out] 与输入完全分离的 INT8 输出。
 * @param step [out] 全层共享的输出量化步长。
 * @param steps [in] 按通道保存的输入步长。
 * @pre 离线确认无池化、无缩放视图，激活为 ReLU，所有通道都重算。
 * @return 成功返回 CNN_NORMAL，量程异常返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_q28_depth_replay(const graph_conv_t *cfg, const int8_t *input,
                                      const graph_q28_filter_t *filter, int8_t *output,
                                      float *step, const float *steps)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t pitch = graph_input_plane(cfg);
    const size_t area = (size_t)s->output_height * s->output_width;
    graph_q28_scale_t scale = {.terms = 9};
    float peak = graph_q28_initial(filter);

    /* 两遍复用同一套窗口裁剪和点积实现。只在第二遍生成定点系数。 */
    for (int32_t pass = 0; pass < 2; pass++) {
        for (int32_t c = 0; c < cfg->outputs; c++) {
            const int8_t *src = input + (size_t)c * pitch;
            const int8_t *weights = filter->weights + (size_t)c * 9u;
            graph_q28_row_t row = {0};
            int32_t low = INT32_MAX;
            int32_t high = INT32_MIN;

            scale.input = steps[filter->read_steps + c];
            if (pass) {
                row = graph_q28_prepare(filter, c, &scale);
            }

            for (int32_t y = 0; y < s->output_height; y++) {
                const int32_t top = y * s->stride_y - s->pad_y;

                for (int32_t x = 0; x < s->output_width;) {
                    const graph_window_t window = {top, x * s->stride_x - s->pad_x,
                                                   s->output_width - x};
                    int32_t sums[GRAPH_TILE_WIDTH] = {0};
                    const int32_t count = graph_q28_scan(cfg, src, weights, window, sums);

                    if (pass) {
                        for (int32_t i = 0; i < count; i++) {
                            *output++ = graph_q28_encode(filter, &scale, &row, c, sums[i]);
                        }
                    } else {
                        for (int32_t i = 0; i < count; i++) {
                            low = sums[i] < low ? sums[i] : low;
                            high = sums[i] > high ? sums[i] : high;
                        }
                    }

                    x += count;
                }
            }

            /* 批归一化可反转端点，须先变换两端再合并全层峰值。 */
            if (!pass) {
                const float a = graph_q28_real(filter, c, low, scale.input);
                const float b = graph_q28_real(filter, c, high, scale.input);

                graph_track_limit(&scale, low, high);
                if (graph_q28_peak(filter, a, &peak) != CNN_NORMAL
                    || graph_q28_peak(filter, b, &peak) != CNN_NORMAL) {
                    return CNN_DATA_EXCEPTION;
                }
            }
        }

        /* 全零输出可在此结束，避免读取无效的乘数。 */
        if (!pass) {
            graph_q28_scale(&scale, peak, filter);
            *step = scale.output;
            if (graph_zero_relu(filter, peak, output, area * cfg->outputs)) {
                return CNN_NORMAL;
            }
        }
    }

    return CNN_NORMAL;
}
#endif
