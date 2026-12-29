/**
 * @file graph_prefix.h
 * @brief 共享步长的 1×1 卷积。借压缩前缀腾出的空间逐组计算，预测失败时只重放一次。
 */
typedef struct graph_prefix {
    const graph_q28_filter_t *filter;
    const int8_t *input;
    int8_t *output;
    int32_t channels;
    int32_t saved;
    int32_t area;
} graph_prefix_t;

/**
 * @brief 在最终编码的写指针处暂存一组原始点积，先检查极值，再就地压缩。
 * @param[in] job 转换器已证明输入与整个写区不相交，且 4 × saved >= channels + 3。
 * @param[in,out] scale 当前输入步长、累加绝对界与尝试的输出步长。
 * @param[in,out] peak 进入时为前缀峰值，返回时为全层峰值。
 * @param[in] first 本遍第一个输出通道。
 * @return 正常时返回 CNN_NORMAL，非有限端点返回 CNN_DATA_EXCEPTION。
 */
static int32_t graph_prefix_pass(const graph_prefix_t *job, graph_q28_scale_t *scale,
                                 float *peak, int32_t first)
{
    const graph_q28_filter_t *filter = job->filter;
    const int32_t area = job->area;
    const float limit = *peak;
    int32_t oc = first;

    while (oc < job->channels) {
        int8_t *cursor = job->output + (size_t)oc * area;
        const int8_t *weights = filter->weights + (size_t)oc * scale->terms;
        int32_t rows = 1;

#if defined(GRAPH_USE_DYNAMIC_PANEL)
        /* 已写的 oc 个字节平面不可覆盖。每个新通道需四个平面，尾组缩窄。 */
        const int32_t room = (4 * job->saved - oc) / 4;
        const int32_t left = job->channels - oc;

        if (scale->terms % 2 == 0) {
            rows = graph_panel_rows(room < left ? room : left, 0);
        }

        if (rows > 1) {
            graph_panel_t block = {job->input, weights, cursor, scale->terms, area, {0}, {0}};

#if defined(GRAPH_USE_DYNAMIC_DSP)
            graph_dsp_project_pair(&block);
#else
            graph_neon_project(&block, rows);
#endif
            for (int32_t j = 0; j < rows; j++) {
                const float a = graph_q28_real(filter, oc + j, block.low[j], scale->input);
                const float b = graph_q28_real(filter, oc + j, block.high[j], scale->input);

                graph_track_limit(scale, block.low[j], block.high[j]);
                if (graph_q28_peak(filter, a, peak) != CNN_NORMAL
                    || graph_q28_peak(filter, b, peak) != CNN_NORMAL) {
                    return CNN_DATA_EXCEPTION;
                }
            }
        } else
#endif
        {
            const graph_q28_plane_t plane = {job->input, weights, cursor, area, oc, 0};

            if (graph_q28_plane_run(&plane, filter, scale, peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }
        }

        /* 峰值只增不减。预测越界后继续取极值，不再用失效步长编码。 */
        if (*peak == limit) {
            for (int32_t j = 0; j < rows; j++) {
                const graph_pack_span_t span = {
                    cursor + (size_t)j * area * sizeof(int32_t), cursor + (size_t)j * area, area};

                graph_q28_pack_channel(filter, scale, oc + j, &span);
            }
        }

        oc += rows;
    }

    return CNN_NORMAL;
}
