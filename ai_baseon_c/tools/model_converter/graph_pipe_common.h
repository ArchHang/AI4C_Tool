/**
 * @file graph_pipe_common.h
 * @brief 两级卷积的共享执行描述和量程归约。步长表只属于本次推理。
 */
typedef struct graph_pipe {
    const graph_conv_t *producer;
    const graph_conv_t *consumer;
    const graph_q28_filter_t *expand;
    const graph_q28_filter_t *depth;
    const int8_t *input;
    int8_t *tile;
    int8_t *output;
    float *steps;
#if defined(GRAPH_SPLIT_PIPE)
    int8_t *spill;       /**< 生产者工作区中不再需要的尾部。 */
    int32_t split_after; /**< 主区保留的完整通道数。零表示全部连续。 */
#endif
} graph_pipe_t;

/** @brief 通道局部量程只能更新一次。本层所有端点均沿用原有 BN 和激活顺序。 */
static inline int32_t graph_pipe_reduce(const graph_q28_filter_t *filter, int32_t c,
                                        graph_q28_scale_t *scale, const int32_t range[2],
                                        float *peak)
{
    const float a = graph_q28_real(filter, c, range[0], scale->input);
    const float b = graph_q28_real(filter, c, range[1], scale->input);

    graph_track_limit(scale, range[0], range[1]);
    if (graph_q28_peak(filter, a, peak) != CNN_NORMAL) {
        return CNN_DATA_EXCEPTION;
    }

    return graph_q28_peak(filter, b, peak);
}
