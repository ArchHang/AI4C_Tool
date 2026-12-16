/**
 * @file graph_depthwise.h
 * @brief 分通道量化深度卷积的输入，所有通道共用一块平面大小的编码缓冲区。
 */

#ifndef AI4C_GRAPH_DEPTHWISE_H_
#define AI4C_GRAPH_DEPTHWISE_H_

/* 仅用于每组一个输入通道的卷积。一个输入通道可对应多个输出通道。
 * 临时切片只移动只读指针，保持核内累加次序及每个输出通道的独立缩放。 */
static void graph_depthwise_@KIND@(const graph_conv_t *cfg, const float *input,
                                  const graph_filter_@KIND@_t *params, graph_code_t *codes,
                                  float *output)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t plane = graph_input_plane(cfg);
    const int32_t output_plane = s->output_height * s->output_width;
    const int32_t kernel = s->kernel_height * s->kernel_width;
    const int32_t multiplier = cfg->outputs / cfg->groups;
    graph_conv_t single = *cfg;

    single.batches = 1;
    single.inputs = 1;
    single.outputs = multiplier;
    single.groups = 1;

    for (int32_t batch = 0; batch < cfg->batches; batch++) {
        for (int32_t ic = 0; ic < cfg->inputs; ic++) {
            const int32_t oc = ic * multiplier;
            const float *x = input + (batch * cfg->inputs + ic) * plane;
            float *y = output + (batch * cfg->outputs + oc) * output_plane;
            graph_filter_@KIND@_t filter = *params;
            graph_post_t post;

#if GRAPH_STATIC_PLANES
            /* 每个输入通道单独校准，同一通道的所有输出共用编码。 */
            const float step = params->input_steps[ic];

            graph_encode(x, (size_t)plane, codes, step);

#else
            const float step = graph_quantize(x, (size_t)plane, codes);

#endif
            filter.weights += oc * kernel;
            filter.scales += oc;

            if (filter.bias != NULL) {
                filter.bias += oc;
            }

            /* 后处理以内核局部通道编号索引 BN 参数。 */
            if (filter.post != NULL && filter.post->scale != NULL) {
                post = *filter.post;
                post.scale += oc;
                post.offset += oc;
                filter.post = &post;
            }

            graph_conv_@KIND@(&single, codes, &filter, step, y);
        }
    }
}

#endif
