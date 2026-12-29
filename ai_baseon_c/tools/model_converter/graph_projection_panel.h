/**
 * @file graph_projection_panel.h
 * @brief 逐点投影直接读取前层编码。在已有工作区空洞内重排一次，供全部行复用。
 */
#if defined(GRAPH_PROJECT_DUAL) && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
#define GRAPH_SILU_PANEL 1

/* 先缩放再加偏置及 BN。保持与普通投影完全相同的舍入顺序。 */
static inline float graph_projection_value(const graph_filter_int8_t *filter, int32_t c,
                                           int32_t sum, float step)
{
    const float bias = filter->bias == NULL ? 0.0f : filter->bias[c];

    return graph_postprocess(graph_rescale(sum, filter->scales[c], step) + bias, filter->post, c);
}

/**
 * @brief 按位置对复用输入，写入 SiLU 所需的原始投影。
 * @pre 无分组、无填充、步长为一。输入通道对齐八，输出通道对齐四。
 *      pack 至少有输入元素数个字节，与源、目的及存活分支分离。
 */
static void graph_projection_panel(const graph_conv_t *cfg, const int8_t *input,
                                    const graph_filter_int8_t *filter, float step,
                                    float *output, int8_t *pack)
{
    const int32_t area = graph_input_plane(cfg);
    const int32_t terms = cfg->inputs;

    /* M7 用双半字点积同时更新两个通道和两个位置。 */
    graph_project_transpose(input, terms, area, pack);
    for (int32_t c = 0; c < cfg->outputs; c += 2) {
        float *dst = output + (size_t)c * area;
        int32_t range[4];

        graph_project_dual(pack, filter->weights + c * terms, cfg,
                           (int8_t *)(void *)dst, range);
        for (int32_t j = 0; j < 2; j++) {
            for (int32_t p = 0; p < area; p++) {
                int32_t sum;

                memcpy(&sum, dst, sizeof(sum));
                *dst++ = graph_projection_value(filter, c + j, sum, step);
            }
        }
    }
}
#endif
