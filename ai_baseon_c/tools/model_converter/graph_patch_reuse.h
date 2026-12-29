/**
 * @file graph_patch_reuse.h
 * @brief 逐位置打包有符号 3×3 窗口，复用连续点积内核。仅在离线选型后启用。
 */
#if defined(NN_GRAPH_PATCH_TERMS)
#if NN_GRAPH_PATCH_TERMS < 1 || NN_GRAPH_PATCH_TERMS > 576
#error "Invalid INT8 patch capacity"
#endif

/**
 * @brief 以通道、行、列的权重次序提取一个带补零的窗口。
 * @pre 输入单批、无分组、单位步幅和膨胀率，四边补一。空间下标均有效。
 * @param[out] patch 可容纳九倍输入通道数的字节。
 * @param[in] cfg 原始卷积几何。
 * @param[in] input 连续的有符号输入编码，零码表示实数零。
 * @param[in] y 输出行。
 * @param[in] x 输出列。
 */
static inline void graph_patch_gather(int8_t *patch, const graph_conv_t *cfg,
                                      const int8_t *input, int32_t y, int32_t x)
{
    const int32_t width = cfg->spatial.width;
    const int32_t height = cfg->spatial.height;
    const int32_t plane = width * height;
    const int32_t first = y == 0 ? 1 : 0;
    const int32_t end = y == height - 1 ? 2 : 3;

    /* 不构造行首之前的指针。首列和末列可同时出现。 */
    for (int32_t c = 0; c < cfg->inputs; c++) {
        const int8_t *base = input + (size_t)c * plane;

        if (first != 0) {
            memset(patch, 0, 3u);
        }

        if (end != 3) {
            memset(patch + 6, 0, 3u);
        }

        for (int32_t k = first; k < end; k++) {
            const int8_t *mid = base + (size_t)(y - 1 + k) * width + x;

            patch[k * 3] = x == 0 ? 0 : mid[-1];
            patch[k * 3 + 1] = mid[0];
            patch[k * 3 + 2] = x == width - 1 ? 0 : mid[1];
        }

        patch += 9;
    }
}

#if defined(NN_GRAPH_PATCH_C)
/**
 * @brief 只替换打包窗口的点积，其余卷积和编码仍使用目标指令集。
 * @param[in] x 已打包的连续输入。
 * @param[in] w 当前输出通道的权重。
 * @param[in] terms 两个向量的共同长度，最大为 576。
 * @return 不改变舍入边界的 INT32 点积。
 */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
__attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize")))
#endif
static inline int32_t graph_patch_scalar(const int8_t *x, const int8_t *w, size_t terms)
{
    int32_t sum = 0;

    for (size_t k = 0; k < terms; k++) {
        sum += (int32_t)x[k] * w[k];
    }

    return sum;
}
#endif

/**
 * @brief 先收集空间邻域，再让全部输出通道共用同一个窗口。
 * @pre 导出器确认输入和 FP32 结果不重叠，且每层抽头数不超过暂存上限。
 * @param[in] cfg 单批卷积配置。
 * @param[in] input 上游已编码的输入。
 * @param[in] params 原有权重、逐通道尺度和后处理。
 * @param[in] input_scale 本帧输入量化步长。
 * @param[out] output NCHW 顺序的浮点输出。
 */
#if defined(NN_GRAPH_PATCH_SHARED) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#define GRAPH_PATCH_INLINE __attribute__((noinline, noclone, unused))
#else
#define GRAPH_PATCH_INLINE inline
#endif
static GRAPH_PATCH_INLINE void graph_patch_reuse(const graph_conv_t *cfg, const int8_t *input,
                              const graph_filter_int8_t *params, float input_scale, float *output)
{
    const int32_t width = cfg->spatial.width;
    const int32_t height = cfg->spatial.height;
    const int32_t plane = width * height;
    const size_t terms = (size_t)cfg->inputs * 9u;
    int8_t patch[NN_GRAPH_PATCH_TERMS];

    if (terms > sizeof(patch)) {
        graph_conv_int8(cfg, input, params, input_scale, output);
        return;
    }

    for (int32_t y = 0; y < height; y++) {
        for (int32_t x = 0; x < width; x++) {
            const int32_t pos = y * width + x;

            graph_patch_gather(patch, cfg, input, y, x);
            for (int32_t oc = 0; oc < cfg->outputs; oc++) {
                const int8_t *weights = params->weights + (size_t)oc * terms;
#if defined(NN_GRAPH_PATCH_C)
                const int32_t sum = graph_patch_scalar(patch, weights, terms);
#else
                const int32_t sum = graph_dot_s8(patch, weights, terms);
#endif
                const float offset = params->bias == NULL ? 0.0f : params->bias[oc];
                const float value = graph_rescale(sum, params->scales[oc], input_scale) + offset;

                output[(size_t)oc * plane + pos] = graph_postprocess(value, params->post, oc);
            }
        }
    }
}
#undef GRAPH_PATCH_INLINE
#endif
