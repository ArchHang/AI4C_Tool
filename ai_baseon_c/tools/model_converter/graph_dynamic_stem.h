/**
 * @file graph_dynamic_stem.h
 * @brief Cortex-M7 三点方核步幅二。左、右列共用一次双半字乘加。
 */
#if GRAPH_SPECIAL_M7 && NN_GRAPH_USE_WINDOW
#define GRAPH_M7_STEM_ENABLED 1

/* 左中右：从两个相邻字节对取中点和右点，最左一列补零，末列不读到下一行。 */
static int32_t graph_stem_match(const graph_conv_t *cfg)
{
    const graph_spatial_t *s = &cfg->spatial;

    return cfg->groups == 1 && cfg->inputs <= 4 && s->width % 8 == 0
           && s->kernel_width == 3 && s->kernel_height == 3 && s->pad_x == 1 && s->pad_y == 1
           && s->stride_x == 2 && s->stride_y == 2 && s->dilation_x == 1 && s->dilation_y == 1;
}

/**
 * @brief 消费八列连续输入，提交四个完整点积并更新范围。
 * @param cfg [in] 通过形状检查的普通卷积。
 * @param input [in] 有符号码。宽度是八的倍数，右边界最后一次读取恰好在本行内。
 * @param weights [in] 当前输出通道的连续权重。
 * @param dest [out] 保留区首地址，空指针表示只计算范围。
 * @param lo [out] 点积最小值。
 * @param hi [out] 点积最大值。
 */
static void graph_stem_h(const graph_conv_t *cfg, const int8_t *input, const int8_t *weights,
                         int8_t *dest, int32_t *lo, int32_t *hi)
{
    const graph_spatial_t *s = &cfg->spatial;
    const int32_t pitch = s->width;
    int32_t low = INT32_MAX;
    int32_t high = INT32_MIN;

    for (int32_t y = 0; y < s->output_height; y++) {
        for (int32_t x = 0; x < pitch; x += 8) {
            int32_t sums[4] = {0};

            for (int32_t c = 0; c < cfg->inputs; c++) {
                const int8_t *plane = input + c * s->height * pitch;

                for (int32_t k = 0; k < 3; k++) {
                    const int32_t pos = y * 2 + k - 1;

                    if ((uint32_t)pos >= (uint32_t)s->height) {
                        continue;
                    }

                    const int8_t *src = plane + pos * pitch + x;
                    const int8_t *w = weights + c * 9 + k * 3;

                    /* 两个四字节加载覆盖中心列和右列。首个窗口单独拼入左邻点。 */
                    const int16x2_t pair =
                        __sxtb16((int8x4_t)((uint8_t)w[0] | ((uint32_t)(uint8_t)w[2] << 16)));
                    const int32_t mid = w[1];
                    const uint32_t a = graph_load_four(src);
                    const uint32_t b = graph_load_four(src + 4);
                    const uint32_t prev = x == 0 ? 0u : (uint8_t)plane[pos * pitch + x - 1];
                    const int16x2_t u = __sxtb16((int8x4_t)((a << 8) | prev));
                    const int16x2_t v = graph_extend_odd(a);
                    const int16x2_t p = __sxtb16((int8x4_t)((b << 8) | (a >> 24)));
                    const int16x2_t q = graph_extend_odd(b);

                    sums[0] = __smlad(pair, u, sums[0]) + src[0] * mid;
                    sums[1] = __smlad(pair, v, sums[1]) + src[2] * mid;
                    sums[2] = __smlad(pair, p, sums[2]) + src[4] * mid;
                    sums[3] = __smlad(pair, q, sums[3]) + src[6] * mid;
                }
            }

            for (int32_t i = 0; i < 4; i++) {
                low = low < sums[i] ? low : sums[i];
                high = high > sums[i] ? high : sums[i];
            }

            if (dest != NULL) {
                memcpy(dest, sums, sizeof(sums));
                dest += sizeof(sums);
            }
        }
    }

    *lo = low;
    *hi = high;
}
#endif
