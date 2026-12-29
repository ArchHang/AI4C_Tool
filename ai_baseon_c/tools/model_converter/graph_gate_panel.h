/**
 * @file graph_gate_panel.h
 * @brief 在门控的最终编码阶段直接生成 Cortex-M7 双行点积所需的位置优先布局。
 */
#if defined(GRAPH_M7_FEED)
/**
 * @brief 在无中点、无饱和且乘数可合并时，提取 Q28 结果的整数部分。
 * @param[in] value 输入有符号码。
 * @param[in] multiplier 已证明可用 INT32 表示的门值与增益乘积。
 * @return 带 128 偏移的无符号高字还原为有符号码。
 */
static inline int8_t graph_gate_high(int8_t value, int32_t multiplier)
{
    const int64_t biased = (int64_t)(value * 16) * multiplier + (INT64_C(257) << 31);

    return (int8_t)((int32_t)((uint64_t)biased >> 32) - 128);
}

/**
 * @brief 将门控数据缩放后按位置排列，投影无需再次转置。
 * @pre 单批、通道广播、两步独占的完整面板。输出与输入和统计量不重叠。
 * @param[in] cfg 一个通道门值对应一个输入平面。
 * @param[out] panel 每个位置的所有通道连续。
 * @param[out] step 当前帧量程对应的步长。
 * @param[in] maxima 全局池化时保留的每通道绝对峰值。
 * @return 成功返回 CNN_NORMAL，步长无效时返回 CNN_DATA_EXCEPTION。
 */
/* 多个门控共享同一个面板写入器，避免每条边的代码重复展开。 */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, noclone))
#elif defined(__clang__)
__attribute__((noinline))
#endif
static int32_t graph_gate_panel(const graph_q28_join_t *cfg, int8_t *panel, float *step,
                                const uint8_t *maxima)
{
    const int8_t *gate = cfg->left_gate ? cfg->left : cfg->right;
    const int8_t *data = cfg->left_gate ? cfg->right : cfg->left;
    const double unit = (double)cfg->left_step * (double)cfg->right_step;
    int32_t peak = 0;
    int64_t gain;

    /* 广播门值在整通道恒定，故先取绝对峰值再相乘与逐点归约等价。 */
    for (int32_t c = 0; c < cfg->planes; c++) {
        const int32_t g = gate[c];
        const int32_t value = (g < 0 ? -g : g) * maxima[c];

        peak = value > peak ? value : peak;
    }

    if (graph_join_scale(peak, unit, step, &gain) != CNN_NORMAL) {
        return CNN_DATA_EXCEPTION;
    }

    /* 最大乘积不触碰饱和边界且不可能出现中点时，合并通道系数。
     * 非零输入与门值的乘积最多含十四个因子二。增益的低十三位非零时，
     * 总数至多为二十六，无法形成 Q28 的半码。 */
    if (gain <= INT32_MAX / 128 && (gain & 8191) != 0 && peak * gain < (INT64_C(255) << 27)) {
        for (int32_t c = 0; c < cfg->planes; c++) {
            const int32_t m = (int32_t)gain * gate[c];
            int32_t i = 0;

            for (; i <= cfg->width - 4; i += 4) {
                for (int32_t j = 0; j < 4; j++) {
                    panel[(size_t)(i + j) * cfg->planes + c] = graph_gate_high(data[i + j], m);
                }
            }

            for (; i < cfg->width; i++) {
                panel[(size_t)i * cfg->planes + c] = graph_gate_high(data[i], m);
            }

            data += cfg->width;
        }

        return CNN_NORMAL;
    }

    /* 极大增益仍按完整乘积饱和取偶，两个分支写出完全相同的布局。 */
    if (gain > INT32_MAX || peak * gain >= (INT64_C(255) << 27)) {
        for (int32_t c = 0; c < cfg->planes; c++) {
            for (int32_t i = 0; i < cfg->width; i++) {
                panel[(size_t)i * cfg->planes + c] =
                    graph_q28_code((int64_t)data[i] * gate[c] * gain, 0);
            }

            data += cfg->width;
        }

        return CNN_NORMAL;
    }

    for (int32_t c = 0; c < cfg->planes; c++) {
        const int32_t g = gate[c];

        for (int32_t i = 0; i < cfg->width; i++) {
            panel[(size_t)i * cfg->planes + c] = graph_join_bounded(data[i] * g, (int32_t)gain);
        }

        data += cfg->width;
    }

    return CNN_NORMAL;
}
#endif
