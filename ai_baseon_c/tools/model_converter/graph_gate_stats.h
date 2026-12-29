/**
 * @file graph_gate_stats.h
 * @brief 全局均值与通道门控共用同一份输入统计量，非线性分支照常执行。
 */

/**
 * @brief 同一遍扫描累加实际编码及其绝对峰值。尾块只读取平面内的元素。
 * @param[in] data 有符号通道平面。
 * @param[in] area 平面长度，满足 128 × area ≤ INT32_MAX。
 * @param[out] peak 输出绝对峰值，使用无符号字节容纳 128。
 * @return 未除以面积、未舍入的整数和。
 */
static inline int32_t graph_gate_statistics(const int8_t *data, int32_t area, uint8_t *peak)
{
    int32_t i = 0;
    int32_t sum = 0;
    int32_t high = 0;

#if defined(GRAPH_NEON_A64)
    int32x4_t acc = vdupq_n_s32(0);
    uint8x16_t maxima = vdupq_n_u8(0);

    for (; area - i >= 16; i += 16) {
        const int8x16_t x = vld1q_s8(data + i);

        acc = vpadalq_s16(acc, vpaddlq_s8(x));
        maxima = vmaxq_u8(maxima, vreinterpretq_u8_s8(vabsq_s8(x)));
    }

    sum = vaddvq_s32(acc);
    high = vmaxvq_u8(maxima);
#endif
    for (; i < area; i++) {
        const int32_t x = data[i];
        const int32_t magnitude = x < 0 ? -x : x;

        sum += x;
        high = magnitude > high ? magnitude : high;
    }

    *peak = (uint8_t)high;

    return sum;
}

/**
 * @brief 归约均值分支，暂存每个通道的整数和及门控分支稍后使用的峰值。
 * @param[in] cfg 无池化填充、覆盖完整空间平面的全局均值。
 * @param[out] output 与原均值算子一致的编码。
 * @param[out] step 均值输出步长。
 * @param[out] storage 规划器借用的 5 × planes 字节区间。
 * @return 激活范围可表示时返回 CNN_NORMAL。
 */
static int32_t graph_gate_mean(const graph_q28_join_t *cfg, int8_t *output, float *step,
                               uint8_t *storage)
{
    const int32_t area = cfg->height * cfg->width;
    uint8_t *sums = storage + cfg->planes;
    int32_t peak = 0;
    int64_t gain;

    for (int32_t c = 0; c < cfg->planes; c++) {
        const int8_t *plane = cfg->left + (size_t)c * area;
        const int32_t sum = graph_gate_statistics(plane, area, storage + c);
        const int32_t value = cfg->relu && sum < 0 ? 0 : sum;
        const int32_t magnitude = value < 0 ? -value : value;

        peak = magnitude > peak ? magnitude : peak;
        memcpy(sums + (size_t)c * sizeof(value), &value, sizeof(value));
    }

    if (graph_join_scale(peak, (double)cfg->left_step / area, step, &gain) != CNN_NORMAL) {
        return CNN_DATA_EXCEPTION;
    }

    for (int32_t c = 0; c < cfg->planes; c++) {
        int32_t value;

        memcpy(&value, sums + (size_t)c * sizeof(value), sizeof(value));
        output[c] = graph_q28_code((int64_t)value * gain, cfg->relu);
    }

    return CNN_NORMAL;
}

/**
 * @brief 使用各通道实际编码峰值和门值恢复全层乘积峰值，不跨过任何量化边界。
 * @param[in] cfg 一侧为每通道一个门值，另一侧为全局均值读过的同一张量。
 * @param[out] output 完整平面的输出，允许原位覆盖数据。
 * @param[out] step 广播乘法独立决定的输出步长。
 * @param[in] maxima 未经均值、非线性或舍入处理的通道绝对峰值。
 * @return 量程有效时返回 CNN_NORMAL。
 */
#if defined(GRAPH_M7_FEED) && (defined(__GNUC__) || defined(__clang__))
__attribute__((unused))
#endif
static int32_t graph_gate_merge(const graph_q28_join_t *cfg, int8_t *output, float *step,
                                const uint8_t *maxima)
{
    const int8_t *gate = cfg->left_gate ? cfg->left : cfg->right;
    const double unit = (double)cfg->left_step * (double)cfg->right_step;
    int32_t peak = 0;
    int64_t gain;

    for (int32_t c = 0; c < cfg->planes; c++) {
        const int32_t g = gate[c];
        const int32_t value = (g < 0 ? -g : g) * maxima[c];

        peak = value > peak ? value : peak;
    }

    if (graph_join_scale(peak, unit, step, &gain) != CNN_NORMAL) {
        return CNN_DATA_EXCEPTION;
    }

    if (gain > INT32_MAX || peak * gain >= (INT64_C(255) << 27)) {
        return graph_q28_join(cfg, output, step);
    }

#if GRAPH_SPECIAL_A64 && defined(GRAPH_DYNAMIC_GATE)
    graph_dynamic_gate(cfg, output, &peak, gain, 1);
#else
    const int8_t *data = cfg->left_gate ? cfg->right : cfg->left;

    for (int32_t c = 0; c < cfg->planes; c++) {
        const int32_t g = gate[c];

        for (int32_t i = 0; i < cfg->width; i++) {
            output[i] = graph_join_bounded((int32_t)data[i] * g, (int32_t)gain);
        }

        data += cfg->width;
        output += cfg->width;
    }

#endif
    return CNN_NORMAL;
}
