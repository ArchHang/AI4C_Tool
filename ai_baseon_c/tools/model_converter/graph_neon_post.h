/**
 * @file graph_neon_post.h
 * @brief AArch64 逐点卷积的浮点写回，仅在量化点积后紧接仿射与 HardSwish 时嵌入。
 */

#define GRAPH_NEON_POST_INCLUDED 1

/**
 * @brief 对四个有限值执行 HardSwish。非有限值原样保留，交由输出检查报告。
 * @param[in] x 完成逐通道变换后的四个激活值。
 * @return 与标量分段函数相同的四个输出，含负半轴末端的负零。
 */
static inline float32x4_t graph_neon_hardswish4(float32x4_t x)
{
    const uint32x4_t bits = vreinterpretq_u32_f32(vabsq_f32(x));
    const uint32x4_t exponent = vshrq_n_u32(bits, 23);
    const uint32x4_t finite = vmvnq_u32(vceqq_u32(exponent, vdupq_n_u32(255u)));
    const float32x4_t value = vbslq_f32(finite, x, vdupq_n_f32(0.0f));
    const uint32x4_t low = vcleq_f32(value, vdupq_n_f32(-3.0f));
    const uint32x4_t high = vcgeq_f32(value, vdupq_n_f32(3.0f));

    /* 先屏蔽两端，避免对原本直接返回的极大值求平方。保留乘法和除法的顺序。 */
    const float32x4_t mid = vbslq_f32(vorrq_u32(low, high), vdupq_n_f32(0.0f), value);
    const float32x4_t product = vmulq_f32(mid, vaddq_f32(mid, vdupq_n_f32(3.0f)));
    const float32x4_t positive = vbslq_f32(high, value, vdivq_f32(product, vdupq_n_f32(6.0f)));
    const float32x4_t result = vbslq_f32(low, vdupq_n_f32(-0.0f), positive);

    return vbslq_f32(finite, result, x);
}

/**
 * @brief 连续处理一行八个点积，保留标量缩放、偏置和仿射变换的舍入顺序。
 * @param[in] params 带逐通道仿射和 HardSwish 的卷积参数。
 * @param[in] channel 当前输出通道。
 * @param[in] sums 同一通道的八个 INT32 点积。
 * @param[in] input_scale 当前输入步长。
 * @param[out] dst 当前通道连续八个输出。
 */
static inline void graph_neon_store_hardswish(const graph_filter_int8_t *params,
                                              int32_t channel, const int32_t sums[8],
                                              float input_scale, float *dst)
{
    const float weight_scale = params->scales[channel];
    const float offset = params->bias == NULL ? 0.0f : params->bias[channel];
    const float scale = params->post->scale[channel];
    const float bias = params->post->offset[channel];

    for (int32_t lane = 0; lane < 8; lane += 4) {
        const float32x4_t sum = vcvtq_f32_s32(vld1q_s32(sums + lane));
        const float32x4_t scaled = vmulq_n_f32(sum, weight_scale);
        const float32x4_t value = vaddq_f32(vmulq_n_f32(scaled, input_scale), vdupq_n_f32(offset));
        const float32x4_t affine = vaddq_f32(vmulq_n_f32(value, scale), vdupq_n_f32(bias));

        vst1q_f32(dst + lane, graph_neon_hardswish4(affine));
    }
}
