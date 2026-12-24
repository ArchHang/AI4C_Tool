/**
 * @file nn_f32_dot.h
 * @brief FP32 全连接的有序点积。连续行共享输入，单个输出和尾行共用单行内核。
 */

#ifndef AI4C_NN_F32_DOT_H_
#define AI4C_NN_F32_DOT_H_

#include <stddef.h>

#if defined(NN_F32_DOT_NEON) && NN_F32_DOT_NEON
#include <arm_neon.h>
#endif /* NN_F32_DOT_NEON */

/**
 * @brief 沿输入顺序累加单行投影，保持浮点加法顺序。
 *
 * 初值由调用方决定。不能把末尾加的偏置提前，也不能将同一行拆成多路部分和。
 * @param[in] input 输入向量。
 * @param[in] weights 一行权重。
 * @param[in] count 向量长度。
 * @param[in] sum 已有的初始值。
 * @return 在初始值上累加点积的结果。
 */
static inline float nn_f32_dot(const float *input, const float *weights, size_t count, float sum)
{
    size_t i = 0u;

#if !defined(__OPTIMIZE_SIZE__) && (!defined(NN_F32_DOT_NEON) || !NN_F32_DOT_NEON)
    const size_t end = count - count % 4u;

    /* 四次独立乘法可以提前发射。加法仍按输入下标递增执行。 */
    for (; i < end; i += 4u) {
        sum += input[i] * weights[i];
        sum += input[i + 1u] * weights[i + 1u];
        sum += input[i + 2u] * weights[i + 2u];
        sum += input[i + 3u] * weights[i + 3u];
    }

#endif /* __OPTIMIZE_SIZE__ */
    for (; i < count; i++) {
        sum += input[i] * weights[i];
    }

    return sum;
}

/**
 * @brief 在连续四行间复用输入，分别保持每一行的累加顺序。
 *
 * 每个累加器对应独立输出，每列只读一次输入。局部和在行结束后一次写回。
 * @param[in] input 输入向量。
 * @param[in] weights 四行连续权重的起点。
 * @param[in] count 每行元素数。
 * @param[in,out] sums 四个初值及累加后的输出。
 * @return 无。
 */
static inline void nn_f32_dot_four(const float *input, const float *weights, size_t count,
                                   float sums[4])
{
    const float *w1 = weights + count;
    const float *w2 = w1 + count;
    const float *w3 = w2 + count;
    size_t i = 0u;

#if defined(NN_F32_DOT_NEON) && NN_F32_DOT_NEON
    const size_t end = count - count % 4u;
    float32x4_t total = vld1q_f32(sums);

    /* 四行各生成四个乘积。先转置乘积，再依次加入四列，避免横向归约改变舍入。 */
    for (; i < end; i += 4u) {
        const float32x4_t input_lanes = vld1q_f32(input + i);
        const float32x4_t a = vmulq_f32(input_lanes, vld1q_f32(weights + i));
        const float32x4_t b = vmulq_f32(input_lanes, vld1q_f32(w1 + i));
        const float32x4_t c = vmulq_f32(input_lanes, vld1q_f32(w2 + i));
        const float32x4_t d = vmulq_f32(input_lanes, vld1q_f32(w3 + i));
        const float32x4x2_t ab = vtrnq_f32(a, b);
        const float32x4x2_t cd = vtrnq_f32(c, d);

        total = vaddq_f32(total, vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0])));
        total = vaddq_f32(total, vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1])));
        total = vaddq_f32(total, vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])));
        total = vaddq_f32(total, vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1])));
    }

    vst1q_f32(sums, total);
#endif /* NN_F32_DOT_NEON */
    float a = sums[0], b = sums[1], c = sums[2], d = sums[3];

    for (; i < count; i++) {
        const float value = input[i];

        a += value * weights[i];
        b += value * w1[i];
        c += value * w2[i];
        d += value * w3[i];
    }

    sums[0] = a;
    sums[1] = b;
    sums[2] = c;
    sums[3] = d;
}

#endif /* AI4C_NN_F32_DOT_H_ */
