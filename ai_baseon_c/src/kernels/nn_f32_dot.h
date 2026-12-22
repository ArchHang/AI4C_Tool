/**
 * @file nn_f32_dot.h
 * @brief FP32 全连接的有序点积。连续行共享输入，单个输出和尾行共用单行内核。
 */
#ifndef AI4C_NN_F32_DOT_H_
#define AI4C_NN_F32_DOT_H_

#include <stddef.h>

#if defined(NN_F32_DOT_NEON) && NN_F32_DOT_NEON
#include <arm_neon.h>
#endif

/* 初值由调用方决定。不能把末尾加的偏置提前，也不能将同一行拆成多路部分和。 */
static inline float nn_f32_dot(const float *x, const float *w, size_t count, float sum)
{
    size_t i = 0;

#if !defined(__OPTIMIZE_SIZE__) && (!defined(NN_F32_DOT_NEON) || !NN_F32_DOT_NEON)
    const size_t end = count - count % 4u;

    /* 四次独立乘法可以提前发射。加法仍按输入下标递增执行。 */
    for (; i < end; i += 4u) {
        sum += x[i] * w[i];
        sum += x[i + 1] * w[i + 1];
        sum += x[i + 2] * w[i + 2];
        sum += x[i + 3] * w[i + 3];
    }

#endif
    for (; i < count; i++) {
        sum += x[i] * w[i];
    }

    return sum;
}

/* 每个累加器对应独立输出，每列只读一次输入。局部和在行结束后一次写回。 */
static inline void nn_f32_dot_four(const float *x, const float *w, size_t count, float sums[4])
{
    const float *w1 = w + count;
    const float *w2 = w1 + count;
    const float *w3 = w2 + count;
    size_t i = 0;

#if defined(NN_F32_DOT_NEON) && NN_F32_DOT_NEON
    const size_t end = count - count % 4u;
    float32x4_t total = vld1q_f32(sums);

    /* 四行各生成四个乘积。先转置乘积，再依次加入四列，避免横向归约改变舍入。 */
    for (; i < end; i += 4u) {
        const float32x4_t input = vld1q_f32(x + i);
        const float32x4_t a = vmulq_f32(input, vld1q_f32(w + i));
        const float32x4_t b = vmulq_f32(input, vld1q_f32(w1 + i));
        const float32x4_t c = vmulq_f32(input, vld1q_f32(w2 + i));
        const float32x4_t d = vmulq_f32(input, vld1q_f32(w3 + i));
        const float32x4x2_t ab = vtrnq_f32(a, b);
        const float32x4x2_t cd = vtrnq_f32(c, d);

        total = vaddq_f32(total, vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0])));
        total = vaddq_f32(total, vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1])));
        total = vaddq_f32(total, vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])));
        total = vaddq_f32(total, vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1])));
    }

    vst1q_f32(sums, total);
#endif
    float a = sums[0], b = sums[1], c = sums[2], d = sums[3];

    for (; i < count; i++) {
        const float value = x[i];

        a += value * w[i];
        b += value * w1[i];
        c += value * w2[i];
        d += value * w3[i];
    }

    sums[0] = a;
    sums[1] = b;
    sums[2] = c;
    sums[3] = d;
}

#endif
