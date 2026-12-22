/**
 * @file nn_f32_window.h
 * @brief 共享三列或五列核的一行。调用方保证窗口中心的四列或八列均在行内。
 */
#ifndef AI4C_NN_F32_WINDOW_H_
#define AI4C_NN_F32_WINDOW_H_

#include <stdint.h>

/* x 是首个输出的中心列，row 已指向该列。步幅和膨胀系数均为 1。 */
typedef struct nn_f32_window {
    int32_t x;
    int32_t width;
    int32_t kernel;
} nn_f32_window_t;

/* 每次只广播一个系数，四个独立的累加器分别对应相邻四列。 */
static inline void nn_f32_tap4(float acc[4], float w, float a, float b,
                               float c, float d)
{
    acc[0] += a * w;
    acc[1] += b * w;
    acc[2] += c * w;
    acc[3] += d * w;
}

/* 同一通道的核系数必须从左向右相加。用真实可读长度判断是否需要补零。 */
static inline void nn_f32_window4(float acc[4], const float *row, const float *w,
                                  const nn_f32_window_t *win)
{
    const int32_t x = win->x;
    const int32_t n = win->width - x;
    const int32_t k = win->kernel;
    const float left = x ? row[-1] : 0;
    const float right = n >= 5 ? row[4] : 0;
    const float *center = w + k / 2;

    if (k == 5) {
        nn_f32_tap4(acc, w[0], x >= 2 ? row[-2] : 0, left, row[0], row[1]);
    }

    nn_f32_tap4(acc, center[-1], left, row[0], row[1], row[2]);
    nn_f32_tap4(acc, center[0], row[0], row[1], row[2], row[3]);
    nn_f32_tap4(acc, center[1], row[1], row[2], row[3], right);

    if (k == 5) {
        nn_f32_tap4(acc, w[4], row[2], row[3], right, n >= 6 ? row[5] : 0);
    }
}

#if defined(NN_F32_WINDOW_NEON) && NN_F32_WINDOW_NEON
#include <arm_neon.h>

/* 首列为八的倍数，左右边界分别从本行内取值。只在寄存器内拼出移位后的窗口。 */
static inline void nn_f32_window8(float32x4x2_t *acc, const float *row, const float *w,
                                  const nn_f32_window_t *win)
{
    const int32_t x = win->x;
    const int32_t width = win->width;
    const int32_t k = win->kernel;
    float32x4_t lo = acc->val[0];
    float32x4_t hi = acc->val[1];
    const float32x2_t zero = vdup_n_f32(0.0f);
    const float32x4_t left = x ? vcombine_f32(zero, vld1_f32(row - 2))
                              : vdupq_n_f32(0.0f);
    const int32_t extra = width - x - 8;
    const float32x2_t end = extra >= 2 ? vld1_f32(row + 8)
                            : extra == 1 ? vset_lane_f32(row[8], zero, 0) : zero;
    const float32x4_t right = vcombine_f32(end, zero);
    const float32x4_t a = vld1q_f32(row);
    const float32x4_t b = vld1q_f32(row + 4);
    const float *mid = w + k / 2;

    if (k == 5) {
        lo = vaddq_f32(lo, vmulq_n_f32(vextq_f32(left, a, 2), mid[-2]));
        hi = vaddq_f32(hi, vmulq_n_f32(vextq_f32(a, b, 2), mid[-2]));
    }

    lo = vaddq_f32(lo, vmulq_n_f32(vextq_f32(left, a, 3), mid[-1]));
    hi = vaddq_f32(hi, vmulq_n_f32(vextq_f32(a, b, 3), mid[-1]));
    lo = vaddq_f32(lo, vmulq_n_f32(a, mid[0]));
    hi = vaddq_f32(hi, vmulq_n_f32(b, mid[0]));
    lo = vaddq_f32(lo, vmulq_n_f32(vextq_f32(a, b, 1), mid[1]));
    hi = vaddq_f32(hi, vmulq_n_f32(vextq_f32(b, right, 1), mid[1]));

    if (k == 5) {
        lo = vaddq_f32(lo, vmulq_n_f32(vextq_f32(a, b, 2), mid[2]));
        hi = vaddq_f32(hi, vmulq_n_f32(vextq_f32(b, right, 2), mid[2]));
    }

    acc->val[0] = lo;
    acc->val[1] = hi;
}
#endif

#endif
