/**
 * @file nn_f32_window.h
 * @brief 共享三列或五列核的一行。调用方保证窗口中心的四列或八列均在行内。
 */

#ifndef AI4C_NN_F32_WINDOW_H_
#define AI4C_NN_F32_WINDOW_H_

#include <stdint.h>

#if defined(NN_F32_WINDOW_NEON) && NN_F32_WINDOW_NEON
#include <arm_neon.h>
#endif /* NN_F32_WINDOW_NEON */

/** @brief 步幅为一的水平滑窗，调用方保证中心列都在输入行内。 */
typedef struct nn_f32_window {
    int32_t x;      /*!< 首个窗口在输入行中的中心列号。 */
    int32_t width;  /*!< 输入行元素数。 */
    int32_t kernel; /*!< 核宽，取 3 或 5。 */
} nn_f32_window_t;

/**
 * @brief 按核列顺序计算四个相邻输出，行外元素按零处理。
 *
 * 同一通道的核系数必须从左向右相加。用真实可读长度判断是否需要补零。
 * @param[in,out] sums 四个输出列的部分和。
 * @param[in] row 指向首个中心列的输入指针。
 * @param[in] weights 当前核行。
 * @param[in] window 窗口位置和合法输入宽度。
 * @return 无。
 */
static inline void nn_f32_window4(float sums[4], const float *row, const float *weights,
                                  const nn_f32_window_t *window)
{
    const int32_t x = window->x;
    const int32_t remaining = window->width - x;
    const int32_t kernel_width = window->kernel;
    const float left = x ? row[-1] : 0.0f;
    const float right = remaining >= 5 ? row[4] : 0.0f;
    const float *middle = kernel_width == 5 ? weights + 1 : weights;

    /* 显式展开四列，让编译器同时看到四条独立的累加链。
     * 不构造临时样本数组，每列仍从最左边的核系数开始累加。 */
    if (kernel_width == 5) {
        sums[0] += (x >= 2 ? row[-2] : 0.0f) * weights[0];
        sums[1] += left * weights[0];
        sums[2] += row[0] * weights[0];
        sums[3] += row[1] * weights[0];
    }

    /* 三列核与五列核共用中间三组系数。每组向右滑动一列。 */
    sums[0] += left * middle[0];
    sums[1] += row[0] * middle[0];
    sums[2] += row[1] * middle[0];
    sums[3] += row[2] * middle[0];

    sums[0] += row[0] * middle[1];
    sums[1] += row[1] * middle[1];
    sums[2] += row[2] * middle[1];
    sums[3] += row[3] * middle[1];

    sums[0] += row[1] * middle[2];
    sums[1] += row[2] * middle[2];
    sums[2] += row[3] * middle[2];
    sums[3] += right * middle[2];

    if (kernel_width == 5) {
        sums[0] += row[2] * weights[4];
        sums[1] += row[3] * weights[4];
        sums[2] += right * weights[4];
        sums[3] += (remaining >= 6 ? row[5] : 0.0f) * weights[4];
    }
}

#if defined(NN_F32_WINDOW_NEON) && NN_F32_WINDOW_NEON

/**
 * @brief 在向量寄存器中拼接平移窗口，避免八列重复加载。
 *
 * 首列为八的倍数，左右边界分别从本行内取值。只在寄存器内拼出移位后的窗口。
 * @param[in,out] sums 两个四列向量的部分和。
 * @param[in] row 指向首个中心列的输入指针。
 * @param[in] weights 当前核行。
 * @param[in] window 中心列为八的倍数的窗口描述。
 * @return 无。
 */
static inline void nn_f32_window8(float32x4x2_t *sums, const float *row, const float *weights,
                                  const nn_f32_window_t *window)
{
    const int32_t x = window->x;
    const int32_t width = window->width;
    const int32_t kernel_width = window->kernel;
    float32x4_t lo = sums->val[0];
    float32x4_t hi = sums->val[1];
    const float32x2_t zero = vdup_n_f32(0.0f);
    const float32x4_t left = x ? vcombine_f32(zero, vld1_f32(row - 2)) : vdupq_n_f32(0.0f);
    const int32_t extra = width - x - 8;
    const float32x2_t end = extra >= 2   ? vld1_f32(row + 8)
                            : extra == 1 ? vset_lane_f32(row[8], zero, 0)
                                         : zero;
    const float32x4_t right = vcombine_f32(end, zero);
    const float32x4_t a = vld1q_f32(row);
    const float32x4_t b = vld1q_f32(row + 4);
    const float *mid = weights + kernel_width / 2;

    if (kernel_width == 5) {
        lo = vaddq_f32(lo, vmulq_n_f32(vextq_f32(left, a, 2), mid[-2]));
        hi = vaddq_f32(hi, vmulq_n_f32(vextq_f32(a, b, 2), mid[-2]));
    }

    lo = vaddq_f32(lo, vmulq_n_f32(vextq_f32(left, a, 3), mid[-1]));
    hi = vaddq_f32(hi, vmulq_n_f32(vextq_f32(a, b, 3), mid[-1]));
    lo = vaddq_f32(lo, vmulq_n_f32(a, mid[0]));
    hi = vaddq_f32(hi, vmulq_n_f32(b, mid[0]));
    lo = vaddq_f32(lo, vmulq_n_f32(vextq_f32(a, b, 1), mid[1]));
    hi = vaddq_f32(hi, vmulq_n_f32(vextq_f32(b, right, 1), mid[1]));

    if (kernel_width == 5) {
        lo = vaddq_f32(lo, vmulq_n_f32(vextq_f32(a, b, 2), mid[2]));
        hi = vaddq_f32(hi, vmulq_n_f32(vextq_f32(b, right, 2), mid[2]));
    }

    sums->val[0] = lo;
    sums->val[1] = hi;
}
#endif /* NN_F32_WINDOW_NEON */

#endif /* AI4C_NN_F32_WINDOW_H_ */
