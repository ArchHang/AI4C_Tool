/**
 * @file nn_recurrent_projection.h
 * @brief 逐行读取一次权重，同时计算相邻两帧的输入投影。
 *
 * 输入点积与上一帧的隐藏状态无关，可以提前计算。循环项仍由调用方按帧更新。
 * 工作区按帧存放两组结果，每组含 rows 个 int32_t 点积，尚未校正零点。
 */

#ifndef AI_BASEON_C_NN_RECURRENT_PROJECTION_H_
#define AI_BASEON_C_NN_RECURRENT_PROJECTION_H_

#include <stddef.h>
#include "nn_dot.h"

/** @brief 输入投影只依赖当前输入，可预先计算相邻两帧。 */
typedef struct nn_input_projection {
    const int8_t *weights; /*!< 按神经元或门行排列的输入权重。 */
    int32_t *scratch;      /*!< 可选的两帧点积区，共需两倍行数的 INT32。 */
    uint32_t width;        /*!< 一帧输入的元素数。 */
    uint32_t rows;         /*!< 每帧投影行数，RNN 为 H，LSTM 为 4H。 */
} nn_input_projection_t;

#if NN_HAS_ARM_DSP
/**
 * @brief 将相邻帧投影中的两个奇数位输入扩展到半字。
 *
 * 开启指令合并时，用一次旋转和扩展提取奇数位置的字节。
 * @param[in] input 四个打包的激活码。
 * @return 第一和第三字节扩展得到的两个输入。
 */
static inline uint32_t nn_projection_odd_input(uint32_t input)
{
#if defined(NN_RECURRENT_DSP_FOLD) && NN_RECURRENT_DSP_FOLD
    return nn_arm_uxtb16_odd(input);
#else
    return nn_arm_uxtb16(nn_arm_ror8(input));
#endif /* NN_RECURRENT_DSP_FOLD */
}

/**
 * @brief 取出与奇数位输入对应的两个有符号权重。
 * @param[in] weight 四个打包权重。
 * @return 第一和第三字节符号扩展得到的两个权重。
 */
static inline uint32_t nn_projection_odd_weight(uint32_t weight)
{
#if defined(NN_RECURRENT_DSP_FOLD) && NN_RECURRENT_DSP_FOLD
    return nn_arm_sxtb16_odd(weight);
#else
    return nn_arm_sxtb16(nn_arm_ror8(weight));
#endif /* NN_RECURRENT_DSP_FOLD */
}
#endif /* NN_HAS_ARM_DSP */

#if NN_HAS_ARM_DSP && defined(NN_RECURRENT_DSP_PAIR) && NN_RECURRENT_DSP_PAIR
/**
 * @brief 两帧共用每对权重行，将结果写入按帧排列的投影区。
 * @param[in] input 连续两帧输入。
 * @param[in] plan 输入投影参数和可写暂存区。
 * @return 已完成的行数，余行交给调用方。
 */
static inline uint32_t nn_project_dsp_row_pairs(const uint8_t *input,
                                                const nn_input_projection_t *plan)
{
    const uint32_t width = plan->width;
    const uint32_t rows = plan->rows;
    const int8_t *weights = plan->weights;
    int32_t *scratch = plan->scratch;
    const uint8_t *next = input + width;
    const uint32_t packed_width = width & ~UINT32_C(3);
    const uint8_t *packed_end = input + packed_width;
    uint32_t row = 0u;

    /* 一次计算两帧、两行，共四个点积。sum 后的两位依次表示帧和权重行，
     * 例如 sum10 是第二帧输入与第一行权重的点积。 */
    for (; rows - row >= 2u; row += 2u) {
        const int8_t *weight0 = weights + (size_t)row * width;
        const int8_t *weight1 = weight0 + width;
        int32_t sum00 = 0;
        int32_t sum01 = 0;
        int32_t sum10 = 0;
        int32_t sum11 = 0;
        const uint8_t *first = input;
        const uint8_t *second = next;
        const int8_t *row0 = weight0;
        const int8_t *row1 = weight1;

        /* 两帧用完第一行的权重后再读取第二行。这样可以复用展开的输入，
         * 同时避免让两行展开后的权重占用寄存器。 */
        while (first != packed_end) {
            const uint32_t x0 = nn_read_u32(first);
            const uint32_t x1 = nn_read_u32(second);
            const uint32_t even0 = nn_arm_uxtb16(x0);
            const uint32_t odd0 = nn_projection_odd_input(x0);
            const uint32_t even1 = nn_arm_uxtb16(x1);
            const uint32_t odd1 = nn_projection_odd_input(x1);
            const uint32_t w0 = nn_read_u32(row0);
            const uint32_t even_w0 = nn_arm_sxtb16(w0);
            const uint32_t odd_w0 = nn_projection_odd_weight(w0);

            sum00 = nn_arm_smlad(even0, even_w0, sum00);
            sum10 = nn_arm_smlad(even1, even_w0, sum10);
            sum00 = nn_arm_smlad(odd0, odd_w0, sum00);
            sum10 = nn_arm_smlad(odd1, odd_w0, sum10);

            const uint32_t w1 = nn_read_u32(row1);
            const uint32_t even_w1 = nn_arm_sxtb16(w1);
            const uint32_t odd_w1 = nn_projection_odd_weight(w1);

            sum01 = nn_arm_smlad(even0, even_w1, sum01);
            sum11 = nn_arm_smlad(even1, even_w1, sum11);
            sum01 = nn_arm_smlad(odd0, odd_w1, sum01);
            sum11 = nn_arm_smlad(odd1, odd_w1, sum11);
            first += 4;
            second += 4;
            row0 += 4;
            row1 += 4;
        }

        for (uint32_t index = packed_width; index < width; index++) {
            const int32_t a = input[index];
            const int32_t b = next[index];
            const int32_t c = weight0[index];
            const int32_t d = weight1[index];

            sum00 += a * c;
            sum01 += a * d;
            sum10 += b * c;
            sum11 += b * d;
        }

        scratch[row] = sum00;
        scratch[row + 1u] = sum01;
        scratch[rows + row] = sum10;
        scratch[rows + row + 1u] = sum11;
    }

    return row;
}
#endif /* NN_HAS_ARM_DSP */

/**
 * @brief 提前计算相邻两帧与隐藏状态无关的输入点积。
 *
 * 两帧共用每次读取的权重。上层已按单项绝对值上限 128 * 255 限制行长，
 * 保证 int32_t 能容纳点积，并为后续的零点校正预留范围。
 * @param[in] input 连续两帧输入。
 * @param[in] plan 权重行与可容纳两帧的投影区。
 * @return 无。
 */
static inline void nn_project_input_pair(const uint8_t *input, const nn_input_projection_t *plan)
{
    const uint8_t *next = input + plan->width;
    const uint32_t width = plan->width;
    const uint32_t rows = plan->rows;
    const int8_t *weights = plan->weights;
    int32_t *scratch = plan->scratch;
#if NN_HAS_ARM_DSP && defined(NN_RECURRENT_DSP_PAIR) && NN_RECURRENT_DSP_PAIR
    uint32_t row = nn_project_dsp_row_pairs(input, plan);
#else
    uint32_t row = 0u;
#endif /* NN_HAS_ARM_DSP */

    for (; row < rows; row++) {
        const int8_t *weight = weights + (size_t)row * width;
        uint32_t index = 0u;
        int32_t first = 0;
        int32_t second = 0;

#if NN_HAS_NEON
        int32x4_t a = vdupq_n_s32(0);
        int32x4_t b = a;

#if NN_NEON_DOTPROD
        /* 两帧共享一次权重读取，先分开累加正、负部分，再合并并处理尾部。 */
        nn_neon_u8_dot_t left = {a, a};
        nn_neon_u8_dot_t right = {b, b};

        for (; width - index >= 16u; index += 16u) {
            const int8x16_t w = vld1q_s8(weight + index);

            nn_neon_dot16(input + index, w, &left);
            nn_neon_dot16(next + index, w, &right);
        }

        a = vsubq_s32(left.low, left.sign);
        b = vsubq_s32(right.low, right.sign);
#endif /* NN_NEON_DOTPROD */
        for (; width - index >= 8u; index += 8u) {
            const int16x8_t w = vmovl_s8(vld1_s8(weight + index));
            const int16x8_t x0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(input + index)));
            const int16x8_t x1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(next + index)));

            a = nn_neon_mac8_centered(a, x0, w);
            b = nn_neon_mac8_centered(b, x1, w);
        }

        first = nn_neon_sum_i32x4(a);
        second = nn_neon_sum_i32x4(b);
#elif NN_HAS_ARM_DSP
        for (; width - index >= 4u; index += 4u) {
            const uint32_t w = nn_read_u32(weight + index);
            const uint32_t even = nn_arm_sxtb16(w);
            const uint32_t odd = nn_projection_odd_weight(w);
            const uint32_t x0 = nn_read_u32(input + index);
            const uint32_t x1 = nn_read_u32(next + index);

            first = nn_arm_smlad(nn_arm_uxtb16(x0), even, first);
            first = nn_arm_smlad(nn_projection_odd_input(x0), odd, first);
            second = nn_arm_smlad(nn_arm_uxtb16(x1), even, second);
            second = nn_arm_smlad(nn_projection_odd_input(x1), odd, second);
        }
#elif NN_HAS_AVX2
        __m256i a = _mm256_setzero_si256();
        __m256i b = a;

        for (; width - index >= 16u; index += 16u) {
            const __m256i w = nn_avx2_load_s8x16(weight + index);
            const __m256i x0 = nn_avx2_load_u8x16(input + index);
            const __m256i x1 = nn_avx2_load_u8x16(next + index);

            a = _mm256_add_epi32(a, _mm256_madd_epi16(x0, w));
            b = _mm256_add_epi32(b, _mm256_madd_epi16(x1, w));
        }

        first = nn_sum_i32x8(a);
        second = nn_sum_i32x8(b);
#endif /* NN_HAS_NEON */

        for (; index < width; index++) {
            const int32_t w = weight[index];

            first += w * (int32_t)input[index];
            second += w * (int32_t)next[index];
        }

        scratch[row] = first;
        scratch[rows + row] = second;
    }
}

/**
 * @brief 偶数帧准备两帧投影，奇数帧取回后一帧的结果。
 *
 * 帧号从 0 开始。偶数帧计算并保存两帧投影，下一帧直接读取后一组结果。
 * 工作区未提供或末帧落单时返回 NULL，由调用方直接计算当前帧的点积。
 * @param[in] input 当前帧的首地址。
 * @param[in] plan 可选的双帧暂存方案。
 * @param[in] frame 从零开始的帧号。
 * @param[in] frames 序列总帧数。
 * @return 当前帧的点积行，未启用暂存或最后一帧落单时为 NULL。
 */
static inline const int32_t *nn_frame_projection(const uint8_t *input,
                                                 const nn_input_projection_t *plan, uint32_t frame,
                                                 uint32_t frames)
{
    if (plan->scratch == NULL) {
        return NULL;
    }

    if ((frame & 1u) != 0u) {
        return plan->scratch + plan->rows;
    }

    if (frames - frame < 2u) {
        return NULL;
    }

    nn_project_input_pair(input, plan);

    return plan->scratch;
}

#endif /* AI_BASEON_C_NN_RECURRENT_PROJECTION_H_ */
