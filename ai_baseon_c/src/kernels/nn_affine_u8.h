/**
 * @file nn_affine_u8.h
 * @brief CNN、RNN 和 LSTM 共用的无符号激活、逐行有符号权重投影。
 */

#ifndef AI_BASEON_C_NN_AFFINE_U8_H_
#define AI_BASEON_C_NN_AFFINE_U8_H_

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../../include/ai_baseon_c/nn_status.h"
#include "../quantization.h"
#include "nn_dot.h"

/** @brief 逐行量化的线性映射，供全连接和循环网络分类头共用。 */
typedef struct nn_affine_s8 {
    uint32_t width;        /*!< 每行的权重数。 */
    uint32_t rows;         /*!< 输出行数。 */
    const int8_t *weights; /*!< 连续的有符号字节权重。 */
    const float *scales;   /*!< 每行一个正的量化步长。 */
    const float *bias;     /*!< 每行一个浮点偏置。 */
} nn_affine_s8_t;

/** @brief 共享一组激活量化参数的连续输入向量。 */
typedef struct nn_vector_u8 {
    const uint8_t *data; /*!< 无符号字节编码首地址。 */
    float scale;         /*!< 每个编码间隔对应的实数增量。 */
    int32_t zero_point;  /*!< 实数零的编码，范围为 0 到 255。 */
} nn_vector_u8_t;

/* 需要修正零点且没有 Arm 双半字点积时，从该行长开始使用向量内核。 */
enum { NN_AFFINE_VECTOR_MIN_COUNT = 64u };

/**
 * @brief 检查投影参数和结果，拒绝无穷值与 NaN。
 *
 * Arm DSP 短行的乘加很快，逐行从浮点状态寄存器取回比较结果反而代价较高。
 * 已确认 binary32 布局时只检查指数域。用 memcpy 读取位模式，避免指针别名问题。
 * @param[in] value 待检查的单精度数。
 * @return 正负零、次正规数和正规数均返回真。
 */
static inline bool nn_affine_is_finite(float value)
{
#if NN_HAS_ARM_DSP && FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 \
    && defined(__SIZEOF_FLOAT__) && __SIZEOF_FLOAT__ == 4 && defined(__FLOAT_WORD_ORDER__) \
    && defined(__BYTE_ORDER__) && __FLOAT_WORD_ORDER__ == __BYTE_ORDER__
    const uint32_t exponent_mask = UINT32_C(0x7f800000);
    uint32_t bits;

    memcpy(&bits, &value, sizeof(bits));

    return (bits & exponent_mask) != exponent_mask;
#else
    return isfinite(value) != 0;
#endif /* NN_HAS_ARM_DSP */
}

/**
 * @brief 让四行权重共享一段输入，并按行长选择零点修正方式。
 * @param[in] input 当前量化向量。
 * @param[in] weights 连续四行的权重起点。
 * @param[in] width 每行权重个数，已按累加范围检查。
 * @param[out] sums 四行去除输入零点影响后的点积。
 * @return 无。
 */
static inline void nn_affine_dot_four(const nn_vector_u8_t *input, const int8_t *weights,
                                      uint32_t width, int32_t sums[4])
{
    const int8_t *const rows[4] = {weights, weights + width, weights + (size_t)2u * width,
                                   weights + (size_t)3u * width};

#if NN_HAS_VECTOR_DOT
    /* Arm DSP 让四行共享半字减法，减少短行标量循环的寄存器压力和栈读写。
     * 其他向量后端保留长行阈值。零点为零时，所有行长均可直接点积。 */
    if (NN_HAS_ARM_DSP || width >= NN_AFFINE_VECTOR_MIN_COUNT || input->zero_point == 0) {
        nn_dot4_u8_s8_centered(input->data, rows, width, input->zero_point, sums);
        return;
    }

#else
    if (input->zero_point == 0) {
        nn_dot4_u8_s8(input->data, rows, width, sums);
        return;
    }

#endif /* NN_HAS_VECTOR_DOT */
    /* 标量路径每个输入只扣一次零点，四个输出共用校正后的输入。 */
    sums[0] = 0;
    sums[1] = 0;
    sums[2] = 0;
    sums[3] = 0;

    for (uint32_t index = 0u; index < width; index++) {
        const int32_t value = (int32_t)input->data[index] - input->zero_point;

        sums[0] += value * (int32_t)rows[0][index];
        sums[1] += value * (int32_t)rows[1][index];
        sums[2] += value * (int32_t)rows[2][index];
        sums[3] += value * (int32_t)rows[3][index];
    }
}

/**
 * @brief 计算不足四行时的单行点积，按后端选择输入零点的修正方式。
 * @param[in] input 当前量化向量。
 * @param[in] weights 当前行的有符号字节权重。
 * @param[in] width 该行的元素数，已按累加范围检查。
 * @return 扣除输入零点影响的整数点积。
 */
static inline int32_t nn_affine_dot_one(const nn_vector_u8_t *input, const int8_t *weights,
                                        uint32_t width)
{
#if NN_HAS_ARM_DSP
    return nn_arm_dot_centered(input->data, weights, width, input->zero_point);
#else
    int32_t sum = 0;

#if NN_HAS_VECTOR_DOT
    if (width >= NN_AFFINE_VECTOR_MIN_COUNT) {
        sum = nn_dot_u8_s8(input->data, weights, width);

        return sum - nn_dot_correction(weights, width, input->zero_point);
    }

#endif /* NN_HAS_VECTOR_DOT */
    for (uint32_t index = 0u; index < width; index++) {
        const int32_t value = (int32_t)input->data[index] - input->zero_point;

        sum += (int32_t)weights[index] * value;
    }

    return sum;
#endif /* NN_HAS_ARM_DSP */
}

/**
 * @brief 将逐行量化的权重投影到浮点输出，按行校正输入零点。
 *
 * 输入与输出由调用方提供，元素数分别为 width 和 rows，二者不得重叠。
 * 保留公开全连接接口的行长和字节偏移上限，避免循环分类头绕过检查。
 * @param[in] input 共享步长的输入向量。
 * @param[in] head 权重、步长和偏置。
 * @param[out] output 每个输出行写入一个浮点值。
 * @return 成功为 CNN_NORMAL，否则返回指针或数据错误码。
 */
static inline int32_t nn_affine_u8_run(const nn_vector_u8_t *input, const nn_affine_s8_t *head,
                                       float *output)
{
    if (input == NULL || input->data == NULL || head == NULL || head->weights == NULL
        || head->scales == NULL || head->bias == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if (!nn_quant_metadata_is_valid(input->scale, input->zero_point) || head->width == 0u
        || head->width > NN_MAX_MACS || head->rows == 0u
        || head->rows > (uint32_t)INT32_MAX / sizeof(float)
        || head->rows > (uint32_t)INT32_MAX / head->width) {
        return CNN_DATA_EXCEPTION;
    }

    /* 先检查所有行的量化参数。即使两个量化步长分别有限，乘积仍可能溢出。 */
    for (uint32_t row = 0u; row < head->rows; row++) {
        if (!nn_affine_is_finite(head->scales[row]) || head->scales[row] <= 0.0f
            || !nn_affine_is_finite(head->scales[row] * input->scale)
            || !nn_affine_is_finite(head->bias[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    /* 先处理完整的四行分组，再单独处理余下的一至三行。 */
    uint32_t row = 0u;

    for (; head->rows - row >= 4u; row += 4u) {
        const int8_t *weights = head->weights + (size_t)row * head->width;
        int32_t sums[4];

        nn_affine_dot_four(input, weights, head->width, sums);

        /* 点积始终在整数域完成。每行只做一次浮点缩放，再加上实数偏置。 */
        for (uint32_t lane = 0u; lane < 4u; lane++) {
            output[row + lane] = (float)sums[lane] * (head->scales[row + lane] * input->scale)
                                 + head->bias[row + lane];

            if (!nn_affine_is_finite(output[row + lane])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    /* 剩余行按相同的缩放顺序写回，避免读到权重矩阵之外。 */
    for (; row < head->rows; row++) {
        const int8_t *weights = head->weights + (size_t)row * head->width;
        const int32_t sum = nn_affine_dot_one(input, weights, head->width);

        output[row] = (float)sum * (head->scales[row] * input->scale) + head->bias[row];

        if (!nn_affine_is_finite(output[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

#endif /* AI_BASEON_C_NN_AFFINE_U8_H_ */
