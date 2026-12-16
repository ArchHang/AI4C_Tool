/**
 * @file nn_affine_u8.h
 * @brief CNN、RNN 和 LSTM 共用的无符号激活、逐行有符号权重投影。
 */

#ifndef AI_BASEON_C_NN_AFFINE_U8_H_
#define AI_BASEON_C_NN_AFFINE_U8_H_

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "../../include/ai_baseon_c/nn_status.h"
#include "../quantization.h"
#include "nn_dot.h"

typedef struct nn_affine_s8 {
    uint32_t width;
    uint32_t rows;
    const int8_t *weights;
    const float *scales;
    const float *bias;
} nn_affine_s8_t;

typedef struct nn_vector_u8 {
    const uint8_t *data;
    float scale;
    int32_t zero_point;
} nn_vector_u8_t;

/* 输入与输出由调用方提供，元素数分别为 width 和 rows，二者不得重叠。
 * 保留公开全连接接口的行长和字节偏移上限，避免循环分类头绕过检查。 */
static inline int32_t nn_affine_u8_run(const nn_vector_u8_t *input, const nn_affine_s8_t *head,
                                       float *output)
{
    if (input == NULL || input->data == NULL || head == NULL || head->weights == NULL
        || head->scales == NULL || head->bias == NULL || output == NULL) {
        return CNN_POINTER_NULL;
    }

    if (!nn_quant_metadata_is_valid(input->scale, input->zero_point)
        || head->width == 0u || head->width > NN_MAX_MACS || head->rows == 0u
        || head->rows > (uint32_t)INT32_MAX / sizeof(float)
        || head->rows > (uint32_t)INT32_MAX / head->width) {
        return CNN_DATA_EXCEPTION;
    }

    /* 先检查所有行的量化参数。即使两个量化步长分别有限，乘积仍可能溢出。 */
    for (uint32_t row = 0; row < head->rows; row++) {
        if (!isfinite(head->scales[row]) || head->scales[row] <= 0.0f
            || !isfinite(head->scales[row] * input->scale) || !isfinite(head->bias[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    /* 同一输入同时供四行点积使用。较长向量可交给平台内核一起处理零点修正。 */
    uint32_t row = 0;

    for (; head->rows - row >= 4u; row += 4u) {
        const int8_t *weights = head->weights + (size_t)row * head->width;
        const int8_t *const weight_rows[4] = {weights, weights + head->width,
                                              weights + (size_t)2 * head->width,
                                              weights + (size_t)3 * head->width};
        int32_t sums[4];

#if NN_HAS_VECTOR_DOT
        if (head->width >= 64u) {
            nn_dot4_u8_s8_centered(input->data, weight_rows, head->width,
                                   input->zero_point, sums);
        } else
#endif
        {
            sums[0] = 0;
            sums[1] = 0;
            sums[2] = 0;
            sums[3] = 0;

            if (input->zero_point == 0) {
                nn_dot4_u8_s8(input->data, weight_rows, head->width, sums);
            } else {
                for (uint32_t index = 0; index < head->width; index++) {
                    const int32_t value = (int32_t)input->data[index] - input->zero_point;

                    sums[0] += value * (int32_t)weights[index];
                    sums[1] += value * (int32_t)weights[head->width + index];
                    sums[2] += value * (int32_t)weights[(size_t)2 * head->width + index];
                    sums[3] += value * (int32_t)weights[(size_t)3 * head->width + index];
                }
            }
        }

        /* 点积始终在整数域完成。每行只做一次浮点缩放，再加上实数偏置。 */
        for (uint32_t lane = 0; lane < 4u; lane++) {
            output[row + lane] = (float)sums[lane] * (head->scales[row + lane] * input->scale)
                                 + head->bias[row + lane];
            if (!isfinite(output[row + lane])) {
                return CNN_DATA_EXCEPTION;
            }
        }
    }

    /* 剩余行单独计算。向量路径用 sum(x*w) - zp*sum(w) 实现与逐项减零点相同的结果。 */
    for (; row < head->rows; row++) {
        const int8_t *weights = head->weights + (size_t)row * head->width;
        int32_t sum = 0;

#if NN_HAS_VECTOR_DOT
        if (head->width >= 64u) {
            sum = nn_dot_u8_s8(input->data, weights, head->width);
            sum -= nn_dot_correction(weights, head->width, input->zero_point);
        } else
#endif
        {
            for (uint32_t index = 0; index < head->width; index++) {
                const int32_t value = (int32_t)input->data[index] - input->zero_point;

                sum += (int32_t)weights[index] * value;
            }
        }

        output[row] = (float)sum * (head->scales[row] * input->scale) + head->bias[row];
        if (!isfinite(output[row])) {
            return CNN_DATA_EXCEPTION;
        }
    }

    return CNN_NORMAL;
}

#endif
