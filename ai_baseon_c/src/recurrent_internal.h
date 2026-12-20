/**
 * @file recurrent_internal.h
 * @brief RNN 和 LSTM 共用的状态管理、参数检查、量化及分类计算。
 *
 * 每个时间步先用 nn_recurrent_frame 读取输入和前一行，再由各自的单元更新状态。
 * 整行计算成功后，nn_recurrent_store_hidden 同时写入隐藏码、步长与零点。
 * 只有输入矩阵可以提前投影。反馈矩阵必须等上一行及其量化参数就绪。
 */

#ifndef AI_BASEON_C_SRC_RECURRENT_INTERNAL_H_
#define AI_BASEON_C_SRC_RECURRENT_INTERNAL_H_

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "kernels/nn_affine_u8.h"
#include "kernels/nn_recurrent_projection.h"
#include "quantization.h"

/* 行号由帧号与掩码按位与得到。全序列保留全部行，浮点分类交替使用两行。
 * INT8 分类在读完上一行后才写回量化结果，因此只需一行量化状态。 */
#define NN_HISTORY_ALL UINT32_MAX
#define NN_HISTORY_TWO 1u
#define NN_HISTORY_ONE 0u

typedef struct nn_sequence_fp32 {
    const float *input;
    uint32_t frames;
    uint32_t row_mask;
    float *hidden;
    float *logits;
} nn_sequence_fp32_t;

typedef struct nn_sequence_int8 {
    const uint8_t *input;
    uint32_t frames;
    float input_scale;
    int input_zero_point;
    uint32_t row_mask;
    uint8_t *hidden;
    float *scales;
    int *zero_points;
    float *work;
    int32_t *projection;
    float *logits;
} nn_sequence_int8_t;

/* projection 指向本帧预先算好的输入点积，每个权重行对应一个结果。
 * 为 NULL 时直接用 input 计算。首帧用 previous 为 NULL 表示初始状态全零。 */
typedef struct nn_frame_int8 {
    const uint8_t *input;
    const uint8_t *previous;
    const int32_t *projection;
    float input_scale;
    float previous_scale;
    int input_zero_point;
    int previous_zero_point;
} nn_frame_int8_t;

typedef struct nn_hidden_range {
    float minimum;
    float maximum;
} nn_hidden_range_t;

/* 四行共享同一个输入值，行内仍按原顺序累加，避免改变浮点舍入。
 * RNN 的相邻指针相隔一行，LSTM 的相邻指针相隔一个门的整块权重。 */
static inline void nn_recurrent_accumulate4_fp32(const float *input, uint32_t width,
                                                 const float *weights, size_t stride, float sums[4])
{
    const float *row1 = weights + stride;
    const float *row2 = row1 + stride;
    const float *row3 = row2 + stride;
    float sum0 = sums[0];
    float sum1 = sums[1];
    float sum2 = sums[2];
    float sum3 = sums[3];

    for (uint32_t i = 0; i < width; i++) {
        const float value = input[i];

        sum0 += weights[i] * value;
        sum1 += row1[i] * value;
        sum2 += row2[i] * value;
        sum3 += row3[i] * value;
    }

    sums[0] = sum0;
    sums[1] = sum1;
    sums[2] = sum2;
    sums[3] = sum3;
}

static inline nn_frame_int8_t nn_recurrent_frame(const nn_sequence_int8_t *seq,
                                                 const nn_input_projection_t *plan, uint32_t step,
                                                 uint32_t hidden_size)
{
    /* 首帧没有上一行。此时无符号减法虽会回绕，下面的条件表达式不会访问该行。 */
    const uint32_t previous_row = (step - 1u) & seq->row_mask;
    const uint8_t *input = seq->input + (size_t)step * plan->width;

    return (nn_frame_int8_t){
        .input = input,
        .projection = nn_frame_projection(input, plan, step, seq->frames),
        .previous = step ? seq->hidden + (size_t)previous_row * hidden_size : NULL,
        .input_scale = seq->input_scale,
        .previous_scale = step ? seq->scales[previous_row] : 1.0f,
        .input_zero_point = seq->input_zero_point,
        .previous_zero_point = step ? seq->zero_points[previous_row] : 0,
    };
}

/* 整行隐藏状态共用同一组量化参数。进入下一帧前，将数据、步长和零点按同一行号保存。 */
static inline void nn_recurrent_store_hidden(const float *values, uint32_t size,
                                             nn_hidden_range_t range, uint32_t row,
                                             const nn_sequence_int8_t *seq)
{
    float scale;
    int32_t zero_point;

    nn_recurrent_quant_params(range.minimum, range.maximum, &scale, &zero_point);
    nn_quantize_u8_row(values, size, scale, zero_point, seq->hidden + (size_t)row * size);
    seq->scales[row] = scale;
    seq->zero_points[row] = zero_point;
}

/* 分类始终使用最后一个有效隐藏行及对应的量化参数，兼容单行复用和完整序列。 */
static inline int32_t nn_recurrent_classify_int8(const nn_sequence_int8_t *seq,
                                                 const nn_affine_s8_t *head)
{
    const uint32_t last = (seq->frames - 1u) & seq->row_mask;
    const nn_vector_u8_t input = {seq->hidden + (size_t)last * head->width, seq->scales[last],
                                  seq->zero_points[last]};

    return nn_affine_u8_run(&input, head, seq->logits);
}

/* 先扩展到 64 位再乘，两个 32 位无符号维度的乘积不会溢出。 */
static inline bool nn_recurrent_matrix_fits(uint32_t rows, uint32_t columns, uint64_t limit)
{
    return (uint64_t)rows * columns <= limit;
}

static inline bool nn_recurrent_shape_is_valid(uint32_t input_size, uint32_t hidden_size,
                                               uint32_t frames, uint32_t classes,
                                               bool has_four_gates)
{
    /* 先把最大字节偏移换算为元素个数。每个隐藏单元在 RNN 中占一行权重，
     * 在 LSTM 中占四行，因此检查权重矩阵时要相应缩小上限。 */
    const uint64_t limit = (uint64_t)PTRDIFF_MAX / sizeof(float);
    const uint64_t weight_limit = has_four_gates ? limit / 4u : limit;

    return input_size != 0u && hidden_size != 0u && frames != 0u
           && nn_recurrent_matrix_fits(input_size, frames, limit)
           && nn_recurrent_matrix_fits(hidden_size, frames, limit)
           && nn_recurrent_matrix_fits(hidden_size, input_size, weight_limit)
           && nn_recurrent_matrix_fits(hidden_size, hidden_size, weight_limit)
           && nn_recurrent_matrix_fits(hidden_size, classes, limit);
}

/* 转换器提供每行权重和。入口已限制 width，这里只核对可能的取值范围，避免重读权重。
 * LSTM 的两个矩阵共用合并后的偏置，第二次检查时可以将 bias 设为 NULL。 */
static inline bool nn_recurrent_rows_are_valid(const float *scales, const float *bias,
                                               const int32_t *sums, uint32_t rows, uint32_t width)
{
    const int32_t min_sum = INT8_MIN * (int32_t)width;
    const int32_t max_sum = INT8_MAX * (int32_t)width;

    for (uint32_t row = 0; row < rows; row++) {
        if (!isfinite(scales[row]) || scales[row] <= 0.0f || (bias != NULL && !isfinite(bias[row]))
            || (sums != NULL && (sums[row] < min_sum || sums[row] > max_sum))) {
            return false;
        }
    }

    return true;
}

static inline bool nn_recurrent_track_hidden(float value, nn_hidden_range_t *range)
{
    /* NaN 与下界比较时，< 和 >= 都为假。借此在统计极值的同一遍扫描中拒绝 NaN。 */
    if (value < range->minimum) {
        range->minimum = value;
    } else if (!(value >= range->minimum)) {
        return false;
    }

    if (value > range->maximum) {
        range->maximum = value;
    }

    return true;
}

typedef struct nn_recurrent_head {
    const float *weights;
    const float *bias;
    uint32_t classes;
} nn_recurrent_head_t;

/* 分类得分从偏置开始逐项累加。调整加法顺序可能改变单精度舍入结果。 */
static inline int32_t nn_recurrent_classify_fp32(const float *hidden, uint32_t width,
                                                 const nn_recurrent_head_t *head, float *logits)
{
    for (uint32_t row = 0; row < head->classes; row++) {
        const float *weights = head->weights + (size_t)row * width;
        float score = head->bias[row];

        for (uint32_t col = 0; col < width; col++) {
            score += weights[col] * hidden[col];
        }

        if (!isfinite(score)) {
            return CNN_DATA_EXCEPTION;
        }

        logits[row] = score;
    }

    return CNN_NORMAL;
}

#endif
