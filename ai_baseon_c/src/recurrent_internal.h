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

#include "../include/ai_baseon_c/nn_recurrent.h"
#include "kernels/nn_affine_u8.h"
#include "kernels/nn_recurrent_projection.h"
#include "quantization.h"

/* 行号由帧号与掩码按位与得到。全序列保留全部行，浮点分类交替使用两行。
 * INT8 分类在读完上一行后才写回量化结果，因此只需一行量化状态。 */
#define NN_HISTORY_ALL UINT32_MAX
#define NN_HISTORY_TWO 1u
#define NN_HISTORY_ONE 0u

/** @brief 浮点执行器使用行掩码选择完整历史或两行滚动缓冲。 */
typedef struct nn_sequence_fp32 {
    const float *input; /*!< 按帧连续的输入序列。 */
    uint32_t frames;    /*!< 有效帧数。 */
    uint32_t row_mask;  /*!< 帧号与此掩码按位与得到写入行号。 */
    float *hidden;      /*!< 调用方提供的隐藏状态矩阵。 */
    float *logits;      /*!< 可选的末帧分类输出。 */
} nn_sequence_fp32_t;

/** @brief 量化执行器的输入、历史缓冲和可选的两帧投影区。 */
typedef struct nn_sequence_int8 {
    const uint8_t *input; /*!< 按帧连续的输入码。 */
    uint32_t frames;      /*!< 有效帧数。 */
    float input_scale;    /*!< 整段输入共用的正步长。 */
    int input_zero_point; /*!< 输入零点，范围为 0 到 255。 */
    uint32_t row_mask;    /*!< 选择历史行或单行复用的掩码。 */
    uint8_t *hidden;      /*!< 逐行量化的隐藏值。 */
    float *scales;        /*!< 与隐藏行对应的步长。 */
    int *zero_points;     /*!< 与隐藏行对应的零点。 */
    float *work;          /*!< 更新隐藏值和细胞状态的浮点缓冲。 */
    int32_t *projection;  /*!< 可选的两帧输入点积，按帧连续。 */
    float *logits;        /*!< 可选的末帧分类分数。 */
} nn_sequence_int8_t;

/** @brief 一次递推需要的输入与上一帧状态，两者使用各自的量化参数。 */
typedef struct nn_frame_int8 {
    const uint8_t *input;      /*!< 本帧的输入码。 */
    const uint8_t *previous;   /*!< 上一帧隐藏码，首帧为 NULL，表示初始状态全零。 */
    const int32_t *projection; /*!< 本帧预计算的逐行点积，为 NULL 时由当前输入现算。 */
    float input_scale;         /*!< 本帧输入的量化步长。 */
    float previous_scale;      /*!< 上一帧隐藏值的量化步长。 */
    int input_zero_point;      /*!< 输入零点。 */
    int previous_zero_point;   /*!< 上一帧隐藏值的零点。 */
} nn_frame_int8_t;

/** @brief 逐单元更新的浮点隐藏值范围。 */
typedef struct nn_hidden_range {
    float minimum; /*!< 本帧下界。 */
    float maximum; /*!< 本帧上界。 */
} nn_hidden_range_t;

/** @brief 浮点分类头的只读参数。 */
typedef struct nn_recurrent_head {
    const float *weights; /*!< 按类别排列的权重行。 */
    const float *bias;    /*!< 每类一个偏置。 */
    uint32_t classes;     /*!< 输出类别数。 */
} nn_recurrent_head_t;

/**
 * @brief 检查一行量化隐藏值、浮点状态和可选双帧投影是否都能放入工作区。
 *
 * RNN 只保存隐藏值。LSTM 还需一行细胞状态，每帧投影有四组门。
 * 先除容量再比较隐藏宽度，避免在 32 位目标上计算 8 倍宽度时回绕。
 * @param[in] io 分类调用的缓冲区描述符。
 * @param[in] hidden_count 每帧隐藏单元数。
 * @param[in] has_four_gates LSTM 为 true，普通 RNN 为 false。
 * @return 工作区足够且投影指针与容量匹配时为真。
 */
static inline bool nn_recurrent_workspace_fits(const nn_recurrent_int8_io_t *io,
                                               uint32_t hidden_count, bool has_four_gates)
{
    const size_t state_rows = has_four_gates ? 2u : 1u;
    const size_t projection_rows = has_four_gates ? 8u : 2u;

    if (hidden_count > io->hidden_capacity || hidden_count > io->work_capacity / state_rows) {
        return false;
    }

    if (io->projection == NULL) {
        return io->projection_capacity == 0u;
    }

    return hidden_count <= io->projection_capacity / projection_rows;
}

/**
 * @brief 为末帧分类绑定单行滚动状态，按帧复用同一对量化参数。
 *
 * 序列只借用调用方的指针。步长和零点必须存活到本次序列执行结束。
 * @param[in] io 已检查容量的输入、工作区和分类输出。
 * @param[out] scale 保存最近一帧隐藏值步长的标量。
 * @param[out] zero_point 保存同一帧零点的标量，类型与公开历史缓冲一致。
 * @return 供 RNN 和 LSTM 执行器共用的序列视图。
 */
static inline nn_sequence_int8_t nn_recurrent_compact_sequence(const nn_recurrent_int8_io_t *io,
                                                               float *scale, int *zero_point)
{
    const nn_sequence_int8_t sequence = {
        .input = io->input,
        .frames = io->seq_len,
        .input_scale = io->input_scale,
        .input_zero_point = io->input_zero_point,
        .row_mask = NN_HISTORY_ONE,
        .hidden = io->hidden,
        .scales = scale,
        .zero_points = zero_point,
        .work = io->work,
        .projection = io->projection,
        .logits = io->logits,
    };

    return sequence;
}

/**
 * @brief 让四个权重行共享一帧输入，按列依次累加。
 *
 * 四行共享同一个输入值，行内仍按原顺序累加，避免改变浮点舍入。
 * RNN 的相邻指针相隔一行，LSTM 的相邻指针相隔一个门的整块权重。
 * @param[in] input 输入向量。
 * @param[in] width 每行参与点积的元素数。
 * @param[in] weights 首行权重。
 * @param[in] stride 相邻两行的起点间距，按元素计。
 * @param[in,out] sums 四个初值及累加结果。
 * @return 无。
 */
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

    for (uint32_t i = 0u; i < width; i++) {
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

/**
 * @brief 为当前时间步绑定输入、上一帧反馈与可选投影。
 * @param[in] sequence 完整序列和状态缓冲。
 * @param[in] plan 预投影方案及可写暂存区。
 * @param[in] step 从零开始的时间步。
 * @param[in] hidden_count 隐藏向量长度。
 * @return 当前时间步的只读视图。
 */
static inline nn_frame_int8_t nn_recurrent_frame(const nn_sequence_int8_t *sequence,
                                                 const nn_input_projection_t *plan, uint32_t step,
                                                 uint32_t hidden_count)
{
    /* 首帧没有上一行。此时无符号减法虽会回绕，下面的条件表达式不会访问该行。 */
    const uint32_t previous_row = (step - 1u) & sequence->row_mask;
    const uint8_t *input = sequence->input + (size_t)step * plan->width;

    return (nn_frame_int8_t){
        .input = input,
        .projection = nn_frame_projection(input, plan, step, sequence->frames),
        .previous = step ? sequence->hidden + (size_t)previous_row * hidden_count : NULL,
        .input_scale = sequence->input_scale,
        .previous_scale = step ? sequence->scales[previous_row] : 1.0f,
        .input_zero_point = sequence->input_zero_point,
        .previous_zero_point = step ? sequence->zero_points[previous_row] : 0,
    };
}

/**
 * @brief 将隐藏编码、步长与零点保存到同一行，供下一帧使用。
 *
 * 整行隐藏状态共用同一组量化参数。进入下一帧前，将数据、步长和零点按同一行号保存。
 * @param[in] values 当前浮点隐藏值。
 * @param[in] hidden_count 隐藏向量长度。
 * @param[in] range 该行的浮点范围。
 * @param[in] row 由行掩码得到的目标行。
 * @param[in] sequence 含可写编码和参数缓冲的序列。
 * @return 无。
 */
static inline void nn_recurrent_store_hidden(const float *values, uint32_t hidden_count,
                                             nn_hidden_range_t range, uint32_t row,
                                             const nn_sequence_int8_t *sequence)
{
    float scale;
    int32_t zero_point;

    nn_recurrent_quant_params(range.minimum, range.maximum, &scale, &zero_point);
    nn_quantize_u8_row(values, hidden_count, scale, zero_point,
                       sequence->hidden + (size_t)row * hidden_count);
    sequence->scales[row] = scale;
    sequence->zero_points[row] = zero_point;
}

/**
 * @brief 从最后一行读取隐藏码及其步长和零点，计算浮点分类分数。
 *
 * 分类始终使用最后一个有效隐藏行及对应的量化参数，兼容单行复用和完整序列。
 * @param[in] sequence 包含完整状态及分类输出区的序列。
 * @param[in] head 量化分类权重与偏置。
 * @return 分类投影的状态码。
 */
static inline int32_t nn_recurrent_classify_int8(const nn_sequence_int8_t *sequence,
                                                 const nn_affine_s8_t *head)
{
    const uint32_t last = (sequence->frames - 1u) & sequence->row_mask;
    const nn_vector_u8_t input = {sequence->hidden + (size_t)last * head->width,
                                  sequence->scales[last], sequence->zero_points[last]};

    return nn_affine_u8_run(&input, head, sequence->logits);
}

/**
 * @brief 在宽整数中检查矩阵元素总数，避免窄位乘法回绕。
 *
 * 先扩展到 64 位再乘，两个 32 位无符号维度的乘积不会溢出。
 * @param[in] rows 矩阵行数。
 * @param[in] columns 每行元素数。
 * @param[in] limit 最多可容纳的元素数。
 * @return 矩阵大小不超过给定容量时为真。
 */
static inline bool nn_recurrent_matrix_fits(uint32_t rows, uint32_t columns, uint64_t limit)
{
    return (uint64_t)rows * columns <= limit;
}

/**
 * @brief 在访问权重和状态前检查所有序列维度及乘积上限。
 * @param[in] input_count 每帧输入宽度。
 * @param[in] hidden_count 隐藏单元数。
 * @param[in] frames 输入帧数。
 * @param[in] classes 分类数，无分类头时为零。
 * @param[in] has_four_gates 是否为每个单元包含四门的 LSTM。
 * @return 维度及索引范围安全时为真。
 */
static inline bool nn_recurrent_shape_is_valid(uint32_t input_count, uint32_t hidden_count,
                                               uint32_t frames, uint32_t classes,
                                               bool has_four_gates)
{
    /* 先把最大字节偏移换算为元素个数。每个隐藏单元在 RNN 中占一行权重，
     * 在 LSTM 中占四行，因此检查权重矩阵时要相应缩小上限。 */
    const uint64_t limit = (uint64_t)PTRDIFF_MAX / sizeof(float);
    const uint64_t weight_limit = has_four_gates ? limit / 4u : limit;

    return input_count != 0u && hidden_count != 0u && frames != 0u
           && nn_recurrent_matrix_fits(input_count, frames, limit)
           && nn_recurrent_matrix_fits(hidden_count, frames, limit)
           && nn_recurrent_matrix_fits(hidden_count, input_count, weight_limit)
           && nn_recurrent_matrix_fits(hidden_count, hidden_count, weight_limit)
           && nn_recurrent_matrix_fits(hidden_count, classes, limit);
}

/**
 * @brief 逐行检查量化步长、偏置及预计算权重和的范围。
 *
 * 转换器提供每行权重和。入口已限制 width，这里只核对可能的取值范围，避免重读权重。
 * LSTM 的两个矩阵共用合并后的偏置，第二次检查时可以将 bias 设为 NULL。
 * @param[in] scales 逐行步长。
 * @param[in] bias 逐行偏置。
 * @param[in] sums 行和数组。
 * @param[in] rows 需要检查的行数。
 * @param[in] width 每行权重个数。
 * @return 所有行的参数均有效时为真。
 */
static inline bool nn_recurrent_rows_are_valid(const float *scales, const float *bias,
                                               const int32_t *sums, uint32_t rows, uint32_t width)
{
    const int32_t min_sum = INT8_MIN * (int32_t)width;
    const int32_t max_sum = INT8_MAX * (int32_t)width;

    for (uint32_t row = 0u; row < rows; row++) {
        if (!isfinite(scales[row]) || scales[row] <= 0.0f || (bias != NULL && !isfinite(bias[row]))
            || (sums != NULL && (sums[row] < min_sum || sums[row] > max_sum))) {
            return false;
        }
    }

    return true;
}

/**
 * @brief 检查当前隐藏值的有限性并更新本帧极值。
 * @param[in] value 待保存的隐藏值。
 * @param[in,out] range 本帧的浮点上下界。
 * @return 隐藏值有限时为真。
 */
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

/**
 * @brief 将末帧隐藏向量投影到分类空间并检查结果。
 *
 * 分类得分从偏置开始逐项累加。调整加法顺序可能改变单精度舍入结果。
 * @param[in] hidden 末帧隐藏向量。
 * @param[in] width 隐藏向量长度。
 * @param[in] head 分类权重和偏置。
 * @param[out] logits 每个类别一个浮点分数。
 * @return 成功为 CNN_NORMAL，分数非有限时为 CNN_DATA_EXCEPTION。
 */
static inline int32_t nn_recurrent_classify_fp32(const float *hidden, uint32_t width,
                                                 const nn_recurrent_head_t *head, float *logits)
{
    for (uint32_t row = 0u; row < head->classes; row++) {
        const float *weights = head->weights + (size_t)row * width;
        float score = head->bias[row];

        for (uint32_t col = 0u; col < width; col++) {
            score += weights[col] * hidden[col];
        }

        if (!isfinite(score)) {
            return CNN_DATA_EXCEPTION;
        }

        logits[row] = score;
    }

    return CNN_NORMAL;
}

#endif /* AI_BASEON_C_SRC_RECURRENT_INTERNAL_H_ */
