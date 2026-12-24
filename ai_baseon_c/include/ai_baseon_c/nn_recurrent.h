/**
 * @file nn_recurrent.h
 * @brief RNN 和 LSTM 末帧分类共用的输入、状态与输出缓冲区。
 *
 * 所有容量按对应指针的元素个数计。调用期间指针由调用方持有，须按元素类型
 * 对齐，使用中的输入、输出、工作区不得重叠；权重和描述符须独立于可写缓冲区。
 * 令 T 为 seq_len、I 为 input_size、H 为 hidden_size、C 为 num_classes。
 * 每次调用从零状态开始。遇到非有限中间结果时，已经写入的状态可能部分有效。
 */

#ifndef AI_BASEON_C_NN_RECURRENT_H_
#define AI_BASEON_C_NN_RECURRENT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/** @brief FP32 输入为行主序 [T][I]，输出 C 个未经 Softmax 归一化的分类分数。 */
typedef struct nn_recurrent_fp32_io {
    const float *input;     /*!< 输入序列，必填。 */
    size_t input_count;     /*!< input 可读的 float 个数，至少 T × I。 */
    uint32_t seq_len;       /*!< 时间步数，必须大于零。 */
    float *hidden;          /*!< 滚动状态；末帧从 ((T - 1) % 2) × H 处开始。 */
    size_t hidden_capacity; /*!< hidden 可写的 float 个数，至少 min(T, 2) × H。 */
    float *cell;            /*!< LSTM 最终细胞状态；RNN 忽略本字段，可传 NULL。 */
    size_t cell_capacity;   /*!< LSTM 至少 H 个 float；RNN 忽略本字段。 */
    float *logits;          /*!< 末帧分类分数，必填。 */
    size_t logits_capacity; /*!< logits 可写的 float 个数，至少 C。 */
} nn_recurrent_fp32_io_t;

/** @brief INT8 输入为逐张量量化的 [T][I]，每步动态量化隐藏状态，分类分数为 FP32。 */
typedef struct nn_recurrent_int8_io {
    const uint8_t *input;       /*!< 量化输入序列，必填。 */
    size_t input_count;         /*!< input 可读的 uint8_t 个数，至少 T × I。 */
    uint32_t seq_len;           /*!< 时间步数，必须大于零。 */
    float input_scale;          /*!< 输入量化步长，必须为有限正数。 */
    int32_t input_zero_point;   /*!< 输入零点，范围 [0,255]。 */
    uint8_t *hidden;            /*!< 末帧量化隐藏状态。 */
    size_t hidden_capacity;     /*!< hidden 至少 H 个 uint8_t。 */
    float *work;                /*!< RNN 存浮点隐藏状态。LSTM 还在其后保存细胞状态。 */
    size_t work_capacity;       /*!< work 可写的 float 个数，RNN 至少 H，LSTM 至少 2H。 */
    int32_t *projection;        /*!< 相邻两步的输入投影；传 NULL 时使用单步点积。 */
    size_t projection_capacity; /*!< 以 int32_t 计，RNN 至少 2H，LSTM 至少 8H。无缓冲区时填 0。 */
    float *logits;              /*!< 末帧分类分数，必填。 */
    size_t logits_capacity;     /*!< logits 可写的 float 个数，至少 C。 */
} nn_recurrent_int8_io_t;

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* AI_BASEON_C_NN_RECURRENT_H_ */
