/**
 * @file recurrent_internal.h
 * @brief Shared shape, quantization metadata and classifier checks for recurrent models.
 */
#ifndef AI_BASEON_C_SRC_RECURRENT_INTERNAL_H_
#define AI_BASEON_C_SRC_RECURRENT_INTERNAL_H_

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../include/ai_baseon_c/cnn.h"
#include "kernels/nn_recurrent_projection.h"
#include "quantization.h"

/* A full sequence uses all row-index bits. Compact FP32 needs the previous and
 * current rows. Compact INT8 reads its previous row before quantizing in place. */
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

/* The projection is either one row per output for this frame, or NULL to
 * compute the dot from input. The first frame has an implicit zero previous state. */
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

/* Accumulate four weight rows in parallel. Each row retains its original FP32
 * addition order. Stride is one row for RNN, one full gate matrix for LSTM. */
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

/* Both recurrence types must publish a complete hidden row before advancing. */
static inline void nn_recurrent_store_hidden(const float *values, uint32_t size,
                                             nn_hidden_range_t range, uint32_t row,
                                             const nn_sequence_int8_t *seq)
{
    float scale;
    int32_t zero_point;
    nn_recurrent_quant_params(range.minimum, range.maximum, &scale, &zero_point);
    quantize_u8(values, size, scale, zero_point, seq->hidden + (size_t)row * size);
    seq->scales[row] = scale;
    seq->zero_points[row] = zero_point;
}

/* Widen before multiplying: two uint32_t dimensions always fit into uint64_t. */
static inline bool nn_recurrent_matrix_fits(uint32_t rows, uint32_t columns, uint64_t limit)
{
    return (uint64_t)rows * columns <= limit;
}

/* RNN has one affine row per hidden unit, LSTM four. Both bounds are constants,
 * so the forward pass can validate indexing ranges without wide division. */
static inline bool nn_recurrent_shape_is_valid(uint32_t input_size, uint32_t hidden_size,
                                               uint32_t frames, uint32_t classes,
                                               bool has_four_gates)
{
    const uint64_t limit = (uint64_t)PTRDIFF_MAX / sizeof(float);
    const uint64_t weight_limit = has_four_gates ? limit / 4u : limit;

    return input_size != 0u && hidden_size != 0u && frames != 0u
           && nn_recurrent_matrix_fits(input_size, frames, limit)
           && nn_recurrent_matrix_fits(hidden_size, frames, limit)
           && nn_recurrent_matrix_fits(hidden_size, input_size, weight_limit)
           && nn_recurrent_matrix_fits(hidden_size, hidden_size, weight_limit)
           && nn_recurrent_matrix_fits(hidden_size, classes, limit);
}

/* width is already bounded by NN_MAX_MACS. This checks representability
 * without scanning weights. The exporter supplies the exact sum of each row.
 * The LSTM shares one bias across both matrices, so check it only once. */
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

/* Hidden activations are bounded by tanh. An unordered comparison rejects NaNs
 * in the same pass that collects the dynamic quantization range. */
static inline bool nn_recurrent_track_hidden(float value, nn_hidden_range_t *range)
{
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

/* Preserve the fp32 evaluation order used when training/exporting these heads. */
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
