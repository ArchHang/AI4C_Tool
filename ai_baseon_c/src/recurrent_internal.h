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

/* A C comparison returns int (0 or 1). Widen before multiplying both uint32_t
 * dimensions so the result fits even for invalid shapes. */
static inline int nn_recurrent_matrix_fits(uint32_t rows, uint32_t columns, uint64_t limit)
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

#if defined(NN_INTERNAL_LSTM_SHAPE)
    /* All terms evaluate to 0 or 1. Combining them without short-circuiting
     * lets GCC's M4 DSP build retain inlining in the LSTM gate and dot loops. */
    return (input_size != 0u) & (hidden_size != 0u) & (frames != 0u)
        & nn_recurrent_matrix_fits(input_size, frames, limit)
        & nn_recurrent_matrix_fits(hidden_size, frames, limit)
        & nn_recurrent_matrix_fits(hidden_size, input_size, weight_limit)
        & nn_recurrent_matrix_fits(hidden_size, hidden_size, weight_limit)
        & nn_recurrent_matrix_fits(hidden_size, classes, limit);
#else
    return input_size != 0u && hidden_size != 0u && frames != 0u
        && nn_recurrent_matrix_fits(input_size, frames, limit)
        && nn_recurrent_matrix_fits(hidden_size, frames, limit)
        && nn_recurrent_matrix_fits(hidden_size, input_size, weight_limit)
        && nn_recurrent_matrix_fits(hidden_size, hidden_size, weight_limit)
        && nn_recurrent_matrix_fits(hidden_size, classes, limit);
#endif
}

/* width is already bounded by NN_MAX_MACS. This checks representability
 * without scanning weights. The exporter supplies the exact sum of each row.
 * The LSTM shares one bias across both matrices, so check it only once. */
static inline bool nn_recurrent_rows_are_valid(const float *scales, const float *bias,
                                              const int32_t *sums, uint32_t rows,
                                              uint32_t width)
{
    const int32_t min_sum = INT8_MIN * (int32_t)width;
    const int32_t max_sum = INT8_MAX * (int32_t)width;

    for (uint32_t row = 0; row < rows; row++) {
        if (!isfinite(scales[row]) || scales[row] <= 0.0f
            || (bias != NULL && !isfinite(bias[row]))
            || (sums != NULL && (sums[row] < min_sum || sums[row] > max_sum))) {
            return false;
        }
    }
    return true;
}

/* Hidden activations are bounded by tanh. An unordered comparison rejects NaNs
 * in the same pass that collects the dynamic quantization range. */
static inline bool nn_recurrent_track_hidden(float value, float *minimum, float *maximum)
{
    if (value < *minimum) {
        *minimum = value;
    } else if (!(value >= *minimum)) {
        return false;
    }
    if (value > *maximum) {
        *maximum = value;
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
