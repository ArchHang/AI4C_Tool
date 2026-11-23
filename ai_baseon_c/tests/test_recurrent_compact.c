/** Regression for bounded recurrent workspaces, odd vector tails and input-frame pairs. */
#include "ai_baseon_c/cnn.h"
#include "ai_baseon_c/rnn.h"
#include "ai_baseon_c/lstm.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { INPUT = 67, HIDDEN = 17, FRAMES = 5, CLASSES = 3, ROWS = 4 * HIDDEN };
static int8_t ih[ROWS * INPUT], hh[ROWS * HIDDEN], head[CLASSES * HIDDEN];
static float fih[ROWS * INPUT], fhh[ROWS * HIDDEN], fhead[CLASSES * HIDDEN];
static int32_t sum_ih[ROWS], sum_hh[ROWS];
static float scales[ROWS], bias[ROWS];
static uint8_t x[FRAMES * INPUT];
static float xf[FRAMES * INPUT];

static void initialize(void)
{
    for (size_t j = 0; j < ROWS; j++) {
        scales[j] = (float)(j % 5 + 1) / 1024.0f;
        bias[j] = (float)((int)(j % 13) - 6) / 128.0f;
        for (size_t i = 0; i < INPUT; i++) {
            const size_t n = j * INPUT + i;
            ih[n] = (int8_t)((int)(n * 47 % 256) - 128);
            fih[n] = (float)ih[n] * scales[j];
            sum_ih[j] += ih[n];
        }
        for (size_t i = 0; i < HIDDEN; i++) {
            const size_t n = j * HIDDEN + i;
            hh[n] = (int8_t)((int)(n * 13 % 256) - 128);
            fhh[n] = (float)hh[n] * scales[j];
            sum_hh[j] += hh[n];
        }
    }
    memcpy(head, hh, sizeof(head));
    memcpy(fhead, fhh, sizeof(fhead));
    for (size_t i = 0; i < sizeof(x); i++) {
        x[i] = (uint8_t)(255u - i * 97u);
        xf[i] = ((float)x[i] - 251.0f) / 255.0f;
    }
}

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "Failed line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)

static int test_signed_row_sum_limits(void)
{
    const float scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float bias_zero[4] = {0};
    const uint8_t input = 128u;
    uint8_t hidden = 0u;
    float work[6];
    float hidden_scale;
    int hidden_zero_point;
    int8_t weights[4] = {INT8_MIN, INT8_MAX, 0, 0};
    int32_t sums[4] = {INT8_MIN, INT8_MAX, 0, 0};
    const rnn_int8_param_t rnn = {
        1u, 1u, weights, scale, sums, bias_zero, weights, scale, sums, bias_zero
    };
    const lstm_int8_param_t lstm = {
        1u, 1u, weights, scale, sums, weights, scale, sums, bias_zero
    };

    CHECK(rnn_forward_int8(&rnn, NULL, &input, 1u, 1.0f, 128, &hidden, &hidden_scale,
                           &hidden_zero_point, work, NULL) == CNN_NORMAL);
    CHECK(lstm_forward_int8(&lstm, NULL, &input, 1u, 1.0f, 128, work, &hidden,
                            &hidden_scale, &hidden_zero_point, NULL) == CNN_NORMAL);
    /* +128 is forbidden even though -128 is representable. Fail before writing state. */
    sums[0] = INT8_MAX + 1;
    hidden = 42u;
    CHECK(rnn_forward_int8(&rnn, NULL, &input, 1u, 1.0f, 128, &hidden, &hidden_scale,
                           &hidden_zero_point, work, NULL) == CNN_DATA_EXCEPTION);
    CHECK(hidden == 42u);
    CHECK(lstm_forward_int8(&lstm, NULL, &input, 1u, 1.0f, 128, work, &hidden,
                            &hidden_scale, &hidden_zero_point, NULL) == CNN_DATA_EXCEPTION);
    CHECK(hidden == 42u);
    return 0;
}

int main(void)
{
    const rnn_fp32_param_t rf = {INPUT, HIDDEN, fih, bias, fhh, bias};
    const rnn_out_fp32_t rfo = {HIDDEN, CLASSES, fhead, bias};
    const lstm_fp32_param_t lf = {INPUT, HIDDEN, fih, fhh, bias};
    const lstm_out_fp32_t lfo = {HIDDEN, CLASSES, fhead, bias};
    const rnn_int8_param_t rq = {
        INPUT, HIDDEN, ih, scales, sum_ih, bias, hh, scales, sum_hh, bias
    };
    const rnn_out_int8_t rqo = {HIDDEN, CLASSES, head, scales, bias};
    const lstm_int8_param_t lq = {INPUT, HIDDEN, ih, scales, sum_ih, hh, scales, sum_hh, bias};
    const lstm_out_int8_t lqo = {HIDDEN, CLASSES, head, scales, bias};
    uint8_t history_q[FRAMES * HIDDEN], hidden_q[HIDDEN];
    float history[FRAMES * HIDDEN], hidden[2 * HIDDEN], cell[HIDDEN], rolling_cell[HIDDEN];
    float full_work[LSTM_INT8_WORK_SIZE(HIDDEN)], compact_work[2 * HIDDEN], step_scales[FRAMES];
    int step_zp[FRAMES];
    int32_t projection[2 * ROWS + 1];
    float reference[CLASSES], logits[CLASSES];
    CHECK(test_signed_row_sum_limits() == 0);
    initialize();
    for (uint32_t t = 1; t <= FRAMES; t++) {
        const size_t capacity = t == 1 ? HIDDEN : 2 * HIDDEN;
        for (int lstm = 0; lstm <= 1; lstm++) {
            const size_t offset = (size_t)(t - 1) * HIDDEN;
            const size_t rolling = (size_t)((t - 1u) & 1u) * HIDDEN;
            if (lstm) {
                CHECK(lstm_forward_fp32(&lf, &lfo, xf, t, cell, history, reference) == CNN_NORMAL);
                CHECK(lstm_classify_fp32(&lf, &lfo, xf, t, rolling_cell, HIDDEN,
                                         hidden, capacity, logits) == CNN_NORMAL);
                CHECK(memcmp(cell, rolling_cell, sizeof(cell)) == 0);
            } else {
                CHECK(rnn_forward_fp32(&rf, &rfo, xf, t, history, reference) == CNN_NORMAL);
                CHECK(rnn_classify_fp32(&rf, &rfo, xf, t, hidden, capacity, logits) == CNN_NORMAL);
            }
            CHECK(memcmp(history + offset, hidden + rolling, sizeof(cell)) == 0);
            CHECK(memcmp(logits, reference, sizeof(logits)) == 0);
            if (lstm) {
                CHECK(lstm_forward_int8(&lq, &lqo, x, t, 1.f/255, 251, full_work, history_q,
                                        step_scales, step_zp, reference) == CNN_NORMAL);
            } else {
                CHECK(rnn_forward_int8(&rq, &rqo, x, t, 1.f/255, 251, history_q, step_scales,
                                       step_zp, full_work, reference) == CNN_NORMAL);
            }
            for (int pair = 0; pair <= 1; pair++) {
                const size_t count = pair ? (size_t)(lstm ? 8 : 2) * HIDDEN : 0;
                int32_t *scratch = pair ? projection : NULL;
                projection[count] = INT32_MAX;
                if (lstm) {
                    CHECK(lstm_classify_int8(&lq, &lqo, x, t, 1.f/255, 251, hidden_q, HIDDEN,
                              compact_work, 2 * HIDDEN, scratch, count, logits) == CNN_NORMAL);
                } else {
                    CHECK(rnn_classify_int8(&rq, &rqo, x, t, 1.f/255, 251, hidden_q, HIDDEN,
                              compact_work, HIDDEN, scratch, count, logits) == CNN_NORMAL);
                }
                CHECK(projection[count] == INT32_MAX);
                CHECK(memcmp(history_q + offset, hidden_q, HIDDEN) == 0);
                CHECK(memcmp(logits, reference, sizeof(logits)) == 0);
            }
        }
    }
    CHECK(lstm_classify_fp32(&lf, &lfo, xf, 3, cell, HIDDEN - 1, hidden, 2 * HIDDEN,
                             logits) == CNN_DATA_EXCEPTION);
    CHECK(rnn_classify_fp32(&rf, &rfo, xf, 3, hidden, 2 * HIDDEN - 1,
                            logits) == CNN_DATA_EXCEPTION);
    CHECK(lstm_classify_int8(&lq, &lqo, x, 3, 1.f/255, 251, hidden_q, HIDDEN, compact_work,
                             2 * HIDDEN - 1, NULL, 0, logits) == CNN_DATA_EXCEPTION);
    CHECK(rnn_classify_int8(&rq, &rqo, x, 3, 1.f/255, 251, hidden_q, HIDDEN - 1, compact_work,
                            HIDDEN, NULL, 0, logits) == CNN_DATA_EXCEPTION);
    CHECK(rnn_classify_int8(&rq, &rqo, x, 3, 1.f/255, 251, hidden_q, HIDDEN, compact_work,
                            HIDDEN, NULL, 1, logits) == CNN_DATA_EXCEPTION);
    CHECK(lstm_classify_int8(&lq, &lqo, x, 3, 1.f/255, 251, hidden_q, HIDDEN, compact_work,
                             2 * HIDDEN, projection, 2 * ROWS - 1, logits) == CNN_DATA_EXCEPTION);
    puts("Full and compact recurrent inference agree bit-for-bit.");
    return 0;
}
