/** @file edge_case.c
 *  @brief Exercise one unmodified converter export. The build assigns its entry a unique name.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "model.h"
#include "case_inputs.h"

#define EDGE_GUARD UINT32_C(0x4a3b6c2d)
#define EDGE_REPEATS 16u
#define EDGE_MODES 3u

extern uint32_t edge_ticks(void);
extern void edge_put(uint32_t value);

static struct {
    uint32_t before;
    ai_model_workspace_t value;
    uint32_t after;
} guarded;
static struct {
    uint32_t before;
    float values[AI_MODEL_OUTPUT_ELEMENTS];
    uint32_t after;
} output;
static float decoded[AI_MODEL_INPUT_ELEMENTS];
static float first[CASE_FRAME_COUNT][EDGE_MODES][AI_MODEL_OUTPUT_ELEMENTS];

/* A set bit records an invalid invocation that returned success. No undersized
 * allocation is accessed: this checks the size/count arguments of the public API. */
static uint32_t edge_rejection_mask(void)
{
    ai_model_workspace_t *workspace = &guarded.value;
    const size_t inputs = AI_MODEL_INPUT_ELEMENTS;
    const size_t capacity = AI_MODEL_OUTPUT_ELEMENTS;
    float *scores = output.values;
    uint32_t bad = 0u;

    bad |= (uint32_t)(ai_model_init(NULL, sizeof(*workspace)) == 0);
    bad |= (uint32_t)(ai_model_init(workspace, sizeof(*workspace) - 1u) == 0) << 1;
    bad |= (uint32_t)(ai_model_run_int8(NULL, inputs, scores, capacity, workspace) == 0) << 2;
    bad |=
        (uint32_t)(ai_model_run_int8(case_inputs[0], inputs - 1u, scores, capacity, workspace) == 0)
        << 3;
    bad |= (uint32_t)(ai_model_run_fp32(decoded, inputs + 1u, scores, capacity, workspace) == 0)
           << 4;
    bad |= (uint32_t)(ai_model_run_fp32(decoded, inputs, scores, capacity - 1u, workspace) == 0)
           << 5;
    bad |= (uint32_t)(ai_model_run_fp32(decoded, inputs, NULL, capacity, workspace) == 0) << 6;
    bad |= (uint32_t)(ai_model_run_quantized(decoded, inputs, scores, capacity, NULL) == 0) << 7;
    decoded[0] = NAN;
    bad |= (uint32_t)(ai_model_run_quantized(decoded, inputs, scores, capacity, workspace) == 0)
           << 8;
    decoded[0] = 0.0f;

    return bad;
}

/* Every call uses the same state buffer; each repetition must reproduce all
 * score bits after other frames, other precisions and the preceding bad calls. */
int EDGE_ENTRY(void)
{
    const size_t inputs = AI_MODEL_INPUT_ELEMENTS;
    const size_t outputs = AI_MODEL_OUTPUT_ELEMENTS;
    const size_t alignment = ai_model_workspace_alignment();
    uint32_t times[EDGE_MODES] = {0};

    guarded.before = guarded.after = output.before = output.after = EDGE_GUARD;
    if (ai_model_workspace_size() != sizeof(guarded.value) || alignment == 0u
        || (uintptr_t)&guarded.value % alignment != 0u
        || ai_model_init(&guarded.value, sizeof(guarded.value)) != 0) {
        return 1;
    }

    edge_put((uint32_t)sizeof(guarded.value));
    edge_put((uint32_t)alignment);

    for (uint32_t pass = 0; pass < EDGE_REPEATS; pass++) {
        uint32_t invalid = edge_rejection_mask();

        if (invalid != 0u) {
            edge_put(invalid);
            return 2;
        }

        for (uint32_t i = 0; i < CASE_FRAME_COUNT; i++) {
            const uint32_t frame = (i + pass) % CASE_FRAME_COUNT;
            const uint8_t *bytes = case_inputs[frame];

            for (size_t j = 0; j < inputs; j++) {
#ifdef CASE_STANDALONE_GRAPH
                decoded[j] = ((float)bytes[j] - CASE_INPUT_ZERO_POINT) * CASE_INPUT_SCALE;
#else
                decoded[j] = (float)bytes[j] / 255.0f;
#endif
            }

            for (uint32_t mode = 0; mode < EDGE_MODES; mode++) {
                uint32_t start = edge_ticks();
                int32_t status;

                if (mode == 0u) {
                    status =
                        ai_model_run_fp32(decoded, inputs, output.values, outputs, &guarded.value);
                } else if (mode == 1u) {
                    status =
                        ai_model_run_int8(bytes, inputs, output.values, outputs, &guarded.value);
                } else {
                    status = ai_model_run_quantized(decoded, inputs, output.values, outputs,
                                                    &guarded.value);
                }

                times[mode] += edge_ticks() - start;
                if (status != 0 || guarded.before != EDGE_GUARD || guarded.after != EDGE_GUARD
                    || output.before != EDGE_GUARD || output.after != EDGE_GUARD) {
                    return 3;
                }

                if (pass == 0u) {
                    (void)memcpy(first[frame][mode], output.values, sizeof(output.values));
                } else if (memcmp(first[frame][mode], output.values, sizeof(output.values)) != 0) {
                    return 4;
                }

                if (mode == 2u
                    && memcmp(first[frame][1], output.values, sizeof(output.values)) != 0) {
                    return 5;
                }
            }
        }
    }

    for (uint32_t mode = 0; mode < EDGE_MODES; mode++) {
        edge_put(times[mode]);
    }

    for (uint32_t frame = 0; frame < CASE_FRAME_COUNT; frame++) {
        for (uint32_t mode = 0; mode < 2u; mode++) {
            for (size_t j = 0; j < outputs; j++) {
                uint32_t bits;

                (void)memcpy(&bits, &first[frame][mode][j], sizeof(bits));
                edge_put(bits);
            }
        }
    }

    return 0;
}
