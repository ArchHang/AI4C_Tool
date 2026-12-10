/** @file guest_model.c
 *  @brief Run a complete exported model and stream exact binary32 scores to the host.
 */

#include <float.h>
#include <stdint.h>
#include <string.h>

#include "model.h"
#include "case_inputs.h"
#ifndef CASE_STANDALONE_GRAPH
#include "nn_platform.h"
#endif

/* Each target supplies a serial or semihosted console. */
extern void qemu_write(const char *text);

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 && FLT_MANT_DIG == 24
                   && FLT_MAX_EXP == 128,
               "binary32 output required");

#define CASE_GUARD UINT32_C(0xa5c33c5a)

static struct {
    uint32_t before;
    ai_model_workspace_t workspace;
    uint32_t after;
} guarded_workspace = {.before = CASE_GUARD, .after = CASE_GUARD};

static float input_values[AI_MODEL_INPUT_ELEMENTS];
static float logits[AI_MODEL_OUTPUT_ELEMENTS];
static float quantized_logits[AI_MODEL_OUTPUT_ELEMENTS];

static void write_hex(uint32_t word)
{
    static const char digits[] = "0123456789abcdef";
    char text[10] = " 00000000";

    for (size_t i = 8u; i > 0u; i--) {
        text[i] = digits[word & 15u];
        word >>= 4u;
    }

    qemu_write(text);
}

static void write_logits(const char *precision, uint32_t frame)
{
    qemu_write(precision);
    write_hex(frame);

    for (size_t i = 0; i < AI_MODEL_OUTPUT_ELEMENTS; i++) {
        uint32_t bits = 0u;

        memcpy(&bits, &logits[i], sizeof(bits));
        write_hex(bits);
    }

    qemu_write("\n");
}

static int32_t run_frame(uint32_t frame)
{
    const uint8_t *input = case_inputs[frame];
    ai_model_workspace_t *workspace = &guarded_workspace.workspace;

    for (size_t i = 0; i < AI_MODEL_INPUT_ELEMENTS; i++) {
#ifdef CASE_STANDALONE_GRAPH
        /* The graph byte entry decodes with a float32 multiply by the declared scale. */
        input_values[i] = ((float)input[i] - CASE_INPUT_ZERO_POINT) * CASE_INPUT_SCALE;
#else
        input_values[i] = (float)input[i] / 255.0f;
#endif
    }

    if (ai_model_run_fp32(input_values, AI_MODEL_INPUT_ELEMENTS, logits, AI_MODEL_OUTPUT_ELEMENTS,
                          workspace)
        != 0) {
        return 1;
    }

    write_logits("FP32", frame);
    if (ai_model_run_int8(input, AI_MODEL_INPUT_ELEMENTS, logits, AI_MODEL_OUTPUT_ELEMENTS,
                          workspace)
        != 0) {
        return 2;
    }

    write_logits("INT8", frame);
    if (ai_model_run_quantized(input_values, AI_MODEL_INPUT_ELEMENTS, quantized_logits,
                               AI_MODEL_OUTPUT_ELEMENTS, workspace)
            != 0
        || memcmp(quantized_logits, logits, sizeof(logits)) != 0) {
        return 3;
    }

    return 0;
}

/** @brief Run all verification frames on an initialized target.
 *  @return Zero after completing the entire transcript, or a nonzero diagnostic code.
 */
int run_models(void)
{
    ai_model_workspace_t *workspace = &guarded_workspace.workspace;
    const size_t alignment = ai_model_workspace_alignment();

    if (ai_model_workspace_size() != sizeof(*workspace) || alignment == 0u
        || (uintptr_t)workspace % alignment != 0u
        || ai_model_init(workspace, sizeof(*workspace) - 1u) == 0
        || ai_model_init(workspace, sizeof(*workspace)) != 0
        || ai_model_run_int8(case_inputs[0], AI_MODEL_INPUT_ELEMENTS - 1u, logits,
                             AI_MODEL_OUTPUT_ELEMENTS, workspace)
               == 0
        || ai_model_run_fp32(input_values, AI_MODEL_INPUT_ELEMENTS, logits,
                             AI_MODEL_OUTPUT_ELEMENTS - 1u, workspace)
               == 0) {
        qemu_write("FAIL workspace or length check\n");
        return 1;
    }

    qemu_write("BEGIN");

#ifdef CASE_STANDALONE_GRAPH
    /* Standalone exports embed only scalar C; there is no runtime backend selector. */
    write_hex(1u);
#else
    write_hex((uint32_t)nn_get_backend());
#endif
    write_hex((uint32_t)sizeof(*workspace));
    write_hex((uint32_t)alignment);
    qemu_write("\n");

    for (uint32_t frame = 0; frame < CASE_FRAME_COUNT; frame++) {
        const int32_t status = run_frame(frame);

        if (status != 0 || guarded_workspace.before != CASE_GUARD
            || guarded_workspace.after != CASE_GUARD) {
            qemu_write("FAIL frame/status");
            write_hex(frame);
            write_hex((uint32_t)status);
            qemu_write("\n");
            return 2;
        }
    }

    qemu_write("END\n");

    return 0;
}
