/** @file measure.c
 *  @brief 固定输入的单图计时。记录完整输出，逐次比较并检查工作区两端。
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "model.h"

#define MEASURE_GUARD UINT32_C(0x335ac459)

extern const float sample[AI_MODEL_INPUT_ELEMENTS];
extern uint32_t edge_ticks(void);
extern void edge_put(uint32_t value);

static struct {
    uint32_t left;
    ai_model_workspace_t workspace;
    uint32_t right;
} guarded;

static struct {
    uint32_t left;
    float values[AI_MODEL_OUTPUT_ELEMENTS];
    uint32_t right;
} output;

static float reference[AI_MODEL_OUTPUT_ELEMENTS];

typedef int32_t (*model_run_t)(const float *, size_t, float *, size_t, ai_model_workspace_t *);

/** 预热一次。只将模型函数及两次取时的开销计入每个样本。 */
static int measure(model_run_t run)
{
    const size_t inputs = AI_MODEL_INPUT_ELEMENTS;
    const size_t outputs = AI_MODEL_OUTPUT_ELEMENTS;

    for (uint32_t pass = 0u; pass <= BENCH_REPEATS; pass++) {
        const uint32_t start = edge_ticks();
        const int32_t status = run(sample, inputs, output.values, outputs, &guarded.workspace);
        const uint32_t elapsed = edge_ticks() - start;

        if (status != 0 || elapsed == 0u || output.left != MEASURE_GUARD
            || output.right != MEASURE_GUARD || guarded.left != MEASURE_GUARD
            || guarded.right != MEASURE_GUARD) {
            return 2;
        }

        if (pass == 0u) {
            (void)memcpy(reference, output.values, sizeof(reference));
            continue;
        }

        if (memcmp(reference, output.values, sizeof(reference)) != 0) {
            return 3;
        }

        edge_put(elapsed);
    }

    for (size_t i = 0u; i < outputs; i++) {
        uint32_t bits;

        if (!isfinite(reference[i])) {
            return 4;
        }

        (void)memcpy(&bits, &reference[i], sizeof(bits));
        edge_put(bits);
    }

    return 0;
}

int EDGE_ENTRY(void)
{
    int status;

    guarded.left = guarded.right = MEASURE_GUARD;
    output.left = output.right = MEASURE_GUARD;

    if (ai_model_workspace_size() != sizeof(guarded.workspace)
        || ai_model_init(&guarded.workspace, sizeof(guarded.workspace)) != 0) {
        return 1;
    }

    edge_put((uint32_t)sizeof(guarded.workspace));
    status = measure(ai_model_run_fp32);
#if BENCH_BOTH
    if (status == 0) {
        status = measure(ai_model_run_quantized);
    }
#endif

    return status;
}
