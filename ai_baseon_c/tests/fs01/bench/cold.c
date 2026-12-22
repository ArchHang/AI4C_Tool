/** @file cold.c
 *  @brief 使用同一条整网执行路径，每帧只改变指定缓存行的初始状态。
 */
#include "bench.h"
#include "model.h"
#include "samples.h"

#ifdef BENCH_WEIGHT_MODE
enum { FRAMES = 360, OUTPUTS = 10, PASSES = 3, MODES = 2 };
#else
enum { FRAMES = 360, OUTPUTS = 10, PASSES = 6, MODES = 5 };
#endif
typedef char fits[(FRAMES * OUTPUTS + PASSES * MODES * (1 + EVENTS) <= PAYLOAD_WORDS
                   && AI_MODEL_INPUT_ELEMENTS == 64 && AI_MODEL_OUTPUT_ELEMENTS == OUTPUTS
                   && FRAMES == sizeof(samples) / sizeof(samples[0])) ? 1 : -1];

static ai_model_workspace_t workspace __attribute__((aligned(64)));
extern void cool_weights(void);

/* 权重所在的独立翻译单元也调用此函数，地址向下取整至缓存行首。 */
void cool_region(const void *ptr, size_t size)
{
    const uintptr_t end = (uintptr_t)ptr + size;
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63;

    while (p < end) {
        __asm__ volatile("dc civac, %0" : : "r"(p) : "memory");
        p += 64;
    }
}

static void cool(unsigned mode)
{
    if (mode & 1u) {
        cool_weights();
    }

    if (mode & 2u) {
        cool_region(&workspace, sizeof(workspace));
    }

    if (mode == 4) {
        __asm__ volatile("ic iallu" : : : "memory");
    }

    __asm__ volatile("dsb sy\nisb" : : : "memory");
}

static int frame(unsigned i, unsigned mode, uint32_t *totals, volatile uint32_t *ref, int store)
{
    float input[64], logits[OUTPUTS];
    uint32_t counters[1 + EVENTS];

    for (size_t k = 0; k < 64; ++k) {
        input[k] = (float)samples[i][k] * 0.0625f;
    }

    cool(mode);
    const uint32_t start = sample_begin();
    const int32_t status = ai_model_run(input, 64, logits, OUTPUTS, &workspace);

    sample_end(start, counters);
    if (status != 0) {
        return 0;
    }

    for (size_t k = 0; k < OUTPUTS; ++k) {
        uint32_t bits;

        memcpy(&bits, logits + k, sizeof(bits));
        if (store) {
            ref[k] = bits;
        } else if (ref[k] != bits) {
            return 0;
        }
    }

    for (size_t k = 0; k <= EVENTS; ++k) {
        if (UINT32_MAX - totals[k] < counters[k]) {
            return 0;
        }

        totals[k] += counters[k];
    }

    return 1;
}

uint32_t run_test(volatile uint32_t *report)
{
    volatile uint32_t *scores = report + REPORT_WORDS;
    volatile uint32_t *out = scores + FRAMES * OUTPUTS;

    begin_report(report);
    select_events();
    if (ai_model_init(&workspace, sizeof(workspace)) != 0) {
        return 1;
    }

    for (unsigned pass = 0; pass < PASSES; ++pass) {
        for (unsigned run = 0; run < MODES; ++run) {
            const unsigned mode = pass & 1u ? MODES - run - 1 : run;
            uint32_t totals[1 + EVENTS] = {0};

            for (unsigned i = 0; i < 16; ++i) {
                uint32_t tmp[OUTPUTS];

                if (!frame(i, mode, totals, tmp, 1)) {
                    return 2;
                }
            }

            memset(totals, 0, sizeof(totals));
            for (unsigned i = 0; i < FRAMES; ++i) {
                if (!frame(i, mode, totals, scores + i * OUTPUTS, !pass && !run)) {
                    return 3;
                }
            }

            for (size_t k = 0; k <= EVENTS; ++k) {
                out[(pass * MODES + mode) * (1 + EVENTS) + k] = totals[k];
            }
        }
    }

    report[21] = FRAMES * OUTPUTS + PASSES * MODES * (1 + EVENTS);

    return TEST_OK;
}
