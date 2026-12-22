/** @file profile.c
 *  @brief 同一固件包含原始导出包与插入分段计数的独立副本。两条路径逐位比对。
 */
#include "bench.h"
#include "model.h"
#include "samples.h"

enum {
    FRAMES = 360, SCORES = 10, PASSES = 4, SLOTS = 12, WHOLE = 10, EMPTY = 11,
    METRICS = EVENTS + 2, GUARD = 0x157093ca
};
typedef char capacity_check[(FRAMES * SCORES + PASSES * SLOTS * METRICS <= PAYLOAD_WORDS
                            && AI_MODEL_INPUT_ELEMENTS == 64 && AI_MODEL_OUTPUT_ELEMENTS == SCORES
                            && FRAMES == sizeof(samples) / sizeof(samples[0])) ? 1 : -1];

typedef struct {
    uint32_t head;
    ai_model_workspace_t workspace;
    uint32_t tail;
} guarded_t;

#ifdef BENCH_DDR
#define CONTEXT (*(guarded_t *)(uintptr_t)BENCH_DDR)
#else
static guarded_t context;
#define CONTEXT context
#endif

static uint32_t totals[SLOTS][METRICS];
static uint32_t started;
static unsigned stage;
static int invalid;

extern int32_t traced_ai_model_run(const float *, size_t, float *, size_t, ai_model_workspace_t *);

/* 聚合在计数窗口以外处理。出现计数溢出或无效编号时整轮作废。 */
static void finish_stage(void)
{
    uint32_t values[METRICS];

    sample_end(started, values);
    values[METRICS - 1] = 1;
    if (stage >= SLOTS) {
        invalid = 1;
        return;
    }

    for (unsigned i = 0; i < METRICS; ++i) {
        uint32_t *dst = &totals[stage][i];

        if (UINT32_MAX - *dst < values[i]) {
            invalid = 1;
            return;
        }

        *dst += values[i];
    }
}

static void begin_stage(unsigned next)
{
    stage = next;
    started = sample_begin();
}

unsigned bench_mark(unsigned next)
{
    const unsigned old = stage;

    finish_stage();
    begin_stage(next);

    return old;
}

static int check_frame(size_t frame, volatile uint32_t *dest, int store, int trace)
{
    float input[64], logits[SCORES];
    ai_model_workspace_t *w = &CONTEXT.workspace;
    int32_t status;

    for (size_t j = 0; j < 64; ++j) {
        input[j] = (float)samples[frame][j] * 0.0625f;
    }

    if (trace) {
        begin_stage(0);
        status = traced_ai_model_run(input, 64, logits, SCORES, w);
    } else {
        begin_stage(WHOLE);
        status = ai_model_run(input, 64, logits, SCORES, w);
    }

    finish_stage();
    if (status != 0 || invalid || CONTEXT.head != GUARD || CONTEXT.tail != GUARD) {
        return 0;
    }

    for (size_t j = 0; j < SCORES; ++j) {
        uint32_t bits;

        memcpy(&bits, logits + j, sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            return 0;
        }

        if (store) {
            dest[j] = bits;
        } else if (dest[j] != bits) {
            return 0;
        }
    }

    return 1;
}

uint32_t run_test(volatile uint32_t *report)
{
    volatile uint32_t *scores = report + REPORT_WORDS;
    volatile uint32_t *out = scores + FRAMES * SCORES;

    begin_report(report);
    select_events();
    CONTEXT.head = GUARD;
    CONTEXT.tail = GUARD;
    if (ai_model_init(&CONTEXT.workspace, sizeof(CONTEXT.workspace)) != 0) {
        return 1;
    }

    /* 两个版本分别预热。逐轮交换顺序，避免每张图交替执行两个代码副本。 */
    for (int pass = 0; pass < PASSES; ++pass) {
        memset(totals, 0, sizeof(totals));
        for (int run = 0; run < 2; ++run) {
            const int trace = run ^ (pass & 1);

            for (size_t j = 0; j < 16; ++j) {
                uint32_t scratch[SCORES];

                if (!check_frame(j, scratch, 1, trace)) {
                    return 2;
                }
            }

            if (trace) {
                memset(totals, 0, WHOLE * sizeof(totals[0]));
            } else {
                memset(totals[WHOLE], 0, sizeof(totals[WHOLE]));
            }

            for (size_t j = 0; j < FRAMES; ++j) {
                if (!check_frame(j, scores + j * SCORES, !pass && !trace, trace)) {
                    return 3;
                }
            }
        }

        for (size_t j = 0; j < FRAMES; ++j) {
            begin_stage(EMPTY);
            finish_stage();
        }

        for (size_t i = 0; i < SLOTS; ++i) {
            for (size_t k = 0; k < METRICS; ++k) {
                *out++ = totals[i][k];
            }
        }
    }

    report[21] = (uint32_t)(out - scores);

    return TEST_OK;
}
