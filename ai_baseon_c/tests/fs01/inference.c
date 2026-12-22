/**
 * @file inference.c
 * @brief PC 与 A35 共用的推理测试。计时只覆盖生成包的 ai_model_run。
 */
#include <math.h>
#include <string.h>
#include "measure.h"
#include "model.h"
#include "samples.h"

#ifdef HOST_CHECK
#include <stdio.h>
#endif

enum {
    INPUTS = AI_MODEL_INPUT_ELEMENTS,
    OUTPUTS = AI_MODEL_OUTPUT_ELEMENTS,
    FRAMES = sizeof(samples) / sizeof(samples[0]),
    SCORES = FRAMES * OUTPUTS,
    WARMUP = 16,
    GUARD = 0x5ace0247
};

typedef char check_size_t[(INPUTS == 64 && OUTPUTS == 10 && FRAMES == 360
                           && (REPORT_WORDS + SCORES + 3 * FRAMES) * 4 <= 20480) ? 1 : -1];

static struct {
    uint32_t head;
    ai_model_workspace_t model;
    uint32_t tail;
} context;

static struct {
    uint32_t head;
    float data[OUTPUTS];
    uint32_t tail;
} result;

static float input[INPUTS];

/* 返回值和写入范围同时检查，防止只返回错误但破坏上一次有效结果。 */
static int check_errors(void)
{
    ai_model_workspace_t *w = &context.model;
    float *out = result.data;
    const size_t bytes = sizeof(*w);

    if (ai_model_workspace_size() != bytes || !ai_model_workspace_alignment()
        || ai_model_init(NULL, bytes) != 8 || ai_model_init(w, bytes - 1) != 3
        || ai_model_init(w, bytes) != 0) {
        return 1;
    }

    memset(out, 0x55, sizeof(result.data));
    if (ai_model_run(NULL, INPUTS, out, OUTPUTS, w) != 8
        || ai_model_run(input, INPUTS, NULL, OUTPUTS, w) != 8
        || ai_model_run(input, INPUTS, out, OUTPUTS, NULL) != 8
        || ai_model_run(input, INPUTS - 1, out, OUTPUTS, w) != 3
        || ai_model_run(input, INPUTS + 1, out, OUTPUTS, w) != 3
        || ai_model_run(input, INPUTS, out, OUTPUTS - 1, w) != 3
        || ai_model_run(input, INPUTS, input, OUTPUTS, w) != 3
        || ai_model_run(input, INPUTS, (float *)(void *)w, OUTPUTS, w) != 3) {
        return 2;
    }

    const float invalid[] = {NAN, INFINITY, -INFINITY};

    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++) {
        input[INPUTS - 1] = invalid[i];
        if (ai_model_run(input, INPUTS, out, OUTPUTS, w) != 3) {
            return 3;
        }
    }

    input[INPUTS - 1] = 0.0f;
    for (size_t i = 0; i < sizeof(result.data); i++) {
        if (((const unsigned char *)out)[i] != 0x55) {
            return 4;
        }
    }

    return 0;
}

static void decode(size_t index)
{
    for (size_t i = 0; i < INPUTS; i++) {
        input[i] = (float)samples[index][i] * 0.0625f;
    }
}

static int guards_intact(void)
{
    return context.head == GUARD && context.tail == GUARD && result.head == GUARD
        && result.tail == GUARD;
}

#if QUANTIZED || defined(AI_MODEL_STREAM_FEATURES)
static int scores_differ(const float *scores, const volatile uint32_t *expected)
{
    for (size_t i = 0; i < OUTPUTS; i++) {
        uint32_t bits;

        memcpy(&bits, scores + i, sizeof(bits));
        if (bits != expected[i]) {
            return 1;
        }
    }

    return 0;
}
#endif

/* 原始像素为 0..16，除以 16 可精确表示。独立验证字节入口和分块入口。 */
static int check_other_entries(size_t frame, volatile uint32_t *report)
{
#if QUANTIZED || defined(AI_MODEL_STREAM_FEATURES)
    float out[OUTPUTS];

    decode(frame);
#if QUANTIZED
    if (ai_model_run_int8(samples[frame], INPUTS, out, OUTPUTS, &context.model) != 0) {
        return 1;
    }

    report[26] += scores_differ(out, report + REPORT_WORDS + frame * OUTPUTS);
#endif

#ifdef AI_MODEL_STREAM_FEATURES
#if QUANTIZED
#define ADVANCE ai_model_stream_run_quantized
#else
#define ADVANCE ai_model_stream_run_fp32
#endif
    static ai_model_stream_t stream;
    const size_t split = (1 + frame % 7) * AI_MODEL_STREAM_FEATURES;

    /* 中途插入长度错误的分块，后续有效分块必须能从原状态继续。 */
    if (ai_model_stream_reset(&stream, sizeof(stream)) != 0
        || ADVANCE(input, split, NULL, 0, &stream) != 0
        || ADVANCE(input + split, 1, out, OUTPUTS, &stream) != 3
        || ADVANCE(input + split, INPUTS - split, out, OUTPUTS, &stream) != 0) {
        return 2;
    }

    report[27] += scores_differ(out, report + REPORT_WORDS + frame * OUTPUTS);
#endif
#else
    (void)frame;
    (void)report;
#endif

    return 0;
}

/* 首轮保留完整分数，后续轮次反向、正向交替，逐位复核工作区复用。 */
static int measure(volatile uint32_t *report)
{
    const size_t passes = report[3];

    if (passes == 0 || passes > 3) {
        return 1;
    }

    for (size_t n = 0; n < WARMUP + FRAMES * passes; n++) {
        const size_t index = n < WARMUP ? n : n - WARMUP;
        const size_t pass = index / FRAMES;
        const size_t frame = pass % 2 ? FRAMES - 1 - index % FRAMES : index % FRAMES;
        const size_t offset = REPORT_WORDS + frame * OUTPUTS;

        decode(frame);
        const uint32_t begin = ticks();
        const int32_t status = ai_model_run(input, INPUTS, result.data, OUTPUTS, &context.model);
        const uint32_t elapsed = ticks() - begin;

        if (status != 0 || !guards_intact()) {
            return 2;
        }

        if (n < WARMUP) {
            continue;
        }

        for (size_t i = 0; i < OUTPUTS; i++) {
            uint32_t bits;

            memcpy(&bits, &result.data[i], sizeof(bits));
            if (!isfinite(result.data[i])) {
                return 3;
            }

            if (pass == 0) {
                report[offset + i] = bits;
            } else if (report[offset + i] != bits) {
                return 4;
            }
        }

        report[REPORT_WORDS + SCORES + pass * FRAMES + frame] = elapsed;
        report[23]++;
    }

    return 0;
}

uint32_t run_test(volatile uint32_t *report)
{
    identify(report);
    result.head = GUARD;
    result.tail = GUARD;
    context.head = GUARD;
    context.tail = GUARD;
    report[20] = FRAMES;
    report[21] = OUTPUTS;
    report[22] = sizeof(context.model);
    report[24] = ai_model_workspace_alignment();
    report[25] = (uint32_t)check_errors();
    if (report[25]) {
        return 0xb100u + report[25];
    }

    const int status = measure(report);

    if (status) {
        return 0xb200u + (uint32_t)status;
    }

    for (size_t frame = 0; frame < FRAMES; frame++) {
        if (check_other_entries(frame, report) || !guards_intact()) {
            return 0xb300u;
        }
    }

    return TEST_OK;
}

#ifdef HOST_CHECK
int main(int argc, char **argv)
{
    static uint32_t report[REPORT_WORDS + SCORES + 3 * FRAMES] = {[3] = 3};
    const uint32_t code = run_test(report);

    if (code != TEST_OK || argc != 2) {
        fprintf(stderr, "host test failed, code %x\n", (unsigned)code);
        return 1;
    }

    FILE *file = fopen(argv[1], "wb");

    if (!file) {
        return 1;
    }

    const size_t bytes = fwrite(report, 1, sizeof(report), file);

    return fclose(file) != 0 || bytes != sizeof(report);
}
#endif
