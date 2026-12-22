/** @file half.c
 *  @brief 将半精度存储与单精度运算分开测量。两组均使用融合乘加和相同累加链数。
 */
#include "bench.h"
#include <arm_neon.h>

enum { TERMS = 65536, RUNS = 7, MAX_LENGTH = 1024 };

typedef struct {
    float f[MAX_LENGTH];
    float16_t h[MAX_LENGTH];
} row_t;

static row_t a, b;

static void fill(row_t *row, uint32_t seed)
{
    for (size_t i = 0; i < MAX_LENGTH; ++i) {
        seed = seed * 1664525u + 1013904223u;
        row->f[i] = (float)((int)(seed >> 28) - 8);
        row->h[i] = (float16_t)row->f[i];
    }
}

/* 同一标量数据依赖链，固定执行一次融合乘加。 */
static float scalar_f32(size_t n)
{
    float sum = 0;

    for (size_t i = 0; i < n; ++i) {
        sum = __builtin_fmaf(a.f[i], b.f[i], sum);
    }

    return sum;
}

static float scalar_f16(size_t n)
{
    float sum = 0;

    for (size_t i = 0; i < n; ++i) {
        sum = __builtin_fmaf((float)a.h[i], (float)b.h[i], sum);
    }

    return sum;
}

static float vector_f32(size_t n)
{
    float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);

    for (size_t i = 0; i < n; i += 8) {
        lo = vfmaq_f32(lo, vld1q_f32(a.f + i), vld1q_f32(b.f + i));
        hi = vfmaq_f32(hi, vld1q_f32(a.f + i + 4), vld1q_f32(b.f + i + 4));
    }

    return vaddvq_f32(vaddq_f32(lo, hi));
}

static float vector_f16(size_t n)
{
    float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);

    for (size_t i = 0; i < n; i += 8) {
        const float16x8_t x = vld1q_f16(a.h + i), y = vld1q_f16(b.h + i);

        lo = vfmaq_f32(lo, vcvt_f32_f16(vget_low_f16(x)), vcvt_f32_f16(vget_low_f16(y)));
        hi = vfmaq_f32(hi, vcvt_high_f32_f16(x), vcvt_high_f32_f16(y));
    }

    return vaddvq_f32(vaddq_f32(lo, hi));
}

uint32_t run_test(volatile uint32_t *report)
{
    static const size_t lengths[] = {8, 16, 64, 192, MAX_LENGTH};
    static float (*const kernels[])(size_t) = {scalar_f32, scalar_f16, vector_f32, vector_f16};
    volatile uint32_t *out = report + REPORT_WORDS;
    uint64_t features;

    begin_report(report);
    fill(&a, 193);
    fill(&b, 8713);
    select_events();
    __asm__ volatile("mrs %0, id_aa64pfr0_el1" : "=r"(features));
    *out++ = (uint32_t)features;
    for (size_t k = 0; k < sizeof(lengths) / sizeof(lengths[0]); ++k) {
        const size_t n = lengths[k];
        const size_t loops = TERMS / n;
        const float ref = scalar_f32(n);

        *out++ = (uint32_t)n;
        *out++ = (uint32_t)(int32_t)ref;
        for (size_t m = 0; m < sizeof(kernels) / sizeof(kernels[0]); ++m) {
            if (kernels[m](n) != ref) {
                return 1;
            }

            for (int r = 0; r < RUNS; ++r) {
                float total = 0;
                const uint32_t start = sample_begin();

                for (size_t i = 0; i < loops; ++i) {
                    total += kernels[m](n);
                }

                sample_end(start, out);
                if (total != ref * (float)loops) {
                    return 2;
                }

                out += 1 + EVENTS;
            }
        }
    }

    report[21] = (uint32_t)(out - (report + REPORT_WORDS));

    return TEST_OK;
}
