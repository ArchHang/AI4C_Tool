/** @file bench.h
 *  @brief 只在计时区外导出原始读数。报告末尾一页留给可选的二级页表。
 */
#ifndef FS01_BENCH_H
#define FS01_BENCH_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "measure.h"

enum { PAYLOAD_WORDS = 4032, EVENTS = 6 };

static inline void begin_report(volatile uint32_t *report)
{
    identify(report);
    report[20] = 0x41333542u;
    for (size_t i = REPORT_WORDS; i < REPORT_WORDS + PAYLOAD_WORDS; ++i) {
        report[i] = 0;
    }
}

/* 计数器在测试之外保持关闭，不复用启动前已启用的计数器。 */
static inline void select_events(void)
{
    __asm__ volatile(
        "msr pmevtyper0_el0, %0\nmsr pmevtyper1_el0, %1\n"
        "msr pmevtyper2_el0, %2\nmsr pmevtyper3_el0, %3\n"
        "msr pmevtyper4_el0, %4\nmsr pmevtyper5_el0, %5\nisb"
        : : "r"(8ul), "r"(4ul), "r"(3ul), "r"(0x16ul), "r"(0x17ul), "r"(1ul) : "memory");
}

static inline uint32_t sample_begin(void)
{
    __asm__ volatile("dsb sy\nisb\n"
                     "msr pmevcntr0_el0,xzr\nmsr pmevcntr1_el0,xzr\n"
                     "msr pmevcntr2_el0,xzr\nmsr pmevcntr3_el0,xzr\n"
                     "msr pmevcntr4_el0,xzr\nmsr pmevcntr5_el0,xzr\n"
                     "msr pmcntenset_el0,%0\nisb" : : "r"(63ul) : "memory");

    return ticks();
}

static inline void sample_end(uint32_t start, volatile uint32_t *out)
{
    const uint32_t dt = ticks() - start;
    uint64_t a, b, c, d, e, f;

    __asm__ volatile(
        "msr pmcntenclr_el0,%6\nisb\nmrs %0,pmevcntr0_el0\nmrs %1,pmevcntr1_el0\n"
        "mrs %2,pmevcntr2_el0\nmrs %3,pmevcntr3_el0\nmrs %4,pmevcntr4_el0\nmrs %5,pmevcntr5_el0"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d), "=r"(e), "=r"(f) : "r"(63ul) : "memory");

    out[0] = dt;
    out[1] = (uint32_t)a;
    out[2] = (uint32_t)b;
    out[3] = (uint32_t)c;
    out[4] = (uint32_t)d;
    out[5] = (uint32_t)e;
    out[6] = (uint32_t)f;
}

#endif
