/** @file clock.c
 *  @brief 运行固定周期的循环，用主机两次不同长度的耗时差估算核频率。
 */
#include "bench.h"

static uint32_t geometry(unsigned long level)
{
    unsigned long reg;

    __asm__ volatile("msr csselr_el1, %1\nisb\nmrs %0, ccsidr_el1"
                     : "=r"(reg) : "r"(level) : "memory");

    return (uint32_t)reg;
}

uint32_t run_test(volatile uint32_t *report)
{
    unsigned long clidr, lo, hi, mdcr, isa;
    volatile uint32_t *out = report + REPORT_WORDS;

    begin_report(report);
    __asm__ volatile("mrs %0, clidr_el1\nmrs %1, pmceid0_el0\nmrs %2, pmceid1_el0\n"
                     "mrs %3, mdcr_el3\nmrs %4, id_aa64isar0_el1"
                     : "=r"(clidr), "=r"(lo), "=r"(hi), "=r"(mdcr), "=r"(isa));

    out[0] = (uint32_t)clidr;
    out[1] = geometry(0);
    out[2] = geometry(1);
    out[3] = geometry(2);
    out[4] = (uint32_t)lo;
    out[5] = (uint32_t)hi;
    out[6] = (uint32_t)mdcr;
    out[7] = (uint32_t)isa;
    select_events();

    /* 两条指令反复执行，独立核验退休指令的计数。 */
    uint32_t start = sample_begin();

    (void)loop_ticks(65536);
    sample_end(start, out + 8);
    start = ticks();
    while ((uint32_t)(ticks() - start) < PERIOD) {
        __asm__ volatile("nop");
    }

    out[15] = ticks() - start;
    report[21] = 16;

    return TEST_OK;
}
