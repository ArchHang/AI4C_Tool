/**
 * @file measure.h
 * @brief 只在裸机端计数，PC 复用同一套输入、检查及结果布局。
 */
#ifndef FS01_MEASURE_H
#define FS01_MEASURE_H

#include <stdint.h>

enum { REPORT_WORDS = 64, TEST_OK = 0x50415353 };

/* 配对屏障让上一次计算先结束，计时包含输出提交和屏障本身。 */
static inline uint32_t ticks(void)
{
#ifdef HOST_CHECK
    return 0u;
#else
    uint64_t value;

    __asm__ volatile("dsb sy\nisb\nmrs %0, pmccntr_el0\nisb" : "=r"(value) : : "memory");

    return (uint32_t)value;
#endif
}

#ifndef HOST_CHECK
/* 两种长度必须经过同一段指令，避免内联副本落在不同的取指边界。 */
static __attribute__((noinline, noclone, aligned(64))) uint32_t loop_ticks(uint32_t count)
{
    const uint32_t start = ticks();

    __asm__ volatile(".balign 16\n1: subs %w0, %w0, #1\nb.ne 1b"
                     : "+r"(count) : : "cc", "memory");

    return ticks() - start;
}
#endif

/* 独立记录两次读数的最低开销及 1:4 循环耗时。保留原始周期，不减常数。 */
static inline void identify(volatile uint32_t *report)
{
    report[16] = report[0] ^ UINT32_C(0x39c52e7a);
#ifndef HOST_CHECK
    uint32_t overhead = UINT32_MAX;

    for (int i = 0; i < 32; i++) {
        uint32_t start = ticks();
        uint32_t delta = ticks() - start;

        if (delta < overhead) {
            overhead = delta;
        }
    }

    (void)loop_ticks(256);
    report[17] = overhead;
    report[18] = loop_ticks(1024);
    report[19] = loop_ticks(4096);
#endif
}

#endif
