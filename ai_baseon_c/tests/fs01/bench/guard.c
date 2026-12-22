/** @file guard.c
 *  @brief 训练后先以不可缓存方式验证整个专用区域，结束后写零并再次验证。
 */
#include "bench.h"

enum { WORDS = 8 * 1024 * 1024 / 4 };

static uint32_t pattern(uint32_t i, unsigned pass)
{
    const uint32_t mixed = (i * 0x9e3779b1u) ^ 0xa5a5a5a5u;

    return pass == 0 ? mixed : pass == 1 ? ~mixed : 0;
}

uint32_t run_test(volatile uint32_t *report)
{
    volatile uint32_t *area = (volatile uint32_t *)(uintptr_t)BENCH_DDR;
    volatile uint32_t *out = report + REPORT_WORDS;

    begin_report(report);
    for (unsigned pass = CLEAR_ONLY ? 2u : 0u; pass < 3; ++pass) {
        for (uint32_t i = 0; i < WORDS; ++i) {
            area[i] = pattern(i, pass);
        }

        __asm__ volatile("dsb sy" : : : "memory");
        for (uint32_t i = 0; i < WORDS; ++i) {
            const uint32_t actual = area[i];

            if (actual != pattern(i, pass)) {
                out[3] = i;
                out[4] = actual;
                return 0xdd10u + pass;
            }
        }

        out[pass] = WORDS;
    }

    report[21] = 3;

    return TEST_OK;
}
