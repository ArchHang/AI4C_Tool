/** @file instruction.c
 *  @brief 单依赖 ADD 的执行时间随代码足迹与一级指令缓存重填的变化。
 */
#include "bench.h"

extern const uint32_t span_end[];
extern uint64_t run_span(uintptr_t start, size_t iterations);

uint32_t run_test(volatile uint32_t *report)
{
    static const unsigned kib[] = {1, 4, 8, 16, 24, 28, 32, 36, 40, 48, 64, 80, 96};
    volatile uint32_t *out = report + REPORT_WORDS;

    begin_report(report);
    select_events();

    for (size_t i = 0; i < sizeof(kib) / sizeof(kib[0]); ++i) {
        const size_t bytes = kib[i] * 1024;
        const uintptr_t entry = (uintptr_t)span_end - bytes;
        const size_t loops = (262144 + bytes / 4 - 1) / (bytes / 4);

        if (run_span(entry, 3) != 3 * (bytes / 4)) {
            return 1;
        }

        *out++ = kib[i];
        *out++ = (uint32_t)loops;
        for (int r = 0; r < 7; ++r) {
            const uint32_t start = sample_begin();
            const uint64_t count = run_span(entry, loops);

            sample_end(start, out);
            if (count != loops * (bytes / 4)) {
                return 2;
            }

            out += 1 + EVENTS;
        }
    }

    report[21] = (uint32_t)(out - (report + REPORT_WORDS));

    return TEST_OK;
}
