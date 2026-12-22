/** @file arithmetic.c
 *  @brief 依赖链测延迟，多条独立指令链测稳态吞吐。退休指令数用于核验循环次数。
 */
#include "bench.h"
#include "loops.h"

uint32_t run_test(volatile uint32_t *report)
{
    const size_t count = sizeof(loops) / sizeof(loops[0]);
    volatile uint32_t *out = report + REPORT_WORDS;

    begin_report(report);
    if (count * RUNS * (1 + EVENTS) > PAYLOAD_WORDS) {
        return 1;
    }

    select_events();
    for (size_t i = 0; i < count; ++i) {
        loops[i](32);
        for (int r = 0; r < RUNS; ++r) {
            const uint32_t start = sample_begin();

            loops[i](LOOPS);
            sample_end(start, out);
            out += 1 + EVENTS;
        }
    }

    report[21] = (uint32_t)(out - (report + REPORT_WORDS));

    return TEST_OK;
}
