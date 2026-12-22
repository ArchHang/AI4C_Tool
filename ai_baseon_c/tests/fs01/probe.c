/**
 * @file probe.c
 * @brief 先单独验证计数、浮点和 SIMD，成功后再执行批量推理。
 */
#include <arm_neon.h>
#include "measure.h"

#ifdef TEST_EDGES
extern int run_models(void);

/* 原 QEMU 回归测试通过该接口输出文本，实板只取返回码。 */
void qemu_write(const char *text)
{
    (void)text;
}
#endif

uint32_t run_test(volatile uint32_t *report)
{
    const float seed = (float)(report[0] & 1023u);
    const float32x4_t values = {1.0f, 2.0f, 3.0f, 4.0f};

    identify(report);
    report[20] = (uint32_t)vaddvq_f32(vmulq_n_f32(values, seed));
#ifdef TEST_EDGES
    report[21] = (uint32_t)run_models();
    if (report[21] != 0u) {
        return 0xfaceu;
    }
#endif

    return TEST_OK;
}
