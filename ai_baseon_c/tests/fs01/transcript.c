/**
 * @file transcript.c
 * @brief 将 Arm 算子回归已有的文本协议写到 OCM，不启用串口或半主机。
 */
#include <stddef.h>
#include "measure.h"

extern int run_models(void);

enum { CAPACITY = 4096 };
static volatile unsigned char *buffer;
static size_t length;

void qemu_write(const char *text)
{
    while (*text && length < CAPACITY) {
        buffer[length++] = (unsigned char)*text++;
    }
}

uint32_t run_test(volatile uint32_t *report)
{
    identify(report);
    buffer = (volatile unsigned char *)(report + REPORT_WORDS);

    for (size_t i = 0; i < CAPACITY; i++) {
        buffer[i] = 0;
    }

    report[20] = (uint32_t)run_models();
    report[21] = (uint32_t)length;

    return report[20] == 0 && length > 0 && length < CAPACITY ? TEST_OK : 0xfa11u;
}
