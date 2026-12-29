/**
 * @file neon_quad.c
 * @brief 对照 AArch64 与 M7 的并行宽度、点积、平面极值和尾部写入。
 */
#include <stdint.h>

#include "model.c"

#ifndef GRAPH_USE_DYNAMIC_PANEL
#error "The dynamic pointwise kernel must be active"
#endif

extern void qemu_write(const char *text);

enum { TEST_TERMS = 18, TEST_MAX_PLANE = 47, TEST_ROWS = 4 };

/** @brief 逐列用标量重算，校验每个通道的两个极值，包括纯正、纯负平面。 */
static int check_planes(const graph_panel_t *block, int32_t rows)
{
    for (int32_t j = 0; j < rows; j++) {
        int32_t low = INT32_MAX;
        int32_t high = INT32_MIN;

        for (int32_t p = 0; p < block->area; p++) {
            const size_t at = (size_t)(j * block->area + p) * sizeof(int32_t);
            int32_t sum = 0;
            int32_t actual;

            for (int32_t k = 0; k < TEST_TERMS; k++) {
                sum += block->input[k * block->area + p] * block->weights[j * TEST_TERMS + k];
            }

            memcpy(&actual, block->destination + at, sizeof(actual));
            if (sum != actual) {
                return 1;
            }

            low = sum < low ? sum : low;
            high = sum > high ? sum : high;
        }

        if (low != block->low[j] || high != block->high[j]) {
            return 2;
        }
    }

    return 0;
}

/** @brief 穷举比较逐行压缩与整层保留的可行上限，包括重算尾部。 */
static int check_capacity(void)
{
    for (int32_t left = -1; left <= 256; left++) {
        const int32_t full = graph_panel_rows(left, 0);
        const int32_t compressed = graph_panel_rows(left, 1);
        int32_t expected_full = 1;
        int32_t expected_compressed = 1;

        for (int32_t rows = 2; rows <= GRAPH_PANEL_ROWS; rows++) {
            if (left >= rows) {
                expected_full = rows;
            }

            if (left + 3 >= 4 * rows) {
                expected_compressed = rows;
            }
        }

        if (full != expected_full || compressed != expected_compressed) {
            return 1;
        }
    }

    return graph_panel_rows(INT32_MAX, 1) != GRAPH_PANEL_ROWS;
}

/** @brief 同时覆盖全部十六种余数、未对齐写入和双乘积允许的最大绝对值。 */
int run_models(void)
{
    static int8_t input[TEST_TERMS * TEST_MAX_PLANE];
    static int8_t weights[TEST_ROWS * TEST_TERMS];
    static int8_t bytes[2 + TEST_ROWS * TEST_MAX_PLANE * sizeof(int32_t)];

    if (check_capacity()) {
        return 2;
    }

    for (int32_t k = 0; k < TEST_TERMS; k++) {
        weights[k] = 127;
        weights[TEST_TERMS + k] = -127;
        weights[2 * TEST_TERMS + k] = (int8_t)(13 * k - 105);
        weights[3 * TEST_TERMS + k] = k % 2 ? -127 : 127;
    }

    for (int32_t area = 16; area <= TEST_MAX_PLANE; area++) {
        graph_panel_t block = {input, weights, bytes + 1, TEST_TERMS, area, {0}, {0}};

        for (int32_t i = 0; i < area * TEST_TERMS; i++) {
            input[i] = (int8_t)((i * 67) % 256 - 128);
        }

        for (int32_t pass = 0; pass < 2; pass++) {
            if (pass == 1) {
                memset(input, 0x80, sizeof(input));
            }

            for (int32_t rows = 2; rows <= GRAPH_PANEL_ROWS; rows++) {
                const size_t end = 1 + (size_t)area * rows * sizeof(int32_t);

                memset(bytes, 0x55, sizeof(bytes));
#if defined(GRAPH_USE_DYNAMIC_DSP)
                graph_dsp_project_pair(&block);
#else
                graph_neon_project(&block, rows);
#endif
                if (bytes[0] != 0x55 || bytes[end] != 0x55 || check_planes(&block, rows)) {
                    return 1;
                }
            }
        }
    }

    qemu_write("QUAD_OK\n");

    return 0;
}
