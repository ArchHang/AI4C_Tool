/**
 * @file neon_dynamic.c
 * @brief 用导出包的标量函数核验动态 Hardswish 的全部有符号编码与舍入边界。
 */
#include <stdint.h>

#include "model.c"

#if !GRAPH_SPECIAL_A64 || !defined(GRAPH_DYNAMIC_STRIP) || !defined(GRAPH_DYNAMIC_HSWISH)
#error "The dynamic AArch64 specialization must be active"
#endif

extern void qemu_write(const char *text);

/* 四个分量覆盖相邻编码。最后一组重复 127，避免测试范围之外的 128。 */
static int32_t graph_test_slope(int32_t slope)
{
    const graph_q28_filter_t filter = {.activation = GRAPH_DYN_HARDSWISH};
    const graph_q28_scale_t scale = {.slope = slope};

    for (int32_t i = -127; i <= 127; i += 4) {
        const int32_t codes[4] = {i, i + 1, i + 2, i == 125 ? 127 : i + 3};
        int32_t actual[4];

        vst1q_s32(actual, graph_dynamic_hardswish4(vld1q_s32(codes), slope));
        for (int32_t lane = 0; lane < 4; lane++) {
            const int8_t expected = graph_q28_gate(&filter, &scale, (int8_t)codes[lane]);

            if (actual[lane] != expected) {
                return 1;
            }
        }
    }

    return 0;
}

/** @brief 固定每个输入幅值，分别测试门饱和前后及中点取偶。 */
int run_models(void)
{
    const int32_t half = INT32_C(1) << 27;

    if (graph_test_slope(0) || graph_test_slope(1) || graph_test_slope(half)) {
        return 1;
    }

    for (int32_t magnitude = 1; magnitude <= 127; magnitude++) {
        const int32_t edge = half / magnitude;

        if (graph_test_slope(edge - 1) || graph_test_slope(edge)
            || (edge < half && graph_test_slope(edge + 1))) {
            return 2;
        }
    }

    qemu_write("DYNAMIC_OK\n");

    return 0;
}
