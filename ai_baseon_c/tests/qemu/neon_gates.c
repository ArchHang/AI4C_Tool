/**
 * @file neon_gates.c
 * @brief 逐位比较同一导出包中的标量与四路 Q20 门函数，覆盖零、饱和与网格交界。
 */
#include <float.h>
#include <stdint.h>
#include <string.h>

#include "model.c"

#if !defined(GRAPH_NEON_A64) || !NN_GRAPH_FIXED_GATES
#error "Requires AArch64 NEON and integer gates"
#endif

extern void qemu_write(const char *text);

/* Sigmoid 的输入放大两倍，使两种激活都经过相同的插值坐标。 */
static int compare_gates(float32x4_t values)
{
    const float32x4_t doubled = vaddq_f32(values, values);
    const float32x4_t actual = graph_neon_tanh4(values);
    const float32x4_t sigmoid = graph_neon_sigmoid4(doubled);
    float reference[4];
    float expected[4];

    for (int lane = 0; lane < 4; lane++) {
        reference[lane] = graph_gate_tanh(values[lane]);
        expected[lane] = graph_gate_sigmoid(doubled[lane]);
    }

    return memcmp(&actual, reference, sizeof(reference))
           || memcmp(&sigmoid, expected, sizeof(expected));
}

int run_models(void)
{
    const float32x4_t special[] = {
        {-0.0f, 0.0f, -0x1p-140f, 0x1p-140f},
        {-0x1p-22f, 0x1p-22f, -FLT_MAX / 2, FLT_MAX / 2},
        {0x1.fffffep0f, -2.0f, 0x1.fffffep1f, -4.0f},
        {-0x1.fffffep2f, 8.0f, -8.0f, 16.0f},
    };
#ifdef AI4C_GATE_EXHAUSTIVE
    const uint32_t stride = 2u;
#else
    const uint32_t stride = 254u;
#endif

    for (size_t i = 0; i < sizeof(special) / sizeof(special[0]); i++) {
        if (compare_gates(special[i])) {
            return 1;
        }
    }

    /* 连续两个正坐标及其相反数。实板遍历 2^24 个位置，模拟器按固定间隔抽验。 */
    for (uint32_t i = 0; i < (1u << 24); i += stride) {
        const float a = (float)i * 0x1p-21f;
        const float b = (float)(i + 1u) * 0x1p-21f;
        const float32x4_t input = {a, -a, b, -b};

        if (compare_gates(input)) {
            return 2;
        }
    }

    qemu_write("GATES_OK\n");

    return 0;
}
