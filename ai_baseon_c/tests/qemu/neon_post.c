/**
 * @file neon_post.c
 * @brief 在实际导出的 AArch64 模型中核对 INT16 局部和以及 HardSwish 分段边界。
 */
#include <stdint.h>
#include <string.h>

#include "model.c"

#if !defined(GRAPH_NEON_POINTWISE4) || !defined(GRAPH_NEON_PAIR_SAFE) \
    || !defined(GRAPH_NEON_AFFINE_HSWISH)
#error "The fixture must enable both paired accumulation and the affine HardSwish kernel"
#endif

extern void qemu_write(const char *text);

/**
 * @brief 四个通道交错取权重极值，覆盖局部和的上下限与抵消。
 * @return 逐项等于标量点积时返回 0。
 */
static int neon_post_check_pairs(void)
{
    int8_t data[16 * 9 + 1];
    int8_t weights[4 * 16 + 1];
    int32_t sums[4][8];

    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 9; j++) {
            data[1 + 9 * i + j] = j < 4 ? INT8_MIN : INT8_MAX;
        }

        weights[1 + i] = -127;
        weights[17 + i] = 127;
        weights[33 + i] = i % 2 ? 127 : -127;
        weights[49 + i] = (int8_t)(i - 7);
    }

    graph_neon_pointwise4(data + 1, weights + 1, 9u, 16, sums);
    for (int row = 0; row < 4; row++) {
        for (int col = 0; col < 8; col++) {
            int32_t expected = 0;

            for (int i = 0; i < 16; i++) {
                expected += data[1 + i * 9 + col] * weights[1 + row * 16 + i];
            }

            if (sums[row][col] != expected) {
                return 1;
            }
        }
    }

    return 0;
}

/**
 * @brief 按位核对 ±3 的邻点、正负零、次正规数、极大值及异常输入。
 * @return 通过返回 0，失败返回 2。
 */
static int neon_post_check_activation(void)
{
    static const uint32_t edge_bits[] = {
        0xc0400001u, 0xc0400000u, 0xc03fffffu, 0x80000000u,
        0x403fffffu, 0x40400000u, 0x40400001u, 0x00000000u,
        0x7f7fffffu, 0xff7fffffu, 0x00000001u, 0x80000001u,
        0x7f800000u, 0xff800000u, 0x7fc01234u, 0xffc01234u
    };

    for (size_t i = 0u; i < sizeof(edge_bits) / sizeof(edge_bits[0]); i += 4u) {
        const float32x4_t x = vreinterpretq_f32_u32(vld1q_u32(edge_bits + i));
        float output[4];

        vst1q_f32(output, graph_neon_hardswish4(x));
        for (size_t j = 0u; j < 4u; j++) {
            float value;

            memcpy(&value, edge_bits + i + j, sizeof(value));
            if (isfinite(value)) {
                value = nn_math_hardswish(value);
            }

            if (memcmp(&value, output + j, sizeof(value)) != 0) {
                return 2;
            }
        }
    }

    return 0;
}

/** @brief 运行两组边界检查，返回第一处错误。 */
int run_models(void)
{
    const int status = neon_post_check_pairs();

    if (status != 0) {
        return status;
    }

    if (neon_post_check_activation() != 0) {
        return 2;
    }

    qemu_write("POST_OK\n");

    return 0;
}
