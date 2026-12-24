/**
 * @file neon_pointwise.c
 * @brief 使用实际导出包检查 AArch64 逐点卷积、门控表和四路定点编码的边界。
 */
#include <stdint.h>
#include <string.h>

#include "model.c"

#if !defined(GRAPH_NEON_A64) || !GRAPH_Q28_POINTWISE || !GRAPH_Q28_SILU || !GRAPH_Q28_JOIN
#error "Requires a signed pointwise graph with SiLU and a join"
#endif

extern void qemu_write(const char *text);

/* 输入包含 -128，权重取对称量化的两个极值。输出故意偏移一个字节。 */
static int check_planes(void)
{
    int8_t data[7 * 49];
    int8_t output[49 * 4 + 2];
    const int8_t taps[] = {-127, -127, 127, 127, 127, -127, 127};
    const int32_t widths[] = {16, 17, 31, 32, 47, 49};

    for (size_t i = 0; i < sizeof(data); i++) {
        data[i] = (i % 7u < 3u) ? INT8_MIN : (int8_t)((int32_t)(i % 256u) - 128);
    }

    for (size_t w = 0; w < sizeof(widths) / sizeof(widths[0]); w++) {
        const int32_t width = widths[w];
        const graph_q28_plane_t plane = {data, taps, output + 1, width, 0, 0};

        for (int32_t terms = 1; terms <= 7; terms++) {
            int32_t low, high;
            int32_t minimum = INT32_MAX;
            int32_t maximum = INT32_MIN;
            int32_t end;

            memset(output, 0x55, sizeof(output));
            end = graph_neon_plane16(&plane, terms, &low, &high);
            if (end != width - width % 16 || output[0] != 0x55) {
                return 1;
            }

            for (int32_t i = 0; i < end; i++) {
                int32_t actual;
                int32_t expected = 0;

                for (int32_t t = 0; t < terms; t++) {
                    expected += data[t * width + i] * taps[t];
                }

                memcpy(&actual, output + 1 + i * 4, sizeof(actual));
                if (actual != expected) {
                    return 2;
                }

                minimum = expected < minimum ? expected : minimum;
                maximum = expected > maximum ? expected : maximum;
            }

            if (minimum != low || maximum != high) {
                return 3;
            }

            for (size_t i = 1u + (size_t)end * 4u; i < sizeof(output); i++) {
                if (output[i] != 0x55) {
                    return 4;
                }
            }
        }
    }

    return 0;
}

/* 首尾编码和所有正负数都必须与逐点二分查找一致。探测阈值两侧各一个整数。 */
static int check_table(void)
{
    int8_t table[256];

    for (uint32_t n = 2; n <= 128; n++) {
        for (uint32_t k = 0; k < n / 2; k++) {
            const uint64_t upper = nn_log_odd_q48_table[n - k - 1u];
            const uint64_t lower = nn_log_odd_q48_table[k];
            const uint64_t edge = (upper - lower) / n;

            for (uint64_t key = edge - 1u; key <= edge + 1u; key++) {
                nn_build_silu_s8_table(key, table);
                for (int32_t i = -128; i <= 127; i++) {
                    if (table[i + 128] != nn_silu_s8_code((int8_t)i, key)) {
                        return 1;
                    }
                }
            }
        }
    }

    return 0;
}

/* 从零到最大合法增益，检查正负中点、取偶和饱和。 */
static int check_join(void)
{
    const int32_t gains[] = {0, 1, 1 << 20, 1 << 26, INT32_MAX / 16};
    int8_t output[6] = {1, 0, 0, 0, 0, 2};

    for (size_t g = 0; g < sizeof(gains) / sizeof(gains[0]); g++) {
        for (int32_t i = -1024; i < 1024; i += 4) {
            const int32x4_t values = {i, i + 1, i + 2, i + 3};

            graph_neon_store_join(output + 1, values, gains[g]);
            for (int32_t j = 0; j < 4; j++) {
                if (output[j + 1] != graph_q28_code((int64_t)(i + j) * gains[g], 0)) {
                    return 1;
                }
            }
        }
    }

    return output[0] != 1 || output[5] != 2;
}

/**
 * @brief 验证四行共用输入的点积与分块边界，输入和权重均偏移一个字节。
 * @return 成功返回零，否则返回失败项。
 */
static int check_four_rows(void)
{
    int8_t data[32 * 17 + 1];
    int8_t weights[4 * 32 + 1];
    int32_t sums[4][8];

    if (graph_neon_prefix(8, 4, 7u) != 0u || graph_neon_prefix(7, 4, 16u) != 0u
        || graph_neon_prefix(9, 4, 16u) != 0u || graph_neon_prefix(8, 6, 16u) != 0u
        || graph_neon_prefix(16, 8, 17u) != 16u) {
        return 1;
    }

    for (size_t i = 0u; i < sizeof(data); i++) {
        data[i] = i % 3u == 0u ? INT8_MIN : (int8_t)((int32_t)(i * 79u % 256u) - 128);
    }

    for (size_t i = 0u; i < sizeof(weights); i++) {
        weights[i] = i % 5u < 3u ? INT8_MIN : INT8_MAX;
    }

    for (int32_t channels = 8; channels <= 32; channels += 8) {
        for (int32_t pos = 0; pos < 16; pos += 8) {
            const int8_t *src = data + 1 + pos;

            graph_neon_pointwise4(src, weights + 1, 17u, channels, sums);
            for (int32_t row = 0; row < 4; row++) {
                for (int32_t lane = 0; lane < 8; lane++) {
                    int32_t reference = 0;

                    for (int32_t ic = 0; ic < channels; ic++) {
                        reference += src[ic * 17 + lane] * weights[1 + row * channels + ic];
                    }

                    if (sums[row][lane] != reference) {
                        return 2;
                    }
                }
            }
        }
    }

    return 0;
}

int run_models(void)
{
    const int plane = check_planes();

    if (plane) {
        return plane;
    }

    if (check_table()) {
        return 5;
    }

    if (check_join()) {
        return 6;
    }

    if (check_four_rows()) {
        return 7;
    }

    qemu_write("POINTWISE_OK\n");

    return 0;
}
