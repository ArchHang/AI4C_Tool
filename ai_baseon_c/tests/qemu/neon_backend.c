/**
 * @file neon_backend.c
 * @brief 在真实导出的有符号卷积图中逐项核对 NEON 点积、舍入与原位写回。
 */

#include <stdint.h>
#include <string.h>

#include "model.c"
#include "nn_recurrent_projection.h"

#if !defined(GRAPH_NEON_PACK) || !NN_HAS_NEON
#error "Boundary checks require both NEON backends"
#endif

extern void qemu_write(const char *text);

enum { MAX_TERMS = INT32_MAX / (255 * 128) };
static uint8_t input[MAX_TERMS + 1];
static int8_t weights[MAX_TERMS + 1];

/* 非对齐起点和奇数长度同时覆盖两个时间步、两行权重及标量尾部。 */
static int check_dots(void)
{
    int8_t values[130];
    const uint8_t *x = input + 1;
    const int8_t *w = weights + 1;

    for (int i = 0; i < 258; i++) {
        input[i + 1] = (uint8_t)(255 - 53 * i);
        weights[i + 1] = (int8_t)((71 * i) % 256 - 128);
    }

    for (int i = 0; i < 130; i++) {
        values[i] = (int8_t)((i * 127) % 256 - 128);
    }

    for (int n = 0; n <= 129; n++) {
        int32_t projection[4], pair[2];
        const nn_input_projection_t plan = {w, projection, (uint32_t)n, 2u};

        nn_project_input_pair(x, &plan);
        graph_dense_pair(values + 1, w, n, pair);

        for (int row = 0; row < 2; row++) {
            const int8_t *kernel = w + row * n;
            int32_t a = 0, b = 0, c = 0;

            for (int i = 0; i < n; i++) {
                a += x[i] * kernel[i];
                b += x[n + i] * kernel[i];
                c += values[i + 1] * kernel[i];
            }

            if (projection[row] != a || projection[row + 2] != b || pair[row] != c
                || nn_dot_u8_s8(x, kernel, (uint32_t)n) != a
                || graph_dot_s8(values + 1, kernel, (size_t)n) != c) {
                return 1;
            }
        }
    }

    /* 最大负积能暴露先在 INT16 中配对求和造成的回绕。 */
    memset(input, 255, sizeof(input));
    memset(weights, 128, sizeof(weights));

    return nn_dot_u8_s8(x, w, MAX_TERMS) != -MAX_TERMS * 255 * 128;
}

/* 用独立整数公式检查半码两侧，覆盖正负中点和全部可对齐小数位。 */
static int check_rounding(void)
{
    for (int bits = 16; bits <= 32; bits++) {
        for (int delta = -1; delta <= 1; delta++) {
            const int64_t bias = INT64_C(0x80000000) + delta * (INT64_C(1) << (32 - bits));

            for (int base = -132; base < 132; base += 4) {
                int32_t sums[4], result[4];

                for (int j = 0; j < 4; j++) {
                    sums[j] = (base + j) * 16 + 8;
                }

                vst1q_s32(result,
                          graph_neon_round4((const int8_t *)sums, 1 << 28, vdupq_n_s64(bias)));

                for (int j = 0; j < 4; j++) {
                    const int whole = base + j;
                    const int add = delta > 0 || (delta == 0 && whole % 2 != 0);

                    if (result[j] != whole + add) {
                        return 1;
                    }
                }
            }
        }
    }

    return 0;
}

/* 原位压缩不应覆盖下一个累加值或改写输出末端以外的字节。 */
static int check_pack(int relu, float gain)
{
    const graph_q28_filter_t filter = {.scales = &gain,
                                       .activation = relu ? GRAPH_DYN_RELU : GRAPH_DYN_IDENTITY,
                                       .relu = (uint8_t)relu};
    const graph_q28_scale_t scale = {
        .input = 1.0f, .output = 1.0f, .unit = 0x1p28f, .terms = 1, .sum_limit = 4096};
    int8_t actual[4 * 33 + 2], expected[sizeof(actual)];

    for (int n = 1; n <= 33; n++) {
        const graph_pack_span_t span = {actual + 1, actual + 1, n};

        memset(actual, 85, sizeof(actual));
        for (int i = 0; i < n; i++) {
            const int32_t sum = (i - 16) * 128 + 4;

            memcpy(actual + 1 + i * sizeof(sum), &sum, sizeof(sum));
        }

        memcpy(expected, actual, sizeof(actual));
        for (int i = 0; i < n; i++) {
            const int32_t sum = (i - 16) * 128 + 4;
            const int64_t factor = gain > 0 ? INT64_C(33554432) : -INT64_C(33554432);

            expected[i + 1] = graph_fixed_code(sum * factor, relu, 28u);
        }

        graph_q28_pack_channel(&filter, &scale, 0, &span);
        if (memcmp(actual, expected, sizeof(actual)) != 0) {
            return 1;
        }
    }

    return 0;
}

/* 分组返回错误，便于从半主机退出码确定出错的运算。 */
int run_models(void)
{
    if (check_dots()) {
        return 1;
    }

    if (check_rounding()) {
        return 2;
    }

    if (check_pack(0, 0.125f) || check_pack(0, -0.125f) || check_pack(1, 0.125f)) {
        return 3;
    }

    qemu_write("NEON_OK\n");
    return 0;
}
