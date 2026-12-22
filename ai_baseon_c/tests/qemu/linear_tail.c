/**
 * @file linear_tail.c
 * @brief 以独立整数计算检查双行投影尾块、单精度中点舍入与非有限值拒绝。
 */
#include <stdint.h>
#include <string.h>

#include "model.c"

#if !defined(GRAPH_S16_PAIR)
#error "The linear tail probe requires the INT16 two-row kernel"
#endif

extern void qemu_write(const char *text);

/* 故意错开一个半字，覆盖非整向量地址。两个最小负数相乘后再累加会越过 INT32 上限。 */
static int check_pair(void)
{
    int16_t input[131];
    int16_t weights[260];

    for (int i = 0; i < 131; i++) {
        input[i] = i % 5 ? INT16_MIN : INT16_MAX;
    }

    for (int i = 0; i < 260; i++) {
        weights[i] = i % 7 ? INT16_MIN : (int16_t)(i - 44);
    }

    for (int n = 0; n <= 129; n++) {
        int64_t sums[2];

        graph_dense_pair(input + 1, weights + 1, n, sums);

        for (int row = 0; row < 2; row++) {
            int64_t expected = 0;

            for (int i = 0; i < n; i++) {
                expected += (int64_t)input[i + 1] * weights[row * n + i + 1];
            }

            if (sums[row] != expected) {
                return 1;
            }
        }
    }

    return 0;
}

/* 1/256 在整个测试区间都能精确表示。预期值只由整数奇偶性决定。 */
static int check_half_codes(void)
{
    for (int32_t n = -32768; n < 32768; n++) {
        const float half = (float)n + 0.5f;
        const int32_t even = n % 2 ? n + 1 : n;

        if (nn_round_bounded_i32(half) != even
            || nn_round_bounded_i32(half - 0.00390625f) != n
            || nn_round_bounded_i32(half + 0.00390625f) != n + 1) {
            return 1;
        }
    }

    return 0;
}

/* 无穷、NaN 既不能成为正常峰值，也不能污染调用方上一次成功取得的步长。 */
static int check_invalid_peak(void)
{
    const uint32_t invalid[] = {0x7f800000u, 0xff800000u, 0x7fc01234u, 0xffc00123u};
    float x[17] = {-1.0f, 1.25f};
    float scale = 1.0f;

    for (int i = 0; i < 4; i++) {
        for (int k = 2; k < 17; k++) {
            memcpy(x + k, invalid + i, sizeof(float));

            if (graph_check_scale(x, 17, &scale) != CNN_DATA_EXCEPTION || scale != 1.0f) {
                return 1;
            }

            x[k] = 0.0f;
        }
    }

    return 0;
}

int run_models(void)
{
    if (check_pair()) {
        return 1;
    }

    if (check_half_codes()) {
        return 2;
    }

    if (check_invalid_peak()) {
        return 3;
    }

    qemu_write("LINEAR_OK\n");
    return 0;
}
