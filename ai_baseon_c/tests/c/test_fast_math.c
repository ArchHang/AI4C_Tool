/** @file test_fast_math.c @brief 验证快速激活的数值范围、近似误差和分段边界。 */
#include <float.h>
#include <math.h>
#include <stdio.h>

#include "nn_math.h"

/* binary32 最小正规值乘以 1 附近的间距，得到最小正次正规值。 */
#define TEST_MIN_SUBNORMAL (FLT_MIN * FLT_EPSILON)

static int check_value(float x)
{
    const double magnitude = fabs((double)x);
    const double term = exp(-magnitude);
    const double reference = (x < 0.0f ? term : 1.0) / (1.0 + term);
    const float sigmoid = nn_math_sigmoid(x);
    const float tangent = nn_math_tanh(x);
    const float exponential = nn_math_exp_nonpositive(-fabsf(x));

    /* 正常指数看相对误差。次正规数的舍入间距固定，比较到最小次正规数即可。 */
    if (!(exponential >= 0.0f && exponential <= 1.0f)
        || fabs((double)exponential - term) > 2.5e-7 * term + TEST_MIN_SUBNORMAL) {
        return 1;
    }

    if (!(sigmoid >= 0.0f && sigmoid <= 1.0f) || fabs((double)sigmoid - reference) > 2.0e-7
        || !(fabsf(tangent) <= 1.0f) || fabs((double)tangent - tanh((double)x)) > 3.0e-7) {
        return 1;
    }

    return 0;
}

int main(void)
{
    static const float edges[] = {0.0f,  TEST_MIN_SUBNORMAL, FLT_MIN, 1.0f,    9.125f,
                                  80.0f, 88.0f,        104.0f,  FLT_MAX, INFINITY};

    if (!isnan(nn_math_exp_nonpositive(NAN)) || !isnan(nn_math_tanh(NAN))
        || !isnan(nn_math_sigmoid(NAN)) || !signbit(nn_math_tanh(-0.0f))
        || nn_math_sigmoid(-0.0f) != 0.5f) {
        return 1;
    }

    /* 同时检查分界点本身及左右相邻的可表示数。 */
    for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); i++) {
        const float x = edges[i];
        const float left = nextafterf(x, -INFINITY);
        const float right = nextafterf(x, INFINITY);

        if (check_value(x) || check_value(-x) || check_value(left) || check_value(-left)
            || check_value(right) || check_value(-right)) {
            fprintf(stderr, "Activation boundary failed at %.9g\n", (double)x);

            return 1;
        }
    }

    for (int i = -106496; i <= 106496; i++) {
        const float x = (float)i / 1024.0f;

        if (check_value(x)) {
            fprintf(stderr, "Activation error budget exceeded at %.9g\n", (double)x);

            return 1;
        }
    }

    return 0;
}
