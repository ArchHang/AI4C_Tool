/**
 * @file int16_edges.c
 * @brief 通过真实 INT16 部署包验证定长内联点积、向量尾部和满幅累加。
 */
#include "model.c"

#if !GRAPH_USE_NEON
#error "The A35 regression must exercise NEON"
#endif

enum { LONGEST = 257 };

static int16_t input_data[LONGEST + 1];
static int16_t kernel[LONGEST + 3];

/* 输入向量错开一个半字，权重错开三个半字，保持 C 所需的自然对齐。 */
int run_models(void)
{
    int16_t *x = input_data + 1;
    int16_t *w = kernel + 3;

    for (int mode = 0; mode < 3; mode++) {
        int64_t expected = 0;

        for (int i = 0; i < LONGEST; i++) {
            x[i] = mode == 2 ? (int16_t)((i * 3241) % 65536 - 32768) : INT16_MIN;
            w[i] = mode == 2 ? (int16_t)((i * 5399) % 65536 - 32768)
                             : (mode == 0 ? INT16_MIN : INT16_MAX);
        }

        for (size_t n = 0; n <= LONGEST; n++) {
            if (graph_dot_s16(x, w, n) != expected) {
                return 1;
            }

            if (n == 192 && graph_dot_s16(x, w, 192u) != expected) {
                return 2;
            }

            if (n < LONGEST) {
                expected += (int64_t)x[n] * w[n];
            }
        }
    }

    return 0;
}
