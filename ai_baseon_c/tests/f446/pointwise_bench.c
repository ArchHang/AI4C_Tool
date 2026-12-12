/** @file pointwise_bench.c
 * @brief 使用 F446 的 DWT 周期计数器测量逐元素算子和动态建表的开销。
 */
#include <math.h>
#include <stdint.h>

#define NN_FAST_ACTIVATIONS 1
#include "../../src/kernels/nn_round.h"
#include "../../src/kernels/nn_silu_s8.h"
#include "../../src/nn_math.h"

#define REGISTER32(address) (*(volatile uint32_t *)(address))
#define COUNT 256u
#define REPEATS 12u
#define NOINLINE __attribute__((noinline))

extern uint32_t SystemCoreClock;
extern void edge_clock_configure(void);

static float values[COUNT];
static int8_t codes[COUNT];
static volatile float output[COUNT];
static volatile int8_t output_s8[COUNT];
static int8_t table[COUNT];
static float scale;
static uint64_t key;

static NOINLINE void copy_f32(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output[i] = values[i];
    }
}

static NOINLINE void abs_f32(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output[i] = fabsf(values[i]);
    }
}

static NOINLINE void silu_libm(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        const float x = values[i];

        output[i] = x / (1.0f + expf(-x));
    }
}

static NOINLINE void silu_fast(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output[i] = nn_math_silu(values[i]);
    }
}

static NOINLINE void softplus_libm(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        const float value = values[i];
        const float correction = log1pf(expf(-fabsf(value)));

        output[i] = value > 0.0f ? value + correction : correction;
    }
}

static NOINLINE void softplus_fast(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output[i] = nn_math_softplus(values[i], 1.0f, 20.0f);
    }
}

static NOINLINE void round_libm(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output_s8[i] = (int8_t)lrintf(values[i]);
    }
}

static NOINLINE void round_bounded(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output_s8[i] = (int8_t)nn_round_bounded_i32(values[i]);
    }
}

/* 覆盖全部有符号对称量化半码和两侧相邻浮点值，避免改变中点归属。 */
static uint32_t check_rounding(void)
{
    uint32_t differences = 0u;

    for (int32_t code = -127; code < 127; code++) {
        const float midpoint = (float)code + 0.5f;
        const float below = nextafterf(midpoint, -INFINITY);
        const float above = nextafterf(midpoint, INFINITY);
        const int32_t even = (code % 2 == 0) ? code : code + 1;

        differences += (uint32_t)(nn_round_bounded_i32(below) != code);
        differences += (uint32_t)(nn_round_bounded_i32(midpoint) != even);
        differences += (uint32_t)(nn_round_bounded_i32(above) != code + 1);
    }

    return differences;
}

static NOINLINE void abs_s8(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output_s8[i] = nn_abs_s8_code(codes[i]);
    }
}

static NOINLINE void silu_s8_libm(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        const float q = (float)codes[i];

        output_s8[i] = (int8_t)lrintf(q / (1.0f + expf(-q * scale)));
    }
}

static NOINLINE void silu_s8_direct(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output_s8[i] = nn_silu_s8_code(codes[i], key);
    }
}

static NOINLINE void silu_prepare(void)
{
    nn_build_silu_s8_table(nn_silu_scale_q48(scale), table);
}

static NOINLINE void silu_lookup(void)
{
    for (unsigned i = 0; i < COUNT; i++) {
        output_s8[i] = table[(int32_t)codes[i] + 128];
    }
}

int run_models(void)
{
    static void (*const kernels[])(void) = {
        copy_f32,      abs_f32,        silu_libm,    silu_fast,   abs_s8,
        silu_s8_libm,  silu_s8_direct, silu_prepare, silu_lookup, softplus_libm,
        softplus_fast, round_libm,     round_bounded};
    static const float steps[] = {1.0f / 128.0f, 6.0f / 128.0f, 16.0f / 128.0f};
    volatile uint32_t *const box = (volatile uint32_t *)0x20000000u;
    const unsigned count = sizeof(kernels) / sizeof(kernels[0]);
    unsigned pos = 4u;

    box[0] = 0x53494c55u;
    box[1] = 0u;
    REGISTER32(0xe000edfcu) |= 1u << 24;
    REGISTER32(0xe0001000u) |= 1u;
    edge_clock_configure();
    box[2] = SystemCoreClock;
    box[3] = REGISTER32(0x40023c00u);

    for (unsigned d = 0; d < sizeof(steps) / sizeof(steps[0]); d++) {
        scale = steps[d];
        key = nn_silu_scale_q48(scale);
        for (unsigned i = 0; i < COUNT; i++) {
            codes[i] = (int8_t)((int32_t)((i * 113u) & 255u) - 128);
            values[i] = (float)codes[i] * scale;
        }

        /* 预热后交替调换测量顺序，建表单独计时。被测循环处理相同的只读输入。 */
        silu_prepare();
        for (unsigned pass = 0; pass < 9u; pass++) {
            for (unsigned k = 0; k < count; k++) {
                const unsigned index = (pass & 1u) ? count - k - 1u : k;
                uint32_t start;

                kernels[index]();
                __asm__ volatile("" ::: "memory");
                start = REGISTER32(0xe0001004u);
                for (unsigned rep = 0; rep < REPEATS; rep++) {
                    kernels[index]();
                    __asm__ volatile("" ::: "memory");
                }

                box[pos++] = REGISTER32(0xe0001004u) - start;
            }
        }

        /* 在计时之外对照完整编码域，并记录两个浮点实现的最大绝对差。 */
        float max_error = 0.0f;
        uint32_t mismatches = 0u;
        union {
            float value;
            uint32_t bits;
        } error;

        silu_fast();
        silu_s8_libm();
        for (unsigned i = 0; i < COUNT; i++) {
            const float x = values[i];
            const float difference = fabsf(output[i] - x / (1.0f + expf(-x)));
            const int8_t expected = output_s8[i];

            max_error = fmaxf(max_error, difference);
            mismatches += (expected != table[(int32_t)codes[i] + 128]);
            mismatches += (expected != nn_silu_s8_code(codes[i], key));
        }

        error.value = max_error;
        box[pos++] = mismatches;
        box[pos++] = error.bits;

        softplus_fast();
        max_error = 0.0f;
        for (unsigned i = 0; i < COUNT; i++) {
            const float reference = log1pf(expf(values[i]));

            max_error = fmaxf(max_error, fabsf(output[i] - reference));
        }

        error.value = max_error;
        box[pos++] = error.bits;
    }

    box[pos++] = check_rounding();
    __asm__ volatile("dsb" ::: "memory");
    box[1] = 0x444f4e45u;

    return 0;
}
