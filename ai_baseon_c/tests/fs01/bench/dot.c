/** @file dot.c
 *  @brief 对照标量、AI4C 生成器中的扩位点积以及显式 NEON 内核。
 */
#include "bench.h"
#define GRAPH_ALLOW_SIMD 1
#define GRAPH_INT16 0
#define GRAPH_NEON_CANDIDATE 1
#include "graph_dot.h"

enum { N = 1024, RUNS = 7, TERMS = 65536 };
typedef struct {
    uint8_t i4[N / 2];
    int8_t i8[N];
    int16_t i16[N];
    int32_t i32[N];
    int64_t i64[N];
    float f32[N];
    double f64[N];
} row_t;

static row_t a, b;
extern int64_t dot_i16_neon(const int16_t *x, const int16_t *w, size_t count);

/* 同一对有符号输入，一半正负，所有格式的真值都能精确表示。 */
static void fill(row_t *row, uint32_t seed)
{
    for (size_t i = 0; i < N; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const int value = (int)(seed >> 28) - 8;

        row->i4[i / 2] |= (uint8_t)((value & 15) << (4 * (i & 1)));
        row->i8[i] = (int8_t)value;
        row->i16[i] = (int16_t)value;
        row->i32[i] = value;
        row->i64[i] = value;
        row->f32[i] = (float)value;
        row->f64[i] = (double)value;
    }
}

static int low(uint8_t bits)
{
    return ((bits & 15) ^ 8) - 8;
}

static int64_t scalar_i4(size_t n)
{
    int32_t sum = 0;

    for (size_t i = 0; i < n / 2; ++i) {
        const uint8_t x = a.i4[i], w = b.i4[i];

        sum += low(x) * low(w) + low(x >> 4) * low(w >> 4);
    }

    return sum;
}

static int64_t neon_i4(size_t n)
{
    int32x4_t acc = vdupq_n_s32(0);

    /* 两个 4 位有符号数打包到一个字节，两次右移分别执行符号扩展。 */
    if (n < 16) {
        return scalar_i4(n);
    }

    for (size_t i = 0; i < n / 2; i += 8) {
        const int8x8_t x = vreinterpret_s8_u8(vld1_u8(a.i4 + i));
        const int8x8_t w = vreinterpret_s8_u8(vld1_u8(b.i4 + i));
        const int8x8_t xl = vshr_n_s8(vshl_n_s8(x, 4), 4);
        const int8x8_t wl = vshr_n_s8(vshl_n_s8(w, 4), 4);
        const int16x8_t sum = vmlal_s8(vmull_s8(xl, wl), vshr_n_s8(x, 4), vshr_n_s8(w, 4));

        acc = vpadalq_s16(acc, sum);
    }

    return vaddvq_s32(acc);
}

#define SCALAR(field, type)                                               \
    static int64_t scalar_##field(size_t n)                               \
    {                                                                     \
        type sum = 0;                                                     \
                                                                          \
        for (size_t i = 0; i < n; ++i) {                                  \
            sum += (type)a.field[i] * b.field[i];                         \
        }                                                                 \
                                                                          \
        return (int64_t)sum;                                              \
    }
SCALAR(i8, int32_t)
SCALAR(i16, int64_t)
SCALAR(i32, int64_t)
SCALAR(i64, int64_t)
SCALAR(f32, float)
SCALAR(f64, double)

static int64_t neon_i8(size_t n)
{
    return graph_dot_s8(a.i8, b.i8, n);
}

static int64_t neon_i16(size_t n)
{
    return dot_i16_neon(a.i16, b.i16, n);
}

static int64_t neon_i32(size_t n)
{
    int64x2_t lo = vdupq_n_s64(0), hi = vdupq_n_s64(0);

    for (size_t i = 0; i < n; i += 4) {
        const int32x4_t x = vld1q_s32(a.i32 + i), w = vld1q_s32(b.i32 + i);

        lo = vmlal_s32(lo, vget_low_s32(x), vget_low_s32(w));
        hi = vmlal_high_s32(hi, x, w);
    }

    return vaddvq_s64(vaddq_s64(lo, hi));
}

static int64_t neon_f32(size_t n)
{
    float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);

    for (size_t i = 0; i < n; i += 8) {
        lo = vfmaq_f32(lo, vld1q_f32(a.f32 + i), vld1q_f32(b.f32 + i));
        hi = vfmaq_f32(hi, vld1q_f32(a.f32 + i + 4), vld1q_f32(b.f32 + i + 4));
    }

    return (int64_t)vaddvq_f32(vaddq_f32(lo, hi));
}

static int64_t neon_f32_split(size_t n)
{
    float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);

    for (size_t i = 0; i < n; i += 8) {
        lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(a.f32 + i), vld1q_f32(b.f32 + i)));
        hi = vaddq_f32(hi, vmulq_f32(vld1q_f32(a.f32 + i + 4), vld1q_f32(b.f32 + i + 4)));
    }

    return (int64_t)vaddvq_f32(vaddq_f32(lo, hi));
}

static int64_t neon_f64(size_t n)
{
    float64x2_t lo = vdupq_n_f64(0), hi = vdupq_n_f64(0);

    for (size_t i = 0; i < n; i += 4) {
        lo = vfmaq_f64(lo, vld1q_f64(a.f64 + i), vld1q_f64(b.f64 + i));
        hi = vfmaq_f64(hi, vld1q_f64(a.f64 + i + 2), vld1q_f64(b.f64 + i + 2));
    }

    return (int64_t)vaddvq_f64(vaddq_f64(lo, hi));
}

uint32_t run_test(volatile uint32_t *report)
{
    static const size_t lengths[] = {8, 16, 64, 192, N};
    static int64_t (*const kernel[])(size_t) = {
        scalar_i4, neon_i4, scalar_i8, neon_i8, scalar_i16, neon_i16, scalar_i32,
        neon_i32, scalar_i64, scalar_f32, neon_f32, neon_f32_split, scalar_f64, neon_f64
    };
    volatile uint32_t *out = report + REPORT_WORDS;

    begin_report(report);
    fill(&a, 193);
    fill(&b, 8713);
    select_events();
    for (size_t k = 0; k < sizeof(lengths) / sizeof(lengths[0]); ++k) {
        const size_t n = lengths[k];
        const size_t loops = TERMS / n;
        const int64_t expected = scalar_i8(n);

        *out++ = (uint32_t)n;
        *out++ = (uint32_t)expected;
        for (size_t m = 0; m < sizeof(kernel) / sizeof(kernel[0]); ++m) {
            if (kernel[m](n) != expected) {
                return 1;
            }

            for (int r = 0; r < RUNS; ++r) {
                int64_t sum = 0;
                const uint32_t start = sample_begin();

                for (size_t i = 0; i < loops; ++i) {
                    sum += kernel[m](n);
                }

                sample_end(start, out);
                if (sum != (int64_t)loops * expected) {
                    return 2;
                }

                out += 1 + EVENTS;
            }
        }
    }

    report[21] = (uint32_t)(out - (report + REPORT_WORDS));

    return TEST_OK;
}
