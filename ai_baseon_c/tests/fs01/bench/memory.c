/** @file memory.c
 *  @brief 数据缓存测量。每个节点只访问一条 64 B 缓存行，构环和回读不计时。
 */
#include "bench.h"

enum { LINE = 64, RUNS = 7, METHODS = 8, STREAM_BYTES = 262144, HOPS = 16384 };

typedef struct node {
    struct node *next;
    uint64_t data[7];
} node_t;

typedef void stream_t(void *, size_t, size_t);
extern node_t *chase(node_t *first, size_t count);
extern stream_t read_gpr, read_simd, write_gpr, write_simd, copy_gpr, copy_simd;

#ifdef BENCH_DDR
#define AREA ((node_t *)(uintptr_t)BENCH_DDR)
#if LARGE
static const uint32_t kib[] = {256, 320, 384, 448, 512, 640, 1024, 2048, 4096, 8192};
#else
static const uint32_t kib[] = {4, 8, 16, 24, 32, 40, 48, 64, 96, 128};
#endif
#else
node_t bench_area[96 * 1024 / LINE] __attribute__((aligned(4096)));
#define AREA bench_area
static const uint32_t kib[] = {4, 8, 16, 24, 28, 32, 40, 48, 64, 96};
#endif

/* 每次把新节点插到已有环中任意一处。依赖链必定遍历全部缓存行。 */
static void link_nodes(node_t *base, size_t count, int random_order)
{
    uint32_t seed = 0x64835731u;

    base[0].next = base;
    for (size_t i = 1; i < count; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const size_t pos = random_order ? ((uint64_t)seed * i) >> 32 : i - 1;

        base[i].next = base[pos].next;
        base[pos].next = base + i;
    }
}

/* 每次比较完整拷贝的两端。用不同位置的地址模式排查别名与长度错误。 */
static uint64_t pattern(size_t line, size_t slot)
{
    return (line * 8 + slot) * UINT64_C(0xd6e8feb86659fd93);
}

static int stream_test(unsigned method, size_t bytes, volatile uint32_t *out)
{
    static stream_t *const kernels[] = {
        read_gpr, read_simd, write_gpr, write_simd, copy_gpr, copy_simd
    };
    const size_t lines = bytes / LINE;
    const size_t passes = (STREAM_BYTES + bytes - 1) / bytes;
    volatile node_t *area = AREA;

    for (size_t i = 0; i < lines; ++i) {
        for (size_t j = 0; j < 7; ++j) {
            area[i].data[j] = pattern(i, j);
        }
    }

    kernels[method](AREA, bytes, 1);
    for (int r = 0; r < RUNS; ++r) {
        const uint32_t start = sample_begin();

        kernels[method](AREA, bytes, passes);
        sample_end(start, out);
        out += 1 + EVENTS;
    }

    for (size_t i = 0; i < lines; ++i) {
        const size_t source = method >= 4 && i >= lines / 2 ? i - lines / 2 : i;

        for (size_t j = 0; j < 7; ++j) {
            const uint64_t expected = method == 2 || method == 3 ?
                                      UINT64_C(0xa5a5a5a5a5a5a5a5) : pattern(source, j);

            if (area[i].data[j] != expected) {
                return 0;
            }
        }
    }

    return 1;
}

uint32_t run_test(volatile uint32_t *report)
{
    const size_t count = sizeof(kib) / sizeof(kib[0]);
    volatile uint32_t *out = report + REPORT_WORDS;

    begin_report(report);
    if (sizeof(node_t) != LINE || count * (1 + METHODS * RUNS * (1 + EVENTS)) > PAYLOAD_WORDS) {
        return 1;
    }

    select_events();
    for (size_t i = 0; i < count; ++i) {
        const size_t bytes = kib[i] * 1024;
        const size_t lines = bytes / LINE;
        const size_t hops = ((HOPS + lines - 1) / lines) * lines;

        *out++ = kib[i];
        for (int order = 0; order < 2; ++order) {
            link_nodes(AREA, lines, order);
            if (chase(AREA, lines) != AREA) {
                return 2;
            }

            for (int r = 0; r < RUNS; ++r) {
                const uint32_t start = sample_begin();
                node_t *end = chase(AREA, hops);

                sample_end(start, out);
                if (end != AREA) {
                    return 3;
                }

                out += 1 + EVENTS;
            }
        }

        for (unsigned method = 0; method < METHODS - 2; ++method) {
            if (!stream_test(method, bytes, out)) {
                return 4 + method;
            }

            out += RUNS * (1 + EVENTS);
        }
    }

    report[21] = (uint32_t)(out - (report + REPORT_WORDS));

    return TEST_OK;
}
