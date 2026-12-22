/** @file train.c
 *  @brief FS01 专用 OCM 训练入口。只在上位机独占验证启动环和未启用 DDR 时使用。
 */
#include "bench.h"
#include "fd_ddr_init.h"

#define MMIO(addr) (*(volatile uint32_t *)(uintptr_t)(addr))
enum { MAX_POLLS = 1000000, LOG_WORD = 32 };
extern int ddr_init_by_params(const ddr_params_t *config);
extern void abort_training(uint32_t code) __attribute__((noreturn));
static volatile uint32_t *data;
static size_t length;

/* 仅保存 SDK 的格式串用于排障。跳过格式化，完全不初始化串口。 */
int al_printf(const char *format, ...)
{
    volatile unsigned char *log = (volatile unsigned char *)(data + LOG_WORD);

    while (*format && length < (PAYLOAD_WORDS - LOG_WORD) * 4u) {
        log[length++] = (unsigned char)*format++;
    }

    return 0;
}

/* 同库内无界的等待改成有限轮询。超时走启动代码的统一恢复路径。 */
void __wrap_pll_ddr_waitLock(void)
{
    for (unsigned i = 0; i < MAX_POLLS; ++i) {
        if (MMIO(0xf8420180u) & 1u) {
            return;
        }
    }

    abort_training(0xdd01u);
}

extern int __real_dr1x90_field_wait(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

int __wrap_dr1x90_field_wait(uint32_t offset, uint32_t shift, uint32_t mask, uint32_t value,
                             uint32_t count)
{
    const uint32_t bound = count > MAX_POLLS ? MAX_POLLS : count;
    const int status = __real_dr1x90_field_wait(offset, shift, mask, value, bound);

    if (status && count > MAX_POLLS) {
        data[10] = offset;
        data[11] = mask;
        data[12] = value;
        abort_training(0xdd02u);
    }

    return status;
}

/* 来自 HPF 的 8 组动态 I/O 使能字段。绝不运行完整的平台初始化脚本。 */
static void configure_glue(void)
{
    static const uint32_t offsets[] = {0x1c, 0x20, 0x24, 0x2c, 0x30};
    static const uint32_t masks[] = {0xffffffff, 0xffff, 0x70000000, 0xffffffff, 0xffff};

    for (unsigned group = 0; group < 8; ++group) {
        const uintptr_t base = 0xf8428000u + 4096u * group;

        for (unsigned i = 0; i < 5; ++i) {
            MMIO(base + offsets[i]) &= ~masks[i];
        }
    }

    __asm__ volatile("dsb sy" : : : "memory");
}

uint32_t run_test(volatile uint32_t *report)
{
    /* FD 的参数接口不读取 io_vol。此处记录实板供电，未设置任何电源控制。 */
    const ddr_params_t params = {
        .osc_clk = 33333333, .type = DDR3_TYPE, .speed = 1333, .dq_width = 16,
        .io_vol = 1.35f, .verf = DDR_VREF_INT, .dram_width = 16, .speed_bin_index = 6,
        .dram_density = 4096, .addr_map = ROW_COL_BANK, .training = 1,
        .dram_drv = 40, .dram_odt = 40, .host_drv_ac = 40, .host_drv_dx = 40, .host_odt_dx = 40
    };

    begin_report(report);
    data = report + REPORT_WORDS;
    data[0] = MMIO(0xf8801074u);
    data[1] = MMIO(0xf84211bcu);
    data[2] = MMIO(0xf8421004u);
    if ((data[0] & 0x4000u) || (data[1] & 1u) || (data[2] & 7u) || (report[5] & 0xffffffu)) {
        return 0xdd03u;
    }

    configure_glue();
    data[3] = (uint32_t)ddr_init_by_params(&params);
    __asm__ volatile("dsb sy" : : : "memory");
    data[4] = MMIO(0xf8801074u);
    data[5] = MMIO(0xf84211bcu);
    data[6] = MMIO(0xf8421004u);
    data[7] = MMIO(0xf8420180u);
    data[8] = (uint32_t)length;
    report[21] = LOG_WORD + ((uint32_t)length + 3u) / 4u;
    if (data[3] || !(data[4] & 0x4000u) || !(data[5] & 1u) || (data[6] & 7u) != 1u
        || !(data[7] & 1u)) {
        return 0xdd04u;
    }

    return TEST_OK;
}
