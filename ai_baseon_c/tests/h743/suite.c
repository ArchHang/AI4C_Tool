/** @file suite.c
 *  @brief 通过 DTCM 交换结果。装入和校验模型时不占用串口。
 */
#include <stdint.h>
#include <string.h>

#include "suite.h"

#define H7_REG(address) (*(volatile uint32_t *)(uintptr_t)(address))
#define H7_WORDS 24575u
#define H7_GO UINT32_C(0x474f2121)

extern void board_init(void);
extern void board_sync(void);
extern void board_invalidate(void);
extern const uint8_t payload_start[];
extern const uint8_t payload_end[];
extern uint8_t scratch_start[];
extern uint8_t scratch_end[];

static volatile uint32_t *const mailbox = (volatile uint32_t *)(uintptr_t)UINT32_C(0x20000000);
static uint32_t next_word = 9u;

/** 先发布记录长度，最后更新状态，避免主机接受尚未写完的结果。 */
static void publish(uint32_t state)
{
    mailbox[2] = next_word;
    __asm__ volatile("dmb" ::: "memory");
    mailbox[1] = state;
    __asm__ volatile("dsb" ::: "memory");
}

void edge_put(uint32_t value)
{
    if (next_word >= H7_WORDS) {
        publish(UINT32_C(0x4f564552));

        for (;;) {
        }
    }

    mailbox[next_word++] = value;
}

uint32_t edge_ticks(void)
{
    return H7_REG(0xe0001004);
}

/* 主机在 DTCM 的最后一个保留字传入 Adler-32。每 4096 字节取模，
 * 避免 32 位累加器溢出。校验发生在计时区间外。 */
static uint32_t payload_checksum(void)
{
    const uint8_t *cursor = payload_start;
    uintptr_t remaining = (uintptr_t)payload_end - (uintptr_t)payload_start;
    uint32_t low = 1u;
    uint32_t high = 0u;

    while (remaining != 0u) {
        const uintptr_t chunk = remaining > 4096u ? 4096u : remaining;

        for (uintptr_t i = 0u; i < chunk; i++) {
            low += *cursor++;
            high += low;
        }

        low %= 65521u;
        high %= 65521u;
        remaining -= chunk;
    }

    return (high << 16) | low;
}

/** 先完成片外 RAM 初始化和检查，等待主机传完权重再开始计时。 */
int run_models(void)
{
    mailbox[0] = UINT32_C(0x45444745);
    mailbox[1] = 0u;
    mailbox[3] = EDGE_SUITE_ID;
    mailbox[8] = 0u;
    board_init();
    mailbox[4] = H7_REG(0x58024410); /* RCC_CFGR */
    mailbox[5] = H7_REG(0x52002000); /* FLASH_ACR */
    mailbox[6] = H7_REG(0xe000ed14); /* SCB_CCR */
    mailbox[7] = H7_REG(0x58024430); /* RCC_PLL1DIVR */
    board_sync();
    publish(UINT32_C(0x52445921));

    while (mailbox[8] != H7_GO) {
    }

    board_invalidate();

    if (payload_checksum() != mailbox[H7_WORDS]) {
        publish(UINT32_C(0x42414431)); /* BAD1 */
        return 1;
    }

    (void)memset(scratch_start, 0, (uintptr_t)scratch_end - (uintptr_t)scratch_start);

    for (uint32_t i = 0; i < sizeof(edge_cases) / sizeof(edge_cases[0]); i++) {
        int status;

        edge_put(i);
        status = edge_cases[i]();

        if (status != 0) {
            edge_put((uint32_t)status);
            publish(UINT32_C(0x4641494c));
            return status;
        }
    }

    board_sync();

    if (payload_checksum() != mailbox[H7_WORDS]) {
        publish(UINT32_C(0x42414432)); /* BAD2 */
        return 1;
    }

    publish(UINT32_C(0x444f4e45));
    return 0;
}
