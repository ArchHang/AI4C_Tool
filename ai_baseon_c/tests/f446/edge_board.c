/** @file edge_board.c
 *  @brief Publish the model suite results to reserved SRAM, independently of serial I/O.
 */

#include <stdint.h>

#include "suite.h"

#ifdef EDGE_USE_RTOS_CLOCK
extern void edge_clock_configure(void);
extern uint32_t SystemCoreClock;
#endif

#define EDGE_REGISTER(address) (*(volatile uint32_t *)(uintptr_t)(address))
#define EDGE_MAIL_WORDS 4096u

static volatile uint32_t *const mailbox = (volatile uint32_t *)(uintptr_t)UINT32_C(0x20000000);
static uint32_t next_word = 4u;

/* Export ordering and completion state together so the host can reject partial data. */
static void edge_finish(uint32_t state)
{
    mailbox[2] = next_word;
    __asm__ volatile("dmb" ::: "memory");
    mailbox[1] = state;
    __asm__ volatile("dsb" ::: "memory");
}

void edge_put(uint32_t value)
{
    if (next_word >= EDGE_MAIL_WORDS) {
        edge_finish(UINT32_C(0x4f564552)); /* OVER */

        for (;;) {
        }
    }

    mailbox[next_word++] = value;
}

uint32_t edge_ticks(void)
{
    return EDGE_REGISTER(UINT32_C(0xe0001004));
}

int run_models(void)
{
    mailbox[0] = UINT32_C(0x45444745); /* EDGE */
    mailbox[1] = 0u;
    mailbox[3] = EDGE_SUITE_ID;
    EDGE_REGISTER(UINT32_C(0xe000edfc)) |= UINT32_C(1) << 24; /* DEMCR.TRCENA */
    EDGE_REGISTER(UINT32_C(0xe0001000)) |= UINT32_C(1);       /* DWT_CTRL.CYCCNTENA */
#ifdef EDGE_USE_RTOS_CLOCK
    edge_clock_configure();
#endif
    edge_put(EDGE_REGISTER(UINT32_C(0x40023808))); /* RCC_CFGR, including clock source. */
    edge_put(EDGE_REGISTER(UINT32_C(0x40023c00))); /* FLASH_ACR */
#ifdef EDGE_USE_RTOS_CLOCK
    edge_put(EDGE_REGISTER(UINT32_C(0x40023804))); /* RCC_PLLCFGR */
    edge_put(EDGE_REGISTER(UINT32_C(0x40023800))); /* RCC_CR */
    edge_put(SystemCoreClock);
#endif

    for (uint32_t i = 0; i < sizeof(edge_cases) / sizeof(edge_cases[0]); i++) {
        edge_put(i);

        int status = edge_cases[i]();

        if (status != 0) {
            edge_put((uint32_t)status);
            edge_finish(UINT32_C(0x4641494c)); /* FAIL */
            return status;
        }
    }

    edge_finish(UINT32_C(0x444f4e45)); /* DONE */

    return 0;
}
