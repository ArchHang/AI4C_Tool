/** @file mb_uart.c
 *  @brief Polled UARTLite console for the PetaLogix Spartan-3A DSP reference design.
 */

#include <stdint.h>

/* Hardware access is confined to this guest port. TX data/status are at +4/+8. */
#define UARTLITE_BASE UINT32_C(0x84000000)
#define UARTLITE_TX_FULL UINT32_C(0x08)

void qemu_write(const char *text)
{
    volatile uint32_t *const uart = (volatile uint32_t *)(uintptr_t)UARTLITE_BASE;

    while (*text != '\0') {
        while ((uart[2] & UARTLITE_TX_FULL) != 0u) {
            /* The console consumes each character through the emulated UART. */
        }

        uart[1] = (uint8_t)*text;
        text++;
    }
}

void qemu_finish(int32_t status)
{
    qemu_write(status == 0 ? "GUEST EXIT OK\n" : "GUEST EXIT FAILED\n");
}
