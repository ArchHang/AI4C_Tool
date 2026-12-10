/** @file edge_clock.c
 *  @brief Apply the speaker RTOS board's clock recipe to the isolated numerical test.
 */

#include <stdint.h>

#include "stm32f4xx_hal.h"

/* The reset handler masks interrupts. Let the HAL measure oscillator timeouts
 * from the free-running cycle counter during its short startup at reset HSI. */
uint32_t HAL_GetTick(void)
{
    return DWT->CYCCNT / (HSI_VALUE / 1000u);
}

HAL_StatusTypeDef HAL_InitTick(uint32_t priority)
{
    (void)priority;

    return HAL_OK;
}

void Error_Handler(void)
{
    volatile uint32_t *const status = (volatile uint32_t *)(uintptr_t)UINT32_C(0x20000004);

    *status = UINT32_C(0x434c4b45); /* CLKE */
    __DSB();

    for (;;) {
    }
}

/* Same F446 clock tree as the production speaker benchmark: 8 MHz HSE,
 * 336 MHz PLL VCO, 168 MHz AHB, 42/84 MHz APB1/APB2 and five Flash wait states. */
static void system_clock_config(void)
{
    RCC_OscInitTypeDef oscillator = {0};
    RCC_ClkInitTypeDef clock = {0};
    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);
    oscillator.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    oscillator.HSEState = RCC_HSE_ON;
    oscillator.PLL.PLLState = RCC_PLL_ON;
    oscillator.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    oscillator.PLL.PLLM = 8u;
    oscillator.PLL.PLLN = 336u;
    oscillator.PLL.PLLP = RCC_PLLP_DIV2;
    oscillator.PLL.PLLQ = 7u;
    oscillator.PLL.PLLR = 2u;
    if (HAL_RCC_OscConfig(&oscillator) != HAL_OK) {
        Error_Handler();
    }

    clock.ClockType =
        RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    clock.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clock.AHBCLKDivider = RCC_SYSCLK_DIV1;
    clock.APB1CLKDivider = RCC_HCLK_DIV4;
    clock.APB2CLKDivider = RCC_HCLK_DIV2;
    if (HAL_RCC_ClockConfig(&clock, FLASH_LATENCY_5) != HAL_OK) {
        Error_Handler();
    }
}

void edge_clock_configure(void)
{
    if (HAL_Init() != HAL_OK) {
        Error_Handler();
    }

    system_clock_config();
    SystemCoreClockUpdate();
    if (SystemCoreClock != UINT32_C(168000000)) {
        Error_Handler();
    }
}
