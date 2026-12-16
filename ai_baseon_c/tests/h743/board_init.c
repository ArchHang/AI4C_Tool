/**
 * @file board_init.c
 * @brief H743XIH6 相机板离线推理测试。复用目标 Cube 工程的 FMC 引脚和时序。
 *
 * 仅供复位后在 AXI SRAM 启动，向量表和栈由启动代码配置。测试期间关中断，
 * HAL 超时由 DWT 计数提供。初始化不使用摄像头、串口、存储卡或外部 Flash。
 */

#include <stdint.h>

#include "fmc.h"

#define BOARD_HZ UINT32_C(480000000)
#define BOARD_SDRAM_BASE UINT32_C(0xd0000000)
#define BOARD_SDRAM_BYTES UINT32_C(0x04000000)
#define BOARD_ERROR ((volatile uint32_t *)(uintptr_t)UINT32_C(0x20000004))

/* 错误码放在 DTCM 中，调试器可以直接读取，无需刷新数据缓存。 */
static _Noreturn void board_fail(uint32_t code)
{
    *BOARD_ERROR = code;
    __DSB();

    for (;;) {
        __NOP();
    }
}

/** 供外部 Cube 工程的 FMC 初始化回调。 */
void Error_Handler(void)
{
    board_fail(UINT32_C(0xe7430001));
}

static void board_counter_start(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    __DSB();
    DWT->LAR = UINT32_C(0xc5acce55);
    DWT->CYCCNT = 0u;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    __DSB();
    __ISB();

    if ((DWT->CTRL & DWT_CTRL_NOCYCCNT_Msk) != 0u || DWT->CYCCNT == 0u) {
        board_fail(UINT32_C(0xe7430002));
    }
}

/** 保持 HAL 接口兼容，变更主频后也不启动 SysTick。 */
HAL_StatusTypeDef HAL_InitTick(uint32_t priority)
{
    (void)priority;
    return HAL_OK;
}

/** 仅用于启动期间的短等待。按当前主频累加整毫秒，支持周期计数回绕。 */
uint32_t HAL_GetTick(void)
{
    static uint32_t last;
    static uint32_t ticks;
    const uint32_t per_ms = SystemCoreClock / 1000u;
    const uint32_t elapsed = (DWT->CYCCNT - last) / per_ms;

    last += elapsed * per_ms;
    ticks += elapsed;

    return ticks;
}

static void board_wait_voltage(void)
{
    const uint32_t start = HAL_GetTick();

    while (__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY) == 0u) {
        if (HAL_GetTick() - start >= 100u) {
            board_fail(UINT32_C(0xe7430003));
        }
    }
}

/* 目标板的 25 MHz 晶振和 Rev V 内核，先调节供电，再切入 480 MHz。 */
static void board_clock_init(void)
{
    RCC_OscInitTypeDef osc = {0};
    RCC_ClkInitTypeDef clocks = {0};

    if (HSE_VALUE != 25000000u || HAL_PWREx_ConfigSupply(PWR_LDO_SUPPLY) != HAL_OK) {
        board_fail(UINT32_C(0xe7430004));
    }

    __HAL_RCC_SYSCFG_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);
    board_wait_voltage();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0);
    board_wait_voltage();

    osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    osc.HSEState = RCC_HSE_ON;
    osc.PLL.PLLState = RCC_PLL_ON;
    osc.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    osc.PLL.PLLM = 5u;
    osc.PLL.PLLN = 192u;
    osc.PLL.PLLP = 2u;
    osc.PLL.PLLQ = 2u;
    osc.PLL.PLLR = 2u;
    osc.PLL.PLLRGE = RCC_PLL1VCIRANGE_2;
    osc.PLL.PLLVCOSEL = RCC_PLL1VCOWIDE;

    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        board_fail(UINT32_C(0xe7430005));
    }

    /* 保持 AHB 240 MHz，各 APB 120 MHz。 */
    clocks.ClockType = RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_D1PCLK1
                       | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2 | RCC_CLOCKTYPE_D3PCLK1;
    clocks.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clocks.SYSCLKDivider = RCC_SYSCLK_DIV1;
    clocks.AHBCLKDivider = RCC_HCLK_DIV2;
    clocks.APB1CLKDivider = RCC_APB1_DIV2;
    clocks.APB2CLKDivider = RCC_APB2_DIV2;
    clocks.APB3CLKDivider = RCC_APB3_DIV2;
    clocks.APB4CLKDivider = RCC_APB4_DIV2;

    if (HAL_RCC_ClockConfig(&clocks, FLASH_LATENCY_4) != HAL_OK || SystemCoreClock != BOARD_HZ
        || HAL_RCC_GetHCLKFreq() != BOARD_HZ / 2u) {
        board_fail(UINT32_C(0xe7430006));
    }
}

#if defined(BOARD_EXTERNAL_WORKSPACE)
/* 仅适用于本板 25 MHz 晶振和 32 位 SDRAM 的独立 RAM 测试。
 * 只修改测试副本中 FMC 的 PLL2R 分频，系统时钟和 APB 分频不变。 */
#define BOARD_PLL2_R 3u
#define BOARD_SDCLK_MHZ (192u / BOARD_PLL2_R / 2u)
#define BOARD_REFRESH (BOARD_SDCLK_MHZ * 6u - 20u)

/** 外部工程配置不匹配时中止，避免误改同一 PLL 的其他使用者。 */
HAL_StatusTypeDef board_fmc_clock(RCC_PeriphCLKInitTypeDef *config)
{
    if (config->PeriphClockSelection != RCC_PERIPHCLK_FMC
        || config->FmcClockSelection != RCC_FMCCLKSOURCE_PLL2
        || config->PLL2.PLL2M != 25u || config->PLL2.PLL2N != 192u
        || config->PLL2.PLL2FRACN != 0u) {
        return HAL_ERROR;
    }

    config->PLL2.PLL2R = BOARD_PLL2_R;
    return HAL_RCCEx_PeriphCLKConfig(config);
}

/** 与测试时钟同步更新刷新计数，保留原工程的 6 微秒预算和 20 周期裕量。 */
HAL_StatusTypeDef board_fmc_refresh(SDRAM_HandleTypeDef *memory, uint32_t project_count)
{
    (void)project_count;

    if (memory->Instance != FMC_SDRAM_DEVICE || memory->Init.SDBank != FMC_SDRAM_BANK2
        || memory->Init.SDClockPeriod != FMC_SDRAM_CLOCK_PERIOD_2) {
        return HAL_ERROR;
    }

    return HAL_SDRAM_ProgramRefreshRate(memory, BOARD_REFRESH);
}

/** 读取实际寄存器，拒绝未生效的重定向和时钟配置。 */
static void board_verify_fmc(void)
{
    const uint32_t dividers = RCC->PLL2DIVR;
    const uint32_t divisor = (dividers & RCC_PLL2DIVR_R2) >> RCC_PLL2DIVR_R2_Pos;
    const uint32_t refresh = FMC_SDRAM_DEVICE->SDRTR & FMC_SDRTR_COUNT;

    if ((RCC->D1CCIPR & RCC_D1CCIPR_FMCSEL) != RCC_FMCCLKSOURCE_PLL2
        || ((RCC->PLLCKSELR & RCC_PLLCKSELR_DIVM2) >> RCC_PLLCKSELR_DIVM2_Pos) != 25u
        || (dividers & RCC_PLL2DIVR_N2) != 191u || divisor + 1u != BOARD_PLL2_R
        || (FMC_SDRAM_DEVICE->SDCR[0] & FMC_SDCRx_SDCLK) != FMC_SDRAM_CLOCK_PERIOD_2
        || (refresh >> FMC_SDRTR_COUNT_Pos) != BOARD_REFRESH) {
        board_fail(UINT32_C(0xe7430009));
    }
}
#endif

/** 先在未启用缓存的情况下检查 SDRAM，再配置普通回写内存。 */
static void board_memory_init(void)
{
    MPU_Region_InitTypeDef memory = {0};
    volatile uint32_t *const sdram = (volatile uint32_t *)(uintptr_t)BOARD_SDRAM_BASE;
    const uint32_t words = BOARD_SDRAM_BYTES / sizeof(uint32_t);

    /* 只开启 FMC 引脚所属的端口，不执行相机和显示器的 GPIO 初始化。 */
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_ENABLE();
    __HAL_RCC_GPIOF_CLK_ENABLE();
    __HAL_RCC_GPIOG_CLK_ENABLE();
    __HAL_RCC_GPIOH_CLK_ENABLE();
    __HAL_RCC_GPIOI_CLK_ENABLE();
    MX_FMC_Init();

#if defined(BOARD_EXTERNAL_WORKSPACE)
    board_verify_fmc();
#endif

    /* 缓存关闭时写入相异的地址标记，检查地址线折返与刷新失效。 */
    sdram[0] = UINT32_C(0xa55a5aa5);

    for (uint32_t i = 1u; i < words; i <<= 1u) {
        sdram[i] = i ^ UINT32_C(0x5aa5a55a);
    }

    __DSB();
    HAL_Delay(2u);

    if (sdram[0] != UINT32_C(0xa55a5aa5)) {
        board_fail(UINT32_C(0xe7430007));
    }

    for (uint32_t i = 1u; i < words; i <<= 1u) {
        if (sdram[i] != (i ^ UINT32_C(0x5aa5a55a))) {
            board_fail(UINT32_C(0xe7430008));
        }
    }

    /* SDRAM 仅保存数据。设为普通回写内存，其余区域沿用内核默认属性。 */
    HAL_MPU_Disable();
    memory.Enable = MPU_REGION_ENABLE;
    memory.Number = MPU_REGION_NUMBER0;
    memory.BaseAddress = BOARD_SDRAM_BASE;
    memory.Size = MPU_REGION_SIZE_64MB;
    memory.TypeExtField = MPU_TEX_LEVEL1;
    memory.AccessPermission = MPU_REGION_FULL_ACCESS;
    memory.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
    memory.IsShareable = MPU_ACCESS_NOT_SHAREABLE;
    memory.IsCacheable = MPU_ACCESS_CACHEABLE;
    memory.IsBufferable = MPU_ACCESS_BUFFERABLE;
    HAL_MPU_ConfigRegion(&memory);
    HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
}

/** 用独立的 32 位定时器检查 DWT 回绕。APB1 为 120 MHz，TIM2 为 240 MHz。 */
static void board_timer_init(void)
{
    __HAL_RCC_TIM2_CLK_ENABLE();
    __HAL_RCC_TIM2_FORCE_RESET();
    __HAL_RCC_TIM2_RELEASE_RESET();

    TIM2->PSC = 239u;
    TIM2->ARR = UINT32_MAX;
    TIM2->EGR = TIM_EGR_UG;
    TIM2->CR1 = TIM_CR1_CEN;
    __DSB();
}

/** 读取微秒计数，调用方采用无符号差值。 */
uint32_t board_time_us(void)
{
    return TIM2->CNT;
}

/** 初始化板级资源，失败时将错误码写入 DTCM 并停在原处。 */
void board_init(void)
{
    board_counter_start();
    board_clock_init();
    board_timer_init();
    board_memory_init();

    SCB_EnableICache();
    SCB_EnableDCache();
}

/** 交还 SDRAM 给调试器前，确保处理器没有待写回的脏行。 */
void board_sync(void)
{
    SCB_CleanInvalidateDCache();
    __DSB();
}

/** 调试器写入完成后仅失效 SDRAM 行，保留内部 AXI 存储区的修改。 */
void board_invalidate(void)
{
    SCB_InvalidateDCache_by_Addr((void *)(uintptr_t)BOARD_SDRAM_BASE, (int32_t)BOARD_SDRAM_BYTES);
    __DSB();
    __ISB();
}
