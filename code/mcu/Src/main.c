/**
 ******************************************************************************
 * @file		main.c
 * @author	MCU Application Team
 * @brief	 Main program body
 ******************************************************************************
 * @attention
 *
 * <h2><center>&copy; Copyright (c) 2023 Puya Semiconductor Co.
 * All rights reserved.</center></h2>
 *
 * This software component is licensed by Puya under BSD 3-Clause license,
 * the "License"; You may not use this file except in compliance with the
 * License. You may obtain a copy of the License at:
 *												opensource.org/licenses/BSD-3-Clause
 *
 ******************************************************************************
 * @attention
 *
 * <h2><center>&copy; Copyright (c) 2016 STMicroelectronics.
 * All rights reserved.</center></h2>
 *
 * This software component is licensed by ST under BSD 3-Clause license,
 * the "License"; You may not use this file except in compliance with the
 * License. You may obtain a copy of the License at:
 *												opensource.org/licenses/BSD-3-Clause
 *
 ******************************************************************************
 */

/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "ws2812_spi.h"
#include <math.h>
#include <stdlib.h>

/* Private define ------------------------------------------------------------*/
#define RSTPIN_MODE_GPIO
#define WS2812_CONFIG_MAGIC 0x31574253UL
#define WS2812_CONFIG_VERSION 0x01U
#define WS2812_CONFIG_FLASH_ADDR 0x08004F80UL
#define WS2812_CONFIG_FLASH_PAGE_SIZE 0x00000080UL
#ifndef FLASH_TYPEERASE_PAGES
#define FLASH_TYPEERASE_PAGES 0x00U
#endif
#ifndef FLASH_TYPEPROGRAM_HALFWORD
#define FLASH_TYPEPROGRAM_HALFWORD 0x01U
#endif
/* Private variables ---------------------------------------------------------*/
UART_HandleTypeDef UartHandle;
SPI_HandleTypeDef Spi1Handle;
static uint8_t uart_rx_byte;
static char uart_line_buffer[256];
static uint8_t led_rgb[WS2812_NUM_LEDS][3];
/* Private user code ---------------------------------------------------------*/
/* Private macro -------------------------------------------------------------*/
/* Private function prototypes -----------------------------------------------*/
static void APP_SystemClockConfig(void);
static void APP_SPIConfig(void);
static void APP_UARTConfig(void);
static void APP_GPIOConfig(void);
static void APP_FlashOBProgram(void);
static int APP_ParseAndApplyLedFrame(const char *frame);
static void APP_RefreshWs2812(void);
static void APP_SetAllLedRgb(uint8_t red, uint8_t green, uint8_t blue);
static void APP_LoadLedConfigFromFlash(void);
static void APP_SaveLedConfigToFlash(void);
static uint16_t APP_CalcChecksum(const uint8_t *data, uint32_t length);
static int APP_Streq(const char *left, const char *right);
static HAL_StatusTypeDef APP_FlashWaitForNotBusy(uint32_t timeout_ms);
static HAL_StatusTypeDef APP_FlashErasePage(uint32_t page_address);
static HAL_StatusTypeDef APP_FlashProgramPage(uint32_t page_address, uint32_t *data_address);

/**
 * @brief	Main program.
 * @retval int
 */
int main(void)
{
	/* Reset of all peripherals, Initializes the Systick. */
	HAL_Init();

	/* Configure the system clock */
	APP_SystemClockConfig();
/* Check RST pin mode */
#if defined(RSTPIN_MODE_GPIO)
	if (READ_BIT(FLASH->OPTR, FLASH_OPTR_NRST_MODE) == OB_RESET_MODE_RESET)
#else
	if (READ_BIT(FLASH->OPTR, FLASH_OPTR_NRST_MODE) == OB_RESET_MODE_GPIO)
#endif
	{
		/* Program OPTION byte */
		APP_FlashOBProgram();
	}
	APP_GPIOConfig();
	APP_SPIConfig();
	APP_UARTConfig();

	ws2812_init();
	APP_LoadLedConfigFromFlash();

	uint16_t line_index = 0;
	uint32_t heartbeat_tick = HAL_GetTick();
	uint8_t heartbeat_state = 0;
	uint32_t led_off_tick = 0;

	while (1)
	{
		if (HAL_UART_Receive(&UartHandle, &uart_rx_byte, 1, 10) == HAL_OK)
		{
			HAL_GPIO_WritePin(GPIOA, GPIO_PIN_0, GPIO_PIN_SET);
			led_off_tick = HAL_GetTick() + 50U;

			if (uart_rx_byte == '\r')
			{
				continue;
			}

			if (uart_rx_byte == '\n')
			{
				uart_line_buffer[line_index] = '\0';
				if (line_index > 0)
				{
					if (APP_Streq(uart_line_buffer, "SAVE"))
					{
						APP_SaveLedConfigToFlash();
					}
					else if (APP_Streq(uart_line_buffer, "LOAD"))
					{
						APP_LoadLedConfigFromFlash();
					}
					else
					{
						APP_ParseAndApplyLedFrame(uart_line_buffer);
					}
				}
				line_index = 0;
			}
			else if (line_index < (sizeof(uart_line_buffer) - 1))
			{
				uart_line_buffer[line_index++] = (char)uart_rx_byte;
			}
			else
			{
				line_index = 0;
			}
		}

		if ((HAL_GetTick() - heartbeat_tick) >= 1000U)
		{
			heartbeat_state ^= 1U;
			heartbeat_tick = HAL_GetTick();
		}

		if ((led_off_tick != 0U) && (HAL_GetTick() >= led_off_tick))
		{
			HAL_GPIO_WritePin(GPIOA, GPIO_PIN_0, heartbeat_state ? GPIO_PIN_SET : GPIO_PIN_RESET);
			led_off_tick = 0;
		}
		else if (led_off_tick == 0U)
		{
			HAL_GPIO_WritePin(GPIOA, GPIO_PIN_0, heartbeat_state ? GPIO_PIN_SET : GPIO_PIN_RESET);
		}
	}
}

static void APP_GPIOConfig(void)
{
	__HAL_RCC_GPIOA_CLK_ENABLE();

	GPIO_InitTypeDef GPIO_InitStruct = {0};
	GPIO_InitStruct.Pin = GPIO_PIN_0;
	GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
	GPIO_InitStruct.Pull = GPIO_NOPULL;
	GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
	HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);
	HAL_GPIO_WritePin(GPIOA, GPIO_PIN_0, GPIO_PIN_RESET);
}

static void APP_UARTConfig(void)
{
	/* Initialize USART */
	UartHandle.Instance = USART1;
	UartHandle.Init.BaudRate = 115200;
	UartHandle.Init.WordLength = UART_WORDLENGTH_8B;
	UartHandle.Init.StopBits = UART_STOPBITS_1;
	UartHandle.Init.Parity = UART_PARITY_NONE;
	UartHandle.Init.HwFlowCtl = UART_HWCONTROL_NONE;
	UartHandle.Init.Mode = UART_MODE_TX_RX;
	UartHandle.Init.OverSampling = UART_OVERSAMPLING_16;
	UartHandle.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
	if (HAL_UART_Init(&UartHandle) != HAL_OK)
	{
		APP_ErrorHandler();
	}
}

static void APP_RefreshWs2812(void)
{
	for (uint16_t led_no = 0; led_no < WS2812_NUM_LEDS; ++led_no)
	{
		ws2812_pixel(led_no, led_rgb[led_no][0], led_rgb[led_no][1], led_rgb[led_no][2]);
	}

	ws2812_send_spi();
}

static void APP_SetAllLedRgb(uint8_t red, uint8_t green, uint8_t blue)
{
	for (uint16_t led_no = 0; led_no < WS2812_NUM_LEDS; ++led_no)
	{
		led_rgb[led_no][0] = red;
		led_rgb[led_no][1] = green;
		led_rgb[led_no][2] = blue;
	}

	APP_RefreshWs2812();
}

static uint16_t APP_CalcChecksum(const uint8_t *data, uint32_t length)
{
	uint16_t checksum = 0;

	for (uint32_t index = 0; index < length; ++index)
	{
		checksum = (uint16_t)(checksum + data[index]);
	}

	return checksum;
}

static int APP_Streq(const char *left, const char *right)
{
	while ((*left != '\0') && (*right != '\0'))
	{
		if (*left != *right)
		{
			return 0;
		}
		left++;
		right++;
	}

	return (*left == '\0') && (*right == '\0');
}

static void APP_LoadLedConfigFromFlash(void)
{
	const uint8_t *flash_bytes = (const uint8_t *)WS2812_CONFIG_FLASH_ADDR;
	uint8_t record[64];

	for (uint32_t index = 0; index < sizeof(record); ++index)
	{
		record[index] = flash_bytes[index];
	}

	if ((record[0] != (uint8_t)(WS2812_CONFIG_MAGIC & 0xFFU)) ||
	    (record[1] != (uint8_t)((WS2812_CONFIG_MAGIC >> 8) & 0xFFU)) ||
	    (record[2] != (uint8_t)((WS2812_CONFIG_MAGIC >> 16) & 0xFFU)) ||
	    (record[3] != (uint8_t)((WS2812_CONFIG_MAGIC >> 24) & 0xFFU)) ||
	    (record[4] != WS2812_CONFIG_VERSION) ||
	    (record[5] != WS2812_NUM_LEDS))
	{
		APP_SetAllLedRgb(0, 0, 0);
		return;
	}

	uint16_t stored_checksum = (uint16_t)(record[62] | ((uint16_t)record[63] << 8));
	if (stored_checksum != APP_CalcChecksum(record, 62U))
	{
		APP_SetAllLedRgb(0, 0, 0);
		return;
	}

	for (uint16_t led_no = 0; led_no < WS2812_NUM_LEDS; ++led_no)
	{
		uint32_t offset = 8U + ((uint32_t)led_no * 3U);
		led_rgb[led_no][0] = record[offset + 0U];
		led_rgb[led_no][1] = record[offset + 1U];
		led_rgb[led_no][2] = record[offset + 2U];
	}

	APP_RefreshWs2812();
}

static void APP_SaveLedConfigToFlash(void)
{
	uint8_t record[64] = {0};
	uint32_t page_buffer[WS2812_CONFIG_FLASH_PAGE_SIZE / 4U];

	record[0] = (uint8_t)(WS2812_CONFIG_MAGIC & 0xFFU);
	record[1] = (uint8_t)((WS2812_CONFIG_MAGIC >> 8) & 0xFFU);
	record[2] = (uint8_t)((WS2812_CONFIG_MAGIC >> 16) & 0xFFU);
	record[3] = (uint8_t)((WS2812_CONFIG_MAGIC >> 24) & 0xFFU);
	record[4] = WS2812_CONFIG_VERSION;
	record[5] = WS2812_NUM_LEDS;

	for (uint16_t led_no = 0; led_no < WS2812_NUM_LEDS; ++led_no)
	{
		uint32_t offset = 8U + ((uint32_t)led_no * 3U);
		record[offset + 0U] = led_rgb[led_no][0];
		record[offset + 1U] = led_rgb[led_no][1];
		record[offset + 2U] = led_rgb[led_no][2];
	}

	uint16_t checksum = APP_CalcChecksum(record, 62U);
	record[62] = (uint8_t)(checksum & 0xFFU);
	record[63] = (uint8_t)((checksum >> 8) & 0xFFU);

	for (uint32_t index = 0; index < (WS2812_CONFIG_FLASH_PAGE_SIZE / 4U); ++index)
	{
		page_buffer[index] = 0xFFFFFFFFUL;
	}

	for (uint32_t index = 0; index < sizeof(record); ++index)
	{
		((uint8_t *)page_buffer)[index] = record[index];
	}

	HAL_FLASH_Unlock();
	if (APP_FlashErasePage(WS2812_CONFIG_FLASH_ADDR) != HAL_OK)
	{
		HAL_FLASH_Lock();
		return;
	}

	if (APP_FlashProgramPage(WS2812_CONFIG_FLASH_ADDR, page_buffer) != HAL_OK)
	{
		HAL_FLASH_Lock();
		return;
	}

	HAL_FLASH_Lock();
}

static HAL_StatusTypeDef APP_FlashWaitForNotBusy(uint32_t timeout_ms)
{
	uint32_t timeout = HAL_GetTick() + timeout_ms;

	while ((__HAL_FLASH_GET_FLAG(FLASH_FLAG_BSY)) != 0U)
	{
		if (HAL_GetTick() >= timeout)
		{
			return HAL_TIMEOUT;
		}
	}

	__HAL_FLASH_CLEAR_FLAG(FLASH_FLAG_EOP | FLASH_FLAG_ALL_ERRORS);
	return HAL_OK;
}

static HAL_StatusTypeDef APP_FlashErasePage(uint32_t page_address)
{
	HAL_StatusTypeDef status = APP_FlashWaitForNotBusy(HAL_MAX_DELAY);
	if (status != HAL_OK)
	{
		return status;
	}

	SET_BIT(FLASH->CR, FLASH_CR_PER);
	*(__IO uint32_t *)(page_address) = 0xFF;

	status = APP_FlashWaitForNotBusy(HAL_MAX_DELAY);
	CLEAR_BIT(FLASH->CR, FLASH_CR_PER);
	return status;
}

static HAL_StatusTypeDef APP_FlashProgramPage(uint32_t page_address, uint32_t *data_address)
{
	uint8_t index = 0;
	uint32_t destination = page_address;
	uint32_t *source = data_address;
	uint32_t primask_bit;
	HAL_StatusTypeDef status;

	status = APP_FlashWaitForNotBusy(HAL_MAX_DELAY);
	if (status != HAL_OK)
	{
		return status;
	}

	SET_BIT(FLASH->CR, FLASH_CR_PG);
	primask_bit = __get_PRIMASK();
	__disable_irq();

	while (index < 32U)
	{
		*(uint32_t *)destination = *source;
		source += 1U;
		destination += 4U;
		index++;
		if (index == 31U)
		{
			SET_BIT(FLASH->CR, FLASH_CR_PGSTRT);
		}
	}

	__set_PRIMASK(primask_bit);
	status = APP_FlashWaitForNotBusy(HAL_MAX_DELAY);
	CLEAR_BIT(FLASH->CR, FLASH_CR_PG);
	return status;
}

static int APP_ParseAndApplyLedFrame(const char *frame)
{
	const char *cursor = frame;

	for (uint16_t led_no = 0; led_no < WS2812_NUM_LEDS; ++led_no)
	{
		char *end_pointer = NULL;
		unsigned long red = strtoul(cursor, &end_pointer, 10);
		if (end_pointer == cursor || red > 255U || *end_pointer != ',')
		{
			return -1;
		}

		cursor = end_pointer + 1;
		unsigned long green = strtoul(cursor, &end_pointer, 10);
		if (end_pointer == cursor || green > 255U || *end_pointer != ',')
		{
			return -1;
		}

		cursor = end_pointer + 1;
		unsigned long blue = strtoul(cursor, &end_pointer, 10);
		if (end_pointer == cursor || blue > 255U)
		{
			return -1;
		}

		cursor = end_pointer;
		if (led_no < (WS2812_NUM_LEDS - 1))
		{
			if (*cursor != ';')
			{
				return -1;
			}
			cursor += 1;
		}

		led_rgb[led_no][0] = (uint8_t)red;
		led_rgb[led_no][1] = (uint8_t)green;
		led_rgb[led_no][2] = (uint8_t)blue;
	}

	while (*cursor == ' ' || *cursor == '\t')
	{
		cursor++;
	}

	if (*cursor != '\0')
	{
		return -1;
	}

	APP_RefreshWs2812();
	return 0;
}

/**
 * @brief  Function to program option byte space
 * @param  None
 * @retval None
 */
static void APP_FlashOBProgram(void)
{
	FLASH_OBProgramInitTypeDef OBInitCfg = {0};

	HAL_FLASH_Unlock();	   /* Unlock FLASH */
	HAL_FLASH_OB_Unlock(); /* Unlock OPTION */

	/* Configure OPTION settings */
	OBInitCfg.OptionType = OPTIONBYTE_USER;
	OBInitCfg.USERType = OB_USER_BOR_EN | OB_USER_BOR_LEV | OB_USER_IWDG_SW | OB_USER_NRST_MODE | OB_USER_nBOOT1;

#if defined(RSTPIN_MODE_GPIO)
	/* Disable BOR/Enable BOR rising 3.2V, falling 3.1V/Software watchdog mode/GPIO functionality/System memory as boot area */
	OBInitCfg.USERConfig = OB_BOR_DISABLE | OB_BOR_LEVEL_3p1_3p2 | OB_IWDG_SW | OB_RESET_MODE_GPIO | OB_BOOT1_SYSTEM;
#else
	/* Disable BOR/Enable BOR rising 3.2V, falling 3.1V/Software watchdog mode/RST functionality/System memory as boot area */
	OBInitCfg.USERConfig = OB_BOR_DISABLE | OB_BOR_LEVEL_3p1_3p2 | OB_IWDG_SW | OB_RESET_MODE_RESET | OB_BOOT1_SYSTEM;
#endif

	/* Start option byte programming */
	HAL_FLASH_OBProgram(&OBInitCfg);

	HAL_FLASH_Lock();	 /* Lock FLASH */
	HAL_FLASH_OB_Lock(); /* Lock OPTION */

	/* Generate a reset to load the option bytes */
	HAL_FLASH_OB_Launch();
}

static void APP_SPIConfig(void)
{
	__HAL_RCC_SPI1_CLK_ENABLE();
	__HAL_RCC_GPIOA_CLK_ENABLE();

	GPIO_InitTypeDef GPIO_InitStruct = {0};
	GPIO_InitStruct.Pin = GPIO_PIN_1;
	GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
	GPIO_InitStruct.Pull = GPIO_NOPULL;
	GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
	GPIO_InitStruct.Alternate = GPIO_AF10_SPI1;
	HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

	Spi1Handle.Instance = SPI1;
	/* The frequency after prescale should be below 8.25MHz */
	Spi1Handle.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_4;
	Spi1Handle.Init.Direction = SPI_DIRECTION_2LINES;
	Spi1Handle.Init.CLKPolarity = SPI_POLARITY_LOW;
	Spi1Handle.Init.CLKPhase = SPI_PHASE_1EDGE;
	Spi1Handle.Init.DataSize = SPI_DATASIZE_8BIT;
	Spi1Handle.Init.FirstBit = SPI_FIRSTBIT_MSB;
	Spi1Handle.Init.NSS = SPI_NSS_SOFT;
	Spi1Handle.Init.Mode = SPI_MODE_MASTER;
	if (HAL_SPI_DeInit(&Spi1Handle) != HAL_OK)
	{
		APP_ErrorHandler();
	}
	if (HAL_SPI_Init(&Spi1Handle) != HAL_OK)
	{
		APP_ErrorHandler();
	}
}

/**
 * @brief	System Clock Configuration
 * @param	None
 * @retval None
 */
static void APP_SystemClockConfig(void)
{
	RCC_OscInitTypeDef RCC_OscInitStruct = {0};
	RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

	/* Oscillator Configuration */
	RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE | RCC_OSCILLATORTYPE_HSI | RCC_OSCILLATORTYPE_LSI; /* Select oscillators HSE,HSI,LSI */
	RCC_OscInitStruct.HSIState = RCC_HSI_ON;																	 /* Enable HSI */
	RCC_OscInitStruct.HSIDiv = RCC_HSI_DIV1;																	 /* HSI not divided */
	RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_24MHz;											 /* Configure HSI clock as 24MHz */
	RCC_OscInitStruct.HSEState = RCC_HSE_OFF;																	 /* Disable HSE */
	RCC_OscInitStruct.LSIState = RCC_LSI_OFF;																	 /* Disable LSI */

	/* Configure oscillators */
	if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
	{
		APP_ErrorHandler();
	}

	/* Clock source configuration */
	RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1; /* Select clock types HCLK, SYSCLK, PCLK1 */
	RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_HSI;										   /* Select HSI as the system clock */
	RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;											   /* AHB clock not divide */
	RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV1;											   /* APB clock not divided */
	/* Configure clock source */
	if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_0) != HAL_OK)
	{
		APP_ErrorHandler();
	}
}

/**
 * @brief	This function is executed in case of error occurrence.
 * @param	None
 * @retval None
 */
void APP_ErrorHandler(void)
{
	/* Infinite loop */
	while (1)
	{
	}
}

#ifdef USE_FULL_ASSERT
/**
 * @brief	Reports the name of the source file and the source line number
 *				 where the assert_param error has occurred.
 * @param	file: pointer to the source file name
 * @param	line: assert_param error line source number
 * @retval None
 */
void assert_failed(uint8_t *file, uint32_t line)
{
	/* User can add his own implementation to report the file name and line number,
		 for example: printf("Wrong parameters value: file %s on line %d\r\n", file, line)	*/
	/* Infinite loop */
	while (1)
	{
	}
}
#endif /* USE_FULL_ASSERT */

/************************ (C) COPYRIGHT Puya *****END OF FILE******************/
