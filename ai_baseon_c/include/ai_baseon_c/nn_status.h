/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file nn_status.h
 * @brief CNN、RNN 和 LSTM 接口共用的状态码。
 *
 * 返回状态码的接口以 0 表示成功。各算子可能返回的错误见对应接口说明。
 * 枚举值属于公共二进制接口（ABI），修改数值会影响已编译的调用方。
 */

#ifndef AI_BASEON_C_NN_STATUS_H_
#define AI_BASEON_C_NN_STATUS_H_

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/** @brief 公共状态码。不同接口只返回其中适用的子集。 */
typedef enum cnn_error {
    CNN_ERR_GENERIC = -1,  /*!< 未分类的错误。 */
    CNN_NORMAL = 0,        /*!< 执行成功。 */
    CNN_MALLOC_FAIL,       /*!< 内存分配失败。 */
    CNN_DATA_NOT_ENOUGH,   /*!< 输入或缓冲区容量不足。 */
    CNN_DATA_EXCEPTION,    /*!< 参数、形状或数值超出允许范围。 */
    CNN_DATA_NULL,         /*!< 缺少数据。 */
    CNN_DATA_INVALID,      /*!< 数据格式或内容无效。 */
    CNN_DATA_TOO_MANY,     /*!< 数据数量超过限制。 */
    CNN_ERR_LOCAL_FREE,    /*!< 释放资源失败。 */
    CNN_POINTER_NULL,      /*!< 必需的指针为空。 */
    CNN_DATA_QUALITY_POOR, /*!< 输入质量不满足要求。 */
    CNN_IO_EXCEPTION       /*!< 输入或输出操作失败。 */
} cnn_error_t;

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* AI_BASEON_C_NN_STATUS_H_ */
