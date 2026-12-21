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

typedef enum cnn_error {
    CNN_ERR_GENERIC = -1,
    CNN_NORMAL = 0,
    CNN_MALLOC_FAIL,
    CNN_DATA_NOT_ENOUGH,
    CNN_DATA_EXCEPTION,
    CNN_DATA_NULL,
    CNN_DATA_INVALID,
    CNN_DATA_TOO_MANY,
    CNN_ERR_LOCAL_FREE,
    CNN_POINTER_NULL,
    CNN_DATA_QUALITY_POOR,
    CNN_IO_EXCEPTION
} cnn_error_t;

#endif /* AI_BASEON_C_NN_STATUS_H_ */
