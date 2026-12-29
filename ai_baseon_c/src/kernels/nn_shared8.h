/**
 * @file nn_shared8.h
 * @brief 按所有输出行共享的列组位图收集分类特征。输入和输出缓冲区不可重叠。
 */
#ifndef AI_BASEON_C_SRC_KERNELS_NN_SHARED8_H_
#define AI_BASEON_C_SRC_KERNELS_NN_SHARED8_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/**
 * @brief 跳过整组为零的列，保持剩余特征和权重的原始顺序。
 * @param[in] input 池化后的连续特征，长度为 groups 乘 8 字节。
 * @param[in] mask 只读位图，低位在前，末字节可能不满。
 * @param[in] groups 原始列组数。调用前转换器已核实位图与矩阵匹配。
 * @param[out] output 复用最后一层卷积的累加区，至少能容纳全部输入。
 * @return 写入的特征字节数，供调用方交叉检查。
 */
static inline size_t nn_gather_shared8(const uint8_t *input, const int8_t *mask,
                                     size_t groups, uint8_t *output)
{
    size_t used = 0u;

    for (size_t group = 0u; group < groups; ++group) {
        const uint32_t word = (uint8_t)mask[group / 8u];

        if ((word & (1u << (group % 8u))) != 0u) {
            memcpy(output + used, input + 8u * group, 8u);
            used += 8u;
        }
    }

    return used;
}

#endif /* AI_BASEON_C_SRC_KERNELS_NN_SHARED8_H_ */
