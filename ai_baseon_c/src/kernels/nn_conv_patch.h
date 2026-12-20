/*
 * Copyright (c) 2025, VeriSilicon Holdings Co., Ltd. All rights reserved
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its contributors
 * may be used to endorse or promote products derived from this software without
 * specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/**
 * @file nn_conv_patch.h
 * @brief 适用于短一维卷积的 Arm DSP 双窗口内核。
 *
 * nn_conv_patch_eligible 限定形状和栈上数组容量，通用滑窗负责其余形状。
 * nn_conv_patch_compute 每次打包两个窗口，跨输出通道复用打包结果。
 * 动态路径收集峰值并按需保存点积，静态路径融合两点最大池化和定点输出。
 */

#ifndef AI_BASEON_C_NN_CONV_PATCH_H_
#define AI_BASEON_C_NN_CONV_PATCH_H_

#include <stddef.h>
#include <stdint.h>

#include "nn_conv_window.h"
#include "nn_conv_requant.h"

#ifndef NN_M4_PATCH_MAX
#define NN_M4_PATCH_MAX 160u
#endif
#if NN_M4_PATCH_MAX < 4u || NN_M4_PATCH_MAX > 256u || (NN_M4_PATCH_MAX % 4u) != 0u
#error "NN_M4_PATCH_MAX must be a multiple of 4 between 4 and 256"
#endif

/* 每四项按 0、2、1、3 排列，与 SXTB16 从权重中取出的偶数对和奇数对一一对应。 */
static inline uint32_t nn_patch_lane(uint32_t index)
{
    return (index & ~3u) | ((index & 1u) << 1) | ((index & 2u) >> 1);
}

#if NN_HAS_ARM_DSP
typedef struct nn_conv_patch_context {
    const conv2d_data_i8_t *input;
    const conv2d_config_i8_t *config;
    const nn_conv_shape_t *shape;
} nn_conv_patch_context_t;

static int32_t nn_conv_patch_eligible(const conv2d_data_i8_t *input,
                                      const conv2d_config_i8_t *config,
                                      const nn_conv_shape_t *shape)
{
    return input->row == 1 && config->filter->row == 1 && config->stride == 1 && config->pad == 0
           && shape->kernel_size >= 4 && shape->kernel_size <= NN_M4_PATCH_MAX
           && config->filter->filter_num >= 4 && config->filter->filter_num <= 32;
}

/* 两个调用点分别指定动态或静态输出。内联后编译器可以删去用不到的分支和局部数组。 */
#if defined(__GNUC__) || defined(__clang__)
#define NN_PATCH_INLINE inline __attribute__((always_inline))
#else
#define NN_PATCH_INLINE inline
#endif
/* 两个窗口的同一组输入相邻存放。点积循环每次从同一基址读取四对半字。 */
typedef struct nn_patch_group {
    int16_t values[2][4];
} nn_patch_group_t;

/* 联合体中的字成员只提供对齐，所有读写均通过窗口数组完成。 */
typedef union nn_patch_windows {
    nn_patch_group_t groups[NN_M4_PATCH_MAX / 4u];
    uint32_t alignment;
} nn_patch_windows_t;

typedef struct nn_patch_dot {
    int32_t first;
    int32_t second;
} nn_patch_dot_t;

typedef struct nn_patch_target {
    int32_t *scratch;
    const cnn_requant_q28_t *coefficients;
    uint8_t *quantized;
    int32_t is_pooled;
} nn_patch_target_t;

/* 所有输出通道共用两个窗口。展开输入占 4 * NN_M4_PATCH_MAX 字节，与序列长度无关。 */
static inline void nn_patch_fill(const nn_conv_patch_context_t *context, uint32_t first_col,
                                 uint32_t second_col, nn_patch_windows_t *patches)
{
    const conv2d_data_i8_t *input = context->input;
    const uint32_t width = context->config->filter->col;

    /* 跨通道连续编号，核宽不足四项也能成组。减零点后用有符号半字保存。 */
    for (uint32_t channel = 0; channel < input->channel; channel++) {
        const uint8_t *source = input->data + (size_t)channel * input->col;

        for (uint32_t tap = 0; tap < width; tap++) {
            const uint32_t index = channel * width + tap;
            const uint32_t lane = nn_patch_lane(index) & 3u;
            nn_patch_group_t *group = &patches->groups[index / 4u];

            group->values[0][lane] =
                (int16_t)((int32_t)source[first_col + tap] - context->config->in_act.zp);
            group->values[1][lane] =
                (int16_t)((int32_t)source[second_col + tap] - context->config->in_act.zp);
        }
    }
}

/* 四个累加器同时占用寄存器。单独编译点积，避免量化和池化的临时量挤占寄存器。 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void nn_patch_dot_two(const nn_patch_windows_t *patches, const int8_t *first_weights,
                             uint32_t kernel_size, nn_patch_dot_t result[2])
{
    const int8_t *second_weights = first_weights + kernel_size;
    const uint32_t packed_size = kernel_size & ~3u;
    int32_t sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;
    const nn_patch_group_t *group = patches->groups;
    const nn_patch_group_t *tail_group = group + kernel_size / 4u;

    /* 先处理末尾不足四项的部分，主循环随后可直接推进两个权重指针。
     * 入口将核大小限制在 256 以内，单个累加值的绝对值不超过 256 * 255 * 128。 */
    for (uint32_t tail = 0; tail < kernel_size - packed_size; tail++) {
        const uint32_t lane = nn_patch_lane(tail);
        const int32_t first_input = (int32_t)tail_group->values[0][lane];
        const int32_t second_input = (int32_t)tail_group->values[1][lane];

        sum00 += first_input * (int32_t)first_weights[packed_size + tail];
        sum01 += second_input * (int32_t)first_weights[packed_size + tail];
        sum10 += first_input * (int32_t)second_weights[packed_size + tail];
        sum11 += second_input * (int32_t)second_weights[packed_size + tail];
    }

    /* sum 后的两位依次表示通道和窗口。例如 sum01 是第一组权重与第二个窗口的点积。 */
    NN_ARM_UNROLL_4
    for (; group != tail_group; group++) {
        const uint32_t input00 = nn_read_u32(group->values[0]);
        const uint32_t input01 = nn_read_u32(group->values[0] + 2);
        const uint32_t input10 = nn_read_u32(group->values[1]);
        const uint32_t input11 = nn_read_u32(group->values[1] + 2);
        const uint32_t packed_first = nn_read_u32(first_weights);
        const uint32_t first_even = nn_arm_sxtb16(packed_first);
        const uint32_t first_odd = nn_arm_sxtb16_odd(packed_first);

        sum00 = nn_arm_smlad(input00, first_even, sum00);
        sum00 = nn_arm_smlad(input01, first_odd, sum00);
        sum01 = nn_arm_smlad(input10, first_even, sum01);
        sum01 = nn_arm_smlad(input11, first_odd, sum01);

        const uint32_t packed_second = nn_read_u32(second_weights);
        const uint32_t second_even = nn_arm_sxtb16(packed_second);
        const uint32_t second_odd = nn_arm_sxtb16_odd(packed_second);

        sum10 = nn_arm_smlad(input00, second_even, sum10);
        sum10 = nn_arm_smlad(input01, second_odd, sum10);
        sum11 = nn_arm_smlad(input10, second_even, sum11);
        sum11 = nn_arm_smlad(input11, second_odd, sum11);
        nn_arm_advance_weight_rows(&first_weights, &second_weights);
    }

    result[0] = (nn_patch_dot_t){sum00, sum01};
    result[1] = (nn_patch_dot_t){sum10, sum11};
}

/* 输出通道数为奇数时，最后一个通道仍计算两个窗口，但只读取自身权重。 */
static NN_PATCH_INLINE nn_patch_dot_t nn_patch_dot_one(const nn_patch_windows_t *patches,
                                                       const int8_t *weights, uint32_t kernel_size)
{
    const uint32_t packed_size = kernel_size & ~3u;
    int32_t sum0 = 0, sum1 = 0;
    uint32_t index = 0;

    for (; index < packed_size; index += 4) {
        const nn_patch_group_t *group = &patches->groups[index / 4u];
        const uint32_t packed = nn_read_u32(weights + index);
        const uint32_t even = nn_arm_sxtb16(packed);
        const uint32_t odd = nn_arm_sxtb16(nn_arm_ror8(packed));

        sum0 = nn_arm_smlad(nn_read_u32(group->values[0]), even, sum0);
        sum0 = nn_arm_smlad(nn_read_u32(group->values[0] + 2), odd, sum0);
        sum1 = nn_arm_smlad(nn_read_u32(group->values[1]), even, sum1);
        sum1 = nn_arm_smlad(nn_read_u32(group->values[1] + 2), odd, sum1);
    }

    /* 末组只读实际存在的项，仍按展开输入时的顺序查找对应半字。 */
    for (; index < kernel_size; index++) {
        const nn_patch_group_t *group = &patches->groups[index / 4u];
        const uint32_t lane = nn_patch_lane(index) & 3u;

        sum0 += (int32_t)group->values[0][lane] * (int32_t)weights[index];
        sum1 += (int32_t)group->values[1][lane] * (int32_t)weights[index];
    }

    return (nn_patch_dot_t){sum0, sum1};
}

typedef struct nn_patch_position {
    uint32_t column;
    uint32_t stored_width;
    int32_t has_second;
} nn_patch_position_t;

/* 同一通道的映射单调不减，最大池化可以先比较整数累加值，再对较大者做一次量化。 */
static NN_PATCH_INLINE void nn_patch_store(const nn_patch_target_t *target,
                                           const nn_patch_position_t *position, uint32_t channel,
                                           nn_patch_dot_t pair, int32_t *channel_maximum)
{
    const size_t offset = (size_t)channel * position->stored_width;
    const uint32_t col = position->column;
    const int32_t peak = pair.first > pair.second ? pair.first : pair.second;

    if (target->coefficients != NULL) {
        const cnn_requant_q28_t quant = target->coefficients[channel];

        target->quantized[offset + col / 2u] = nn_q28_to_u8(peak * quant.multiplier + quant.bias);
        return;
    }

    /* 动态尺度取自池化前的峰值。落单的末列也参与统计，但只在不池化时写入。 */
    if (peak > channel_maximum[channel]) {
        channel_maximum[channel] = peak;
    }

    if (target->is_pooled) {
        if (position->has_second) {
            target->scratch[offset + col / 2u] = peak;
        }
    } else {
        target->scratch[offset + col] = pair.first;
        if (position->has_second) {
            target->scratch[offset + col + 1u] = pair.second;
        }
    }
}

static NN_PATCH_INLINE int32_t nn_conv_patch_compute(const nn_conv_patch_context_t *context,
                                                     const nn_patch_target_t *target,
                                                     float *maximum)
{
    const conv2d_config_i8_t *config = context->config;
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t kernel_size = context->shape->kernel_size;
    const uint32_t width = context->shape->output_col;
    const uint32_t stored = target->is_pooled ? width / 2u : width;

    /* 静态池化已知尺度，只算完整窗口对。动态模式还要查看可能落单的末列。 */
    const uint32_t end = target->coefficients == NULL ? width : stored * 2u;
    nn_patch_windows_t patches;
    int32_t channel_maximum[32];

    if (target->coefficients == NULL) {
        for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
            channel_maximum[channel] = INT32_MIN;
        }
    }

    /* 每对窗口只展开一次，随后遍历所有输出通道。末列落单时复制自身，避免读过行尾。 */
    for (uint32_t col = 0; col < end; col += 2u) {
        const nn_patch_position_t position = {col, stored, col + 1u < width};

        nn_patch_fill(context, col, position.has_second ? col + 1u : col, &patches);

        uint32_t channel = 0;

        for (; filter->filter_num - channel >= 2u; channel += 2u) {
            const int8_t *weights = filter->data + (size_t)channel * kernel_size;
            nn_patch_dot_t result[2];

            nn_patch_dot_two(&patches, weights, kernel_size, result);
            nn_patch_store(target, &position, channel, result[0], channel_maximum);
            nn_patch_store(target, &position, channel + 1u, result[1], channel_maximum);
        }

        if (channel < filter->filter_num) {
            const int8_t *weights = filter->data + (size_t)channel * kernel_size;
            const nn_patch_dot_t result = nn_patch_dot_one(&patches, weights, kernel_size);

            nn_patch_store(target, &position, channel, result, channel_maximum);
        }
    }

    if (target->coefficients != NULL) {
        return CNN_NORMAL;
    }

    /* 各通道的尺度和偏置不同，先将各自峰值还原到实数域再比较。以零为下限对应 ReLU。 */
    *maximum = 0.0f;

    for (uint32_t channel = 0; channel < filter->filter_num; channel++) {
        const float value =
            (float)channel_maximum[channel] * (filter->scale[channel] * config->in_act.scale)
            + filter->bias[channel];

        if (!isfinite(value)) {
            return CNN_DATA_EXCEPTION;
        }

        if (value > *maximum) {
            *maximum = value;
        }
    }

    return CNN_NORMAL;
}

#undef NN_PATCH_INLINE

static int32_t nn_conv_patch_collect(const nn_conv_patch_context_t *context, int32_t *scratch,
                                     int32_t pooled, float *maximum)
{
    const nn_patch_target_t target = {scratch, NULL, NULL, pooled};

    return nn_conv_patch_compute(context, &target, maximum);
}

static void nn_conv_patch_q28(const nn_conv_patch_context_t *context,
                              const cnn_requant_q28_t *coefficients, uint8_t *output)
{
    /* 入口已校验 Q28 系数。静态路径直接写池化结果，不访问 maximum，因此可传 NULL。 */
    const nn_patch_target_t target = {NULL, coefficients, output, 1};

    (void)nn_conv_patch_compute(context, &target, NULL);
}
#endif

#endif /* AI_BASEON_C_NN_CONV_PATCH_H_ */
