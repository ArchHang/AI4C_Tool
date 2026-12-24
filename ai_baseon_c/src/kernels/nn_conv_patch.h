/*
 * AI4C Tool
 * Copyright (c) 2026 Bytecoin
 * SPDX-License-Identifier: BSD-3-Clause
 * See LICENSE for the full license text.
 */

/**
 * @file nn_conv_patch.h
 * @brief 短一维卷积的窗口复用。Arm DSP 和 AArch64 NEON 按输入形状选择内核。
 *
 * nn_conv_patch_is_eligible 限定形状和栈上数组容量，通用滑窗负责其余形状。
 * nn_conv_patch_compute 每次打包两个窗口，跨输出通道复用打包结果。
 * 动态路径收集峰值并按需保存点积，静态路径融合两点最大池化和定点输出。
 * nn_neon_pool5 在静态五点核上将八个相邻位置的输入复用于四个输出通道。
 */

#ifndef AI_BASEON_C_NN_CONV_PATCH_H_
#define AI_BASEON_C_NN_CONV_PATCH_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "nn_conv_window.h"
#include "nn_conv_requant.h"

/* 每个窗口最多容纳的半字数。两个窗口共占 4 倍该数值的字节。 */
#ifndef NN_M4_PATCH_MAX
#define NN_M4_PATCH_MAX 160u
#endif /* NN_M4_PATCH_MAX */

#if NN_M4_PATCH_MAX < 4u || NN_M4_PATCH_MAX > 256u || (NN_M4_PATCH_MAX % 4u) != 0u
#error "NN_M4_PATCH_MAX must be a multiple of 4 between 4 and 256"
#endif /* NN_M4_PATCH_MAX */

/**
 * @brief 把连续的输入下标转换成双半字乘加所需的分组位置。
 *
 * 每四项按 0、2、1、3 排列，与 SXTB16 从权重中取出的偶数对和奇数对一一对应。
 * @param[in] index 窗口中的线性下标。
 * @return 每四项按偶数位在前重排后的下标。
 */
static inline uint32_t nn_patch_lane(uint32_t index)
{
    return (index & ~3u) | ((index & 1u) << 1) | ((index & 2u) >> 1);
}

#if NN_HAS_ARM_DSP
/** @brief 双窗口路径在所有输出列间复用的卷积参数。 */
typedef struct nn_conv_patch_context {
    const conv2d_data_i8_t *input;    /*!< 量化输入。 */
    const conv2d_config_i8_t *config; /*!< 权重及激活参数。 */
    const nn_conv_shape_t *shape;     /*!< 已验证的卷积几何。 */
} nn_conv_patch_context_t;

/** @brief 相邻两列的同一组输入紧邻存放，便于顺序取数。 */
typedef struct nn_patch_group {
    int16_t values[2][4]; /*!< 每个窗口四个半字，按 DSP 通道顺序排列。 */
} nn_patch_group_t;

/** @brief 提供双窗口存储并保证字对齐。 */
typedef union nn_patch_windows {
    nn_patch_group_t groups[NN_M4_PATCH_MAX / 4u]; /*!< 每组包含两个窗口的四个分量。 */
    uint32_t alignment;                            /*!< 仅用于对齐，读写均通过 groups。 */
} nn_patch_windows_t;

/** @brief 同一权重行与相邻两个窗口的点积。 */
typedef struct nn_patch_dot {
    int32_t first;  /*!< 首列的累加结果。 */
    int32_t second; /*!< 后一列的累加结果，有第二列时有效。 */
} nn_patch_dot_t;

/** @brief 区分动态峰值收集和静态定点写回的目标。 */
typedef struct nn_patch_target {
    int32_t *scratch;                      /*!< 动态路径可选的点积缓冲。 */
    const cnn_requant_q28_t *coefficients; /*!< 静态路径每个输出通道一对系数。 */
    uint8_t *quantized;                    /*!< 静态路径的可写输出码。 */
    int32_t is_pooled;                     /*!< 非零时相邻两列只写入较大值。 */
} nn_patch_target_t;

/** @brief 标识本对输出列及其在存储平面内的位置。 */
typedef struct nn_patch_position {
    uint32_t column;       /*!< 首个卷积输出列号。 */
    uint32_t stored_width; /*!< 每通道实际写入的元素数。 */
    int32_t has_second;    /*!< 非零表示第二列有效。 */
} nn_patch_position_t;

/**
 * @brief 判定一维卷积是否满足双窗口路径的几何与容量限制。
 * @param[in] input 量化输入。
 * @param[in] config 卷积配置。
 * @param[in] shape 已检查的几何参数。
 * @return 可使用双窗口路径时为真。
 */
static bool nn_conv_patch_is_eligible(const conv2d_data_i8_t *input,
                                      const conv2d_config_i8_t *config,
                                      const nn_conv_shape_t *shape)
{
    return input->row == 1u && config->filter->row == 1u && config->stride == 1 && config->pad == 0
           && shape->kernel_count >= 4u && shape->kernel_count <= NN_M4_PATCH_MAX
           && config->filter->filter_num >= 4u;
}

/* 两个调用点分别指定动态或静态输出。内联后编译器可以删去用不到的分支和局部数组。 */
#if defined(__GNUC__) || defined(__clang__)
#define NN_PATCH_INLINE inline __attribute__((always_inline))
#else
#define NN_PATCH_INLINE inline
#endif /* __GNUC__ */

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__                         \
    && !defined(__OPTIMIZE_SIZE__)
/**
 * @brief 四个无符号字节一次拆成偶、奇两对半字，匹配权重的 SXTB16 顺序。
 * @param[out] dst 四个半字，输入零点必须已经消除。
 * @param[in] value 按小端顺序拼成的一组输入。
 * @return 无。
 */
static inline void nn_patch_split(int16_t dst[4], uint32_t value)
{
    const uint32_t even = value & 0x00ff00ffu;
    const uint32_t odd = (value >> 8u) & 0x00ff00ffu;

    (void)memcpy(dst, &even, sizeof(even));
    (void)memcpy(dst + 2, &odd, sizeof(odd));
}

/**
 * @brief 将四个通道的五点窗口连续拼成五组，省去逐元素寻址和零点运算。
 * @param[in] input 通道数是四的倍数，调用方已验证窗口长度和工作区容量。
 * @param[in] col 当前窗口的起始列。
 * @param[in] slot 窗口对内的下标，取 0 或 1。
 * @param[out] patches 按点积读取顺序写入当前窗口，不修改另一个窗口。
 * @return 无。
 */
static inline void nn_patch_five(const conv2d_data_i8_t *input, uint32_t col, uint32_t slot,
                                 nn_patch_windows_t *patches)
{
    for (uint32_t ch = 0u; ch < input->channel; ch += 4u) {
        const uint8_t *a = input->data + (size_t)ch * input->col + col;
        const uint8_t *b = a + input->col;
        const uint8_t *c = b + input->col;
        const uint8_t *d = c + input->col;
        const uint32_t wa = nn_read_u32(a);
        const uint32_t wb = nn_read_u32(b);
        const uint32_t wc = nn_read_u32(c);
        const uint32_t wd = nn_read_u32(d);
        nn_patch_group_t *group = patches->groups + (ch / 4u) * 5u;

        /* 每行只读前四字节和独立的第五字节。最后一列也无需尾部填充。 */
        nn_patch_split(group[0].values[slot], wa);
        nn_patch_split(group[1].values[slot], a[4] | (wb << 8u));
        nn_patch_split(group[2].values[slot], (wb >> 24u) | ((uint32_t)b[4] << 8u) | (wc << 16u));
        nn_patch_split(group[3].values[slot], (wc >> 16u) | ((uint32_t)c[4] << 16u) | (wd << 24u));
        nn_patch_split(group[4].values[slot], (wd >> 8u) | ((uint32_t)d[4] << 24u));
    }
}
#define NN_PATCH_FIVE 1
#endif /* 小端且以速度为目标 */

/**
 * @brief 将两个输入窗口扣除零点后按权重半字顺序写入工作区。
 *
 * 所有输出通道共用两个窗口。展开输入占 4 * NN_M4_PATCH_MAX 字节，与序列长度无关。
 * @param[in] context 输入与卷积几何。
 * @param[in] first_col 首个窗口列号。
 * @param[in] second_col 另一个有效窗口列号。
 * @param[out] patches 当前窗口对，可由所有输出通道复用。
 * @return 无。
 */
static inline void nn_patch_fill(const nn_conv_patch_context_t *context, uint32_t first_col,
                                 uint32_t second_col, nn_patch_windows_t *patches)
{
    const conv2d_data_i8_t *input = context->input;
    const uint32_t width = context->config->filter->col;

#if defined(NN_PATCH_FIVE)
    if (width == 5u && input->channel % 4u == 0u && context->config->in_act.zp == 0) {
        nn_patch_five(input, first_col, 0u, patches);
        nn_patch_five(input, second_col, 1u, patches);
        return;
    }

#endif /* NN_PATCH_FIVE */
    /* 跨通道连续编号，核宽不足四项也能成组。减零点后用有符号半字保存。 */
    for (uint32_t channel = 0u; channel < input->channel; channel++) {
        const uint8_t *source = input->data + (size_t)channel * input->col;

        for (uint32_t tap = 0u; tap < width; tap++) {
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

/* 只约束下方的热点函数。其他编译器保留相同的 C99 实现。 */
#if defined(__GNUC__) || defined(__clang__)
#define NN_PATCH_NOINLINE __attribute__((noinline))
#else
#define NN_PATCH_NOINLINE
#endif /* __GNUC__ */

/**
 * @brief 两行权重各自与同一对窗口计算点积。
 *
 * 四个累加器同时占用寄存器。单独编译点积，避免量化和池化的临时量挤占寄存器。
 * @param[in] patches 已展开的两个窗口。
 * @param[in] first_weights 连续两行权重的起点。
 * @param[in] kernel_count 单行权重个数。
 * @param[out] result 每行对应两个窗口的点积。
 * @return 无。
 */
static NN_PATCH_NOINLINE void nn_patch_dot_two(const nn_patch_windows_t *patches,
                                               const int8_t *first_weights, uint32_t kernel_count,
                                               nn_patch_dot_t result[2])
{
    const int8_t *second_weights = first_weights + kernel_count;
    const uint32_t packed_count = kernel_count & ~3u;
    int32_t sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;
    const nn_patch_group_t *group = patches->groups;
    const nn_patch_group_t *tail_group = group + kernel_count / 4u;

    /* 先处理末尾不足四项的部分，主循环随后可直接推进两个权重指针。
     * 入口将核大小限制在 256 以内，单个累加值的绝对值不超过 256 * 255 * 128。 */
    for (uint32_t tail = 0u; tail < kernel_count - packed_count; tail++) {
        const uint32_t lane = nn_patch_lane(tail);
        const int32_t first_input = (int32_t)tail_group->values[0][lane];
        const int32_t second_input = (int32_t)tail_group->values[1][lane];

        sum00 += first_input * (int32_t)first_weights[packed_count + tail];
        sum01 += second_input * (int32_t)first_weights[packed_count + tail];
        sum10 += first_input * (int32_t)second_weights[packed_count + tail];
        sum11 += second_input * (int32_t)second_weights[packed_count + tail];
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

#undef NN_PATCH_NOINLINE

/**
 * @brief 处理无法组成通道对的最后一行权重。
 *
 * 输出通道数为奇数时，最后一个通道仍计算两个窗口，但只读取自身权重。
 * @param[in] patches 已展开的两个窗口。
 * @param[in] weights 当前权重行。
 * @param[in] kernel_count 单行权重个数。
 * @return 相邻两个窗口的点积。
 */
static NN_PATCH_INLINE nn_patch_dot_t nn_patch_dot_one(const nn_patch_windows_t *patches,
                                                       const int8_t *weights, uint32_t kernel_count)
{
    const uint32_t packed_count = kernel_count & ~3u;
    int32_t sum0 = 0, sum1 = 0;
    uint32_t index = 0u;

    for (; index < packed_count; index += 4u) {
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
    for (; index < kernel_count; index++) {
        const nn_patch_group_t *group = &patches->groups[index / 4u];
        const uint32_t lane = nn_patch_lane(index) & 3u;

        sum0 += (int32_t)group->values[0][lane] * (int32_t)weights[index];
        sum1 += (int32_t)group->values[1][lane] * (int32_t)weights[index];
    }

    return (nn_patch_dot_t){sum0, sum1};
}

/**
 * @brief 根据池化与定标方式选择暂存点积或直接编码。
 *
 * 同一通道的映射单调不减，最大池化可以先比较整数累加值，再对较大者做一次量化。
 * @param[in] target 包含可写目标的配置。
 * @param[in] position 输出列及末尾标志。
 * @param[in] channel 输出通道号。
 * @param[in] pair 两个窗口的点积。
 * @param[in,out] channel_maximum 当前通道在本组内的峰值地址，静态定标时不访问。
 * @return 无。
 */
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
    if (peak > *channel_maximum) {
        *channel_maximum = peak;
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

/**
 * @brief 每次展开相邻两列，跨输出通道复用输入窗口。
 * @param[in] context 卷积上下文。
 * @param[in] target 输出路径和目标缓冲。
 * @param[out] maximum 动态路径写入全局峰值，静态路径可为 NULL。
 * @return 成功为 CNN_NORMAL，动态峰值无效时为 CNN_DATA_EXCEPTION。
 */
static NN_PATCH_INLINE int32_t nn_conv_patch_compute(const nn_conv_patch_context_t *context,
                                                     const nn_patch_target_t *target,
                                                     float *maximum)
{
    enum { NN_PATCH_OUTPUT_BLOCK = 32u };
    const conv2d_config_i8_t *config = context->config;
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t kernel_count = context->shape->kernel_count;
    const uint32_t width = context->shape->output_col;
    const uint32_t stored = target->is_pooled ? width / 2u : width;

    /* 静态池化只算完整窗口对。动态定标还要查看可能落单的末列。 */
    const uint32_t end = target->coefficients == NULL ? width : stored * 2u;
    nn_patch_windows_t patches;
    int32_t channel_maximum[NN_PATCH_OUTPUT_BLOCK];
    float peak = 0.0f;

    /* 每组重新展开输入并复用峰值数组，避免栈占用随通道数增长。
     * 权重和输出按全局通道寻址，只有峰值使用组内下标。 */
    for (uint32_t first = 0u; first < filter->filter_num;) {
        const uint32_t remaining = filter->filter_num - first;
        const uint32_t count =
            remaining < NN_PATCH_OUTPUT_BLOCK ? remaining : NN_PATCH_OUTPUT_BLOCK;

        if (target->coefficients == NULL) {
            for (uint32_t lane = 0u; lane < count; lane++) {
                channel_maximum[lane] = INT32_MIN;
            }
        }

        for (uint32_t col = 0u; col < end; col += 2u) {
            const nn_patch_position_t position = {col, stored, col + 1u < width};
            uint32_t lane = 0u;

            nn_patch_fill(context, col, position.has_second ? col + 1u : col, &patches);

            /* 两行权重共享一对窗口，末尾的单通道只读取自身权重。 */
            for (; count - lane >= 2u; lane += 2u) {
                const uint32_t channel = first + lane;
                const int8_t *weights = filter->data + (size_t)channel * kernel_count;
                nn_patch_dot_t result[2];

                nn_patch_dot_two(&patches, weights, kernel_count, result);
                nn_patch_store(target, &position, channel, result[0], &channel_maximum[lane]);
                nn_patch_store(target, &position, channel + 1u, result[1],
                               &channel_maximum[lane + 1u]);
            }

            if (lane < count) {
                const uint32_t channel = first + lane;
                const int8_t *weights = filter->data + (size_t)channel * kernel_count;
                const nn_patch_dot_t result = nn_patch_dot_one(&patches, weights, kernel_count);

                nn_patch_store(target, &position, channel, result, &channel_maximum[lane]);
            }
        }

        /* 各通道尺度和偏置不同，先还原到实数域再更新跨组峰值。 */
        if (target->coefficients == NULL) {
            for (uint32_t lane = 0u; lane < count; lane++) {
                const uint32_t channel = first + lane;
                const float gain = filter->scale[channel] * config->in_act.scale;
                const float value = (float)channel_maximum[lane] * gain + filter->bias[channel];

                if (!isfinite(value)) {
                    return CNN_DATA_EXCEPTION;
                }

                if (value > peak) {
                    peak = value;
                }
            }
        }

        first += count;
    }

    if (target->coefficients == NULL) {
        *maximum = peak;
    }

    return CNN_NORMAL;
}

/**
 * @brief 通过双窗口内核收集动态输出范围并按需缓存点积。
 * @param[in] context 卷积上下文。
 * @param[out] scratch 可选的池化前或池化后点积数组。
 * @param[in] pooled 非零表示合并相邻两列。
 * @param[out] maximum 用于动态定标的峰值。
 * @return 双窗口计算的状态码。
 */
static int32_t nn_conv_patch_collect(const nn_conv_patch_context_t *context, int32_t *scratch,
                                     int32_t pooled, float *maximum)
{
    const nn_patch_target_t target = {scratch, NULL, NULL, pooled};

    return nn_conv_patch_compute(context, &target, maximum);
}

/**
 * @brief 用逐行定点系数直接生成双窗口池化输出。
 * @param[in] context 卷积上下文。
 * @param[in] coefficients 每个输出通道一组静态系数。
 * @param[out] output 池化后的输出码。
 * @return 无。
 */
static NN_PATCH_INLINE void nn_conv_patch_q28(const nn_conv_patch_context_t *context,
                                              const cnn_requant_q28_t *coefficients,
                                              uint8_t *output)
{
    /* 内联到分派入口，允许编译器复用互斥路径上的窗口栈空间。 */
    /* 入口已校验 Q28 系数。静态路径直接写池化结果，不访问 maximum，因此可传 NULL。 */
    const nn_patch_target_t target = {NULL, coefficients, output, 1};

    (void)nn_conv_patch_compute(context, &target, NULL);
}
#undef NN_PATCH_INLINE
#endif /* NN_HAS_ARM_DSP */

#if NN_HAS_NEON && defined(__aarch64__) && !defined(__OPTIMIZE_SIZE__) && !NN_NEON_DOTPROD \
    && (!defined(NN_USE_NEON_PATCH) || NN_USE_NEON_PATCH)
#define NN_NEON_POOL_PATCH 1

/* 仅暂存两个字节窗口和每个输出通道的峰值，共 576 B。与输入长度无关。 */
enum { NN_NEON_PATCH_TERMS = 160, NN_NEON_PATCH_ROWS = 64 };

/** @brief 两个相邻位置共用同一权重行。每个向量包含四组独立的部分和。 */
typedef struct nn_neon_pool_pair {
    int32x4_t left;  /*!< 偶数列。 */
    int32x4_t right; /*!< 奇数列。尾部不足两列时重复偶数列。 */
} nn_neon_pool_pair_t;

/**
 * @brief 同一组权重只扩展一次，更新两列的累加器。
 * @param[in,out] pair 当前输出通道的两组部分和。
 * @param[in] weights 连续八个有符号权重，允许 -128。
 * @param[in] left 已扣除输入零点的左列。
 * @param[in] right 已扣除输入零点的右列。
 */
static inline void nn_neon_pool_mac(nn_neon_pool_pair_t *pair, const int8_t *weights,
                                     int16x8_t left, int16x8_t right)
{
    const int16x8_t w = vmovl_s8(vld1_s8(weights));

    /* 乘积直接累加到 32 位。160 × 255 × 128 仍在 INT32 范围内。 */
    pair->left = vmlal_s16(pair->left, vget_low_s16(w), vget_low_s16(left));
    pair->right = vmlal_s16(pair->right, vget_low_s16(w), vget_low_s16(right));
    pair->left = vmlal_high_s16(pair->left, w, left);
    pair->right = vmlal_high_s16(pair->right, w, right);
}

/**
 * @brief 按 CHW 顺序拼接相邻两个窗口，供所有输出通道共用。
 * @param[in] input 已验证的一维输入。
 * @param[in] col 第一个窗口的起点。
 * @param[in] step 第二个窗口的偏移，最后一列单独出现时为 0。
 * @param[in] taps 每个通道的卷积核宽度。
 * @param[out] patch 两个按原始权重顺序排列的字节窗口。
 */
static inline void nn_neon_pool_pack(const conv2d_data_i8_t *input, uint32_t col, uint32_t step,
                                      uint32_t taps, uint8_t patch[2][NN_NEON_PATCH_TERMS])
{
    for (uint32_t ch = 0u; ch < input->channel; ch++) {
        const uint8_t *src = input->data + (size_t)ch * input->col + col;
        const uint32_t index = ch * taps;

        /* 常量长度使编译器可内联短拷贝，无需从行尾额外读取字节。 */
        if (taps == 5u) {
            memcpy(patch[0] + index, src, 5u);
            memcpy(patch[1] + index, src + step, 5u);
        } else {
            memcpy(patch[0] + index, src, 3u);
            memcpy(patch[1] + index, src + step, 3u);
        }
    }
}

/**
 * @brief 计算四个输出通道共用的两个窗口，保留池化前的定标范围。
 *
 * 入口已验证一维、步幅为 1、无补零和完整的池化工作区。只处理完整的
 * 四通道组和八项点积块。短尾或不适用的形状由调用方选择通用滑窗。
 * @param[in] input 一维输入。
 * @param[in] config 逐输出通道的权重、尺度和偏置。
 * @param[in] shape 已校验的卷积几何。
 * @param[out] scratch 按通道连续排列的池化后点积。
 * @param[out] maximum 池化前的 ReLU 峰值。
 * @return 正常为 CNN_NORMAL，定标值非有限时为 CNN_DATA_EXCEPTION。
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static int32_t nn_neon_pool_collect(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                    const nn_conv_shape_t *shape, int32_t *scratch, float *maximum)
{
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t terms = shape->kernel_count;
    const uint32_t width = shape->output_col;
    const uint8x8_t zero = vdup_n_u8((uint8_t)config->in_act.zp);
    uint8_t patch[2][NN_NEON_PATCH_TERMS];
    int32_t peak[NN_NEON_PATCH_ROWS];

    for (uint32_t ch = 0u; ch < filter->filter_num; ch++) {
        peak[ch] = INT32_MIN;
    }

    for (uint32_t col = 0u; col < width; col += 2u) {
        const uint32_t paired = col + 1u < width;

        nn_neon_pool_pack(input, col, paired, filter->col, patch);

        for (uint32_t ch = 0u; ch < filter->filter_num; ch += 4u) {
            const int8_t *weights = filter->data + ch * terms;
            nn_neon_pool_pair_t sums[4] = {0};

            /* 两列输入在四个输出通道间共享。八条累加链可交错执行。 */
            for (uint32_t i = 0u; i < terms; i += 8u) {
                const uint8x8_t a = vld1_u8(patch[0] + i);
                const uint8x8_t b = vld1_u8(patch[1] + i);

                /* 零点已验证为字节。USUBL 扩展后再减，差值在 [-255, 255] 内，
                 * 按有符号半字解释时负值也精确，无需单独扩展两列输入。 */
                const int16x8_t left = vreinterpretq_s16_u16(vsubl_u8(a, zero));
                const int16x8_t right = vreinterpretq_s16_u16(vsubl_u8(b, zero));

                nn_neon_pool_mac(&sums[0], weights + i, left, right);
                nn_neon_pool_mac(&sums[1], weights + terms + i, left, right);
                nn_neon_pool_mac(&sums[2], weights + 2u * terms + i, left, right);
                nn_neon_pool_mac(&sums[3], weights + 3u * terms + i, left, right);
            }

            /* 先在各列内求和，再比较两列。孤立末列只影响峰值，不写池化结果。 */
            for (uint32_t j = 0u; j < 4u; j++) {
                const int32x4_t halves = vpaddq_s32(sums[j].left, sums[j].right);
                const int32x2_t pair = vpadd_s32(vget_low_s32(halves), vget_high_s32(halves));
                const int32_t best = vmaxv_s32(pair);
                const uint32_t row = ch + j;

                if (peak[row] < best) {
                    peak[row] = best;
                }

                if (paired) {
                    scratch[(size_t)row * (width / 2u) + col / 2u] = best;
                }
            }
        }
    }

    /* 不同通道的整数峰值尺度不同。保持通用路径的乘加次序。 */
    *maximum = 0.0f;
    for (uint32_t ch = 0u; ch < filter->filter_num; ch++) {
        const float value = (float)peak[ch] * (filter->scale[ch] * config->in_act.scale)
                            + filter->bias[ch];

        if (!isfinite(value)) {
            return CNN_DATA_EXCEPTION;
        }

        if (value > *maximum) {
            *maximum = value;
        }
    }

    return CNN_NORMAL;
}

/** @brief 静态五点卷积一次计算四个输出通道，每个通道覆盖八个连续位置。 */
enum { NN_POOL5_ROWS = 4, NN_POOL5_TAPS = 5, NN_POOL5_OUTPUTS = 4 };

/** @brief 同一通道的八个 INT32 点积，按位置拆为两个向量。 */
typedef struct nn_pool5_acc {
    int32x4_t low;
    int32x4_t high;
} nn_pool5_acc_t;

#if CNN_HAS_POOL5_INTERLEAVED
/**
 * @brief 一个滑窗向量与四行权重分别相乘，直接使用向量中的半字。
 * @param[in,out] accum 四个输出通道各自的八个点积。
 * @param[in] source 当前核位置的八个输入码。
 * @param[in] weights 同一核位置的四个有符号权重。
 * @return 无。
 */
static inline void nn_pool5_lane(nn_pool5_acc_t accum[NN_POOL5_ROWS], const uint8_t *source,
                                 int16x4_t weights)
{
    const int16x8_t x = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(source)));
    const int16x4_t low = vget_low_s16(x);

    /* 通道编号须为编译期常量。低、高四列独立累加，允许 -128 权重。 */
    accum[0].low = vmlal_lane_s16(accum[0].low, low, weights, 0);
    accum[0].high = vmlal_high_lane_s16(accum[0].high, x, weights, 0);
    accum[1].low = vmlal_lane_s16(accum[1].low, low, weights, 1);
    accum[1].high = vmlal_high_lane_s16(accum[1].high, x, weights, 1);
    accum[2].low = vmlal_lane_s16(accum[2].low, low, weights, 2);
    accum[2].high = vmlal_high_lane_s16(accum[2].high, x, weights, 2);
    accum[3].low = vmlal_lane_s16(accum[3].low, low, weights, 3);
    accum[3].high = vmlal_high_lane_s16(accum[3].high, x, weights, 3);
}

/**
 * @brief 每个输入通道读取转换器排好的二十字节权重。
 * @param[in,out] accum 四行点积累加器。
 * @param[in] source 八个连续窗口共用的十二个输入码。
 * @param[in] weights 按核位置排列，每个位置连续四行。
 * @return 无。
 */
static inline void nn_pool5_interleaved(nn_pool5_acc_t accum[NN_POOL5_ROWS],
                                        const uint8_t *source, const int8_t *weights)
{
    const int8x16_t bytes = vld1q_s8(weights);
    const int16x8_t first = vmovl_s8(vget_low_s8(bytes));
    const int16x8_t second = vmovl_high_s8(bytes);
    int32_t tail;

    /* 末四字节不能用八字节加载，最后一组紧邻权重数组的末端。 */
    (void)memcpy(&tail, weights + 16, sizeof(tail));
    const int16x8_t last = vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(tail)));

    nn_pool5_lane(accum, source, vget_low_s16(first));
    nn_pool5_lane(accum, source + 1, vget_high_s16(first));
    nn_pool5_lane(accum, source + 2, vget_low_s16(second));
    nn_pool5_lane(accum, source + 3, vget_high_s16(second));
    nn_pool5_lane(accum, source + 4, vget_low_s16(last));
}
#endif /* CNN_HAS_POOL5_INTERLEAVED */

/**
 * @brief 一个输入通道的五个滑窗向量由四个输出通道共用。
 * @param[in,out] accum 四行独立的点积。
 * @param[in] source 当前通道的首个窗口，至少有十二个有效字节。
 * @param[in] weights 首个输出行的五个权重，后续各行相距 terms 字节。
 * @param[in] terms 每行权重元素数。
 * @return 无。
 */
static inline void nn_pool5_accumulate(nn_pool5_acc_t accum[NN_POOL5_ROWS], const uint8_t *source,
                                       const int8_t *weights, uint32_t terms)
{
    uint8x8_t windows[NN_POOL5_TAPS];

    for (uint32_t tap = 0u; tap < NN_POOL5_TAPS; tap++) {
        windows[tap] = vld1_u8(source + tap);
    }

    /* 每个乘积直接累加到 INT32，权重允许 -128。输入只需做零扩展。 */
    for (uint32_t row = 0u; row < NN_POOL5_ROWS; row++) {
        const int8_t *kernel = weights + (size_t)row * terms;

        for (uint32_t tap = 0u; tap < NN_POOL5_TAPS; tap++) {
            const int16x8_t x = vreinterpretq_s16_u16(vmovl_u8(windows[tap]));

            accum[row].low = vmlal_n_s16(accum[row].low, vget_low_s16(x), kernel[tap]);
            accum[row].high = vmlal_high_n_s16(accum[row].high, x, kernel[tap]);
        }
    }
}

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
/**
 * @brief 同通道的四个池化点积共用一次乘数和偏置加载。
 * @param[in] sums 已扣除零点的四个点积。
 * @param[in] coeff 已校验的静态系数，乘数在 [0, INT32_MAX]。
 * @param[out] dest 连续四个输出字节，允许非对齐地址。
 * @return 无。
 */
static inline void nn_pool5_store4(int32x4_t sums, cnn_requant_q28_t coeff, uint8_t *dest)
{
    const int32_t gain = (int32_t)coeff.multiplier;
    const int64x2_t bias = vdupq_n_s64(coeff.bias);
    const int64x2_t lo = vmlal_n_s32(bias, vget_low_s32(sums), gain);
    const int64x2_t hi = vmlal_high_n_s32(bias, sums, gain);

    /* 仅乘加需要宽结果。按位置提取低字，用 32 位比较找出需撤销进位的半码。 */
    const uint32x4_t low = vuzp1q_u32(vreinterpretq_u32_s64(lo), vreinterpretq_u32_s64(hi));
    const uint32x4_t part = vandq_u32(low, vdupq_n_u32(0x1fffffffu));
    const uint32x4_t ties = vceqq_u32(part, vdupq_n_u32(0x08000000u));
    const int32x4_t code = vqrshrn_high_n_s64(vqrshrn_n_s64(lo, 28), hi, 28);

    /* 先饱和到 INT32。全一掩码等于减一，负向极值不能回绕为正。 */
    const int32x4_t rounded = vqaddq_s32(code, vreinterpretq_s32_u32(ties));
    const uint16x4_t clipped = vqmovun_s32(rounded);
    const uint8x8_t bytes = vqmovn_u16(vcombine_u16(clipped, clipped));
    const uint32_t word = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);

    memcpy(dest, &word, sizeof(word));
}
#endif

/**
 * @brief 融合一维五点卷积、相邻两点最大池化和静态逐行重定标。
 * @param[in] input 已验证的单行 CHW 输入，长度至少为十二。
 * @param[in] config 步幅一、无填充，输出通道数是四的倍数。
 * @param[in] table 每个输出通道一对非负乘数和有符号偏置。
 * @param[out] output 每行至少容纳 (input->col - 4) / 2 个输出码。
 * @param[in] interleaved 入口指定的权重顺序，交错入口要求零点已经消除。
 * @return 无。
 */
static inline void nn_neon_pool5(const conv2d_data_i8_t *input, const conv2d_config_i8_t *config,
                                 const cnn_requant_q28_t *table, uint8_t *output, bool interleaved)
{
    const conv2d_filter_i8_t *filter = config->filter;
    const uint32_t width = (input->col - (NN_POOL5_TAPS - 1u)) / 2u;
    const uint32_t terms = input->channel * NN_POOL5_TAPS;

    for (uint32_t row = 0u; row < filter->filter_num; row += NN_POOL5_ROWS) {
        const int8_t *weights = filter->data + (size_t)row * terms;
        int32_t correction[NN_POOL5_ROWS] = {0};

        /* 交错行已在导出时扣除零点。行主序入口允许在运行时指定零点。 */
        if (!interleaved) {
            for (uint32_t k = 0u; k < NN_POOL5_ROWS; k++) {
                correction[k] = nn_dot_correction(weights + (size_t)k * terms, terms,
                                                   config->in_act.zp);
            }
        }

        for (uint32_t pos = 0u; pos < width; pos += NN_POOL5_OUTPUTS) {
            /* 尾块回退到最后四个完整池化位置。重叠写回相同值，绝不跨越输入行尾。 */
            const uint32_t last = width - NN_POOL5_OUTPUTS;
            const uint32_t first = pos < last ? pos : last;
            nn_pool5_acc_t accum[NN_POOL5_ROWS] = {0};

            for (uint32_t c = 0u; c < input->channel; c++) {
                const uint8_t *source = input->data + (size_t)c * input->col + 2u * first;

#if CNN_HAS_POOL5_INTERLEAVED
                if (interleaved) {
                    nn_pool5_interleaved(accum, source,
                                         weights + c * NN_POOL5_TAPS * NN_POOL5_ROWS);
                    continue;
                }

#endif /* CNN_HAS_POOL5_INTERLEAVED */
                nn_pool5_accumulate(accum, source, weights + c * NN_POOL5_TAPS, terms);
            }

            /* 同一输出行共用修正量，先取最大值，再减零点并按原规则舍入。 */
            for (uint32_t k = 0u; k < NN_POOL5_ROWS; k++) {
                const cnn_requant_q28_t coeff = table[row + k];
                uint8_t *dest = output + (size_t)(row + k) * width + first;
                const int32x4_t peaks = vpmaxq_s32(accum[k].low, accum[k].high);
                int32_t best[NN_POOL5_OUTPUTS];

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
                if (NN_QUANT_BITS == 28u && coeff.multiplier <= INT32_MAX) {
                    nn_pool5_store4(vsubq_s32(peaks, vdupq_n_s32(correction[k])), coeff, dest);
                    continue;
                }

#endif
                /* 乘数超出有符号字长时保留原宽度。 */
                vst1q_s32(best, peaks);

                for (uint32_t j = 0u; j < NN_POOL5_OUTPUTS; j++) {
                    const int32_t sum = best[j] - correction[k];

                    dest[j] = nn_q28_to_u8(sum * coeff.multiplier + coeff.bias);
                }
            }
        }
    }
}
#endif /* AArch64 NEON */

#endif /* AI_BASEON_C_NN_CONV_PATCH_H_ */
