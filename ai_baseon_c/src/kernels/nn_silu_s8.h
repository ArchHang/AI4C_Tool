/**
 * @file nn_silu_s8.h
 * @brief 同一步长、零点为零的有符号 INT8 SiLU。逐元素计算只使用整数。
 */

#ifndef AI_BASEON_C_SRC_KERNELS_NN_SILU_S8_H_
#define AI_BASEON_C_SRC_KERNELS_NN_SILU_S8_H_

#include <stdint.h>

/* 第 i 项是 round(ln(2*i+1) * 2^48)。阈值单调，只需比较两个表项之差。 */
static const uint64_t nn_log_odd_q48_table[128] = {
    0x0ULL,
    0x1193ea7aad031ULL,
    0x19c041f7ed8d3ULL,
    0x1f2272ae325a5ULL,
    0x2327d4f55a061ULL,
    0x265dc76efe6e9ULL,
    0x290a08566318aULL,
    0x2b542c729a904ULL,
    0x2d54d783f4fefULL,
    0x2f1c6c0c09666ULL,
    0x30b65d28df5d6ULL,
    0x322afbfba367eULL,
    0x338083efdb1a6ULL,
    0x34bbbf7007092ULL,
    0x35e071979bfc4ULL,
    0x36f19c912256bULL,
    0x37f1b1e9ab71aULL,
    0x38e2b4a61fe79ULL,
    0x39c651dc758f8ULL,
    0x3a9df2d1101bbULL,
    0x3b6aca8b1d58aULL,
    0x3c2de02c29d82ULL,
    0x3ce816ed47935ULL,
    0x3d9a345f21e17ULL,
    0x3e44e55c64b4bULL,
    0x3ee8c1fea2020ULL,
    0x3f8650d044795ULL,
    0x401e0966ebfbdULL,
    0x40b05686b6696ULL,
    0x413d97e71ca5eULL,
    0x41c623ac49b03ULL,
    0x424a47a38c607ULL,
    0x42ca4a4e50a5dULL,
    0x43466bc4a044bULL,
    0x43bee676506afULL,
    0x4433efd0935b2ULL,
    0x44a5b8cc88bfaULL,
    0x45146e6a881d7ULL,
    0x45803a1d30c8fULL,
    0x45e94226bec5dULL,
    0x464fa9eab40c3ULL,
    0x46b392358b920ULL,
    0x4715197be28c2ULL,
    0x47745c1248ff5ULL,
    0x47d1745eba2beULL,
    0x482c7b0495730ULL,
    0x4885870bcf59cULL,
    0x48dcae03f6f39ULL,
    0x49320423952feULL,
    0x49859c645874bULL,
    0x49d7889c6ee8cULL,
    0x4a27d995644fbULL,
    0x4a769f20ccea9ULL,
    0x4ac3e82afd1d7ULL,
    0x4b0fc2cc05542ULL,
    0x4b5a3c5722928ULL,
    0x4ba36168ce0d7ULL,
    0x4beb3df390f51ULL,
    0x4c31dd4bbd1ebULL,
    0x4c774a3227595ULL,
    0x4cbb8eddfcdd3ULL,
    0x4cfeb505ca5baULL,
    0x4d40c5e7c8a7aULL,
    0x4d81ca5180b91ULL,
    0x4dc1caa6d6db3ULL,
    0x4e00cee88b219ULL,
    0x4e3edeba3bc0bULL,
    0x4e7c0167f4965ULL,
    0x4eb83deb56027ULL,
    0x4ef39af05c2c5ULL,
    0x4f2e1ed9cee47ULL,
    0x4f67cfc561874ULL,
    0x4fa0b38f89897ULL,
    0x4fd8cfd711b7cULL,
    0x50102a006f9cbULL,
    0x5046c738e0015ULL,
    0x507cac794f051ULL,
    0x50b1de890fe3eULL,
    0x50e6620068217ULL,
    0x511a3b4af17c6ULL,
    0x514d6ea9d5c23ULL,
    0x51800035e755fULL,
    0x51b1f3e198fedULL,
    0x51e34d7ad75d8ULL,
    0x521410acc6314ULL,
    0x52444101636c7ULL,
    0x5273e1e311ea2ULL,
    0x52a2f69e0d74cULL,
    0x52d18261c9a8fULL,
    0x52ff88423d216ULL,
    0x532d0b391a3cbULL,
    0x535a0e26f6b34ULL,
    0x538693d4631cbULL,
    0x53b29ef2f36d9ULL,
    0x53de321e39637ULL,
    0x54094fdcb1c2eULL,
    0x5433faa0a5398ULL,
    0x545e34c8fda8eULL,
    0x548800a2108f0ULL,
    0x54b160665f362ULL,
    0x54da563f4d47cULL,
    0x5502e445ce569ULL,
    0x552b0c830ae5dULL,
    0x5552d0f0fd6dfULL,
    0x557a337b07d4fULL,
    0x55a135fe81c7fULL,
    0x55c7da4b405e3ULL,
    0x55ee222417655ULL,
    0x56140f3f54b11ULL,
    0x5639a34735c2aULL,
    0x565edfda58179ULL,
    0x5683c68c2468dULL,
    0x56a858e535208ULL,
    0x56cc9863b846bULL,
    0x56f0867bcd231ULL,
    0x57142497ddcc0ULL,
    0x57377418f4d98ULL,
    0x575a76570f6eaULL,
    0x577d2ca16bc8dULL,
    0x579f983ed4826ULL,
    0x57c1ba6de8b20ULL,
    0x57e39465610f3ULL,
    0x580527545241eULL,
    0x582674626c7f0ULL,
    0x58477cb038951ULL,
    0x5868415752879ULL,
    0x5888c36aa1d67ULL,
    0x58a903f68f8f3ULL,
};

/**
 * @brief 在建表阶段把输入步长转换成定点比较单位。
 *
 * 调用方保证步长是有限正数。大于 6 的步长与 6 的所有输出编码相同。
 * @param[in] scale 有限且为正的实数步长。
 * @return 限制到有效区间的 Q48 步长。
 */
static inline uint64_t nn_silu_scale_q48(float scale)
{
    const float bounded = scale < 6.0f ? scale : 6.0f;

    return (uint64_t)(bounded * 0x1p48f);
}

/**
 * @brief 通过单调对数阈值搜索 SiLU 相对于线性部分的修正幅度。
 *
 * 对幅度 n，负输入的输出为 -d，正输入为 n-d，d 是 n/(1+exp(n*s)) 的最近整数。
 * d 越过 k+0.5 等价于 n*s < ln(2*n-2*k-1) - ln(2*k+1)。
 * @param[in] magnitude 字节编码的绝对值。
 * @param[in] scaled 输入幅度乘以 Q48 步长。
 * @return 按最近整数规则得到的修正幅度。
 */
static inline uint32_t nn_silu_tail_s8(uint32_t magnitude, uint64_t scaled)
{
    uint32_t low = 0u;
    uint32_t high = magnitude / 2u;

    /* 只有 INT8 的绝对值才是合法输入。0 和 1 的尾量恒为零，禁止向前查表。 */
    if (magnitude < 2u || magnitude > 128u) {
        return 0u;
    }

    while (low < high) {
        const uint32_t middle = low + (high - low) / 2u;
        const uint32_t other = magnitude - 1u - middle;
        const uint64_t boundary = nn_log_odd_q48_table[other] - nn_log_odd_q48_table[middle];

        if (scaled < boundary) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }

    return low;
}

/**
 * @brief 利用正负输入共享的尾量计算同尺度 SiLU 编码。
 * @param[in] code 输入的有符号字节。
 * @param[in] scale_q48 经限制的 Q48 步长。
 * @return 与输入共用零点和步长的输出码。
 */
static inline int8_t nn_silu_s8_code(int8_t code, uint64_t scale_q48)
{
    const int32_t value = (int32_t)code;
    const uint32_t magnitude = (uint32_t)(value < 0 ? -value : value);
    const int32_t tail = (int32_t)nn_silu_tail_s8(magnitude, scale_q48 * magnitude);

    return (int8_t)(value < 0 ? -tail : value - tail);
}

/**
 * @brief 沿幅度递推修正量，同时建立正负两侧的 SiLU 查找表。
 *
 * 连续两个幅度对应的实数尾量之差小于 1，其舍入值至多移动一个编码。
 * 按幅度递增生成全部输出，正负两侧共用一次阈值判断。下标为 code + 128。
 * @param[in] scale_q48 已限制的 Q48 步长。
 * @param[out] table 按输入编码偏移 128 后索引的 256 项数组。
 * @return 无。
 */
static inline void nn_build_silu_s8_table(uint64_t scale_q48, int8_t *table)
{
    uint64_t scaled = 0u;
    uint32_t tail = 0u;

    table[128] = 0;
    for (uint32_t n = 1u; n <= 128u; n++) {
        scaled += scale_q48;
        if (tail < n / 2u
            && scaled < nn_log_odd_q48_table[n - tail - 1u] - nn_log_odd_q48_table[tail]) {
            tail++;
        } else if (tail > 0u
                   && scaled >= nn_log_odd_q48_table[n - tail] - nn_log_odd_q48_table[tail - 1u]) {
            tail--;
        }

        table[128u - n] = (int8_t)-(int32_t)tail;
        if (n < 128u) {
            table[128u + n] = (int8_t)(n - tail);
        }
    }
}

#endif /* AI_BASEON_C_SRC_KERNELS_NN_SILU_S8_H_ */
