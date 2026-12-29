/**
 * @file graph_silu_compact.h
 * @brief 同尺度 INT8 SiLU 的紧凑分界。只用于 binary32 步长生成的可达键。
 *
 * 码幅 n 的尾量跨过 k+0.5 的条件是 n*s < log(2*n-2*k-1) - log(2*k+1)。
 * 由原 Q48 常量加 2048 后右移 12 位得到 Q36，下标 33、43 再各减一以保持临界码。
 * 高低位分离后只需 640 B，避免未对齐宽读取。
 */
#ifndef AI4C_GRAPH_SILU_COMPACT_H_
#define AI4C_GRAPH_SILU_COMPACT_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const uint32_t graph_silu_log_low[128] = {
    0x00000000u, 0x93ea7aadu, 0xc041f7eeu, 0x2272ae32u,
    0x27d4f55au, 0x5dc76efeu, 0x0a085663u, 0x542c729bu,
    0x54d783f5u, 0x1c6c0c09u, 0xb65d28dfu, 0x2afbfba3u,
    0x8083efdbu, 0xbbbf7007u, 0xe071979cu, 0xf19c9122u,
    0xf1b1e9abu, 0xe2b4a620u, 0xc651dc76u, 0x9df2d110u,
    0x6aca8b1du, 0x2de02c2au, 0xe816ed48u, 0x9a345f22u,
    0x44e55c65u, 0xe8c1fea2u, 0x8650d044u, 0x1e0966ecu,
    0xb05686b6u, 0x3d97e71du, 0xc623ac4au, 0x4a47a38cu,
    0xca4a4e51u, 0x466bc49fu, 0xbee67650u, 0x33efd093u,
    0xa5b8cc89u, 0x146e6a88u, 0x803a1d31u, 0xe94226bfu,
    0x4fa9eab4u, 0xb392358cu, 0x15197be3u, 0x745c1248u,
    0xd1745ebau, 0x2c7b0495u, 0x85870bcfu, 0xdcae03f7u,
    0x32042395u, 0x859c6458u, 0xd7889c6fu, 0x27d99564u,
    0x769f20cdu, 0xc3e82afdu, 0x0fc2cc05u, 0x5a3c5723u,
    0xa36168ceu, 0xeb3df391u, 0x31dd4bbdu, 0x774a3227u,
    0xbb8eddfdu, 0xfeb505cau, 0x40c5e7c9u, 0x81ca5181u,
    0xc1caa6d7u, 0x00cee88bu, 0x3edeba3cu, 0x7c0167f5u,
    0xb83deb56u, 0xf39af05cu, 0x2e1ed9cfu, 0x67cfc562u,
    0xa0b38f8au, 0xd8cfd712u, 0x102a0070u, 0x46c738e0u,
    0x7cac794fu, 0xb1de8910u, 0xe6620068u, 0x1a3b4af1u,
    0x4d6ea9d6u, 0x800035e7u, 0xb1f3e199u, 0xe34d7ad7u,
    0x1410acc6u, 0x44410163u, 0x73e1e312u, 0xa2f69e0du,
    0xd18261cau, 0xff88423du, 0x2d0b391au, 0x5a0e26f7u,
    0x8693d463u, 0xb29ef2f3u, 0xde321e39u, 0x094fdcb2u,
    0x33faa0a5u, 0x5e34c8feu, 0x8800a211u, 0xb160665fu,
    0xda563f4du, 0x02e445ceu, 0x2b0c830bu, 0x52d0f0fdu,
    0x7a337b08u, 0xa135fe82u, 0xc7da4b40u, 0xee222417u,
    0x140f3f55u, 0x39a34736u, 0x5edfda58u, 0x83c68c24u,
    0xa858e535u, 0xcc9863b8u, 0xf0867bcdu, 0x142497deu,
    0x377418f5u, 0x5a76570fu, 0x7d2ca16cu, 0x9f983ed5u,
    0xc1ba6de9u, 0xe3946561u, 0x05275452u, 0x2674626cu,
    0x477cb039u, 0x68415753u, 0x88c36aa2u, 0xa903f690u
};

static const uint8_t graph_silu_log_high[128] = {
    0, 17, 25, 31, 35, 38, 41, 43, 45, 47, 48, 50, 51, 52, 53, 54,
    55, 56, 57, 58, 59, 60, 60, 61, 62, 62, 63, 64, 64, 65, 65, 66,
    66, 67, 67, 68, 68, 69, 69, 69, 70, 70, 71, 71, 71, 72, 72, 72,
    73, 73, 73, 74, 74, 74, 75, 75, 75, 75, 76, 76, 76, 76, 77, 77,
    77, 78, 78, 78, 78, 78, 79, 79, 79, 79, 80, 80, 80, 80, 80, 81,
    81, 81, 81, 81, 82, 82, 82, 82, 82, 82, 83, 83, 83, 83, 83, 84,
    84, 84, 84, 84, 84, 85, 85, 85, 85, 85, 85, 85, 86, 86, 86, 86,
    86, 86, 86, 87, 87, 87, 87, 87, 87, 87, 88, 88, 88, 88, 88, 88
};

/** @brief 还原 log(2*i+1) 的定点值。调用者保证 i 在 0 到 127 之间。 */
static inline uint64_t graph_silu_log36(uint32_t i)
{
    return ((uint64_t)graph_silu_log_high[i] << 32) | graph_silu_log_low[i];
}

/**
 * @brief 依幅度递推建立正负半表，越过尾量最后一个非零码后顺序填充。
 * @param[in] step 正常区间的 binary32 步长，按 Q36 编码。
 * @param[out] table 256 个字节，以有符号码加 128 为下标。
 */
static inline void graph_silu_build36(uint64_t step, int8_t *table)
{
    /* 尾量的峰值位置约为 1.27846。以相邻两点的中点判定候选方向。 */
    const uint64_t limit = (UINT64_C(1309) << 26) + (step >> 1);
    uint64_t scaled = 0u;
    uint32_t tail = 0u;
    uint32_t n = 1u;

    table[128] = 0;
    for (; n <= 128u; ++n) {
        scaled += step;
        if (scaled > limit && tail == 0u) {
            break;
        }

        /* 上升时只可能保持或加一，下降时只可能减一或保持。 */
        const uint32_t low = tail - (uint32_t)(scaled > limit);

        tail = low + (uint32_t)(scaled + graph_silu_log36(low) < graph_silu_log36(n - 1u - low));
        table[128u - n] = (int8_t)-(int32_t)tail;
        if (n < 128u) {
            table[128u + n] = (int8_t)(n - tail);
        }
    }

    for (; n < 128u; ++n) {
        table[128u - n] = 0;
        table[128u + n] = (int8_t)n;
    }

    if (n == 128u) {
        table[0] = 0;
    }
}

/** @brief 尾量全为零时按字节清除负码。memcpy 允许非对齐输入及任意字节序。 */
static inline void graph_silu_relu(int8_t *codes, size_t count)
{
    size_t i = 0u;

#if defined(GRAPH_NEON_A64)
    for (; count - i >= 16u; i += 16u) {
        vst1q_s8(codes + i, vmaxq_s8(vld1q_s8(codes + i), vdupq_n_s8(0)));
    }

#endif
    for (; count - i >= 4u; i += 4u) {
        uint32_t word;

        memcpy(&word, codes + i, sizeof(word));
        word &= ~(((word >> 7) & UINT32_C(0x01010101)) * UINT32_C(255));
        memcpy(codes + i, &word, sizeof(word));
    }

    for (size_t j = 0u; j < (count & 3u); ++j) {
        codes[i + j] = codes[i + j] < 0 ? 0 : codes[i + j];
    }
}

#endif /* AI4C_GRAPH_SILU_COMPACT_H_ */
