/**
 * @file graph_gate_lookup.h
 * @brief 查表循环模板，直接嵌入选定的门控函数以保留寄存器分配和内联边界。
 */

    size_t i = 0u;

#if defined(GRAPH_NEON_A64) && defined(__GNUC__) && __GNUC__ >= 12 && !defined(__clang__)          \
    && !defined(__OPTIMIZE_SIZE__)
    /* 整组装载避免编译器在栈上拼接向量。每组覆盖 64 个编码，越界索引
     * 返回零，四次查表只命中一组。其他工具链及不足一组的尾部逐项查表。 */
    const int8x16x4_t t0 = vld1q_s8_x4(table);
    const int8x16x4_t t1 = vld1q_s8_x4(table + 64);
    const int8x16x4_t t2 = vld1q_s8_x4(table + 128);
    const int8x16x4_t t3 = vld1q_s8_x4(table + 192);

    for (; count - i >= 16u; i += 16u) {
        const uint8x16_t key = vreinterpretq_u8_s8(vld1q_s8(codes + i));
        const int8x16_t a = vqtbl4q_s8(t0, veorq_u8(key, vdupq_n_u8(128)));
        const int8x16_t b = vqtbl4q_s8(t1, vaddq_u8(key, vdupq_n_u8(64)));
        const int8x16_t c = vqtbl4q_s8(t2, key);
        const int8x16_t d = vqtbl4q_s8(t3, vsubq_u8(key, vdupq_n_u8(64)));

        vst1q_s8(codes + i, vorrq_s8(vorrq_s8(a, b), vorrq_s8(c, d)));
    }

#elif defined(GRAPH_M7_GATE_PACK) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14 \
    && (defined(GRAPH_POST_SILU) || defined(GRAPH_POST_HARDSWISH))
    /* 交错八个独立的索引读取，先取值再写回，缩短相邻读操作的依赖链。 */
    for (; count - i >= 8u; i += 8u) {
        const int8_t v0 = table[128 + (int32_t)codes[i + 0u]];
        const int8_t v1 = table[128 + (int32_t)codes[i + 1u]];
        const int8_t v2 = table[128 + (int32_t)codes[i + 2u]];
        const int8_t v3 = table[128 + (int32_t)codes[i + 3u]];
        const int8_t v4 = table[128 + (int32_t)codes[i + 4u]];
        const int8_t v5 = table[128 + (int32_t)codes[i + 5u]];
        const int8_t v6 = table[128 + (int32_t)codes[i + 6u]];
        const int8_t v7 = table[128 + (int32_t)codes[i + 7u]];

        codes[i + 0u] = v0;
        codes[i + 1u] = v1;
        codes[i + 2u] = v2;
        codes[i + 3u] = v3;
        codes[i + 4u] = v4;
        codes[i + 5u] = v5;
        codes[i + 6u] = v6;
        codes[i + 7u] = v7;
    }

#endif
    for (; i < count; i++) {
        codes[i] = table[128 + (int32_t)codes[i]];
    }
