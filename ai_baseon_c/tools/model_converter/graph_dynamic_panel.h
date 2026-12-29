/**
 * @file graph_dynamic_panel.h
 * @brief 动态 1×1 投影共用的容量约束及目标选择。点积内核不改变内存规划。
 */
#if GRAPH_Q28_POINTWISE && NN_GRAPH_USE_POINTWISE && !defined(__OPTIMIZE_SIZE__)
#if GRAPH_SPECIAL_A64 && defined(GRAPH_DYNAMIC_QUAD) && defined(GRAPH_DOT_PAIR_SAFE)
#define GRAPH_USE_DYNAMIC_QUAD 1
#define GRAPH_USE_DYNAMIC_PANEL 1
#elif GRAPH_SPECIAL_M7 && GRAPH_DSP_POINTWISE && defined(GRAPH_DYNAMIC_DSP)
#define GRAPH_USE_DYNAMIC_DSP 1
#define GRAPH_USE_DYNAMIC_PANEL 1
#endif
#endif

#if defined(GRAPH_USE_DYNAMIC_PANEL)
#if defined(GRAPH_USE_DYNAMIC_DSP)
enum { GRAPH_PANEL_ROWS = 2, GRAPH_PANEL_WORK = 1024 };
#else
enum { GRAPH_PANEL_ROWS = 4, GRAPH_PANEL_WORK = 4096 };
#endif

typedef struct graph_panel {
    const int8_t *input;
    const int8_t *weights;
    int8_t *destination;
    int32_t terms;
    int32_t area;
    int32_t low[GRAPH_PANEL_ROWS];
    int32_t high[GRAPH_PANEL_ROWS];
} graph_panel_t;

/**
 * @brief 计算已保留前缀中下一组可并行的通道数，不借用尚待重算的通道。
 * @param[in] remaining 保留区中尚未处理的行数，可为负数。
 * @param[in] independent 每行定标后能否立即原地压缩。
 * @return 可执行的并行宽度。返回 1 时沿用单行逻辑。
 */
static inline int32_t graph_panel_rows(int32_t remaining, int32_t independent)
{
    if (remaining < 2) {
        return 1;
    }

    /* 独立定标的临时区含额外三行字节。先减后除，避免 remaining + 3 溢出。 */
    const int32_t room = independent ? 1 + (remaining - 1) / 4 : remaining;

    return room < GRAPH_PANEL_ROWS ? room : GRAPH_PANEL_ROWS;
}
#endif
