/** @file dot16.c
 *  @brief 与导出器一样，单独编译 16 位点积，避免和 INT8 头文件选择相互干扰。
 */
#define GRAPH_ALLOW_SIMD 1
#define GRAPH_INT16 1
#include "graph_dot.h"

int64_t dot_i16_neon(const int16_t *x, const int16_t *w, size_t count)
{
    return graph_dot_s16(x, w, count);
}
