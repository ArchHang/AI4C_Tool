/**
 * @file graph_downsample.h
 * @brief 逐点扩张与降采样深度卷积共享通道分块，整层定标前只保存无损点积。
 */

/**
 * @brief 将一个输入平面的逐点结果交给单通道 3×3 窗口。
 * @pre 四通道整组，输入宽度为八的倍数且至少 32，高度为偶数。工作区由离线规划。
 * @param[in,out] job 两个量化边界对应的独立滤波器、工作区和步长表。
 * @param[in,out] step 输入逐点卷积的步长，返回深度卷积整层步长。
 * @return 成功返回 CNN_NORMAL，定标异常时拒绝发布输出。
 */
static int32_t graph_downsample_run(const graph_pipe_t *job, float *step)
{
    const graph_spatial_t *s = &job->consumer->spatial;
    const int32_t terms = job->producer->inputs;
    const int32_t channels = job->producer->outputs;
    const int32_t n = s->height * s->width;
    const int32_t m = n / 4;
    const int32_t pitch = 4 + 5 * m / 2;
    int8_t *records = job->tile + (size_t)(terms + 8) * n;
    graph_q28_scale_t out = {.terms = 9, .input_steps = job->steps, .outputs_per_input = 1};
    float peak = graph_q28_initial(job->depth);

#if defined(GRAPH_PROJECT_DUAL)
    /* M7 在两个点积平面后转置一次输入。A35 在同一段空间暂存四个点积平面。 */
    int8_t *pack = job->tile + 8 * n;

    graph_project_transpose(job->input, terms, n, pack);
#endif

    for (int32_t first = 0; first < channels;) {
        const int8_t *weights = job->expand->weights + (size_t)first * terms;

#if defined(GRAPH_USE_DYNAMIC_QUAD)
        const int32_t rows = 4;
        graph_panel_t panel = {job->input, weights, job->tile, terms, n, {0}, {0}};

        graph_neon_project(&panel, rows);
#elif defined(GRAPH_PROJECT_DUAL)
        const int32_t rows = 2;
        int32_t limits[4];

        graph_project_dual(pack, weights, job->producer, job->tile, limits);
#else
        const int32_t rows = 2;
        int32_t limits[4] = {INT32_MAX, INT32_MIN, INT32_MAX, INT32_MIN};

        /* 两个输出通道共享四个相邻输入。保持每个点积内部的求和顺序。 */
        for (int32_t i = 0; i < n; i += 4) {
            int32_t sums[2][4] = {{0}};

            for (int32_t t = 0; t < terms; t++) {
                const int8_t *x = job->input + (size_t)t * n + i;

                for (int32_t p = 0; p < 4; p++) {
                    sums[0][p] += weights[t] * x[p];
                    sums[1][p] += weights[terms + t] * x[p];
                }
            }

            for (int32_t j = 0; j < rows; j++) {
                int32_t *range = limits + 2 * j;

                for (int32_t p = 0; p < 4; p++) {
                    const int32_t val = sums[j][p];

                    range[0] = val < range[0] ? val : range[0];
                    range[1] = val > range[1] ? val : range[1];
                }

                memcpy(job->tile + 4 * (j * n + i), sums[j], sizeof(sums[j]));
            }
        }
#endif

        for (int32_t j = 0; j < rows; j++) {
            const int32_t c = first + j;
            int8_t *data = job->tile + (size_t)j * 4 * n;
            graph_q28_scale_t in = {.input = *step, .terms = terms};
            graph_front_rows_t band = {0, s->output_height, {0}};
            float local = graph_q28_initial(job->expand);
#if defined(GRAPH_USE_DYNAMIC_QUAD)
            const int32_t range[2] = {panel.low[j], panel.high[j]};
#else
            const int32_t *range = limits + 2 * j;
#endif

            /* 本通道的 INT32 平面先缩成 n 字节。后面 n 字节立即接收 m 个深度点积。 */
            if (graph_pipe_reduce(job->expand, c, &in, range, &local) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

            graph_q28_finish_channel(job->expand, &in, c, n, data, &local);
            job->steps[c] = local;
            out.input = local;
            graph_front_scan(job->consumer, data, job->depth->weights + 9 * c, data + n, &band);

            if (graph_pipe_reduce(job->depth, c, &out, band.range, &peak) != CNN_NORMAL) {
                return CNN_DATA_EXCEPTION;
            }

            graph_front_write(records + (size_t)c * pitch, data + n, m, band.range);
        }

        first += rows;
    }

    /* 最后一个输入读完后才释放原地址。解码区位于末尾，避开全部最终输出。 */
    graph_q28_scale(&out, peak, job->depth);
    *step = out.output;
    if (graph_zero_relu(job->depth, peak, job->output, (size_t)channels * m)) {
        return CNN_NORMAL;
    }

    for (int32_t c = 0; c < channels; c++) {
        const graph_pack_span_t span = {records - n, job->output + (size_t)c * m, m};

        graph_front_read(records - n, records + (size_t)c * pitch, m);
        out.input = job->steps[c];
        graph_q28_pack_channel(job->depth, &out, c, &span);
    }

    return CNN_NORMAL;
}
