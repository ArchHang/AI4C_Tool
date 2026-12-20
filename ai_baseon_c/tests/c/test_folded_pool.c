/** @file test_folded_pool.c @brief Bitwise FP32 fusion regression and optional host microbenchmark. */
#include "ai_baseon_c/cnn.h"

#include <float.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

struct test_float_probe {
    unsigned char prefix;
    float value;
};

enum { MAX_DATA = 32768, MAX_CHANNELS = 48 };
static float inputs[MAX_DATA], weights[MAX_DATA], unfused_result[MAX_DATA], fused_result[MAX_DATA];
static float bias[MAX_CHANNELS], zeros[MAX_CHANNELS], identity[MAX_CHANNELS];
static uint32_t state = 28723u;

static float random_float(void)
{
    state = 1664525u * state + 1013904223u;

    return (float)((int32_t)(state >> 8) - 8388608) / 6553601.0f;
}

static int run_separate_ops(conv2d_data_t *input, conv1d_folded_filter_t *f, conv2d_data_t *output)
{
    conv2d_filter_t kernel = {1, f->kernel, f->input_channels, f->output_channels, weights};
    batch_norm2d_t bn = {f->output_channels, zeros, zeros, identity, bias};
    conv2d_config_t conv = {1, 0, &kernel, &bn};
    max_pool_config_t pool = {1, 2, 2, 0};

    if (conv2d_bn_no_bias(input, &conv, output) != CNN_NORMAL
        || leaky_relu(0.0f, output->data, output->channel * output->col, output->data)) {
        return 1;
    }

    conv2d_data_t activated = *output;

    return maxpool(&activated, &pool, output);
}

static int compare(uint32_t width, uint32_t kernel, uint32_t channels, uint32_t outputs)
{
    const uint32_t elements = ((width - kernel + 1) / 2) * outputs;
    conv2d_data_t input = {1, width, channels, inputs};
    conv1d_folded_filter_t folded = {kernel, channels, outputs, weights, bias};
    conv2d_data_t reference = {0, 0, 0, unfused_result};
    conv2d_data_t fused = {0, 0, 0, fused_result + 1};

    fused_result[0] = -1234.0f;
    fused_result[elements + 1] = 1234.0f;
    if (run_separate_ops(&input, &folded, &reference) != 0
        || conv1d_fp32_relu_maxpool2(&input, &folded, &fused, elements) != CNN_NORMAL
        || reference.col != fused.col || reference.channel != fused.channel || fused.row != 1
        || memcmp(reference.data, fused.data, elements * sizeof(float)) != 0
        || fused_result[0] != -1234.0f || fused_result[elements + 1] != 1234.0f) {
        fprintf(stderr, "mismatch width=%u kernel=%u in=%u out=%u\n", width, kernel, channels,
                outputs);
        return 1;
    }

    /* Independent output-stationary reference. It shares no FIR code with either
     * implementation above and evaluates channels, taps and pooling in the same order. */
    for (uint32_t out_ch = 0; out_ch < outputs; out_ch++) {
        for (uint32_t pos = 0; pos < fused.col; pos++) {
            float pair[2];

            for (uint32_t lane = 0; lane < 2; lane++) {
                float sum = 0.0f;

                for (uint32_t in_ch = 0; in_ch < channels; in_ch++) {
                    for (uint32_t tap = 0; tap < kernel; tap++) {
                        sum += weights[(out_ch * channels + in_ch) * kernel + tap]
                               * inputs[in_ch * width + 2 * pos + lane + tap];
                    }
                }

                sum += bias[out_ch];
                pair[lane] = sum < 0.0f ? sum * 0.0f : sum;
            }

            const float expected = pair[1] > pair[0] ? pair[1] : pair[0];
            const float actual = fused.data[out_ch * fused.col + pos];

            if (!(isnan(actual) && isnan(expected))
                && memcmp(&actual, &expected, sizeof(float)) != 0) {
                return 1;
            }
        }
    }

    return 0;
}

static int invalid_inputs(void)
{
    conv2d_data_t input = {1, 35, 3, inputs};
    conv1d_folded_filter_t folded = {5, 3, 4, weights, bias};
    conv2d_data_t output = {0, 0, 0, fused_result};
    const uintptr_t alignment = offsetof(struct test_float_probe, value);

    if (conv1d_fp32_relu_maxpool2(NULL, &folded, &output, 60) != CNN_POINTER_NULL
        || conv1d_fp32_relu_maxpool2(&input, &folded, &output, 59) != CNN_DATA_EXCEPTION
        || conv1d_fp32_relu_maxpool2(&input, &folded, &input, 60) != CNN_DATA_EXCEPTION) {
        return 1;
    }

    output.data = inputs + 1;
    if (conv1d_fp32_relu_maxpool2(&input, &folded, &output, 60) != CNN_DATA_EXCEPTION) {
        return 1;
    }

    output.data = fused_result;
    folded.output_channels = UINT32_MAX;
    if (conv1d_fp32_relu_maxpool2(&input, &folded, &output, 60) != CNN_DATA_EXCEPTION) {
        return 1;
    }

    folded.output_channels = 4;
    output.data = (float *)(void *)&folded;
    if (conv1d_fp32_relu_maxpool2(&input, &folded, &output, 60) != CNN_DATA_EXCEPTION) {
        return 1;
    }

    output.data = (float *)((uintptr_t)fused_result + 1u);
    if (conv1d_fp32_relu_maxpool2(&input, &folded, &output, 60) != CNN_DATA_EXCEPTION) {
        return 1;
    }

    output.data = fused_result;
    input.data = (float *)(UINTPTR_MAX & ~(alignment - 1u));
    if (conv1d_fp32_relu_maxpool2(&input, &folded, &output, 60) != CNN_DATA_EXCEPTION) {
        return 1;
    }

    input.data = inputs;
    input.col = 5;
    if (conv1d_fp32_relu_maxpool2(&input, &folded, &output, 60) != CNN_DATA_EXCEPTION) {
        return 1;
    }

    input.col = 35;

    const float bad_bias[4] = {0.0f, 0.0f, NAN, 0.0f};

    folded.bias = bad_bias;

    return conv1d_fp32_relu_maxpool2(&input, &folded, &output, 60) != CNN_DATA_EXCEPTION;
}

static int exceptional_values(void)
{
    /* Bias and external graph inputs are validated by the exporter. This operator must
     * also match the separate operators if finite operands overflow in a retained position. */
    const float cases[] = {0.0f, -0.0f, -1.0f, FLT_MAX, -FLT_MAX, INFINITY, -INFINITY, NAN};

    bias[0] = -0.0f;

    for (size_t tap = 0; tap < 5; tap++) {
        weights[tap] = 2.0f;
    }

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        for (size_t j = 0; j < sizeof(cases) / sizeof(cases[0]); j++) {
            for (size_t pos = 0; pos < 8; pos++) {
                inputs[pos] = pos % 2 == 0 ? cases[i] : cases[j];
            }

            if (compare(3, 1, 1, 1) || compare(8, 5, 1, 1)) {
                return 1;
            }
        }
    }

    return 0;
}

static double elapsed_us(int fused, conv2d_data_t *input, conv1d_folded_filter_t *filter,
                         uint32_t repeats)
{
    conv2d_data_t output = {0, 0, 0, fused ? fused_result : unfused_result};
    const clock_t start = clock();

    for (uint32_t repeat = 0; repeat < repeats; repeat++) {
        const int status = fused ? conv1d_fp32_relu_maxpool2(input, filter, &output, MAX_DATA)
                                 : run_separate_ops(input, filter, &output);

        if (status != CNN_NORMAL) {
            return -1.0;
        }
    }

    return (double)(clock() - start) * 1e6 / ((double)CLOCKS_PER_SEC * repeats);
}

static void benchmark(uint32_t width, uint32_t channels, uint32_t outputs, uint32_t repeats)
{
    conv2d_data_t input = {1, width, channels, inputs};
    conv1d_folded_filter_t filter = {5, channels, outputs, weights, bias};

    for (uint32_t batch = 0; batch < 7; batch++) {
        double times[2];

        for (uint32_t round = 0; round < 2; round++) {
            const int fused = (int)((round + batch) % 2);

            times[fused] = elapsed_us(fused, &input, &filter, repeats);
        }

        printf("%u,%u,%u,%u,%.3f,%.3f\n", width, channels, outputs, batch, times[0], times[1]);
    }
}

int main(int argc, char **argv)
{
    for (size_t index = 0; index < MAX_DATA; index++) {
        inputs[index] = random_float();
        weights[index] = random_float();
    }

    for (size_t index = 0; index < MAX_CHANNELS; index++) {
        bias[index] = random_float();
        identity[index] = sqrtf(1e-5f);
    }

    for (uint32_t kernel = 1; kernel <= 9; kernel += 2) {
        for (uint32_t width = kernel + 1; width < kernel + 40; width++) {
            if (compare(width, kernel, 3, 5)) {
                return 1;
            }
        }
    }

    for (uint32_t tile = 1; tile <= 2; tile++) {
        for (uint32_t tail = 0; tail < 7; tail++) {
            if (compare(tile * 64u + tail, 5, 3, 5)) {
                return 1;
            }
        }
    }

    if (invalid_inputs() || compare(64, 5, 32, 24) || compare(30, 5, 24, 32)
        || compare(13, 5, 32, 48) || compare(2048, 5, 1, 8)) {
        return 1;
    }

    if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        puts("width,input_channels,output_channels,batch,unfused_us,fused_us");
        benchmark(64, 32, 24, 1500);
        benchmark(30, 24, 32, 2500);
        benchmark(13, 32, 48, 3000);
        benchmark(2048, 1, 8, 1500);
    }

    if (exceptional_values()) {
        return 1;
    }

    puts("FP32 folded pooling passed (213 shapes, 128 exceptional pairs and invalid arguments)");

    return 0;
}
