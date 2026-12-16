"""Check standalone pooling, pointwise, grouped and signed dot-product paths."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from test_model_converter import ExportedModel, LIBRARY, TEST_BUILD_DIR
from test_model_general_graph import _q
from model_converter import convert_checkpoint, save_graph_checkpoint
from model_converter.graph_ir import parse_graph
from model_converter.loaders import load_checkpoint


def _run_variants(
    model, x, target="auto", *,
    flags_pair=("-DNN_GRAPH_USE_POINTWISE=0", "-DNN_GRAPH_USE_POINTWISE=1"),
    **options,
):
    """Compile a single export twice so scheduling, scale selection and weights stay identical."""
    with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
        source = Path(tmp) / "graph.pth"
        package = Path(tmp) / "package"
        save_graph_checkpoint(model.eval(), x, source)
        spec = parse_graph(*load_checkpoint(source)[:2])
        convert_checkpoint(
            source, package, precision="both", runtime_target=target, **options
        )
        variants = []
        for flag in flags_pair:
            flags = ("-std=c11", "-fno-fast-math", flag)
            binary = ExportedModel(package, spec, extra_flags=flags)
            try:
                outputs = [binary.run(x.numpy(), entry) for entry in ("run_fp32", "run_quantized")]
                variants.append(outputs)
            finally:
                binary.close()
        for generic, fast in zip(*variants):
            np.testing.assert_array_equal(generic.view(np.uint32), fast.view(np.uint32))
        return variants[1]


class ByteQuantizationTests(unittest.TestCase):
    def test_all_byte_ranges_against_binary32(self):
        """Cross every zero point and reachable radius with every contained code."""
        source = r"""
#include <float.h>
#include <stddef.h>
#include <string.h>

#include "nn_round.h"

enum { CNN_NORMAL = 0, CNN_DATA_EXCEPTION = 3 };

#include "graph_quantization.h"

/* 覆盖极小步长、半码、满量程、非对齐地址和解码溢出。 */
static int32_t check_radius(int32_t zero, int32_t radius, float scale)
{
    const int32_t low = zero < radius ? 0 : zero - radius;
    const int32_t high = zero + radius > 255 ? 255 : zero + radius;
    const size_t count = (size_t)(high - low + 1);
    uint8_t input[257];
    graph_code_t codes[258];

    for (size_t i = 0; i < count; i++) {
        input[i + 1] = (uint8_t)(low + (int32_t)i);
    }

    codes[0] = -12;
    codes[count + 1] = -19;
    const float result = graph_encode_bytes(input + 1, count, codes + 1, scale, zero);
    const float peak = (float)radius * scale;

    if (codes[0] != -12 || codes[count + 1] != -19) {
        return 1;
    }

    if (!isfinite(peak)) {
        return result != 0.0f;
    }

    const float step = fmaxf(peak / GRAPH_CODE_LIMIT, 1e-12f);

    if (step != result) {
        return 2;
    }

    for (size_t i = 0; i < count; i++) {
        const float value = (float)((int32_t)input[i + 1] - zero) * scale;
        const float ratio = value / step;
        const float bounded = fmaxf(-GRAPH_CODE_LIMIT, fminf(GRAPH_CODE_LIMIT, ratio));

        if (codes[i + 1] != (graph_code_t)lrintf(bounded)) {
            return 3;
        }
    }

    return 0;
}

int main(void)
{
    const float scales[] = {1.0f / 255.0f, 0.0625f, 0.0037f, 0.1f, 1e-16f,
                            1e-12f, 1e-10f, 4.2e25f, FLT_MAX / 128.0f};

    for (size_t i = 0; i < sizeof(scales) / sizeof(scales[0]); i++) {
        for (int32_t zero = 0; zero <= 255; zero++) {
            const int32_t limit = zero > 127 ? zero : 255 - zero;

            for (int32_t radius = 0; radius <= limit; radius++) {
                const int32_t status = check_radius(zero, radius, scales[i]);

                if (status != 0) {
                    return status;
                }
            }
        }
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            for width in (8, 16):
                binary = Path(tmp) / f"encode{width}.exe"
                subprocess.run([
                    "gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-fno-fast-math", "-ffp-contract=off", "-DGRAPH_QUANTIZE=1",
                    f"-DGRAPH_INT16={int(width == 16)}",
                    "-I", str(LIBRARY / "tools/model_converter"),
                    "-I", str(LIBRARY / "src/kernels"),
                    "-x", "c", "-", "-lm", "-o", str(binary),
                ], input=source, text=True, check=True)
                subprocess.run([str(binary)], check=True)


class PoolingBackendTests(unittest.TestCase):
    @torch.no_grad()
    def _check_pool(self, pool: nn.Module, x: torch.Tensor) -> None:
        # Keep one pool per translation unit so the optimizer sees fixed shapes.
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            checkpoint = Path(tmp) / "pool.pth"
            package = Path(tmp) / "package"
            save_graph_checkpoint(pool.eval(), x, checkpoint)
            spec = parse_graph(*load_checkpoint(checkpoint)[:2])
            convert_checkpoint(checkpoint, package, precision="fp32")
            binary = ExportedModel(
                package, spec, precision="fp32",
                extra_flags=("-std=c11", "-fno-fast-math"),
            )
            try:
                actual = binary.run(x.numpy(), "run_fp32")
            finally:
                binary.close()
            np.testing.assert_array_equal(actual, pool(x).numpy().ravel())

    def test_average_2x2_uses_both_rows_at_o3(self):
        # GCC 15.2 -O3 used to give 0.5 for the first window, ignoring row 1.
        x = torch.arange(512, dtype=torch.float32).view(1, 8, 8, 8)
        self._check_pool(nn.AvgPool2d(2), x)

    def test_pool_clipped_windows_and_divisor(self):
        # The last window extends even beyond the explicit right/bottom pad.
        x = torch.arange(-80, 80, dtype=torch.float32).view(1, 2, 8, 10)
        for include, divisor in ((True, None), (False, None), (True, 7)):
            with self.subTest(include=include, divisor=divisor):
                pool = nn.AvgPool2d(
                    3, stride=2, padding=1, ceil_mode=True,
                    count_include_pad=include, divisor_override=divisor,
                )
                self._check_pool(pool, x)
        self._check_pool(nn.AvgPool1d(3, 2, 1, ceil_mode=True), x.flatten(2))
        self._check_pool(nn.MaxPool2d(3, 2, 1, dilation=2, ceil_mode=True), x)


class DepthwiseBackendTests(unittest.TestCase):
    @torch.no_grad()
    def test_clipped_borders_and_channel_multipliers(self):
        # -Os selects the generic window. Both precisions must be bit-exact
        # with odd widths, multipliers, empty windows and per-plane scales.
        torch.manual_seed(743)
        for kernel, shape, stride, pad, per_channel in (
            (3, (8, 11), (1, 1), 1, False),
            (3, (7, 12), (1, 2), 0, True),
            (5, (14, 14), (2, 2), 2, False),
            (5, (6, 10), (2, 1), 2, True),
            (5, (1, 2), (1, 2), 6, True),
        ):
            with self.subTest(kernel=kernel, shape=shape, stride=stride):
                model = nn.Sequential(
                    nn.Conv2d(3, 6, kernel, stride, pad, groups=3),
                    nn.BatchNorm2d(6), nn.Hardswish(),
                ).eval()
                model[1].running_mean.uniform_(-0.3, 0.3)
                x = torch.randn(1, 3, *shape)
                x[:, 0].mul_(0.002)
                fp, quant = _run_variants(
                    model, x, flags_pair=("-Os", "-O3"),
                    depthwise_per_channel=per_channel,
                )
                np.testing.assert_allclose(
                    fp, model(x).numpy().ravel(), rtol=2e-6, atol=2e-6
                )
                self.assertTrue(np.isfinite(quant).all())


class ArmDispatchTests(unittest.TestCase):
    """Compare the generated portable path and the host mirror of paired rows."""

    @torch.no_grad()
    def test_paired_rows_preserve_per_channel_scales_and_odd_tail(self):
        torch.manual_seed(4282)
        for width, bias in ((31, False), (32, True), (65, False), (79, True)):
            with self.subTest(width=width, bias=bias):
                model = nn.Sequential(nn.Linear(width, 7, bias=bias)).eval()
                model[0].weight.mul_(torch.arange(1, 8).reshape(7, 1))
                values = torch.randn(1, 3, width)
                _run_variants(
                    model, values,
                    flags_pair=("-DNN_FORCE_PORTABLE=1", "-DNN_GRAPH_PACKED_REFERENCE=1"),
                )

    @torch.no_grad()
    def test_core_hint_never_grants_an_instruction_set(self):
        torch.manual_seed(4283)
        net = nn.Sequential(nn.Conv1d(3, 5, 5), nn.ReLU(), nn.Conv1d(5, 7, 1)).eval()
        for target in ("auto", "portable"):
            with self.subTest(target=target):
                _run_variants(net, torch.randn(1, 3, 23), target=target,
                              flags_pair=("-DNN_GRAPH_M_CORE=4", "-DNN_GRAPH_M_CORE=7"))


class PointwiseBackendTests(unittest.TestCase):
    @torch.no_grad()
    def test_wide_pointwise_grouped_tails_and_activation(self):
        torch.manual_seed(743)
        for length in (7, 16, 31, 32, 40, 45, 49, 64, 113):
            with self.subTest(length=length):
                model = nn.Sequential(
                    nn.Conv1d(51, 24, 1, groups=3),
                    nn.BatchNorm1d(24), nn.Hardswish(),
                ).eval()
                x = torch.randn(1, 51, length)
                _run_variants(
                    model, x,
                    flags_pair=("-DNN_GRAPH_WIDE_POINTWISE=0", "-DNN_GRAPH_WIDE_POINTWISE=1"),
                )

    @torch.no_grad()
    def test_grouped_2d_odd_channels_and_three_column_tail(self):
        # 15 positions cover an 8-lane group, a 4-lane group and three scalar outputs.
        torch.manual_seed(841)
        conv = nn.Conv2d(15, 21, 1, groups=3)
        model = nn.Sequential(conv, nn.ReLU6()).eval()
        x = torch.randn(1, 15, 3, 5)
        fp, quant = _run_variants(model, x)
        np.testing.assert_allclose(fp, model(x).numpy().ravel(), rtol=1e-6, atol=2e-6)

        # Integer matrix reference in group-major order, including per-output scales.
        inputs, step = _q(x.numpy().reshape(3, 5, 15))
        weights, scales = _q(conv.weight.numpy().reshape(21, 5), axis=1)
        dots = (weights.reshape(3, 7, 5) @ inputs).reshape(21, 15)
        expected = dots.astype(np.float32) * scales * step.item() + conv.bias.numpy()[:, None]
        np.testing.assert_allclose(quant, np.clip(expected, 0, 6).ravel(), rtol=1e-6, atol=2e-6)

    @torch.no_grad()
    def test_1d_branches_stride_padding_and_single_spatial_position(self):
        class Branches(nn.Module):
            def __init__(self):
                super().__init__()
                self.head = nn.Conv1d(17, 13, 1, bias=False)
                self.shift = nn.Conv1d(17, 13, 1, stride=2, padding=1)

            def forward(self, x):
                return torch.cat([self.head(nn.functional.adaptive_avg_pool1d(x, n))
                                  for n in (1, 5, 6, 8)] + [self.shift(x)], dim=2)

        torch.manual_seed(842)
        model = Branches().eval()
        x = torch.randn(1, 17, 13)
        fp, quant = _run_variants(model, x, target="portable")
        np.testing.assert_allclose(fp, model(x).numpy().ravel(), rtol=1e-6, atol=2e-6)
        self.assertTrue(np.isfinite(quant).all())

    def test_signed_dot_extremes_unaligned_and_capacity_limit(self):
        # Keep this probe independent of Torch so the helper's exact overflow contract is visible.
        source = r"""
#include "graph_dot.h"

enum { MAX_TERMS = INT32_MAX / (127 * 127) };

static int8_t input[MAX_TERMS + 1];
static int8_t weights[MAX_TERMS + 3];

int main(void)
{
    if (graph_dot_s8(NULL, NULL, 0u) != 0) {
        return 1;
    }

    for (int32_t i = 0; i < MAX_TERMS; i++) {
        input[i + 1] = -127;
        weights[i + 3] = 127;
    }

    const int32_t value = graph_dot_s8(input + 1, weights + 3, MAX_TERMS);

    if (value != -MAX_TERMS * 127 * 127) {
        return 2;
    }

    int32_t sum = 0;

    for (size_t i = 0u; i < 65u; i++) {
        input[i + 1] = (int8_t)((int32_t)(i * 23u % 255u) - 127);
        weights[i + 3] = (int8_t)((int32_t)(i * 53u % 255u) - 127);
        sum += (int32_t)input[i + 1] * (int32_t)weights[i + 3];
        if (graph_dot_s8(input + 1, weights + 3, i + 1u) != sum) {
            return 3;
        }
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            app = Path(tmp) / "dot.exe"
            subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O3",
                            "-DGRAPH_ALLOW_SIMD=1", "-I", str(LIBRARY / "tools/model_converter"),
                            "-x", "c", "-", "-o", str(app)], input=source, text=True, check=True)
            subprocess.run([str(app)], check=True)


if __name__ == "__main__":
    unittest.main()
