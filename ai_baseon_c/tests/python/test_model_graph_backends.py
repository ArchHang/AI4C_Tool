"""Check standalone pooling, pointwise, grouped and signed dot-product paths."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from test_model_converter import ExportedModel, LIBRARY, TEST_BUILD_DIR
from test_model_general_graph import _q
from test_platform_matrix import can_execute_avx2
from model_converter import convert_checkpoint, graph_emit, graph_q28, save_graph_checkpoint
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
            flags = ("-fno-fast-math", flag)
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

#if GRAPH_INT16
/* 同时覆盖浮点舍入中点的两侧、窄化边界与完整 64 位回退。 */
static int check_accumulator(void)
{
    for (unsigned int bit = 24; bit <= 62; bit++) {
        const int64_t base = INT64_C(1) << bit;
        const int64_t half = INT64_C(1) << (bit - 24);

        for (int64_t offset = -256; offset <= 256; offset++) {
            for (int64_t tie = 0; tie <= 3; tie++) {
                const int64_t x = base + tie * half + offset;

                if (graph_s16_to_float(x) != (float)x || graph_s16_to_float(-x) != (float)-x) {
                    return 4;
                }
            }
        }
    }

    return graph_s16_to_float(INT64_MIN) != (float)INT64_MIN
           || graph_s16_to_float(INT64_MAX) != (float)INT64_MAX;
}
#endif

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

#if GRAPH_INT16
    if (check_accumulator() != 0) {
        return 4;
    }
#endif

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
                    "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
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
                extra_flags=("-fno-fast-math",),
            )
            try:
                actual = binary.run(x.numpy(), "run_fp32")
            finally:
                binary.close()
            np.testing.assert_array_equal(actual, pool(x).numpy().ravel())

    @torch.no_grad()
    def test_max_comparison_preserves_clipped_windows_and_negative_peaks(self):
        x = -torch.arange(1, 106, dtype=torch.float32).reshape(1, 3, 5, 7)
        # A quantizable identity head exposes every pooled value to the two C entry points.
        head = nn.Linear(36, 36, bias=False)
        head.weight.copy_(torch.eye(36))
        pool = nn.Sequential(nn.MaxPool2d(3, stride=2, padding=1), nn.Flatten(), head)
        outputs = _run_variants(
            pool, x, flags_pair=("-DNN_GRAPH_POOL_COMPARE=0", "-DNN_GRAPH_POOL_COMPARE=1")
        )
        np.testing.assert_array_equal(outputs[0].reshape(-1), pool(x).numpy().reshape(-1))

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
    def test_plane_entries_match_materialized_input(self):
        """Drop only the new plan decision to get a full-copy reference."""
        torch.manual_seed(3407)
        select = graph_q28.select

        def materialized(*args, **kwargs):
            return replace(select(*args, **kwargs), direct_planes=0)

        for shape, conv in (((1, 3, 17), nn.Conv1d), ((1, 3, 7, 9), nn.Conv2d)):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
                source = Path(tmp) / "depthwise.pth"
                net = nn.Sequential(
                    conv(3, 3, 3, padding=1, groups=3), nn.ReLU(), conv(3, 2, 1),
                )
                x = torch.randn(shape)
                x[:, 0].zero_()
                x[:, 1].mul_(1e-13)
                save_graph_checkpoint(net.eval(), x, source)
                spec = parse_graph(*load_checkpoint(source)[:2])
                options = dict(precision="int8", q28=True, input_scale=0.013, input_zero_point=127,
                               depthwise_per_channel=True)
                ref, direct = Path(tmp) / "ref", Path(tmp) / "direct"
                with patch.object(graph_q28, "select", materialized):
                    convert_checkpoint(source, ref, **options)
                convert_checkpoint(source, direct, **options)
                codes = np.arange(x.numel(), dtype=np.uint8).reshape(shape)
                codes.ravel()[-1] = 255
                frames = ((codes, "run_int8"), (np.full(shape, 127, np.uint8), "run_int8"),
                          (x.numpy(), "run_quantized"), (x.numpy() * 31, "run_quantized"))
                outputs = []
                sizes = []
                for folder, planes in ((ref, 0), (direct, 3)):
                    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
                    self.assertEqual(meta["graph_optimizations"]["direct_input_planes"], planes)
                    sizes.append(meta["workspace_bytes_lower_bound"])
                    binary = ExportedModel(folder, spec, "int8")
                    try:
                        for value in (np.nan, np.inf, -np.inf):
                            invalid = x.numpy().copy()
                            invalid.ravel()[-1] = value
                            with self.assertRaisesRegex(AssertionError, "returned status"):
                                binary.run(invalid, "run_quantized")
                        outputs.append([binary.run(data, entry) for data, entry in frames])
                    finally:
                        binary.close()
                self.assertLess(sizes[1], sizes[0])
                for expected, actual in zip(*outputs):
                    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_shared_input_and_multiplier_keep_their_buffer(self):
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Conv1d(3, 3, 3, padding=1, groups=3)
                self.head = nn.Conv1d(3, 3, 1)

            def forward(self, x):
                return self.head(self.first(x).relu()) + x

        multiple = nn.Sequential(nn.Conv1d(3, 6, 3, groups=3), nn.ReLU(), nn.Conv1d(6, 2, 1))
        for net in (Shared(), multiple):
            with self.subTest(net=type(net)), tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
                path, out = Path(tmp) / "model.pth", Path(tmp) / "out"
                save_graph_checkpoint(net.eval(), torch.rand(1, 3, 11), path)
                convert_checkpoint(path, out, precision="int8", q28=True, depthwise_per_channel=True)
                meta = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["graph_optimizations"]["direct_input_planes"], 0)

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
    """Verify Arm kernel eligibility and compare Cortex-M paths on the host."""

    def test_dense_panel_layout_and_partial_rows(self):
        """Reconstruct each panel as an independent kernel reader would."""
        rng = np.random.default_rng(1406)
        for rows, width in ((8, 64), (15, 80), (24, 128), (31, 256), (1000, 1280)):
            original = rng.integers(-127, 128, (rows, width), dtype=np.int8)
            packed = graph_emit._pack_dense8(original)
            self.assertEqual(packed.nbytes, original.nbytes)
            self.assertFalse(np.shares_memory(packed, original))
            end = rows - rows % 8
            for row in range(0, end, 8):
                block = packed[row:row + 8].reshape(-1, 128)
                for lane in range(8):
                    values = block[:, 16 * lane:16 * (lane + 1)].ravel()
                    np.testing.assert_array_equal(values, original[row + lane])
            np.testing.assert_array_equal(packed[end:], original[end:])

    @torch.no_grad()
    def test_neon_dense_plan_follows_final_codes_and_target(self):
        """One unsafe row disables the layout for its matrix without affecting other layers."""
        torch.manual_seed(1406)
        quantize = graph_emit.quantize_rows

        def encode(array, *args, **kwargs):
            codes, scales, sums, metrics = quantize(array, *args, **kwargs)
            if array.shape == (80, 128):
                codes[0, 0] = -128
                sums = codes.sum(axis=1)
            return codes, scales, sums, metrics

        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            path = Path(tmp)
            model = nn.Sequential(nn.Linear(128, 80), nn.ReLU(), nn.Linear(80, 9)).eval()
            checkpoint = save_graph_checkpoint(model, torch.randn(1, 128), path / "dense.pth")
            np.save(path / "cal.npy", torch.randn(8, 128).numpy())
            for target, goal, encoder, expected in (
                ("auto", "balanced", quantize, [0, 2]),
                ("auto", "balanced", encode, [2]),
                ("auto", "flash", quantize, []),
                ("portable", "balanced", quantize, []),
            ):
                out = path / f"{target}-{goal}-{encoder.__name__}"
                with patch.object(graph_emit, "quantize_rows", encoder):
                    report = convert_checkpoint(
                        checkpoint, out, precision="int8", runtime_target=target, optimize=goal,
                        q28=True, activation_policy="static", calibration_data=path / "cal.npy",
                    )
                self.assertEqual(report.get("dense_layout", {}).get("nodes", []), expected)
                source = (out / "model.c").read_text(encoding="utf-8")
                self.assertEqual("void graph_neon_panel8(" in source, bool(expected))

    @torch.no_grad()
    def test_neon_patch_eligibility(self):
        """Narrow tails, channel multipliers and dilation must not enter the padded kernel."""
        torch.manual_seed(20261223)
        for width, dilation, multiplier, target, static, allowed in (
            (7, 1, 1, "auto", True, True),
            (8, 1, 1, "auto", True, True),
            (6, 1, 1, "auto", True, False),
            (9, 2, 1, "auto", True, False),
            (9, 1, 2, "auto", True, False),
            (9, 1, 1, "auto", False, False),
            (9, 1, 1, "portable", True, False),
        ):
            with self.subTest(width=width, dilation=dilation, multiplier=multiplier,
                              target=target, static=static), tempfile.TemporaryDirectory(
                dir=TEST_BUILD_DIR
            ) as tmp:
                model = nn.Sequential(
                    nn.Conv2d(8, 8 * multiplier, 3, padding=dilation, dilation=dilation, groups=8),
                    nn.ReLU(), nn.Conv2d(8 * multiplier, 8, 1), nn.Flatten(),
                ).eval()
                folder = Path(tmp)
                inputs = torch.randn(8, 8, 9, width)
                source = save_graph_checkpoint(model, inputs[:1], folder / "graph.pth")
                options = {}
                if static:
                    np.save(folder / "cal.npy", inputs.numpy())
                    options.update(activation_policy="static", calibration_data=folder / "cal.npy")
                convert_checkpoint(source, folder / "c", precision="int8", q28=True,
                                   runtime_target=target, **options)
                code = (folder / "c/model.c").read_text(encoding="utf-8")
                self.assertEqual("#define GRAPH_NEON_DEPTH_PATCH 1" in code, allowed)
                self.assertEqual("void graph_depth_patches(" in code, allowed)
                self.assertFalse("#define GRAPH_NEON_PLANE_PATCH 1" in code)
                self.assertFalse("void graph_plane_gather(" in code)

    @torch.no_grad()
    def test_neon_pair_proof_and_postprocessor_eligibility(self):
        """Reject unsafe packed sums and omit unreachable postprocessing code."""
        torch.manual_seed(438)
        quantize = graph_emit.quantize_rows

        def full_range(*args, **kwargs):
            codes, scales, _, metrics = quantize(*args, **kwargs)
            codes.flat[0] = -128
            sums = codes.reshape(len(codes), -1).sum(axis=1)
            return codes, scales, sums, metrics

        for width, encoder, affine in (
            (17, quantize, True), (17, full_range, True), (7, quantize, True),
            (8, quantize, False), (9, quantize, True), (16, quantize, False),
        ):
            post = [nn.BatchNorm2d(8), nn.Hardswish()] if affine else [nn.ReLU()]
            model = nn.Sequential(nn.Conv2d(16, 8, 1), *post, nn.Flatten()).eval()
            with self.subTest(width=width, encoder=encoder.__name__), tempfile.TemporaryDirectory(
                dir=TEST_BUILD_DIR
            ) as tmp:
                source, package = Path(tmp) / "test.pth", Path(tmp) / "package"
                save_graph_checkpoint(model, torch.randn(1, 16, 1, width), source)
                with patch.object(graph_emit, "quantize_rows", encoder):
                    convert_checkpoint(source, package, precision="int8", optimize="manual")
                code = (package / "model.c").read_text(encoding="utf-8")
                writeback = affine and width >= 8
                pair = encoder is quantize and (width >= 16 or writeback)
                self.assertEqual("#define GRAPH_NEON_PAIR_SAFE 1" in code, pair)
                self.assertEqual("#define GRAPH_NEON_AFFINE_HSWISH 1" in code, writeback)
                self.assertEqual("void graph_neon_store_hardswish(" in code, writeback)

    @torch.no_grad()
    def test_clipped_rows_preserve_borders_and_accumulation_order(self):
        """Exercise four lanes on the host without emitting Arm instructions."""
        torch.manual_seed(436)
        core = ("-D__ARM_ARCH_7M__=1", "-DNN_GRAPH_M_CORE=4", "-D__ARM_FP=4")
        for width, early in ((4, False), (8, True), (8, False)):
            pool = nn.MaxPool2d(2)
            layers = [nn.Conv2d(2, 5, 3, padding=1), nn.ReLU()]
            if early:
                layers.append(pool)
            layers.extend((nn.Conv2d(5, 7, 3, padding=1), nn.ReLU()))
            if not early:
                layers.append(pool)
            model = nn.Sequential(
                *layers, nn.Flatten(), nn.Linear(7 * 4 * (width // 2), 3)
            ).eval()
            x = torch.randn(1, 2, 9, width)
            corners = torch.zeros_like(x)
            corners[:, :, (0, -1), 0] = 12.0
            corners[:, :, (0, -1), -1] = -11.0
            frames = (x, corners, -corners, torch.zeros_like(x))
            with self.subTest(width=width, early=early), tempfile.TemporaryDirectory(
                dir=TEST_BUILD_DIR
            ) as tmp:
                root = Path(tmp)
                source = root / "edges.pth"
                save_graph_checkpoint(model, x, source)
                spec = parse_graph(*load_checkpoint(source)[:2])
                for precision in ("int8", "fp32"):
                    package = root / precision
                    convert_checkpoint(source, package, precision=precision)
                    outputs = []
                    for mode in (0, 2):
                        flags = (*core, f"-DNN_GRAPH_USE_WINDOW={mode}")
                        lib = ExportedModel(package, spec, precision, flags)
                        try:
                            values = [lib.run(f.numpy(), "run") for f in frames]
                            outputs.append(np.stack(values).view(np.uint32))
                        finally:
                            lib.close()
                    np.testing.assert_array_equal(*outputs)

    def test_m7_uniform_pairs_require_bounded_matrices(self):
        """A large classifier may narrow its own loop without vetoing earlier layers."""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            for index, (width, rows, last, expected) in enumerate((
                (32, 4, 2, False), (63, 7, 3, False), (64, 4, 2, True),
                (65, 9, 3, False), (512, 32, 5, True), (1024, 16, 5, True),
                (1025, 4, 5, False), (1024, 17, 5, False), (64, 128, 129, False),
            )):
                with self.subTest(width=width, rows=rows, last=last):
                    net = nn.Sequential(nn.Linear(width, rows), nn.ReLU(), nn.Linear(rows, last))
                    root = Path(tmp) / str(index)
                    source = root.with_suffix(".pth")
                    save_graph_checkpoint(net.eval(), torch.zeros(1, width), source)
                    convert_checkpoint(source, root, precision="int8", q28=True)
                    code = (root / "model.c").read_text(encoding="utf-8")
                    self.assertEqual("#define GRAPH_M7_DENSE_PAIR 1" in code, expected)
                    if last == 129:
                        self.assertIn("#define GRAPH_M7_MIXED_PAIR 1", code)
                        self.assertIn("GRAPH_DENSE_HINT(0, 1)", code)
                        self.assertIn("GRAPH_DENSE_HINT(2, 0)", code)

    def test_row_proof_requires_all_windows_to_fit(self):
        """Ignore an incompatible chain even when the final layer fits."""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            for index, (width, stride, kernel, groups) in enumerate((
                (7, 1, 3, 1), (8, 2, 3, 1), (8, 1, 5, 1), (8, 1, 3, 2)
            )):
                net = nn.Sequential(
                    nn.Conv2d(2, 4, kernel, stride, kernel // 2, groups=groups),
                    nn.ReLU(), nn.Conv2d(4, 6, 3, padding=1), nn.ReLU(),
                    nn.MaxPool2d(2), nn.Flatten(),
                ).eval()
                x = torch.zeros(1, 2, 8, width)
                net.append(nn.Linear(net(x).shape[1], 3))
                folder = Path(tmp) / str(index)
                source = folder.with_suffix(".pth")
                save_graph_checkpoint(net.eval(), x, source)
                for precision in ("int8", "fp32"):
                    bundle = folder / precision
                    convert_checkpoint(source, bundle, precision=precision)
                    code = (bundle / "model.c").read_text(encoding="utf-8")
                    for flag in ("COMPACT_POOL_ROWS", "FP32_ROWS",
                                 "VECTOR_ROWS", "SEPARABLE_ROWS"):
                        self.assertNotIn(f"#define GRAPH_{flag} 1", code)

    def test_pooled_row_dispatch_obeys_platform_and_build_mode(self):
        """A scalar M4 can reuse four outputs without enabling integer DSP."""
        model = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 12, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Flatten(), nn.Linear(192, 10),
        ).eval()
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            root = Path(tmp)
            source = root / "cnn.pth"
            save_graph_checkpoint(model, torch.zeros(1, 1, 8, 8), source)
            for target in ("auto", "portable", "cortex-m3", "cortex-m4-no-dsp"):
                path = root / target
                convert_checkpoint(source, path, precision="int8", runtime_target=target)
                code = (path / "model.c").read_text(encoding="utf-8")
                self.assertEqual("#define GRAPH_COMPACT_POOL_ROWS 1" in code,
                                 target in ("auto", "cortex-m4-no-dsp"))
            base = ["gcc", "-std=c99", "-E", "-dM", "-O3", "-D__arm__=1",
                    "-D__ARM_ARCH_7M__=1", "-D__ARM_FP=4", "-D__ARM_PCS_VFP=1"]
            for flags in ([], ["-Os"], ["-O0"], ["-DNN_GRAPH_USE_WINDOW=0"],
                          ["-DNN_FORCE_PORTABLE=1"], ["-DNN_GRAPH_INLINE_Q28=0"]):
                macros = subprocess.check_output(
                    [*base, *flags, "model.c"], cwd=root / "cortex-m4-no-dsp",
                )
                self.assertIn(b"#define GRAPH_USE_ARM_DSP 0", macros)
                # A host GCC checks the optional GNU inlining policy.
                if b"#define __clang__" not in macros:
                    self.assertEqual(b"#define GRAPH_INLINE_POOL_ROWS 1" in macros, not flags)
            tiny = nn.Sequential(
                nn.Conv2d(1, 3, 3, padding=1), nn.ReLU(),
                nn.MaxPool2d(2), nn.Flatten(), nn.Linear(48, 10),
            ).eval()
            source = root / "single.pth"
            save_graph_checkpoint(tiny, torch.zeros(1, 1, 8, 8), source)
            convert_checkpoint(source, root / "single", runtime_target="cortex-m4")
            text = (root / "single/model.c").read_text(encoding="utf-8")
            self.assertNotIn("#define GRAPH_COMPACT_POOL_ROWS 1", text)

    @torch.no_grad()
    def test_compact_q28_respects_geometry_and_portable_target(self):
        """The compiler hint is bounded by shape and cannot grant DSP support."""
        torch.manual_seed(389)
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            root = Path(tmp)
            for width, count, target, expected in (
                (4, 2, "auto", True),
                (9, 3, "auto", True),
                (10, 2, "auto", False),
                (8, 4, "auto", False),
                (8, 2, "portable", False),
            ):
                with self.subTest(width=width, count=count, target=target):
                    layers = []
                    for _ in range(count):
                        layers.extend((nn.Conv2d(3, 3, 3, padding=1), nn.ReLU()))
                    layers.extend((nn.Flatten(), nn.Linear(3 * width * width, 2)))
                    x = torch.randn(1, 3, width, width)
                    path = root / f"{target}_{width}_{count}"
                    source = path.with_suffix(".pth")
                    save_graph_checkpoint(nn.Sequential(*layers).eval(), x, source)
                    convert_checkpoint(source, path, precision="int8", q28=True,
                                       runtime_target=target)
                    text = (path / "model.c").read_text(encoding="utf-8")
                    self.assertEqual("#define GRAPH_COMPACT_Q28 1" in text, expected)

    @torch.no_grad()
    def test_four_columns_keep_padding_tails_and_wide_sums(self):
        torch.manual_seed(821)
        for width in (4, 5, 7, 8, 9):
            model = nn.Sequential(
                nn.Conv2d(4, 6, 3, padding=1, groups=2),
                nn.Conv2d(6, 6, 3, padding=1, groups=6),
                nn.Conv2d(6, 3, (1, 3), padding=(0, 2), dilation=(1, 2)),
            ).eval()
            # Three full-scale products exceed INT32 even at the left border.
            model[0].weight.fill_(1)
            model[0].weight[::2].neg_()
            x = torch.randn(1, 4, 5, width)
            with self.subTest(width=width), tempfile.TemporaryDirectory(
                dir=TEST_BUILD_DIR
            ) as tmp:
                source = Path(tmp) / "windows.pth"
                save_graph_checkpoint(model, x, source)
                spec = parse_graph(*load_checkpoint(source)[:2])
                for mode in ("int8", "int16"):
                    package = Path(tmp) / mode
                    convert_checkpoint(source, package, precision=mode)
                    frames = (x, torch.ones_like(x), -torch.ones_like(x))
                    variants = []
                    for flag in ("-DNN_FORCE_PORTABLE=1", "-DNN_GRAPH_PACKED_REFERENCE=1"):
                        lib = ExportedModel(package, spec, mode, ("-O3", flag))
                        try:
                            scores = [lib.run(t.numpy(), "run") for t in frames]
                            variants.append(np.stack(scores).view(np.uint32))
                        finally:
                            lib.close()
                    np.testing.assert_array_equal(*variants)

    def test_arm_row_proof_is_scoped_to_dynamic_full_tiles(self):
        """An unpooled row is safe only when every layer ends on a tile boundary."""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            root = Path(tmp)
            for width, target, goal, m4, neon in (
                (8, "auto", "balanced", True, True),
                (7, "auto", "balanced", False, False),
                (4, "auto", "balanced", False, False),
                (8, "cortex-m4", "speed", True, False),
                (8, "cortex-m7", "speed", False, False),
                (8, "cortex-m4-no-dsp", "speed", False, False),
                (8, "cortex-m4", "flash", False, False),
                (8, "cortex-a7-softfp", "speed", False, True),
                (8, "cortex-a9", "balanced", False, True),
                (8, "cortex-a35", "flash", False, False),
                (8, "cortex-a53", "balanced", False, True),
                (8, "portable", "balanced", False, False),
            ):
                net = nn.Sequential(
                    nn.Conv2d(2, 5, 3, padding=1), nn.ReLU(),
                    nn.Conv2d(5, 7, 3, padding=1), nn.ReLU(),
                    nn.Flatten(), nn.Linear(7 * 4 * width, 5),
                ).eval()
                key = f"{width}-{target}-{goal}"
                path = save_graph_checkpoint(net, torch.zeros(1, 2, 4, width), root / (key + ".pth"))
                with self.subTest(model=key):
                    convert_checkpoint(path, root / key, precision="int8", q28=True,
                                       optimize=goal, runtime_target=target)
                    source = (root / key / "model.c").read_text(encoding="utf8")
                    self.assertEqual("#define GRAPH_M4_INLINE_ROWS 1" in source, m4)
                    self.assertEqual("#define GRAPH_NEON_ROWS 1" in source, neon)
                    if target == "auto" and width == 8:
                        self._check_neon_guards(root / key)

    def _check_neon_guards(self, package):
        """Check dispatch with the host preprocessor. Only QEMU executes the intrinsics."""
        (package / "arm_neon.h").write_text("", encoding="ascii")
        base = ["gcc", "-E", "-dM", "-I.", "-O3", "-D__ARM_NEON=1", "-std=c99"]
        for flag in ("", "-Os", "-DNN_GRAPH_NEON_TUNE=0", "-DNN_GRAPH_USE_NEON=0",
                     "-DNN_FORCE_PORTABLE=1", "-DNN_GRAPH_USE_WINDOW=0"):
            with self.subTest(flag=flag):
                flags = [flag] if flag else []
                macros = subprocess.check_output([*base, *flags, "model.c"], cwd=package)
                self.assertEqual(b"#define GRAPH_USE_VECTOR_ROWS 1" in macros, not flag)
                if b"#define __BYTE_ORDER__ __ORDER_LITTLE_ENDIAN__" in macros:
                    self.assertEqual(b"#define GRAPH_NEON_PACK 1" in macros,
                                     flag in ("", "-DNN_GRAPH_USE_WINDOW=0"))
        invalid = subprocess.run([*base, "-DNN_GRAPH_NEON_TUNE=2", "model.c"], cwd=package,
                                 capture_output=True)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn(b"NN_GRAPH_NEON_TUNE must be 0 or 1", invalid.stderr)

    def test_word_store_full_lookup_and_signed_limits(self):
        """Check Cortex-M word rounding against exact half steps, including negative ties."""
        probe = r"""
#include <stdint.h>
#include <stddef.h>
#define GRAPH_ARM_M_TARGET 1
#define GRAPH_USE_ARM_DSP 1
#define GRAPH_Q28_STATIC 1
#define GRAPH_Q28_LUT 1
#define GRAPH_Q28_MIXED_LUT 0
#define GRAPH_Q28_LUT_PARITY 0
#define GRAPH_Q28_RADIUS 511
#define GRAPH_AFFINE_BITS 28
#include "graph_q28.h"
#define GRAPH_SPECIAL_M7 1
#define GRAPH_SHARED_CONV
#include "graph_channel_gate.h"

/* 覆盖全部有符号字节组合，倍率含半码、两侧邻值及 INT32 两端。 */
static int check_channel_gate(void)
{
    static const int32_t gains[] = {
        INT32_MIN, -134217728, 0, 134217727, 134217728, 134217729, INT32_MAX
    };
    int8_t input[2 * 257 + 2];

    for (size_t k = 0; k < sizeof(gains) / sizeof(gains[0]); k++) {
        const graph_gate_t cfg = {2, 257, gains[k]};

        for (int g = -128; g <= 127; g++) {
            const int8_t gates[] = {(int8_t)g, (int8_t)(-1 - g)};

            input[0] = 65;
            input[515] = -67;
            for (int i = 0; i < 514; i++) {
                input[i + 1] = (int8_t)(i % 256 - 128);
            }

            graph_channel_gate(&cfg, gates, input + 1, input + 1);
            if (input[0] != 65 || input[515] != -67) {
                return 1;
            }

            for (int i = 0; i < 514; i++) {
                const int64_t value = (int64_t)cfg.gain * gates[i / 257] * (i % 256 - 128);

                if (input[i + 1] != graph_q28_code(value, 0)) {
                    return 2;
                }
            }
        }
    }

    return 0;
}

int main(void)
{
    const int64_t unit = INT64_C(1) << GRAPH_AFFINE_BITS;
    int8_t codes[2 * GRAPH_Q28_RADIUS + 1];
    graph_q28_filter_t filter = {0};

    if (check_channel_gate() != 0) {
        return 3;
    }

    for (int i = 0; i <= 2 * GRAPH_Q28_RADIUS; i++) {
        codes[i] = (int8_t)(i % 251 - 125);
    }

    /* 覆盖跨字进位、全部表项、半码两侧及高字提前饱和的交界。 */
    for (int i = -1050; i <= 1050; i++) {
        for (int d = -1; d <= 1; d++) {
            const int64_t value = i * unit + unit / 2 + d;
            const int rounded = i + (d > 0 || (d == 0 && i % 2 != 0));
            const int index = rounded < -511 ? -511 : (rounded > 511 ? 511 : rounded);

            filter.lookup = codes;
            if (graph_q28_store(&filter, value) != codes[511 + index]) {
                return 1;
            }

            filter.lookup = NULL;
            for (int relu = 0; relu <= 1; relu++) {
                const int low = relu ? 0 : -127;
                const int clipped = rounded < low ? low : (rounded > 127 ? 127 : rounded);

                filter.relu = (uint8_t)relu;
                if (graph_q28_store(&filter, value) != clipped) {
                    return 2;
                }
            }
        }
    }

    filter.lookup = codes;

    return graph_q28_store(&filter, INT64_MIN) != codes[0]
           || graph_q28_store(&filter, INT64_MAX) != codes[1022];
}
"""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            executable = Path(tmp) / "word_rounding.exe"
            subprocess.run([
                "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-pedantic-errors",
                "-I", str(LIBRARY / "tools" / "model_converter"), "-x", "c", "-", "-o", str(executable),
            ], input=probe, text=True, check=True)
            subprocess.run([str(executable)], check=True)

    def test_high_word_rounding_matches_signed_fixed_point(self):
        """Check exact ties and both adjacent codes with positive and negative inputs."""
        probe = r"""
#define NN_GRAPH_PACKED_REFERENCE 1
#include "model.c"

int main(void)
{
    for (int32_t bits = 16; bits <= 32; bits++) {
        const int64_t unit = INT64_C(1) << bits;
        const int64_t align = INT64_C(1) << (32 - bits);

        for (int32_t i = -256; i <= 256; i++) {
            for (int32_t d = -1; d <= 1; d++) {
                const int64_t value = i * unit + unit / 2 + d;
                const uint64_t raw = (uint64_t)(value * align + INT64_C(0x80000000));
                const int32_t code = graph_nearest_high(raw);
                const int32_t expected = i + (d > 0 || (d == 0 && i % 2 != 0));

                if (code != expected) {
                    return 1;
                }

                for (int32_t relu = 0; relu <= 1; relu++) {
                    const int32_t low = relu ? 0 : -127;
                    const int32_t clipped = code < low ? low : (code > 127 ? 127 : code);

                    if (clipped != graph_fixed_code(value, relu, (uint32_t)bits)) {
                        return 2;
                    }
                }
            }
        }
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            root = Path(tmp)
            net = nn.Sequential(nn.Conv2d(1, 5, 3, padding=1), nn.Conv2d(5, 3, 1))
            save_graph_checkpoint(net.eval(), torch.zeros(1, 1, 8, 8), root / "graph.pth")
            convert_checkpoint(root / "graph.pth", root / "int8", precision="int8", q28=True)
            binary = root / "rounding.exe"
            subprocess.run([
                "gcc", "-std=c99", "-pedantic-errors", "-O3", "-Wall", "-Wextra", "-Werror",
                "-fno-fast-math", "-I", str(root / "int8"), "-x", "c", "-", "-lm", "-o", str(binary),
            ], input=probe, text=True, check=True)
            subprocess.run([str(binary)], check=True)

    def test_dynamic_gate_tables_match_each_signed_code(self):
        """Exercise the generated scalar lookup, including ties and frame changes."""
        probe = r"""
#define GRAPH_DEFER_GATE 1
#include "model.c"

static int compare(int activation, uint32_t slope, size_t count)
{
    graph_q28_filter_t filter = {0};
    graph_q28_scale_t scale = {0};
    int8_t buffer[1 + 527 + 256 + 1];
    int8_t *codes = buffer + 1;

    filter.activation = activation;
    scale.slope = slope;
    scale.silu_key = nn_silu_scale_q48((float)slope / 268435456.0f);
    buffer[0] = 17;
    codes[count + 256] = 19;
    for (size_t i = 0; i < count; ++i) {
        codes[i] = (int8_t)((int32_t)(i % 256u) - 128);
    }

    graph_apply_gate(&filter, &scale, codes, count);
    for (size_t i = 0; i < count; ++i) {
        const int8_t code = (int8_t)((int32_t)(i % 256u) - 128);

        if (codes[i] != graph_q28_gate(&filter, &scale, code)) {
            return 1;
        }
    }

    return buffer[0] != 17 || codes[count + 256] != 19;
}

int main(void)
{
    const uint32_t half = UINT32_C(1) << 27;

    for (uint32_t n = 1; n <= 128; ++n) {
        const uint32_t edge = half / n;

        for (uint32_t s = edge - 1; s <= edge + 1; ++s) {
            if (compare(GRAPH_DYN_HARDSWISH, s, 527u)
                || compare(GRAPH_DYN_SILU, s, 257u)) {
                return 1;
            }
        }
    }

    for (uint32_t s = 0; s <= half; s += 8192u) {
        if (compare(GRAPH_DYN_HARDSWISH, s, 256u)) {
            return 2;
        }
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            source, package = Path(tmp) / "gate.pth", Path(tmp) / "out"
            net = nn.Sequential(nn.Conv1d(1, 2, 1), nn.SiLU(), nn.Conv1d(2, 2, 1),
                                nn.Hardswish(), nn.Conv1d(2, 1, 1)).eval()
            save_graph_checkpoint(net, torch.rand(1, 1, 129), source)
            convert_checkpoint(source, package, precision="int8", q28=True)
            binary = Path(tmp) / "gate.exe"
            subprocess.run([
                "gcc", "-std=c99", "-pedantic-errors", "-O3", "-Wall", "-Wextra", "-Werror",
                "-fno-fast-math", "-I", str(package), "-x", "c", "-", "-lm", "-o", str(binary),
            ], input=probe, text=True, check=True)
            subprocess.run([str(binary)], check=True)
            save_graph_checkpoint(net, torch.rand(1, 1, 127), source)
            small = Path(tmp) / "small"
            convert_checkpoint(source, small, precision="int8", q28=True)
            self.assertNotIn("graph_hardswish_table", (small / "model.c").read_text(encoding="utf-8"))

    def test_gate_rounding_matches_wide_reference(self):
        """Cross the whole Q16 domain with tie, clipping and limit cases."""
        probe = r"""
#define NN_GRAPH_PACKED_REFERENCE 1
#include "model.c"
#ifndef GRAPH_GATE_NARROW
#error "Expected the narrow rounding path"
#endif

int main(void)
{
    const int32_t gains[] = {
        1, 520192, 1048576, 2097152, 4194304, 16646144, 16777216, INT32_MAX
    };

    for (size_t i = 0; i < sizeof(gains) / sizeof(gains[0]); i++) {
        for (int32_t a = -65536; a <= 65536; a++) {
            const int8_t expected = graph_q28_code((int64_t)a * gains[i], 0);

            if (graph_gate_code(a, gains[i]) != expected) {
                return 1;
            }
        }
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            source = Path(tmp) / "gate.pth"
            package = Path(tmp) / "int8"
            net = nn.Sequential(nn.Conv1d(2, 3, 3), nn.Tanh(), nn.Conv1d(3, 1, 1))
            save_graph_checkpoint(net.eval(), torch.ones(1, 2, 25), source)
            convert_checkpoint(source, package, precision="int8", q28=True)
            binary = Path(tmp) / "rounding.exe"
            subprocess.run([
                "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
                "-fno-fast-math", "-I", str(package), "-x", "c", "-",
                "-lm", "-o", str(binary),
            ], input=probe, text=True, check=True)
            subprocess.run([str(binary)], check=True)

    @torch.no_grad()
    def test_gate_channel_fallback_matches_portable(self):
        torch.manual_seed(822)
        for activation in (nn.Sigmoid(), nn.Tanh()):
            model = nn.Sequential(
                nn.Conv1d(3, 4, 3, bias=False), activation, nn.Conv1d(4, 2, 1)
            )
            model[0].weight[0].zero_()
            for amplitude in (1e-8, 1.0, 512.0):
                x = torch.randn(1, 3, 19) * amplitude
                with self.subTest(op=type(activation).__name__, amplitude=amplitude):
                    _run_variants(
                        model, x, q28=True,
                        flags_pair=("-DNN_FORCE_PORTABLE=1", "-DNN_GRAPH_PACKED_REFERENCE=1"),
                    )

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

#if defined(EXPECT_AVX2) && GRAPH_USE_AVX2 != EXPECT_AVX2
#error "Wrong AVX2 dispatch"
#endif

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

#if GRAPH_USE_AVX2
        int32_t pair[2];
        int32_t second = 0;

        for (size_t j = 0; j <= i; ++j) {
            second += (int32_t)input[1u + j] * weights[4u + i + j];
        }

        graph_dense_pair(input + 1, weights + 3, (int32_t)i + 1, pair);
        if (pair[0] != sum || pair[1] != second) {
            return 4;
        }

#endif
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            app = Path(tmp) / "dot.exe"
            subprocess.run(["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-O3",
                            "-DGRAPH_ALLOW_SIMD=1", "-I", str(LIBRARY / "tools/model_converter"),
                            "-x", "c", "-", "-o", str(app)], input=source, text=True, check=True)
            subprocess.run([str(app)], check=True)

            # Exercise the actual exported header order and the forced portable path.
            root = Path(tmp).resolve()
            if can_execute_avx2("gcc", root, os.environ.copy()):
                path = root / "dense.pth"
                net = nn.Sequential(nn.Linear(63, 5), nn.ReLU(), nn.Linear(5, 3))
                save_graph_checkpoint(net.eval(), torch.zeros(1, 63), path)
                convert_checkpoint(path, root / "auto", precision="int8", runtime_target="auto")
                probe = source.replace('#include "graph_dot.h"', '#include "model.c"')
                for enabled in (0, 1):
                    subprocess.run(
                        ["gcc", "-std=c99", "-pedantic-errors", "-Wall", "-Wextra", "-Werror",
                         "-O3", "-mavx2", f"-DEXPECT_AVX2={enabled}",
                         f"-DNN_FORCE_PORTABLE={1 - enabled}", "-I", str(root / "auto"),
                         "-x", "c", "-", "-lm", "-o", str(app)],
                        input=probe, text=True, check=True,
                    )
                    subprocess.run([str(app)], check=True)


if __name__ == "__main__":
    unittest.main()
