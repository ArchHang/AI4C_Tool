"""Check integer graph admission, producer lifetimes and generated C99 without model downloads."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from model_converter import (
    graph_kernels,
    lite_channels,
    lite_graph,
    lite_int8,
    lite_plan,
    schema,
)
from test_model_converter import TEST_BUILD_DIR


def _pair() -> list[lite_graph.Node]:
    src = lite_graph.Tensor(0, 3, 5, 1, 1.0, -2)
    mid = lite_graph.Tensor(1, 3, 5, 3, 1.0, 3)
    dst = lite_graph.Tensor(2, 3, 5, 3, 1.0, 7)
    kernel = np.zeros((3, 3, 3, 1), np.int8)
    kernel[:, 1, 1, 0] = 1
    factor = (lite_graph.multiplier(1.0),) * 3
    projection = lite_graph.Conv(
        np.ones((3, 1, 1, 1), np.int8), np.full(3, 2), factor, 1, 1, 1, 0, 0, False
    )
    depth = lite_graph.Conv(kernel, np.full(3, -3), factor, 3, 3, 1, 1, 1, False)
    return [
        lite_graph.Node("conv", (src,), mid, -128, 127, projection),
        lite_graph.Node("depth", (mid,), dst, -128, 127, depth),
    ]


def _max_pool_file() -> bytes:
    """Build a single VALID 2×2 INT8 pool directly from the optional schema."""
    import flatbuffers
    import tflite as tf

    builder = flatbuffers.Builder(512)

    def vector(values: list[int]) -> int:
        return builder.CreateNumpyVector(np.asarray(values, dtype=np.int32))

    def offsets(*values: int) -> int:
        builder.StartVector(4, len(values), 4)
        for value in reversed(values):
            builder.PrependUOffsetTRelative(value)
        return builder.EndVector()

    def tensor(side: int) -> int:
        shape = vector([1, side, side, 1])
        tf.TensorStart(builder)
        tf.TensorAddShape(builder, shape)
        tf.TensorAddType(builder, tf.TensorType.INT8)
        tf.TensorAddQuantization(builder, grid)
        return tf.TensorEnd(builder)

    scale = builder.CreateNumpyVector(np.array([0.5], np.float32))
    zero = builder.CreateNumpyVector(np.array([-2], np.int64))
    tf.QuantizationParametersStart(builder)
    tf.QuantizationParametersAddScale(builder, scale)
    tf.QuantizationParametersAddZeroPoint(builder, zero)
    grid = tf.QuantizationParametersEnd(builder)
    tensors = offsets(tensor(2), tensor(1))
    src, dst = vector([0]), vector([1])
    tf.Pool2DOptionsStart(builder)
    tf.Pool2DOptionsAddPadding(builder, tf.Padding.VALID)
    tf.Pool2DOptionsAddFilterWidth(builder, 2)
    tf.Pool2DOptionsAddFilterHeight(builder, 2)
    tf.Pool2DOptionsAddStrideW(builder, 2)
    tf.Pool2DOptionsAddStrideH(builder, 2)
    opts = tf.Pool2DOptionsEnd(builder)
    tf.OperatorStart(builder)
    tf.OperatorAddInputs(builder, src)
    tf.OperatorAddOutputs(builder, dst)
    tf.OperatorAddBuiltinOptionsType(builder, tf.BuiltinOptions.Pool2DOptions)
    tf.OperatorAddBuiltinOptions(builder, opts)
    ops = offsets(tf.OperatorEnd(builder))
    tf.SubGraphStart(builder)
    tf.SubGraphAddInputs(builder, src)
    tf.SubGraphAddOutputs(builder, dst)
    tf.SubGraphAddTensors(builder, tensors)
    tf.SubGraphAddOperators(builder, ops)
    graphs = offsets(tf.SubGraphEnd(builder))
    tf.OperatorCodeStart(builder)
    tf.OperatorCodeAddDeprecatedBuiltinCode(builder, tf.BuiltinOperator.MAX_POOL_2D)
    tf.OperatorCodeAddBuiltinCode(builder, tf.BuiltinOperator.MAX_POOL_2D)
    tf.OperatorCodeAddVersion(builder, 2)
    codes = offsets(tf.OperatorCodeEnd(builder))
    tf.BufferStart(builder)
    buffers = offsets(tf.BufferEnd(builder))
    tf.ModelStart(builder)
    tf.ModelAddVersion(builder, 3)
    tf.ModelAddSubgraphs(builder, graphs)
    tf.ModelAddOperatorCodes(builder, codes)
    tf.ModelAddBuffers(builder, buffers)
    builder.Finish(tf.ModelEnd(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


class LiteExportTests(unittest.TestCase):
    """Use an odd-width graph with three distinct affine zero points."""

    def test_public_imports(self) -> None:
        """A lightweight planning process must not need torch or an already imported CLI."""
        tools = pathlib.Path(__file__).resolve().parents[2] / "tools"
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; sys.modules['torch'] = None; "
                    "from model_converter import export_lite_int8, ConversionError; "
                    "import convert_model; assert callable(export_lite_int8)"
                ),
            ],
            cwd=tools,
            check=True,
        )
        import model_converter

        self.assertIs(model_converter.ConversionError, schema.ConversionError)
        for key in model_converter.__all__:
            self.assertIn(key, dir(model_converter))
            self.assertTrue(callable(getattr(model_converter, key)))

    @unittest.skipUnless(importlib.util.find_spec("tflite"), "optional TFLite reader")
    def test_real_flatbuffer(self) -> None:
        """Check the binary reader and a graph without any convolution code."""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            folder = pathlib.Path(tmp)
            model = folder / "pool.tflite"
            model.write_bytes(_max_pool_file())
            package = folder / "export"
            meta = lite_int8.export_lite_int8(model, package)
            self.assertEqual(meta["workspace_bytes"], 4)
            self.assertEqual(meta["steps"][0]["op"], "max")
            self.assertEqual(meta["input"]["zero_point"], -2)
            subprocess.run(
                [
                    "gcc",
                    "-std=c99",
                    "-pedantic-errors",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    "model.c",
                    "-o",
                    "pool.o",
                ],
                cwd=package,
                check=True,
            )

    def test_depthwise_row_capacity(self) -> None:
        """Admit complete filters only when their padded input fits the M7 ring."""
        spec = SimpleNamespace(metadata={"nodes": [{"op": "conv2d"}]})
        plan = SimpleNamespace(
            has_resize_window=False,
            packed=False,
            compact_sums={},
            q28={0: SimpleNamespace(pool=None)},
        )
        with mock.patch.object(graph_kernels, "spatial_config") as config:
            for kernel, limit in ((3, 64), (5, 64), (7, 40)):
                pad = kernel // 2
                for stride in (1, 2):
                    for width in (limit - 1, limit, limit + 1):
                        ow = (width + stride - 1) // stride
                        geometry = (
                            64, width, 64 // stride, ow, kernel, kernel,
                            stride, stride, pad, pad, 1, 1,
                        )
                        config.return_value = ("conv", geometry, (1, 64, 64, 64))
                        with self.subTest(kernel=kernel, stride=stride, width=width):
                            self.assertEqual(
                                graph_kernels._m7_dynamic_rows(spec, plan, [0]), width <= limit
                            )

    def test_signed_depth_replay_guard(self) -> None:
        """The M7 first pass may skip stores, but cannot write into packed storage."""
        spec = SimpleNamespace(metadata={"nodes": [{"op": "conv2d"}]})
        plan = SimpleNamespace(
            has_resize_window=False,
            packed=False,
            recompute={0: 3},
            compact_sums={},
            q28={0: SimpleNamespace(pool=None)},
        )
        geometry = (40, 40, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1)
        with mock.patch.object(graph_kernels, "spatial_config") as config:
            config.return_value = ("conv", geometry, (1, 32, 32, 32))
            self.assertTrue(graph_kernels._m7_dynamic_rows(spec, plan, [0]))
            plan.compact_sums = {0: 3}
            self.assertFalse(graph_kernels._m7_dynamic_rows(spec, plan, [0]))
            plan.compact_sums = {}
            config.return_value = ("conv", geometry, (1, 8, 8, 8))
            self.assertFalse(graph_kernels._m7_dynamic_rows(spec, plan, [0]))
            config.return_value = ("conv", geometry, (1, 32, 32, 1))
            self.assertFalse(graph_kernels._m7_dynamic_rows(spec, plan, [0]))

    def test_bounds_and_multiplier(self) -> None:
        """Reject malformed sources, unsafe shifts and poisoned scales."""
        for data in (b"", b"not a model", bytes(4) + b"TFL3"):
            with self.assertRaises(schema.ConversionError):
                lite_graph.read_graph(data)
        self.assertEqual(lite_graph.multiplier(2**-40), (0, 0))
        self.assertEqual(lite_graph.multiplier(0.25), (1 << 30, -1))
        for value in (0, -1, float("nan"), float("inf"), 2**30):
            with self.assertRaises(schema.ConversionError):
                lite_graph.multiplier(value)

    def test_interval_proof_respects_signed_half_ties(self) -> None:
        """Enumerate all 256 input codes, including -128 weights and zero multipliers."""
        tensor = lite_graph.Tensor(0, 1, 1, 1, 1, 0)
        result = lite_graph.Tensor(1, 1, 1, 4, 1, -17)
        weights = np.array([-128, 1, -3, 5], np.int8).reshape(4, 1, 1, 1)
        bias = np.array([2, -1, 3, 5], np.int64)
        factors = (lite_graph.multiplier(0.25),) * 3 + ((0, 0),)
        conv = lite_graph.Conv(weights, bias, factors, 1, 1, 1, 0, 0, True)
        node = lite_graph.Node("conv", (tensor,), result, -128, 127, conv)
        x = np.arange(-128, 128, dtype=np.int64)
        high = (x[:, None] * weights.ravel() + bias + 1) // 2
        values = np.sign(high) * ((np.abs(high) + 1) // 2)
        values[:, -1] = 0
        codes = np.clip(values + result.zero, node.low, node.high)
        low, upper = lite_channels._limits(node, -128, 127)
        np.testing.assert_array_equal(low, codes.min(axis=0))
        np.testing.assert_array_equal(upper, codes.max(axis=0))

    def test_zero_channel_removal_preserves_asymmetric_dot(self) -> None:
        """Constant real zero has a nonzero stored code and affects the folded bias."""
        unit = lite_graph.multiplier(0.25)
        src = lite_graph.Tensor(0, 1, 1, 1, 1, 0)
        mid = lite_graph.Tensor(1, 1, 1, 5, 1, 0)
        out = lite_graph.Tensor(2, 1, 1, 5, 1, -17)
        dst = lite_graph.Tensor(3, 1, 1, 1, 1, 0)
        weights = np.ones((5, 1, 1, 1), np.int8)
        bias = np.zeros(5, np.int64)
        first = lite_graph.Conv(weights, bias, (unit,) * 5, 1, 1, 1, 0, 0, True)
        depth = lite_graph.Conv(
            weights, bias, ((0, 0), unit, (0, 0), (0, 0), (0, 0)), 1, 1, 1, 0, 0, True
        )
        row = np.array([2, 3, -7, 2, 4], np.int8)
        last = lite_graph.Conv(row.reshape(1, 1, 1, 5), np.array([9]), (unit,), 1, 1, 1, 0, 0, True)
        chain = [
            lite_graph.Node("conv", (src,), mid, -128, 127, first),
            lite_graph.Node("depth", (mid,), out, -128, 127, depth),
            lite_graph.Node("conv", (out,), dst, -128, 127, last),
        ]
        reduced, proof = lite_channels.compact(chain)
        self.assertEqual(proof[0]["removed"], [0, 2, 3, 4])
        self.assertEqual(reduced[1].output.c, 1)
        self.assertEqual(reduced[2].inputs[0], reduced[1].output)
        consumer = reduced[2].conv
        self.assertIsNotNone(consumer)
        values = np.arange(-128, 128, dtype=np.int64)
        x = np.full((256, 5), -17, np.int64)
        x[:, 1] = values
        np.testing.assert_array_equal(
            x @ row + 9, values * consumer.weights.item() + consumer.bias.item()
        )
        self.assertEqual(chain[1].output.c, 5)
        for shared in (mid, out):
            branch = lite_graph.Node(
                "add", (shared, shared), lite_graph.Tensor(4, 1, 1, 5, 1, 0), -128, 127
            )
            self.assertFalse(lite_channels.compact([*chain, branch])[1])

    def test_branch_preserves_intermediate(self) -> None:
        """Adding an independent reader must disable destructive pairing."""
        graph = _pair()
        mid, end = (op.output for op in graph)
        self.assertEqual(len(lite_plan.schedule(graph).steps), 1)
        graph.append(
            lite_graph.Node("add", (end, mid), lite_graph.Tensor(3, 3, 5, 3, 1, 0), -128, 127)
        )
        plan = lite_plan.schedule(graph)
        self.assertEqual(len(plan.steps), 3)
        self.assertEqual(len(set(plan.offsets.values())), 3)
        for low in plan.offsets.values():
            self.assertLessEqual(low + end.size, plan.peak)

    def test_plan_rejects_unsupported_residual_scale(self) -> None:
        """Do not approve a plan when the residual output would need a left shift."""
        source = lite_graph.Tensor(0, 1, 1, 2, 1, 0)
        target = lite_graph.Tensor(1, 1, 1, 2, 2**-24, 0)
        graph = [lite_graph.Node("add", (source, source), target, -128, 127)]
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            folder = pathlib.Path(tmp)
            model = folder / "source"
            model.write_bytes(b"unit fixture")
            with mock.patch.object(lite_graph, "read_graph", return_value=graph):
                for output in (None, folder / "test"):
                    with self.assertRaisesRegex(schema.ConversionError, "Residual rescale"):
                        lite_int8.export_lite_int8(model, output)
            self.assertFalse((folder / "test").exists())

    def test_bounded_stream_and_output(self) -> None:
        """Fit one plane, reject one byte less and check all negative and positive outputs."""
        graph = _pair()
        plan = lite_plan.schedule(graph, budget=124)
        self.assertEqual(plan.groups, [1])
        self.assertEqual(plan.peak, 124)
        self.assertGreater(lite_plan.schedule(graph, stream=False).peak, plan.peak)
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            folder = pathlib.Path(tmp)
            source = folder / "source"
            package = folder / "test"
            source.write_bytes(b"unit fixture")
            with mock.patch.object(lite_graph, "read_graph", return_value=graph):
                with self.assertRaises(schema.ConversionError):
                    lite_int8.export_lite_int8(source, package, workspace_bytes=123)
                self.assertFalse(package.exists())
                prediction = lite_int8.export_lite_int8(source, None, workspace_bytes=124)
                emitted = lite_int8.export_lite_int8(source, package, workspace_bytes=124)
                self.assertEqual(emitted["steps"], prediction["steps"])
                with self.assertRaises(FileExistsError):
                    lite_int8.export_lite_int8(source, package)
            (package / "driver.c").write_text(_DRIVER, encoding="utf-8")
            binary = package / "check.exe"
            for level in ("-O0", "-O3"):
                subprocess.run(
                    [
                        "gcc",
                        "-std=c99",
                        "-pedantic-errors",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        level,
                        "driver.c",
                        "model.c",
                        "-o",
                        str(binary),
                    ],
                    cwd=package,
                    check=True,
                )
                subprocess.run([str(binary)], cwd=package, check=True)


_DRIVER = r"""
#include "model.h"

int main(void)
{
    ai_model_workspace_t arena;
    uint8_t x[15];
    float y[45];

    if (ai_model_init(&arena, sizeof(arena) - 1u) == 0 ||
        ai_model_init(&arena, sizeof(arena)) != 0) {
        return 1;
    }

    for (int32_t i = 0; i < 15; i++) {
        x[i] = (uint8_t)(i - 8);
    }

    if (ai_model_run_int8(x, 15, y, 45, &arena) != 0) {
        return 2;
    }

    for (int32_t j = 0; j < 45; j++) {
        if (y[j] != (float)(j / 3 - 6)) {
            return 3;
        }
    }

    if (ai_model_run_int8(x, 15, y, 44, &arena) == 0 ||
        ai_model_run_int8((uint8_t *)&arena, 15, y, 45, &arena) == 0) {
        return 4;
    }

    return 0;
}
"""
