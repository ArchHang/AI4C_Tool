"""Exercise the byte-budgeted writable INT8 cache and a standalone folded FP32 bundle."""

import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from test_model_converter import ExportedModel, LIBRARY, make_cnn
from model_converter.cli import convert_checkpoint
from model_converter.emitter import emit_model, quantize_parameters, weight_cache_plan
from model_converter.schema import ConversionError, parse_spec


@unittest.skipUnless(shutil.which("gcc"), "gcc is required")
class PortableWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=LIBRARY, prefix=".cnn-workspace-test-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.state = make_cnn(length=67).state_dict()
        self.meta = {"schema": "cnn_voice_v1", "input_length": 67}
        self.spec = parse_spec(self.state, self.meta)

    def test_kernel_selection_and_budget(self):
        # Layer tensors occupy 10, 30 and 60 bytes. Skipping a large middle layer
        # must still allow a later, smaller one to fit.
        for budget, layers in ((0, []), (9, []), (10, [0]), (39, [0]),
                               (40, [0, 1]), (100, [0, 1, 2])):
            selected = weight_cache_plan(self.spec, "int8", "copy", budget)
            self.assertEqual([layer["layer"] for layer in selected], layers)
            self.assertLessEqual(sum(layer["bytes"] for layer in selected), budget)
        self.spec.dimensions["conv_shapes"] = [(3, 1), (50, 30), (1, 3)]
        self.assertEqual([layer["layer"] for layer in weight_cache_plan(
            self.spec, "int8", "copy", 30)], [0, 2])
        for budget in (-1, 2.0, True, 2**31):
            with self.assertRaisesRegex(ConversionError, "cache_budget_bytes"):
                weight_cache_plan(self.spec, "int8", "copy", budget)

    def test_copied_bytes_are_read_by_inference_and_are_instance_local(self):
        exports = []
        for policy in ("none", "copy"):
            directory = self.directory / policy
            manifest = emit_model(self.spec, directory, precision="both", cache_policy=policy,
                                  cache_budget_bytes=40)
            executable = ExportedModel(directory, self.spec, "both", cache_policy=policy)
            self.addCleanup(executable.close)
            exports.append(executable)
        plain, copy = exports
        self.assertEqual(manifest["weight_cache"]["bytes"], 40)
        self.assertEqual(manifest["weight_cache"]["budget_bytes"], 40)
        params, _ = quantize_parameters(self.spec)
        for index in (0, 1):
            ram = np.ctypeslib.as_array(getattr(copy.workspace, f"conv{index}_copy"))
            np.testing.assert_array_equal(ram, params[f"conv{index}_weight_q"].reshape(-1))
        self.assertFalse(hasattr(copy.workspace, "conv2_copy"))
        rng = np.random.default_rng(149)
        inputs = rng.integers(0, 256, (32, 67), dtype=np.uint8)
        original = np.stack([plain.run(x) for x in inputs])
        np.testing.assert_array_equal([copy.run(x) for x in inputs], original)
        other = copy.workspace_type()
        self.assertEqual(copy.library.ai_model_init(ct.byref(other), ct.sizeof(other)), 0)
        copy.workspace.conv0_copy[:] = [0] * len(copy.workspace.conv0_copy)
        self.assertFalse(np.array_equal([copy.run(x) for x in inputs], original))
        copy.workspace, damaged = other, copy.workspace
        np.testing.assert_array_equal([copy.run(x) for x in inputs], original)
        self.assertEqual(copy.library.ai_model_init(ct.byref(damaged), ct.sizeof(damaged)), 0)
        copy.workspace = damaged
        np.testing.assert_array_equal([copy.run(x) for x in inputs], original)

    def test_standalone_bundle(self):
        checkpoint, directory = self.directory / "cnn.pth", self.directory / "bundle"
        torch.save({"state_dict": self.state, "metadata": self.meta}, checkpoint)
        manifest = convert_checkpoint(checkpoint, directory, precision="both", cache_policy="copy",
                                      cache_budget_bytes=40, bundle_runtime=True)
        self.assertEqual(manifest["weight_cache"]["bytes"], 40)
        runtime = directory / "runtime"
        build = ["gcc", "-std=c11", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                 "-I" + str(runtime), str(directory / "model.c"), str(directory / "example.c")]
        build.extend(str(runtime / source) for source in manifest["bundled_runtime"]["sources"])
        example = directory / "example.exe"
        subprocess.run(build + ["-lm", "-o", str(example)], check=True, capture_output=True)
        result = subprocess.run([str(example)], check=True, capture_output=True, text=True)
        self.assertEqual(len(result.stdout.strip().split()), 3)
