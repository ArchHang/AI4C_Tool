"""Verify offline workspace plans, fixed scales and transactional deployment limits."""

import ctypes as ct
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from test_model_converter import ExportedModel, TEST_BUILD_DIR
from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.budget import aligned_workspace
from model_converter.graph_memory import Scratch, place_scratch
from model_studio.analysis import analyze_session, load_session
from model_studio.services import export_session


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "train.npy"
        self.file = self.root / "model.pth"
        self.package = self.root / "package"
        torch.manual_seed(450)

    def capture(self, model, example):
        save_graph_checkpoint(model.eval(), example, self.file)
        return load_session(self.file)

    def native(self, folder, session, precision="int8", opt="-O3"):
        native = ExportedModel(folder, session.spec, precision, ("-std=c11", opt))
        self.addCleanup(native.close)
        return native

    def test_scratch_respects_inclusive_lifetimes_and_shared_branches(self):
        members = [("float", "arena", 32), ("int8_t", "codes", 24),
                   ("int8_t", "silu_table", 16)]
        owners = {0: 0, 1: 1, 2: 1, 3: 3}
        ends = {0: 2, 1: 2, 2: 3, 3: 3}
        offsets = {0: 0, 1: 12, 2: 12, 3: 0}
        counts = {key: 10 for key in owners}
        requests = [Scratch("codes", 1, 3, 24), Scratch("silu_table", 2, 2, 16)]
        fields, places = place_scratch(members, requests, owners, ends, offsets, counts)
        self.assertEqual(fields, members[:1])
        self.assertEqual(places, {1: 22, 2: 28})
        # No gap: keep the byte array instead of rounding the arena up.
        base = [("float", "arena", 10), ("int8_t", "codes", 1)]
        self.assertEqual(place_scratch(base, [Scratch("codes", 0, 0, 1)],
                                       {0: 0}, {0: 1}, {0: 0}, {0: 10}), (base, {}))

    @torch.no_grad()
    def test_reused_storage_is_bit_exact_at_two_optimization_levels(self):
        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.wide = nn.Conv2d(1, 16, 3, padding=1)
                self.pool = nn.MaxPool2d(2)
                self.a = nn.Conv2d(16, 4, 1)
                self.b = nn.Conv2d(16, 4, 1)
                self.gate = nn.SiLU()

            def forward(self, x):
                z = self.pool(self.wide(x).relu())
                y = self.a(z)
                return self.gate(y) + self.b(z)

        x = torch.randn(1, 1, 12, 12)
        session = self.capture(Branch(), x)
        base = self.root / "base"
        with patch("model_converter.graph_emit.place_scratch",
                   side_effect=lambda members, *args: (members, {})):
            old = convert_checkpoint(self.file, base, precision="both")
        new = convert_checkpoint(self.file, self.package, precision="both")
        self.assertTrue(new["graph_optimizations"]["shared_input_codes"])
        self.assertGreater(new["scratch_reuse_bytes"], 0)
        self.assertEqual(new["scratch_reuse_bytes"], old["workspace_bytes_lower_bound"]
                         - new["workspace_bytes_lower_bound"])
        reference = self.native(base, session, "both")
        for opt in ("-O0", "-O3"):
            other = self.root / opt
            convert_checkpoint(self.file, other, precision="both")
            candidate = self.native(other, session, "both", opt)
            for v in (x, -x, x * 0, x / 4096, x):
                for entry in ("run_quantized", "run_fp32"):
                    self.assertEqual(reference.run(v.numpy(), entry).tobytes(),
                                     candidate.run(v.numpy(), entry).tobytes())

    @torch.no_grad()
    def test_fixed_steps_saturate_and_match_independent_dot(self):
        linear = nn.Linear(4, 2)
        linear.weight.copy_(torch.tensor([[1., 0., 0., 0.], [0., -1., 1., 0.]]))
        linear.bias.zero_()
        session = self.capture(linear, torch.ones(1, 4))
        np.save(self.data, np.array([[127, 2, 3, 0], [255, 0, 0, 0]], np.uint8))
        opts = dict(precision="both", activation_policy="static", input_scale=1.,
                    calibration_data=self.data, calibration_samples=1)
        result = export_session(session, self.package, **opts)
        manifest = result["manifest"]
        self.assertEqual(manifest["activation_calibration"]["samples"], 1)
        self.assertEqual(manifest["parameter_bytes"],
                         result["analysis"]["summary"]["deployed_parameter_bytes"])
        c = self.native(self.package, session, "both")
        v = np.array([280., 2.5, 3.5, -1.], np.float32)
        np.testing.assert_allclose(c.run(v, "run_quantized"), [127, 2], atol=1e-5)
        np.testing.assert_allclose(c.run(v, "run_fp32"), [280, 1])
        np.testing.assert_allclose(c.run(np.array([255, 2, 4, 1], np.uint8)), [127, 2], atol=1e-5)
        for bad in (np.nan, np.inf, -np.inf):
            output = np.full(2, -100., np.float32)
            v[-1] = bad
            status = c.library.ai_model_run_quantized(v.ctypes.data, 4, output.ctypes.data,
                                                       2, ct.byref(c.workspace))
            self.assertNotEqual(status, 0)
            np.testing.assert_equal(output, -100.)
        v[-1] = 0.
        np.testing.assert_allclose(c.run(v, "run_quantized"), [127, 2], atol=1e-5)

    @torch.no_grad()
    def test_depthwise_per_channel_and_graph_operators(self):
        model = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1, groups=3),
                              nn.BatchNorm2d(6), nn.Hardswish(), nn.AvgPool2d(2),
                              nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                              nn.Linear(6, 2)).eval()
        x = torch.randn(1, 3, 8, 8)
        x[:, 0] *= 20
        x[:, 1] *= 0.001
        x[:, 2] = 0
        session = self.capture(model, x)
        data = self.root / "training.npz"
        np.savez(data, inputs=x.numpy())
        for name, opts in (("plane", {"depthwise_per_channel": True}),
                           ("mixed", {"fp32_depthwise": True})):
            folder = self.root / name
            manifest = convert_checkpoint(self.file, folder, activation_policy="static",
                                          calibration_data=data, **opts)
            report = analyze_session(session, activation_policy="static", **opts)
            self.assertEqual(manifest["parameter_bytes"], report["summary"]["deployed_parameter_bytes"])
            self.assertEqual(manifest["workspace_members"], report["deployment"]["workspace_members"])
            if name == "plane":
                steps = manifest["activation_calibration"]["input_scales"]
                observed = steps[manifest["depthwise_per_channel_nodes"][0]]
                expected = (x.abs().amax((0, 2, 3)) / 127).clamp_min(1e-12)
                np.testing.assert_array_equal(observed, expected.numpy())
            actual = self.native(folder, session).run(x.numpy(), "run_quantized")
            np.testing.assert_allclose(actual, model(x).numpy()[0], atol=0.08)

    def test_invalid_calibration_is_transactional(self):
        self.capture(nn.Conv1d(1, 2, 3), torch.ones(1, 1, 6))
        for data in (np.zeros((1, 1, 6)), np.empty((0, 1, 6)), np.ones((1, 2, 3)),
                     np.ones((1, 1, 6), np.int64), np.full((1, 1, 6), np.nan),
                     np.array([object()], dtype=object)):
            np.save(self.data, data)
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, activation_policy="static",
                                   calibration_data=self.data)
            self.assertFalse(self.package.exists())
        np.save(self.data, np.ones((1, 1, 6)))
        for bad in ({"calibration_samples": False}, {"precision": "fp32"},
                    {"calibration_method": "balanced"}):
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, activation_policy="static",
                                   calibration_data=self.data, **bad)
        self.assertFalse(self.package.exists())

    def test_cli_and_studio_share_a_budget_check(self):
        session = self.capture(nn.Linear(5, 3), torch.ones(1, 5))
        report = analyze_session(session)
        ram = aligned_workspace(report["deployment"]["workspace_members"])
        flash = report["summary"]["deployed_parameter_bytes"]
        for invalid in ({"ram_budget_bytes": ram-1}, {"flash_budget_bytes": flash-1},
                        {"ram_budget_bytes": -1}, {"flash_budget_bytes": True}):
            with self.assertRaises(ConversionError):
                export_session(session, self.package, **invalid)
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, **invalid)
            self.assertFalse(self.package.exists())
        result = convert_checkpoint(self.file, self.package, ram_budget_bytes=ram,
                                    flash_budget_bytes=flash)
        self.assertEqual(result["deployment_budget"]["workspace_bytes_aligned"], ram)
        self.assertEqual(json.loads((self.package / "manifest.json").read_text(encoding="utf-8")),
                         result)
        self.assertEqual(self.native(self.package, session).library.ai_model_workspace_size(), ram)
