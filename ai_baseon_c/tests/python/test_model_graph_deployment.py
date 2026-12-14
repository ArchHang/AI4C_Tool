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

    def test_int16_rejects_missing_projection_and_unsupported_formats(self):
        session = self.capture(nn.SiLU(), torch.randn(1, 4))
        for precision in ("int16", "int4"):
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, precision=precision)
            with self.assertRaises(ConversionError):
                analyze_session(session, precision=precision)
            self.assertFalse(self.package.exists())

    @torch.no_grad()
    def test_int16_full_scale_signed_dot_and_byte_entry(self):
        # A three-term sum already exceeds INT32_MAX. The odd width tests the tail.
        model = nn.Linear(513, 3, bias=False)
        model.weight[0].fill_(1.0)
        model.weight[1].fill_(-1.0)
        model.weight[2].zero_()
        x = torch.ones(1, 513)
        session = self.capture(model, x)
        manifest = convert_checkpoint(self.file, self.package, precision="int16",
                                      input_scale=0.125, input_zero_point=128)
        self.assertEqual(manifest["weight_quantization"]["range"], [-32767, 32767])
        self.assertEqual(manifest["parameter_bytes"], 2 * 513 * 3 + 4 * 3)
        self.assertEqual(manifest["quantized_projection"]["accumulator_bits"], 64)
        self.assertEqual(manifest["workspace_members"][-1]["type"], "int16_t")
        lib = self.native(self.package, session, "int16")
        for code in (0, 127, 128, 136, 255):
            values = np.full(513, code, dtype=np.uint8)
            decoded = (values.astype("float32") - 128) * 0.125
            result = lib.run(values)
            np.testing.assert_array_equal(result, lib.run(decoded, "run"))
            np.testing.assert_array_equal(result, lib.run(decoded, "run_quantized"))
            np.testing.assert_allclose(result, decoded @ model.weight.numpy().T, rtol=2e-7)
        for bad in (np.nan, np.inf, -np.inf):
            decoded[-1] = bad
            with self.assertRaisesRegex(AssertionError, "status 3"):
                lib.run(decoded, "run")

    @torch.no_grad()
    def test_int16_static_half_steps_clipping_and_admission(self):
        model = nn.Linear(7, 7, bias=False)
        model.weight.copy_(torch.eye(7))
        session = self.capture(model, torch.zeros(1, 7))
        np.save(self.data, np.full((1, 7), 32767.0, np.float32))
        opts = dict(precision="int16", activation_policy="static")
        forecast = analyze_session(session, **opts)["summary"]
        info = convert_checkpoint(self.file, self.package, calibration_data=self.data, **opts)
        self.assertEqual(info["parameter_bytes"], forecast["deployed_parameter_bytes"])
        self.assertEqual(info["workspace_bytes_lower_bound"], forecast["workspace_bytes_lower_bound"])
        self.assertEqual(list(info["activation_calibration"]["input_scales"].values()), [[1.]])
        lib = self.native(self.package, session, "int16")
        vector = np.array([-1e25, -2.5, -1.5, 0.5, 1.5, 2.5, 1e25], np.float32)
        expected = np.array([-32767, -2, -2, 0, 2, 2, 32767])
        np.testing.assert_allclose(lib.run(vector, "run"), expected, rtol=1e-7)
        for extra in ({"q28": True}, {"activation_policy": "static"}, {"ram_budget_bytes": 1}):
            dest = self.root / "invalid"
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, dest, precision="int16", **extra)
            self.assertFalse(dest.exists())

    @torch.no_grad()
    def test_int16_depthwise_and_float_activations(self):
        model = nn.Sequential(nn.Conv1d(2, 4, 3, groups=2), nn.SiLU(), nn.Conv1d(4, 3, 1),
                              nn.Tanh(), nn.Flatten(), nn.Linear(15, 2)).eval()
        x = torch.randn(1, 2, 7)
        session = self.capture(model, x)
        np.save(self.data, x.numpy())
        for index, options in enumerate((dict(depthwise_per_channel=True),
                                         dict(fp32_depthwise=True))):
            dest = self.root / str(index)
            opts = dict(precision="int16", activation_policy="static", weight_scaling="mse", **options)
            forecast = analyze_session(session, **opts)["summary"]
            info = convert_checkpoint(self.file, dest, calibration_data=self.data, **opts)
            self.assertEqual(info["parameter_bytes"], forecast["deployed_parameter_bytes"])
            self.assertNotIn("silu_table", str(info["workspace_members"]))
            lib = self.native(dest, session, "int16", "-Os" if index else "-O3")
            np.testing.assert_allclose(lib.run(x.numpy(), "run"), model(x).numpy()[0], atol=1e-4)

    @torch.no_grad()
    def test_int16_recurrent_two_layers_and_both_directions(self):
        class Classifier(nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer(3, 5, batch_first=True, bidirectional=True, num_layers=2)
                self.head = nn.Linear(10, 3)

            def forward(self, x):
                sequence, _ = self.layer(x)
                return self.head(sequence[:, -1, :])

        for kind in (nn.RNN, nn.LSTM):
            model = Classifier(kind).eval()
            x = torch.randn(1, 6, 3)
            session = self.capture(model, x)
            dest = self.root / kind.__name__
            opts = dict(precision="int16")
            manifest = convert_checkpoint(self.file, dest, **opts)
            fields = {m["name"]: m for m in manifest["workspace_members"]}
            self.assertEqual(fields["codes"]["elements"], 15)
            lib = self.native(dest, session, "int16")
            expected = lib.run(x.numpy(), "run")
            np.testing.assert_allclose(expected, model(x).numpy()[0], atol=1e-4)
            lib.run(-x.numpy(), "run")
            np.testing.assert_array_equal(expected, lib.run(x.numpy(), "run"))
            with self.assertRaisesRegex(ConversionError, "dynamic"):
                analyze_session(session, activation_policy="static", **opts)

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
        with patch("model_converter.graph_resources.place_scratch",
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

    @torch.no_grad()
    def test_fixed_point_pooling_and_negative_batchnorm(self):
        """Negative BN reverses extrema. Verify both layouts and calibration policies."""
        for dim, conv, norm, pool, shape in (
                (1, nn.Conv1d, nn.BatchNorm1d, nn.MaxPool1d, (1, 2, 18)),
                (2, nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, (1, 2, 6, 10))):
            bn = norm(4)
            bn.weight.copy_(torch.tensor([-2., 0., .75, 1.5]))
            bn.bias.copy_(torch.tensor([.1, .2, -.3, 0.]))
            model = nn.Sequential(conv(2, 4, 3, padding=1, groups=2), bn, nn.ReLU(),
                                  pool(2), conv(4, 3, 1), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(27 if dim == 1 else 45, 5)).eval()
            x = torch.randn(shape)
            session = self.capture(model, x)
            np.save(self.data, x.numpy())
            for policy in ("dynamic", "static"):
                options = {"activation_policy": policy}
                if policy == "static":
                    options["calibration_data"] = self.data
                base = self.root / f"ref{dim}{policy}"
                ref = convert_checkpoint(self.file, base, **options)
                expected = self.native(base, session)
                for precision in ("int8", "both"):
                    path = self.root / f"q{dim}{policy}{precision}"
                    result = export_session(session, path, precision=precision, q28=True, **options)
                    manifest = result["manifest"]
                    self.assertEqual(len(manifest["q28"]["paths"]), 2)
                    self.assertEqual(result["analysis"]["summary"]["deployed_parameter_bytes"],
                                     manifest["parameter_bytes"])
                    self.assertEqual(result["analysis"]["deployment"]["workspace_members"],
                                     manifest["workspace_members"])
                    if precision == "int8":
                        self.assertLess(manifest["workspace_bytes_lower_bound"],
                                        ref["workspace_bytes_lower_bound"])
                    actual = self.native(path, session, precision)
                    for v in (x.numpy(), -x.numpy(), x.numpy() * 0):
                        a = actual.run(v, "run_quantized")
                        b = expected.run(v, "run_quantized")
                        np.testing.assert_allclose(a, b, atol=.02, rtol=.01)
                        if precision == "both":
                            np.testing.assert_allclose(actual.run(v, "run_fp32"),
                                                       model(torch.from_numpy(v)).numpy()[0], atol=2e-6)

    @torch.no_grad()
    def test_integer_branch_gate_pool_and_projection(self):
        class ResidualGate(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.SiLU())
                self.project = nn.Sequential(nn.Conv2d(4, 4, 1), nn.BatchNorm2d(4))
                self.pool = nn.AvgPool2d((2, 3))
                self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(4, 4, 1),
                                          nn.Hardsigmoid())
                self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * 2 * 2, 3))

            def forward(self, x):
                y = self.first(x)
                z = self.pool(torch.relu(y + self.project(y)))
                return self.head(self.gate(z) * z)

        x = torch.randn(1, 2, 5, 7)
        net = ResidualGate().eval()
        session = self.capture(net, x)
        np.save(self.data, torch.cat([x, -x]).numpy())
        for precision in ("int8", "both"):
            path = self.root / precision
            bundle = export_session(session, path, precision=precision, q28=True,
                                    activation_policy="static", calibration_data=self.data)
            m = bundle["manifest"]
            self.assertEqual(len(m["q28"]["fused_residuals"]), 1)
            self.assertEqual(list(m["q28"]["lookup_entries"].values()), [1023])
            self.assertEqual(len(m["q28"]["integer_operators"]), len(m["nodes"]) - 1)
            self.assertEqual(bundle["analysis"]["summary"]["deployed_parameter_bytes"],
                             m["parameter_bytes"])
            c = self.native(path, session, precision)
            for data in (x, -x, x * 0):
                target = net(data).numpy().ravel()
                np.testing.assert_allclose(c.run(data.numpy(), "run_quantized"),
                                           target, atol=.025, rtol=.02)
                if precision == "both":
                    np.testing.assert_allclose(c.run(data.numpy(), "run_fp32"),
                                               target, atol=2e-6)

    @torch.no_grad()
    def test_q28_activations_and_signed_byte_input(self):
        class Absolute(nn.Module):
            def forward(self, x):
                return x.abs()

        # Identity projections make the expected output directly observable.
        x = torch.arange(-128, 128).reshape(1, 1, -1).float() / 16
        raw = np.arange(256, dtype=np.uint8)
        np.save(self.data, x.numpy())
        activations = (nn.ReLU6(), nn.Hardsigmoid(), nn.Hardswish(), nn.SiLU(),
                       nn.GELU(), nn.GELU(approximate="tanh"), nn.Softplus(beta=2.),
                       nn.LeakyReLU(.15), nn.Sigmoid(), nn.Tanh(), Absolute())
        for i, activation in enumerate(activations):
            model = nn.Sequential(nn.Conv1d(1, 1, 1, bias=False), activation,
                                  nn.Conv1d(1, 1, 1, bias=False)).eval()
            model[0].weight.fill_(1.0)
            model[2].weight.fill_(1.0)
            session = self.capture(model, x)
            path = self.root / str(i)
            manifest = convert_checkpoint(self.file, path, q28=True, activation_policy="static",
                                          calibration_data=self.data, input_scale=1 / 16,
                                          input_zero_point=128)
            self.assertEqual(len(manifest["q28"]["lookup_entries"]), int(i >= 2))
            c = self.native(path, session, opt="-Os" if i % 2 else "-O3")
            y = c.run(x.numpy(), "run_quantized")
            np.testing.assert_array_equal(c.run(raw, "run_int8"), y)
            np.testing.assert_allclose(y, model(x).numpy().ravel(), atol=.102)
            self.assertTrue(np.isfinite(c.run(x.numpy() * 100, "run_quantized")).all())

    @torch.no_grad()
    def test_q28_depthwise_multiplier_and_channel_scale(self):
        model = nn.Sequential(nn.Conv1d(2, 3, 1), nn.ReLU(), nn.Conv1d(3, 6, 3, groups=3),
                              nn.Hardswish(), nn.AvgPool1d(2), nn.Conv1d(6, 2, 1)).eval()
        x = torch.randn(1, 2, 17)
        session = self.capture(model, x)
        np.save(self.data, torch.cat([x, -x]).numpy())
        m = convert_checkpoint(self.file, self.package, activation_policy="static",
                               depthwise_per_channel=True, q28=True, calibration_data=self.data)
        self.assertEqual(len(m["q28"]["integer_operators"]), 5)
        c = self.native(self.package, session)
        for v in (x, -x):
            np.testing.assert_allclose(c.run(v.numpy(), "run_quantized"),
                                       model(v).numpy().ravel(), atol=.025, rtol=.02)

    @torch.no_grad()
    def test_static_q28_fused_max_matches_materialized_codes(self):
        """Compare the unchanged calibration and exact codes on both sides of a pool."""
        cases = (
            (nn.Conv1d, nn.BatchNorm1d, nn.MaxPool1d, (1, 2, 17), 1, 1, nn.Identity()),
            (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, (1, 2, 7, 9), 1, 1, nn.ReLU6()),
            (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, (1, 2, 5, 6), 2, 1, nn.Hardsigmoid()),
            (nn.Conv1d, nn.BatchNorm1d, nn.MaxPool1d, (1, 2, 15), 1, 2, nn.ReLU()),
        )
        for i, (conv, norm, pool, shape, dilation, stride, gate) in enumerate(cases):
            bn = norm(4)
            bn.weight.copy_(torch.tensor([-2., 0., 1., -.5]))
            bn.bias.copy_(torch.tensor([.1, .2, -.3, 0.]))
            model = nn.Sequential(
                conv(2, 4, 3, stride=stride, padding=dilation, dilation=dilation, groups=2),
                bn, gate, pool(2), conv(4, 5, 1), pool(2), nn.Flatten())
            x = torch.randn(shape)
            # A final projection keeps both maxima on integer edges.
            model.append(nn.Linear(model.eval()(x).numel(), 3))
            session = self.capture(model, x)
            np.save(self.data, torch.cat([x, -x]).numpy())
            args = dict(activation_policy="static", q28=True, calibration_data=self.data)
            base = self.root / f"unfused{i}"
            with patch("model_converter.graph_q28._static_pool", return_value=None):
                ref = convert_checkpoint(self.file, base, **args)
            expected = self.native(base, session, opt="-Os")
            for precision in ("int8", "both"):
                dest = self.root / f"pool{i}{precision}"
                result = export_session(session, dest, precision=precision,
                                        runtime_target="portable", **args)
                info = result["manifest"]
                self.assertEqual(len(info["q28"]["fused_max_pools"]), 2)
                self.assertEqual(info["activation_calibration"]["input_scales"],
                                 ref["activation_calibration"]["input_scales"])
                self.assertEqual(result["analysis"]["deployment"]["q28"], info["q28"])
                native = self.native(dest, session, precision)
                for frame in (x, -x, x * 0, x * 1e3, torch.randn_like(x)):
                    v = frame.numpy()
                    self.assertEqual(native.run(v, "run_quantized").tobytes(),
                                     expected.run(v, "run_quantized").tobytes())
                    if precision == "both":
                        np.testing.assert_allclose(native.run(v, "run_fp32"),
                                                   model(frame).numpy().ravel(),
                                                   rtol=2e-5, atol=2e-5)
                raw = np.random.default_rng(i).integers(256, size=shape, dtype=np.uint8)
                self.assertEqual(native.run(raw).tobytes(), expected.run(raw).tobytes())

    @torch.no_grad()
    def test_static_q28_fusion_requires_private_monotone_projection(self):
        class Fork(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Conv2d(1, 3, 3, padding=1)
                self.maximum = nn.MaxPool2d(2)
                self.mean = nn.AvgPool2d(2)
                self.head = nn.Conv2d(3, 2, 1)

            def forward(self, x):
                y = self.proj(x)
                return self.head(self.maximum(y) + self.mean(y))

        models = (Fork(), nn.Sequential(nn.Conv2d(1, 3, 3, padding=1), nn.SiLU(),
                                        nn.MaxPool2d(2), nn.Conv2d(3, 2, 1)))
        x = torch.randn(1, 1, 9, 11)
        np.save(self.data, torch.cat([x, -x]).numpy())
        for i, model in enumerate(models):
            session = self.capture(model, x)
            dest = self.root / f"separate{i}"
            info = convert_checkpoint(self.file, dest, q28=True,
                                      activation_policy="static", calibration_data=self.data)
            self.assertFalse(info["q28"]["fused_max_pools"])
            self.assertGreater(len(info["q28"]["integer_operators"]), 1)
            native = self.native(dest, session)
            np.testing.assert_allclose(native.run(x.numpy(), "run_quantized"),
                                       model(x).numpy().ravel(), rtol=.02, atol=.04)

    @torch.no_grad()
    def test_dynamic_q28_budget_preserves_every_score(self):
        """The first layer has the largest buffer, the second has the most MACs."""
        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Conv2d(8, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Flatten(), nn.Linear(48, 10)).eval()
        x = torch.randn(1, 1, 8, 8)
        session = self.capture(model, x)
        source = np.random.default_rng(25).integers(256, size=(16, 64), dtype=np.uint8)
        source[0].fill(0)
        source[1].fill(255)
        baseline = None
        for size, passes in ((580, [1, 1]), (324, [2, 1]), (196, [2, 2])):
            directory = self.root / str(size)
            opts = {"precision": "int8", "q28": True, "ram_budget_bytes": size}
            report = export_session(session, directory, **opts)
            manifest = report["manifest"]
            self.assertEqual(report["analysis"]["deployment"]["q28"], manifest["q28"])
            self.assertEqual(manifest["deployment_budget"]["workspace_bytes_aligned"], size)
            buffers = list(manifest["q28"]["dynamic_buffers"].values())
            self.assertEqual([entry["dot_passes"] for entry in buffers], passes)
            self.assertEqual([entry["output_bytes"] for entry in buffers], [128, 48])
            self.assertEqual([entry["extra_macs"] for entry in buffers],
                             [(passes[0] - 1) * 4608, (passes[1] - 1) * 13824])
            native = self.native(directory, session)
            self.assertEqual(native.library.ai_model_workspace_size(), size)
            scores = np.stack([native.run(row) for row in source])
            floating = native.run(x.numpy(), "run_quantized")
            if baseline is None:
                baseline = scores, floating
            self.assertEqual(scores.tobytes(), baseline[0].tobytes())
            self.assertEqual(floating.tobytes(), baseline[1].tobytes())
            np.testing.assert_allclose(floating, model(x).numpy()[0], atol=.025, rtol=.02)

        with self.assertRaisesRegex(ConversionError, "196 B"):
            convert_checkpoint(self.file, self.package, q28=True, ram_budget_bytes=195)
        self.assertFalse(self.package.exists())

    @torch.no_grad()
    def test_dynamic_q28_pool_ignores_odd_tail(self):
        """After a negative BN the retained signed magnitude must come from a winning cell."""
        bn = nn.BatchNorm1d(1)
        bn.weight.fill_(-1.)
        model = nn.Sequential(nn.Conv1d(1, 1, 1, bias=False), bn, nn.MaxPool1d(2),
                              nn.Conv1d(1, 1, 1, bias=False))
        model[0].weight.fill_(1.)
        model[3].weight.fill_(1.)
        x = torch.tensor([[[1., 127., -2., 126., 3., 4., -127.]]])
        session = self.capture(model, x)
        for mode in ("int8", "both"):
            path = self.root / mode
            convert_checkpoint(self.file, path, q28=True, precision=mode)
            c = self.native(path, session, mode, "-Os")
            np.testing.assert_allclose(c.run(x.numpy(), "run_quantized"),
                                       model(x).numpy().ravel(), atol=.011)

    @torch.no_grad()
    def test_dynamic_q28_odd_grouped_pool_with_live_skip(self):
        """A float skip remains live across compacted sums and a fused signed pool."""
        class Skip(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(nn.Conv2d(2, 6, 3, padding=2, dilation=2, groups=2),
                                          nn.BatchNorm2d(6), nn.MaxPool2d(2),
                                          nn.Conv2d(6, 2, 1))
                self.body[1].weight[::2].fill_(-1.25)
                self.skip = nn.AvgPool2d(2)

            def forward(self, x):
                return self.skip(x) + self.body(x)

        model = Skip().eval()
        x = torch.randn(1, 2, 7, 11)
        session = self.capture(model, x)
        ref = analyze_session(session, precision="int8", q28=True, ram_budget_bytes=0)
        cap = aligned_workspace(ref["deployment"]["workspace_members"])
        convert_checkpoint(self.file, self.package, q28=True)
        low = self.root / "low"
        m = convert_checkpoint(self.file, low, q28=True, ram_budget_bytes=cap,
                               runtime_target="portable")
        buffers = m["q28"]["dynamic_buffers"]
        self.assertEqual(next(iter(buffers.values()))["output_bytes"], 90)
        a, b = self.native(self.package, session), self.native(low, session, opt="-Os")
        for frame in (x, -x, x * 0, torch.randn_like(x)):
            expected = model(frame).numpy().ravel()
            result = a.run(frame.numpy(), "run_quantized")
            np.testing.assert_allclose(result, expected, atol=.04, rtol=.02)
            self.assertEqual(result.tobytes(), b.run(frame.numpy(), "run_quantized").tobytes())

    @torch.no_grad()
    def test_dynamic_q28_gates_and_dense_replay(self):
        """Large signed hidden layers force a second multirow projection in a small arena."""
        class Absolute(nn.Module):
            def forward(self, x):
                return x.abs()

        x = torch.randn(1, 3, 7)
        for i, act in enumerate((nn.Hardswish(), nn.SiLU(), nn.ReLU6(), nn.Hardsigmoid(), Absolute())):
            model = nn.Sequential(nn.Linear(7, 64), act, nn.Linear(64, 4))
            session = self.capture(model, x)
            baseline = self.root / f"retained{i}"
            replay = self.root / f"replayed{i}"
            convert_checkpoint(self.file, baseline, q28=True)
            budget = analyze_session(session, precision="int8", q28=True, ram_budget_bytes=0)
            limit = aligned_workspace(budget["deployment"]["workspace_members"])
            m = convert_checkpoint(self.file, replay, q28=True, ram_budget_bytes=limit)
            first = next(iter(m["q28"]["dynamic_buffers"].values()))
            self.assertEqual(first["dot_passes"], 2)
            a, b = self.native(baseline, session), self.native(replay, session)
            for sample in (x, -x, x * 0, x * 10):
                out = a.run(sample.numpy(), "run_quantized")
                self.assertEqual(out.tobytes(), b.run(sample.numpy(), "run_quantized").tobytes())
                np.testing.assert_allclose(out, model(sample).numpy().ravel(),
                                           atol=.025 * max(1, sample.abs().max().item()), rtol=.02)

    @torch.no_grad()
    def test_q28_dynamic_multirow_projection_and_static_branch_barrier(self):
        x = torch.randn(1, 3, 7)
        model = nn.Sequential(nn.Linear(7, 9), nn.ReLU(), nn.Linear(9, 4))
        session = self.capture(model, x)
        convert_checkpoint(self.file, self.package, q28=True)
        c = self.native(self.package, session)
        np.testing.assert_allclose(c.run(x.numpy(), "run_quantized"),
                                   model(x).numpy().ravel(), atol=.02, rtol=.02)

        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.left = nn.Linear(7, 7)
                self.right = nn.Linear(7, 7)
                self.head = nn.Linear(7, 2)

            def forward(self, v):
                a = self.left(v)
                return self.head(self.right(a) + a * .125)

        # The scalar multiply reads a floating value, so the fork must stay
        # floating. It would be unsafe to mix a byte tensor with that reader.
        self.capture(Branch(), x)
        np.save(self.data, x.numpy())
        with self.assertRaisesRegex(ConversionError, "Q28"):
            convert_checkpoint(self.file, self.root / "bad", q28=True,
                               activation_policy="static", calibration_data=self.data)

    def test_q28_dynamic_coefficients_round_across_word_boundaries(self):
        model = nn.Sequential(nn.Conv1d(1, 1, 1), nn.Conv1d(1, 1, 1))
        session = self.capture(model, torch.ones(1, 1, 3))
        convert_checkpoint(self.file, self.package, q28=True)
        # Expose the private helper only in this test's translation unit.
        with (self.package / "model.c").open("a", encoding="utf-8") as source:
            source.write("\nint64_t test_coefficient(float x) { return graph_q28_round(x); }\n")
        coefficient = self.native(self.package, session).library.test_coefficient
        coefficient.argtypes = [ct.c_float]
        coefficient.restype = ct.c_int64
        for magnitude in (0., .5, 1.5, 2.5, 2**23, 2**31, 2**32, 3 * 2**32, 2**55, 7.99e18):
            x = np.float32(magnitude)
            for v in (np.nextafter(x, np.float32(0)), x, np.nextafter(x, np.float32(np.inf))):
                for sign in (-1, 1):
                    value = sign * float(v)
                    self.assertEqual(coefficient(value), round(value), value)

    @torch.no_grad()
    def test_q28_signed_rounding_and_saturation(self):
        # Each row has unit maximum. Calibration peaks of 127 on both sides
        # make the input and hidden scales one. The middle rows exercise ties.
        a, b = nn.Linear(3, 5), nn.Linear(5, 5, bias=False)
        a.weight.copy_(torch.eye(3)[[0, 1, 1, 2, 2]])
        a.bias.copy_(torch.tensor([0., 2.5, 3.5, -2.5, -3.5]))
        b.weight.copy_(torch.eye(5))
        model = nn.Sequential(a, b).eval()
        np.save(self.data, np.array([[1., 0., 0.], [-127., 0., 0.]], np.float32))
        session = self.capture(model, torch.zeros(1, 3))
        convert_checkpoint(self.file, self.package, activation_policy="static",
                           calibration_data=self.data, q28=True)
        c = self.native(self.package, session)
        for v, target in (([0, 0, 0], [0, 2, 4, -2, -4]),
                          ([999, 127, -127], [127, 127, 127, -127, -127])):
            np.testing.assert_allclose(c.run(np.array(v, np.float32), "run_quantized"),
                                       target, atol=1e-5)

    @torch.no_grad()
    def test_q28_rejects_unsafe_or_unsupported_paths(self):
        class FanOut(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Conv1d(1, 2, 1)
                self.head = nn.Conv1d(2, 2, 1)

            def forward(self, x):
                y = self.proj(x)
                return self.head(y) + y

        x = torch.ones(1, 1, 7)
        for model in (FanOut(), nn.Sequential(nn.Conv1d(1, 2, 1), nn.ReLU(),
                                              nn.MaxPool1d(2, stride=1), nn.Conv1d(2, 1, 1))):
            self.capture(model, x)
            with self.assertRaisesRegex(ConversionError, "Q28"):
                convert_checkpoint(self.file, self.package, q28=True)
            self.assertFalse(self.package.exists())
        model = nn.Sequential(nn.Conv1d(1, 2, 1), nn.ReLU(), nn.Conv1d(2, 1, 1))
        model[0].weight.fill_(-1.)
        model[0].bias.fill_(-1.)
        session = self.capture(model, x)
        np.save(self.data, x.numpy())
        fixed = self.root / "silent"
        report = convert_checkpoint(self.file, fixed, q28=True, activation_policy="static",
                                    calibration_data=self.data)
        limits = report["activation_calibration"]["q28_step_adjustments"]
        step = next(iter(limits.values()))
        self.assertGreater(step["deployed"], step["observed"])
        static = self.native(fixed, session)
        np.testing.assert_allclose(static.run(x.numpy(), "run_quantized"),
                                   model(x).numpy().ravel(), atol=1e-6)
        # A dynamic all-negative channel has a tiny output scale. Its guarded
        # fallback must produce finite zeros before applying the last bias.
        convert_checkpoint(self.file, self.package, q28=True)
        c = self.native(self.package, session)
        np.testing.assert_allclose(c.run(x.numpy(), "run_quantized"),
                                   model(x).numpy().ravel(), atol=1e-6)

        # A finite calibration example cannot make an unsafe FP32 envelope valid.
        huge = nn.Sequential(nn.Linear(2, 1, bias=False), nn.Linear(1, 1))
        huge[0].weight.copy_(torch.tensor([[2e38, -2e38]]))
        self.capture(huge, torch.ones(1, 2))
        np.save(self.data, np.ones((1, 2), np.float32))
        with self.assertRaisesRegex(ConversionError, "overflow"):
            convert_checkpoint(self.file, self.root / "unsafe", q28=True,
                               activation_policy="static", calibration_data=self.data)
        self.assertFalse((self.root / "unsafe").exists())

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
