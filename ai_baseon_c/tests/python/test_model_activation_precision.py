"""Regression coverage for the sample-free dynamic activation policy."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import test_model_converter as native
import torch
from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.api import plan_checkpoint
from model_converter.planning import DeploymentOptions
from torch import nn


class ActivationPrecisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=native.TEST_BUILD_DIR)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = torch.zeros(1, 1, 17, 19)
        self.source = self.root / "model.pth"

    def capture(self, *layers):
        save_graph_checkpoint(nn.Sequential(*layers).eval(), self.x, self.source)

    def plan(self, **kwargs):
        options = DeploymentOptions(precision="int8", optimize="manual", mixed_activations=True,
                                    **kwargs)
        return plan_checkpoint(self.source, options=options)["graph_optimizations"]

    def test_contraction_and_eligibility(self):
        for gain, active in ((0.0, False), (0.5, False), (1.0, True), (2.0, True)):
            conv = nn.Conv2d(1, 1, 1, bias=False)
            conv.weight.detach().fill_(gain)
            self.capture(nn.Conv2d(1, 1, 1), nn.SiLU(), conv)
            report = self.plan()
            self.assertEqual(bool(report["int16_activation_nodes"]), active)
            self.assertEqual(list(report["activation_gain_inf"].values()), [gain])

        self.capture(nn.Conv2d(1, 1, 1), nn.AdaptiveAvgPool2d(1), nn.SiLU())
        self.assertFalse(self.plan()["int16_activation_nodes"])

    def test_preserve_linked_convolutions_and_inactive_output(self):
        self.capture(nn.Conv2d(1, 2, 1), nn.SiLU(), nn.Conv2d(2, 2, 1), nn.ReLU(),
                     nn.Conv2d(2, 1, 1))
        options = {"precision": "int8", "q28": True, "optimize": "manual"}
        a = convert_checkpoint(self.source, self.root / "a", **options)
        b = convert_checkpoint(self.source, self.root / "b", mixed_activations=True, **options)
        self.assertFalse(b["graph_optimizations"]["int16_activation_nodes"])
        self.assertEqual(a["workspace_size"], b["workspace_size"])
        self.assertEqual((self.root / "a/model.c").read_bytes(), (self.root / "b/model.c").read_bytes())

    def test_c99_table_and_precision(self):
        from model_studio.analysis import load_session

        self.capture(nn.BatchNorm2d(1, eps=0.0), nn.SiLU())
        folder = self.root / "high"
        options = {"precision": "int8", "optimize": "manual"}
        plain = convert_checkpoint(self.source, self.root / "base", **options)
        high = convert_checkpoint(self.source, folder, mixed_activations=True, **options)
        self.assertEqual(high["parameter_bytes"] - plain["parameter_bytes"], 770)
        self.assertEqual(high["graph_optimizations"], self.plan())
        native.CLayoutTests().check_layout(folder / "model.c")
        binary = native.ExportedModel(folder, load_session(self.source).spec, "int8")
        self.addCleanup(binary.close)
        for peak in (0, 1e-15, 0.2, 1.0, 11.99, 12.0, 128, 1e6, 1e30):
            x = np.linspace(-peak, peak, self.x.numel(), dtype=np.float32)
            a = binary.run(x, "run_quantized")
            b = torch.nn.functional.silu(torch.tensor(x, dtype=torch.float64)).numpy()
            self.assertTrue(np.isfinite(a).all())
            self.assertLessEqual(abs(a - b).max(), 5 * max(peak / 32767, 1e-12))
            np.testing.assert_array_equal(binary.run(x, "run_quantized"), a)

    def test_silu_plane_single_reader(self):
        from model_studio.analysis import load_session

        layer = nn.Conv2d(3, 6, 3, padding=1, groups=3, bias=False)
        layer.weight.detach().fill_(0.25)
        self.capture(nn.Conv2d(1, 3, 1), nn.SiLU(), layer)
        folder = self.root / "planes"
        plan = self.plan()
        self.assertEqual(len(plan["silu_plane_readers"]), 1)
        args = {"precision": "int8", "optimize": "manual", "mixed_activations": True}
        info = convert_checkpoint(self.source, folder, **args)
        self.assertEqual(info["graph_optimizations"], plan)
        native.CLayoutTests().check_layout(folder / "model.c")
        self.assertIn("graph_silu16_planes(", (folder / "model.c").read_text(encoding="utf-8"))
        spec = load_session(self.source).spec
        binary = native.ExportedModel(folder, spec, "int8")
        self.addCleanup(binary.close)
        reference = self._ordinary_encoding(spec, args)
        for peak in (0, 1e-14, 0.2, 12.0, 127.0, 1e15):
            x = np.linspace(-peak, peak, self.x.numel(), dtype=np.float32)
            result = binary.run(x, "run_quantized")
            self.assertTrue(np.isfinite(result).all())
            self.assertEqual(result.tobytes(), reference.run(x, "run_quantized").tobytes())

    def _ordinary_encoding(self, spec, args):
        from dataclasses import replace

        from model_converter import graph_precision

        select = graph_precision._standalone
        folder = self.root / "ordinary"
        with patch.object(graph_precision, "_standalone",
                          lambda *a: replace(select(*a), silu_planes={})):
            convert_checkpoint(self.source, folder, **args)
        binary = native.ExportedModel(folder, spec, "int8")
        self.addCleanup(binary.close)
        return binary

    @staticmethod
    def _projection():
        """An independent expansion, including negative and zero BN factors."""
        norm = nn.BatchNorm2d(32)
        norm.weight.detach().copy_(torch.linspace(-1, 1, 32))
        norm.weight.detach()[8] = 0
        depthwise = nn.Conv2d(32, 32, 3, stride=2, padding=1, groups=32)
        depthwise.weight.detach().fill_(0.25)
        return (nn.Conv2d(3, 16, 1), nn.ReLU(), nn.Conv2d(16, 32, 1),
                norm, nn.SiLU(), depthwise)

    def test_projection_shares_storage_with_depthwise(self):
        from model_studio.analysis import load_session

        self.x = torch.zeros(1, 3, 8, 16)
        self.capture(*self._projection())
        args = {"precision": "int8", "optimize": "manual", "q28": True, "mixed_activations": True}
        dst = self.root / "compact"
        info = convert_checkpoint(self.source, dst, **args)
        self.assertEqual(len(info["graph_optimizations"]["packed_silu"]), 1)
        self.assertEqual(info["graph_optimizations"]["silu_sum_bytes"], 2)
        self.assertEqual(info["graph_optimizations"]["silu_replay_max_macs"], 16 * 32 * 8 * 16)
        size = info["workspace_bytes_lower_bound"]
        self.assertLess(size, 32 * 8 * 16 * 4)
        native.CLayoutTests().check_layout(dst / "model.c")
        for limit, expected in ((size, True), (size - 1, False)):
            options = DeploymentOptions(ram_budget_bytes=limit, **args)
            report = plan_checkpoint(self.source, options=options)
            self.assertEqual(report["memory"]["workspace_bytes_lower_bound"], size)
            self.assertEqual(report["fits_budget"], expected)

        spec = load_session(self.source).spec
        reference = self._ordinary_encoding(spec, args)
        trial = native.ExportedModel(dst, spec, "int8")
        self.addCleanup(trial.close)
        for peak in (0, 1e-14, 0.125, 12, 1e16):
            x = np.linspace(-peak, peak, self.x.numel(), dtype=np.float32)
            self.assertEqual(trial.run(x, "run_quantized").tobytes(),
                             reference.run(x, "run_quantized").tobytes())
        x = np.arange(self.x.numel(), dtype=np.uint8)
        self.assertEqual(trial.run(x).tobytes(), reference.run(x).tobytes())

    def test_projection_replays_both_signs_without_clipping(self):
        """Identical input planes force ±16 × 127² before the signed BN."""
        from model_studio.analysis import load_session

        self.x = torch.ones(1, 3, 8, 16)
        layers = self._projection()
        with torch.no_grad():
            layers[0].weight.fill_(1.0)
            layers[0].bias.zero_()
            layers[2].weight[:16].fill_(1.0)
            layers[2].weight[16:].fill_(-1.0)
            layers[2].bias.zero_()
        self.capture(*layers)
        args = {"precision": "int8", "optimize": "manual", "q28": True, "mixed_activations": True}
        dst = self.root / "outlier"
        info = convert_checkpoint(self.source, dst, **args)
        self.assertEqual(info["graph_optimizations"]["silu_sum_bytes"], 2)
        spec = load_session(self.source).spec
        reference = self._ordinary_encoding(spec, args)
        trial = native.ExportedModel(dst, spec, "int8")
        self.addCleanup(trial.close)
        for x in (self.x, self.x * 0, self.x * 0.001, self.x):
            array = x.numpy().ravel()
            actual = trial.run(array, "run_quantized")
            self.assertEqual(actual.tobytes(), reference.run(array, "run_quantized").tobytes())

    def test_projection_keeps_three_bytes_for_longer_dots(self):
        self.x = torch.zeros(1, 3, 8, 16)
        self.capture(nn.Conv2d(3, 24, 1), nn.ReLU(), nn.Conv2d(24, 32, 1),
                     *self._projection()[3:])
        report = self.plan(q28=True)
        self.assertIn("packed_silu", report)
        self.assertNotIn("silu_replay_max_macs", report)

    def test_projection_rejects_ineligible_layouts(self):
        self.x = torch.zeros(1, 3, 7, 9)
        self.capture(*self._projection())
        self.assertNotIn("packed_silu", self.plan(q28=True))
        self.x = torch.zeros(1, 3, 8, 16)
        self.capture(*self._projection())
        self.assertNotIn("packed_silu", self.plan(q28=False))
        report = plan_checkpoint(self.source, options=DeploymentOptions(
            precision="int8", q28=True, optimize="flash", mixed_activations=True))
        self.assertNotIn("packed_silu", report["graph_optimizations"])

    def test_projection_panel_is_a_verified_arena_loan(self):
        """The second, smaller expansion can borrow space after the first."""
        self.x = torch.zeros(1, 3, 8, 14)
        other = nn.Conv2d(32, 32, 3, padding=1, groups=32)
        other.weight.detach().fill_(0.25)
        self.capture(*self._projection(), nn.Softsign(), nn.Conv2d(32, 16, 1), nn.ReLU(),
                     nn.Conv2d(16, 32, 1), nn.SiLU(), other, nn.Softsign(),
                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 7))
        opts = DeploymentOptions(precision="int8", optimize="manual", q28=True,
                                 mixed_activations=True)
        report = plan_checkpoint(self.source, options=opts)
        routes = report["graph_optimizations"]
        self.assertEqual(len(routes["packed_silu"]), 1)
        offsets = routes["m7_projection_offsets_bytes"]
        self.assertEqual(len(offsets), 1)
        start = next(iter(offsets.values()))
        self.assertEqual(start % 4, 0)
        self.assertLessEqual(start + 16 * 32, report["memory"]["arena"]["capacity_bytes"])

    def test_silu_contraction_preserves_unread_input(self):
        from model_studio.analysis import load_session

        layer = nn.Conv2d(8, 8, 3, 2, 1, groups=8, bias=False)
        layer.weight.detach().fill_(0.25)
        self.capture(nn.Conv2d(1, 8, 1), nn.SiLU(), layer)
        args = {"precision": "int8", "optimize": "manual", "mixed_activations": True}
        folder = self.root / "contraction"
        info = convert_checkpoint(self.source, folder, **args)
        self.assertTrue(any(item["kind"] == "float_depth" for item in info["forward_overwrites"]))
        self.assertNotIn("silu_plane_readers", info["graph_optimizations"])
        spec = load_session(self.source).spec
        binary = native.ExportedModel(folder, spec, "int8")
        self.addCleanup(binary.close)
        reference = self._ordinary_encoding(spec, args)
        x = np.linspace(-8, 4, self.x.numel(), dtype=np.float32)
        self.assertEqual(binary.run(x, "run_quantized").tobytes(),
                         reference.run(x, "run_quantized").tobytes())

    def test_invalid_combinations(self):
        self.capture(nn.Conv2d(1, 1, 1), nn.SiLU())
        for bad in ({"precision": "fp32"}, {"precision": "int16"}, {"precision": "both"},
                    {"activation_policy": "static"}, {"fp32_depthwise": True},
                    {"projection_fusion": True}, {"mixed_activations": "true"}):
            opts = {"mixed_activations": True, **bad}
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.source, self.root / "bad", **opts)
            self.assertFalse((self.root / "bad/model.c").exists())


    def test_project_replay_comparison_and_budget(self):
        from model_converter import projects, workflow
        from model_converter.loaders import load_checkpoint
        from model_converter.schema import parse_spec

        self.capture(nn.Conv2d(1, 2, 1), nn.SiLU())
        state, meta, _ = load_checkpoint(self.source)
        spec = parse_spec(state, meta)
        args = {"precision": "int8", "mixed_activations": True, "optimize": "manual"}
        policy = DeploymentOptions(**args)
        report = workflow.compare(spec, policy)
        selected = next(r for r in report["candidates"] if r["candidate"] == "int8_mixed_activations")
        self.assertEqual(selected["int16_activation_count"], 1)

        target = self.root / "project"
        projects.create(target, state, spec, args)
        self.assertTrue(projects.read(target).policy.mixed_activations)
        result = projects.replay(target, self.root / "replay")
        self.assertTrue(result["graph_optimizations"]["int16_activation_nodes"])
        with self.assertRaises(ConversionError):
            convert_checkpoint(self.source, self.root / "short", **args,
                               flash_budget_bytes=result["parameter_bytes"] - 1)

        record = target / projects.FILENAME
        values = json.loads(record.read_bytes())
        del values["deployment"]["mixed_activations"]
        record.write_text(json.dumps(values), encoding="utf8")
        with self.assertRaises(ConversionError):
            projects.read(target)

        # Recreate a valid previous-format project with its own checksum.
        del values["sha256"]
        values["sha256"] = hashlib.sha256(projects._canonical(values)).hexdigest()
        record.write_text(json.dumps(values), encoding="utf8")
        self.assertFalse(projects.read(target).policy.mixed_activations)

    def test_bn_gain_and_no_extra_table_for_an_inactive_policy(self):
        conv = nn.Conv2d(1, 1, 1, bias=False)
        conv.weight.detach().fill_(2.0)
        bn = nn.BatchNorm2d(1, eps=0.0)
        bn.weight.detach().fill_(0.125)
        self.capture(nn.Conv2d(1, 1, 1), nn.SiLU(), conv, bn)
        report = self.plan()
        self.assertEqual(list(report["activation_gain_inf"].values()), [0.25])
        self.assertFalse(report["int16_activation_nodes"])
        high = self.root / "high"
        convert_checkpoint(self.source, high, precision="int8", optimize="manual",
                           mixed_activations=True)
        self.assertNotIn("code_sigmoid_tail", (high / "model.c").read_text(encoding="utf8"))
