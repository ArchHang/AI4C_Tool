"""Affine fusion contracts, compiler replay and rollback on an invalid device record."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_converter import algebra_search, api, graph_algebra, graph_ir, model_types, planning
from model_studio import analysis, services


_FAMILIES = frozenset({"linear", "pointwise", "batchnorm"})


class _Branch(nn.Module):
    def __init__(self, shared: bool):
        super().__init__()
        self.left = nn.Linear(8, 8)
        self.right = self.left if shared else nn.Linear(8, 8)
        self.end = nn.Linear(8, 8)
        self.shared = shared

    def forward(self, x):
        a = self.left(x)
        b = self.right(x)
        return self.end(a) + (b if self.shared else a + b)


class AlgebraTests(unittest.TestCase):
    """Exercise real capture, shape inference and execution on non-template graphs."""

    def setUp(self) -> None:
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.manual_seed(4191)

    def test_bias_and_axes(self) -> None:
        for rank in (1, 2):
            factory = nn.Conv1d if rank == 1 else nn.Conv2d
            norm = nn.BatchNorm1d if rank == 1 else nn.BatchNorm2d
            for bias in (True, False):
                x = torch.randn(1, 3, *([9] * rank))
                net = nn.Sequential(factory(3, 11, 3, 2, 2, dilation=2, bias=bias),
                                    norm(11), nn.Identity(), factory(11, 4, 1, bias=bias))
                net[1].running_mean.copy_(torch.randn(11))
                net[1].running_var.copy_(torch.rand(11))
                spec = graph_ir.parse_graph(*graph_ir.capture_graph(net.eval(), x))
                old = {key: a.copy() for key, a in spec.arrays.items()}
                result = graph_algebra.compose(spec, frozenset({"pointwise"}))
                self.assertEqual(len(result.spec.metadata["nodes"]), 1)
                node = result.spec.metadata["nodes"][0]
                params = {k: torch.from_numpy(result.spec.arrays[v])
                          for k, v in node["params"].items()}
                conv = F.conv1d if rank == 1 else F.conv2d
                torch.testing.assert_close(conv(x, **params, **node["attrs"]), net(x))
                for key, original in old.items():
                    np.testing.assert_array_equal(spec.arrays[key], original)

    def test_batched_linear_and_multi_step_composition(self) -> None:
        x = torch.randn(1, 3, 8)
        net = nn.Sequential(nn.Linear(8, 23), nn.Identity(), nn.Linear(23, 7), nn.Linear(7, 2))
        spec = graph_ir.parse_graph(*graph_ir.capture_graph(net.eval(), x))
        merged = graph_algebra.compose(spec, _FAMILIES)
        self.assertEqual(len(merged.changes), 2)
        self.assertEqual(merged.spec.metadata["output"], 0)
        params = {k: torch.from_numpy(merged.spec.arrays[v])
                  for k, v in merged.spec.metadata["nodes"][0]["params"].items()}
        torch.testing.assert_close(F.linear(x, **params), net(x))

    def test_fanout_and_shared_params(self) -> None:
        for shared, reason in ((True, "shared_parameter"), (False, "fanout")):
            spec = graph_ir.parse_graph(*graph_ir.capture_graph(
                _Branch(shared).eval(), torch.ones(1, 8)))
            result = graph_algebra.compose(spec, _FAMILIES)
            self.assertIs(result.spec, spec)
            self.assertEqual(result.skipped[0]["reason"], reason)

    def test_boundaries_and_negative_controls(self) -> None:
        cases = [
            (nn.Sequential(nn.Linear(8, 20), nn.SiLU(), nn.Linear(20, 4)), (1, 8)),
            (nn.Sequential(nn.Linear(8, 1), nn.Linear(1, 8)), (1, 8)),
            (nn.Sequential(nn.Linear(8, 3), nn.BatchNorm1d(3), nn.Linear(3, 2)), (1, 3, 8)),
            (nn.Sequential(nn.Conv2d(2, 7, 3), nn.Conv2d(7, 2, 1, stride=2)), (1, 2, 8, 8)),
            (nn.Sequential(nn.Conv1d(2, 8, 3), nn.Conv1d(8, 3, 1, padding=1)), (1, 2, 9)),
            (nn.Sequential(nn.Conv2d(2, 4, 3, groups=2), nn.Conv2d(4, 2, 1)), (1, 2, 7, 7)),
        ]
        for model, shape in cases:
            spec = graph_ir.parse_graph(*graph_ir.capture_graph(model.eval(), torch.ones(shape)))
            self.assertIs(graph_algebra.compose(spec, _FAMILIES).spec, spec)

    def test_overflow_rejected_before_conversion(self) -> None:
        net = nn.Sequential(nn.Linear(2, 8), nn.Linear(8, 2)).eval()
        spec = graph_ir.parse_graph(*graph_ir.capture_graph(net, torch.zeros(1, 2)))
        for value in spec.arrays.values():
            value.fill(1e32)
        rewritten = graph_algebra.compose(spec, _FAMILIES)
        self.assertIs(rewritten.spec, spec)
        self.assertEqual(rewritten.skipped[0]["reason"], "not_representable")

    def test_independent_guards(self) -> None:
        base = dict(relative_l2=0.1, relative_peak=0.1, decision_rate=0, task_loss=0.2)
        for key, high in (("relative_l2", 0.11), ("relative_peak", 0.15),
                          ("decision_rate", 0.02), ("task_loss", 0.21), ("lost_correct", 1)):
            self.assertEqual(algebra_search._veto(base, {**base, key: high}, True), key)
        self.assertIsNone(algebra_search._veto(base, base, True))

    def test_projection_fusion_before_budget_and_report(self) -> None:
        """Only explicit opt-in may replace the graph, even if its arrays do not fit."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            net = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 4))
            path = graph_ir.save_graph_checkpoint(net.eval(), torch.ones(1, 4), root / "net.pth")
            session = analysis.load_session(path)
            defaults = api.plan_checkpoint(path)
            options = planning.DeploymentOptions(projection_fusion=True)
            plan = api.plan_checkpoint(path, options=options)
            report = plan["memory"]["projection_fusion"]
            self.assertTrue(report["selected"])
            self.assertFalse(plan["calibration_required"])
            self.assertEqual(len(defaults["nodes"]), 2)
            self.assertEqual(len(plan["nodes"]), 1)
            ceiling = report["candidate"]["parameters"]
            self.assertLess(ceiling, report["original"]["parameters"])
            with self.assertRaises(model_types.ConversionError):
                api.convert_checkpoint(path, root / "blocked", flash_budget_bytes=ceiling)
            with self.assertRaises(model_types.ConversionError):
                api.convert_checkpoint(path, root / "short", flash_budget_bytes=ceiling - 1,
                                       projection_fusion=True)
            settings = dict(flash_budget_bytes=ceiling, projection_fusion=True)
            preview = analysis.analyze_session(session, **settings)
            result = services.export_session(session, root / "ok", **settings)
            manifest = result["manifest"]
            self.assertFalse(manifest["projection_fusion"]["original"]["fits"])
            self.assertEqual(manifest["projection_fusion"]["accuracy"], "unverified")
            self.assertEqual(manifest["acceptance"]["task"]["status"], "not_run")
            self.assertEqual(preview["summary"], result["analysis"]["summary"])
            self.assertEqual(len(session.spec.metadata["nodes"]), 2)
            for conflict in ({"precision": "fp32"}, {"activation_policy": "static"},
                             {"calibration_method": "algebra"}, {"projection_fusion": 1}):
                with self.subTest(conflict=conflict), self.assertRaises(model_types.ConversionError):
                    api.plan_checkpoint(path, options=planning.DeploymentOptions(
                        **{"projection_fusion": True, **conflict}))

    @unittest.skipUnless(shutil.which("gcc"), "C replay needs GCC")
    def test_projection_verifies_original_and_matches_stage_names(self) -> None:
        """Merging two adjacent layers changes the numbering of the remaining nodes."""
        from model_converter import diagnostics

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            net = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 4), nn.ReLU(), nn.Linear(4, 4))
            path = graph_ir.save_graph_checkpoint(net.eval(), torch.ones(1, 4), root / "net.pth")
            data = root / "inputs.npy"
            np.save(data, np.eye(4, dtype=np.float32))
            a = api.convert_checkpoint(path, root / "a", verify_data=data)
            b = api.convert_checkpoint(path, root / "b", verify_data=data, projection_fusion=True)
            self.assertEqual(b["projection_fusion"]["evidence"], "unlabelled")
            self.assertEqual(a["host_check"]["fp32_c"], b["host_check"]["fp32_c"])
            self.assertTrue(b["projection_fusion"]["selected"])
            report = diagnostics.diagnose(analysis.load_session(path).spec,
                                          planning.DeploymentOptions(projection_fusion=True),
                                          verify_data=data)
            self.assertEqual(report["layers"][-1]["name"], report["fp32_layers"][-1]["name"])
            self.assertEqual(report["layers"][-1]["error"], report["output_error"])


    @unittest.skipUnless(shutil.which("gcc"), "C replay needs GCC")
    def test_export_and_profile_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = nn.Sequential(nn.Linear(4, 16, bias=False), nn.Linear(16, 4, bias=False))
            with torch.no_grad():
                model[0].weight.copy_(torch.eye(4).repeat(4, 1))
                model[1].weight.copy_(torch.eye(4).repeat(1, 4) / 4)
            frames = np.eye(4, dtype=np.float32).repeat(8, 0)
            ck = graph_ir.save_graph_checkpoint(model.eval(), torch.ones(1, 4), root / "net.pth")
            session = analysis.load_session(ck)
            np.savez(root / "train.npz", inputs=frames, labels=frames.argmax(1))
            np.save(root / "verify.npy", frames[:4] * 2)
            cfg = dict(calibration_method="algebra", precision="int8", protect_decisions=True,
                       calibration_data=root / "train.npz", verify_data=root / "verify.npy")
            result = services.export_session(session, root / "kit", profile_candidates=True, **cfg)
            manifest = result["manifest"]
            self.assertEqual(manifest["graph_algebra"]["selected"], 1, manifest["graph_algebra"])
            self.assertEqual(len(manifest["nodes"]), 1)
            self.assertEqual(len(session.spec.metadata["nodes"]), 2)
            self.assertEqual(manifest["host_check"]["samples"], 4)
            with zipfile.ZipFile(root / "kit/benchmark.zip") as pack:
                sheet = json.loads(pack.read("profile.json"))
            sheet.update(device="synthetic", build="unit-test", clock_hz=1000)
            for row in sheet["measurements"]:
                row.update(image_bytes=20, stack_bytes=10, p95_cycles=100 + row["trial"])
            device = root / "measurements.json"
            device.write_text(json.dumps(sheet), encoding="utf-8")
            kept = api.convert_checkpoint(ck, root / "kept", device_profile=device, **cfg)
            self.assertEqual(kept["graph_algebra"]["selected"], 0)
            sheet["measurements"][1]["model_c_sha256"] = "0" * 64
            device.write_text(json.dumps(sheet), encoding="utf-8")
            with self.assertRaises(model_types.ConversionError):
                api.convert_checkpoint(ck, root / "reject", device_profile=device, **cfg)
            self.assertFalse((root / "reject").exists())
            # Mandatory integer rescaling cannot lose its only internal edge.
            pinned = api.convert_checkpoint(ck, root / "pinned", q28=True, **cfg)
            self.assertEqual(pinned["graph_algebra"]["selected"], 0)
            self.assertTrue(pinned["graph_algebra"]["algebra"]["excluded"])
            with self.assertRaises(model_types.ConversionError):
                api.plan_checkpoint(ck, options=planning.DeploymentOptions(
                    calibration_method="algebra", precision="both"))
