"""End-to-end, offline regressions for deployment projects and host reports."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from model_converter import demos, host_check, projects, workflow
from model_converter.deployment import DeploymentOptions, plan_deployment
from model_converter.device import DeviceBudget
from model_converter.emitter import emit_deployment
from model_converter.graph_ir import save_graph_checkpoint
from model_converter.loaders import load_checkpoint
from model_converter.model_types import ConversionError
from model_converter.schema import parse_spec


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        demo = self.root / "demo"
        with patch("model_converter.demos.shutil.which", return_value=None):
            demos.build("image", demo)
        self.state, meta, _ = load_checkpoint(demo / "model.pth")
        self.spec = parse_spec(self.state, meta)
        self.data = demo / "samples.npz"
        self.settings = dict(precision="int8", prefix="portable_image", bundle_runtime=True,
                             input_zero_point=8, runtime_target="portable",
                             device=DeviceBudget(device_ram_bytes=8192, stack_bytes=512),
                             io_contract=demo / "io.json")

    def save(self, **settings):
        return projects.create(self.root / "original", self.state, self.spec, {**self.settings, **settings})

    def test_relocated_snapshot_replays_after_originals_disappear(self):
        project = self.save(verify_data=self.data, verify_min_accuracy=1.0, verify_max_abs=0.01)
        moved = self.root / "portable folder"
        project.root.rename(moved)
        self.data.rename(self.root / "relocated.npz")
        config = moved / projects.FILENAME
        self.assertNotIn(self.root.name, config.read_text(encoding="utf-8"))
        self.assertEqual(projects.read(config).policy.device.stack_bytes, 512)
        actual = projects.replay(config, self.root / "output")
        self.assertEqual(actual["project_sha256"], project.fingerprint)
        self.assertEqual(actual["acceptance"]["task"]["status"], "passed")
        self.assertEqual(actual["acceptance"]["samples"], 4)
        self.assertEqual(actual["io_contract"]["layout"], "NCHW")
        # Graph kernels are compiled into model.c. The generated example must
        # accompany the self-contained graph when bundling is enabled.
        self.assertTrue((self.root / "output/example.c").is_file())
        self.assertIn("portable_image_run_quantized", (self.root / "output/model.h").read_text(encoding="utf-8"))
        (moved / "verification.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ConversionError, "changed"):
            projects.replay(config, self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())

    def test_configuration_hash_and_fixed_filenames(self):
        project = self.save(verify_data=self.data)
        path = project.root / projects.FILENAME
        config = json.loads(path.read_text(encoding="utf-8"))
        config["deployment"]["prefix"] = "changed"
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ConversionError, "configuration changed"):
            projects.read(path)
        config.pop("sha256")
        config["assets"]["verify_data"]["name"] = "../demo/samples.npz"
        config["sha256"] = hashlib.sha256(projects._canonical(config)).hexdigest()
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ConversionError, "sibling"):
            projects.read(path)

    def test_identical_calibration_and_verification_copies_rejected(self):
        duplicate = self.root / "calibration.npz"
        shutil.copyfile(self.data, duplicate)
        with self.assertRaisesRegex(ConversionError, "independent"):
            self.save(activation_policy="static", calibration_data=duplicate, verify_data=self.data)
        self.assertFalse((self.root / "original").exists())

    def test_estimates_only_and_constraint_filtering(self):
        with patch("model_converter.host_check._run", side_effect=AssertionError):
            report = workflow.compare(self.spec, DeploymentOptions())
            self.assertEqual(len(report["candidates"]), 3)
            self.assertEqual(report["frontier"]["scope"], "resources_only")
            for row in report["candidates"]:
                self.assertNotIn("acceptance", row)
                self.assertNotIn("host_latency", row)
            tight = workflow.compare(self.spec, DeploymentOptions(device=DeviceBudget(device_ram_bytes=1)))
            self.assertEqual(tight["frontier"]["candidates"], [])
            self.assertEqual({r["status"] for r in tight["candidates"]}, {"over_budget"})
            with self.assertRaises(ConversionError):
                workflow.compare(self.spec, DeploymentOptions(), verify_min_accuracy=0.8)
            with self.assertRaises(ConversionError):
                workflow.experiment("--diagnose", self.spec, {})

    def test_calibrated_comparison_and_failed_acceptance(self):
        calibration = self.root / "calibration.npy"
        with np.load(self.data) as data:
            np.save(calibration, data["inputs"] * 1.1)
        report = workflow.compare(self.spec, DeploymentOptions(), verify_data=self.data,
                                  calibration_data=calibration, verify_min_accuracy=1.0)
        self.assertEqual(report["frontier"]["scope"], "host")
        self.assertIn("accuracy", report["frontier"]["metrics"])
        self.assertEqual(len(report["candidates"]), 4)
        self.assertEqual(report["target_performance"], "not_measured")
        for row in report["candidates"]:
            self.assertEqual(row["status"], "measured", row.get("reason"))
            self.assertEqual(row["acceptance"]["task"]["accuracy"], 1.0)
            self.assertEqual(row["host_latency"]["rounds"], 7)
        rejected = workflow.compare(self.spec, DeploymentOptions(), verify_min_accuracy=1.0,
                                    verify_data=self.data.with_name("wrong_order.npz"))
        self.assertEqual({r["status"] for r in rejected["candidates"]}, {"rejected"})
        self.assertFalse(rejected["frontier"]["candidates"])

    def test_graph_objects_are_local_and_keyed_by_code_header_and_flags(self):
        folder = self.root / "private"
        folder.mkdir()
        source = folder / "model.c"
        header = folder / "model.h"
        source.write_bytes(b"source")
        header.write_bytes(b"header")

        def compile_object(args, _work):
            Path(args[-1]).write_bytes(b"compiled")

        def build(flag="-O3"):
            return host_check._graph_object(["gcc", flag], folder, self.root)

        self.assertEqual(build(), source)
        with patch.object(host_check, "_command", side_effect=compile_object) as compiler:
            with host_check.reuse_graph_objects():
                first = build()
                self.assertEqual(build(), first)
                header.write_bytes(b"different header")
                second = build()
                source.write_bytes(b"source with probes")
                third = build()
                fourth = build("-O2")
                self.assertEqual(len({first, second, third, fourth}), 4)
                self.assertEqual(compiler.call_count, 4)
            self.assertFalse(first.exists())
            self.assertEqual(build(), source)
            with host_check.reuse_graph_objects():
                compiler.side_effect = ConversionError("failed build")
                with self.assertRaises(ConversionError):
                    build()
                compiler.side_effect = compile_object
                self.assertTrue(build().is_file())

    def test_probes_leave_normal_export_identical(self):
        settings = dict(precision="int8", runtime_target="portable")
        plan = plan_deployment(self.spec, DeploymentOptions(**settings))
        before, after = self.root / "before", self.root / "after"
        emit_deployment(plan, before)
        report = workflow.experiment("--diagnose", self.spec, dict(**settings, verify_data=self.data))
        emit_deployment(plan, after)
        self.assertEqual(report["samples"], 4)
        self.assertEqual(report["output_error"]["max_abs"], 0.0)
        self.assertEqual(report["layers"][-1]["error"], report["output_error"])
        self.assertEqual(report["latency"]["rounds"], 7)
        for name in ("model.c", "model.h"):
            content = (after / name).read_bytes()
            self.assertNotIn(b"ai4c_probe", content)
            self.assertEqual(content, (before / name).read_bytes())
        json.dumps(report, allow_nan=False)

    def test_depthwise_codes_and_static_fusion_agree_with_export(self):
        """Compare actual generated C across different arena reuse policies."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(924)
            model = nn.Sequential(
                nn.Conv2d(3, 8, 1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1, groups=8),
                nn.ReLU(), nn.Conv2d(8, 4, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3))
        checkpoint = self.root / "conv.pth"
        save_graph_checkpoint(model.eval(), torch.zeros(1, 3, 8, 8), checkpoint)
        state, meta, _ = load_checkpoint(checkpoint)
        spec = parse_spec(state, meta)
        data, cal = self.root / "frames.npy", self.root / "calibration.npy"
        rng = np.random.default_rng(625)
        np.save(data, rng.integers(0, 256, (8, 3, 8, 8), dtype=np.uint8))
        np.save(cal, rng.uniform(-0.6, 0.6, (16, 3, 8, 8)).astype(np.float32))
        reports = {}
        for policy in ("dynamic", "static"):
            settings = dict(precision="int8", runtime_target="portable", input_zero_point=135,
                            activation_policy=policy)
            inputs = dict(verify_data=data)
            if policy == "static":
                inputs["calibration_data"] = cal
            reports[policy] = workflow.experiment("--diagnose", spec, {**settings, **inputs})
            plan = plan_deployment(spec, DeploymentOptions(**settings))
            manifest = emit_deployment(plan, self.root / policy, **inputs)
            self.assertEqual(manifest["acceptance"]["numerical"]["max_abs"],
                             reports[policy]["output_error"]["max_abs"])
            self.assertTrue(all("error" in row for row in reports[policy]["layers"]
                                if row["storage"] != "timing_only"))
        self.assertEqual(reports["dynamic"]["layers"][0]["scale_count"], 8)

    def test_quantization_deltas_can_affect_selection_without_task_labels(self):
        def row(name, size, error):
            return dict(candidate=name, status="measured",
                        resources=dict(known_ram_bytes=size, parameter_bytes=size),
                        evidence=dict(independent_reference=False),
                        acceptance=dict(numerical=dict(reference=None if error is None else "fp32_c",
                                                       max_abs=error),
                                        task=dict(accuracy=None, rmse=None)))

        result = workflow._frontier([row("fp32", 100, None), row("int16", 80, 0.01),
                                    row("int8_dynamic", 40, 0.1), row("int8_static", 60, 0.2)], True)
        self.assertIn("max_abs_vs_fp32_c", result["metrics"])
        self.assertEqual(result["candidates"], ["fp32", "int16", "int8_dynamic"])


if __name__ == "__main__":
    unittest.main()
