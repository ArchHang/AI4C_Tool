"""Regression tests for user-facing deployment decisions."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from model_converter import (ConversionError, DeploymentOptions, DeviceBudget,
                             convert_checkpoint, plan_checkpoint)
from model_converter import acceptance, demos
from model_converter.model_types import ModelSpec
from model_studio import review


class ProductTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_preview_and_device_limits(self):
        demo = self.root / "example"
        with patch("shutil.which", return_value=None):
            result = demos.build("image", demo)
        self.assertEqual(result["status"], "preview")
        self.assertEqual(result["acceptance"]["host"], "not_run")
        self.assertEqual(result["acceptance"]["task"]["status"], "not_run")
        source = demo / "model.pth"

        def plan(**device):
            opts = DeploymentOptions(instances=2, device=DeviceBudget(**device))
            return plan_checkpoint(source, options=opts)

        measured = plan(device_ram_bytes=8192)
        sizes = measured["resources"]
        self.assertEqual(sizes["input_bytes"], 128)
        self.assertEqual(sizes["output_bytes"], 16)
        self.assertEqual(sizes["known_ram_bytes"], sizes["workspace_bytes"] + 144)
        self.assertEqual(sizes["firmware"], "not_linked")
        reused = plan(device_ram_bytes=8192, reserved_ram_bytes=144, stack_bytes=512,
                      reuse_input=True, reuse_output=True)
        self.assertEqual(reused["resources"]["known_ram_bytes"], sizes["known_ram_bytes"] + 512)
        self.assertEqual(reused["budget"]["ram_budget_bytes"], 8192 - 144 - 512)
        self.assertFalse(plan(device_ram_bytes=64)["fits_budget"])
        with self.assertRaises(ConversionError):
            plan(device_ram_bytes=1024, reserved_ram_bytes=127, reuse_input=True)
        with self.assertRaises(ConversionError):
            convert_checkpoint(source, self.root / "over", device=DeviceBudget(device_ram_bytes=1))
        self.assertFalse((self.root / "over").exists())

    def test_image_workspace_fits_but_device_overflows(self):
        from generate_example_models import generate_examples

        models = self.root / "models"
        generate_examples(models, image_graph=True)
        source = models / "image.pth"
        base = plan_checkpoint(source, options=DeploymentOptions(
            runtime_target="cortex-m4", ram_budget_bytes=16384, flash_budget_bytes=512))
        self.assertTrue(base["fits_budget"])
        self.assertGreater(base["resources"]["known_ram_bytes"], 16384)
        self.assertEqual(base["resources"]["input_bytes"], 4608)
        full = plan_checkpoint(source, options=DeploymentOptions(
            runtime_target="cortex-m4", device=DeviceBudget(device_ram_bytes=16384)))
        self.assertFalse(full["fits_budget"])
        self.assertEqual(full["resources"]["ram_shortfall_bytes"], full["resources"]["known_ram_bytes"] - 16384)

    def test_emitted_examples_and_wrong_order(self):
        for name in ("image", "sensor"):
            folder = self.root / name
            report = demos.build(name, folder)
            self.assertEqual(report["status"], "host_verified")
            c = folder / "c99"
            binary = folder / "example.exe"
            subprocess.run([shutil.which("gcc"), "-std=c99", "-pedantic-errors", "-O2",
                            "model.c", "example.c", "-lm", "-o", str(binary)],
                           check=True, cwd=c, timeout=60)
            out = subprocess.check_output([str(binary)], timeout=10)
            self.assertIn(b"ai_model_run_fp32", out)
            self.assertIn(b"ai_model_run_quantized", out)
            with self.assertRaises(acceptance.VerificationError) as error:
                convert_checkpoint(folder / "model.pth", folder / "blocked",
                                   verify_data=folder / "wrong_order.npz",
                                   verify_min_accuracy=0.9, verify_max_abs=0.1,
                                   io_contract=folder / "io.json")
            check = error.exception.acceptance
            self.assertEqual(check["numerical"]["reference"], "fp32_c")
            self.assertEqual(check["numerical"]["status"], "passed")
            self.assertEqual(check["task"]["status"], "failed")
            self.assertEqual(check["task"]["wrong_samples"][0]["index"], 0)
            self.assertFalse((folder / "blocked").exists())

    def test_contract_and_threshold_validation(self):
        spec = ModelSpec("graph", "test", dict(input_shape=[1, 3, 6, 6], num_classes=2), {}, {})
        io = dict(layout="NCHW", channels=["R", "G", "B"], mean=[0], std=[255],
                  labels=["a", "b"])
        self.assertEqual(acceptance.contract(spec, "stream", io)["state_reset"], "stream_start")
        for bad in (dict(layout="NHWC"), dict(std=[0]), dict(std=[float("nan")]),
                    dict(layout="NCT"), dict(labels=["a", "a"]), dict(state_reset="stream_start"),
                    dict(unused=True), dict(mean=[0, 1])):
            with self.assertRaises(ConversionError):
                acceptance.contract(spec, "once", io | bad)
        self.assertEqual(review.thresholds("", "0"), {"verify_min_accuracy": 0.0})
        for bad in ("nan", "1.1", "-1", "Inf"):
            with self.assertRaises(ValueError):
                review.thresholds("1", bad)
        measured = acceptance.review({"vs_fp32_c": {"max_abs": 0.0}}, {})
        self.assertEqual(measured["task"]["status"], "not_run")
        self.assertEqual(measured["numerical"]["status"], "measured")
        json.dumps(measured, allow_nan=False)
