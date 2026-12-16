"""Deployment search, arena safety and fixed-point rounding at the generated C boundary."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from generate_example_models import generate_examples
from model_converter import (ConversionError, DeploymentOptions, convert_checkpoint,
                             plan_checkpoint, save_graph_checkpoint)
from model_converter.cli import main
from model_converter.graph_integer import _affine_precision
from model_converter.graph_memory import ArenaTrace, Scratch
from model_converter.quantization import INT8, INT16, quantize_rows
from model_studio.analysis import analyze_session, load_session
from model_studio.services import export_session
from test_model_converter import ExportedModel


class CompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name) / "models"
        generate_examples(cls.root, image_graph=True)
        cls.image = cls.root / "image.pth"

    def test_frontends_use_the_same_selected_layout(self):
        for goal in ("balanced", "ram", "flash"):
            with self.subTest(goal=goal):
                settings = dict(optimize=goal, weight_scaling="refine")
                plan = plan_checkpoint(self.image, options=DeploymentOptions(**settings))
                session = load_session(self.image)
                preview = analyze_session(session, **settings)
                export = export_session(session, self.root / goal, **settings)
                search = plan["memory"]["optimization"]
                for report in (preview["deployment"], export["manifest"],
                               export["analysis"]["deployment"]):
                    self.assertEqual(search, report["optimization"])
                    self.assertEqual(plan["memory"]["arena"], report["arena"])
                row = search["candidates"][search["selected"]]
                self.assertEqual(row["workspace_bytes"], plan["budget"]["workspace_bytes_aligned"])
                self.assertEqual(row["parameter_bytes"], export["manifest"]["parameter_bytes"])
                self.assertTrue(row["fits_budget"])
                if goal == "ram":
                    self.assertEqual(row["workspace_bytes"],
                                     min(item["workspace_bytes"] for item in search["candidates"]))
                if goal == "balanced":
                    self.assertTrue(row["q28"])

    def test_explicit_constraints_and_ineligible_graph(self):
        self.assertNotIn("optimization", plan_checkpoint(self.image)["memory"])
        fixed = DeploymentOptions(optimize="ram", q28=True, depthwise_per_channel=False)
        plan = plan_checkpoint(self.image, options=fixed)
        self.assertTrue(all(o["q28"] for o in plan["memory"]["optimization"]["candidates"]))
        single = save_graph_checkpoint(nn.Sequential(nn.Linear(3, 2)).eval(),
                                       torch.ones(1, 3), self.root / "single.pth")
        report = plan_checkpoint(single, options=DeploymentOptions(optimize="ram"))
        self.assertNotIn("q28", report["memory"])
        invalid = (dict(optimize="faster"), dict(adaptive_q28=True),
                   dict(adaptive_q28=True, activation_policy="static", precision="int16"))
        for settings in invalid:
            with self.assertRaises(ConversionError):
                plan_checkpoint(self.image, options=DeploymentOptions(**settings))

    def test_budget_boundaries_and_exit_code(self):
        options = DeploymentOptions(optimize="ram")
        minimum = plan_checkpoint(self.image, options=options)["budget"]
        ram, flash = minimum["workspace_bytes_aligned"], minimum["parameter_bytes"]
        for r, f in ((ram, flash), (ram - 1, flash), (ram, flash - 1)):
            args = [str(self.image), "--plan", "--optimize", "ram", "--ram-budget-bytes", str(r),
                    "--flash-budget-bytes", str(f)]
            with redirect_stdout(io.StringIO()) as stream:
                code = main(args)
            report = json.loads(stream.getvalue())
            fits = r == ram and f == flash
            self.assertEqual(report["fits_budget"], fits)
            self.assertEqual(code, 0 if fits else 3)
            if not fits:
                output = self.root / "unreachable"
                with self.assertRaises(ConversionError):
                    convert_checkpoint(self.image, output, optimize="ram",
                                       ram_budget_bytes=r, flash_budget_bytes=f)
                self.assertFalse(output.exists())

    def test_recurrent_projection_respects_budget(self):
        for kind in ("rnn", "lstm"):
            file = self.root / (kind + ".pth")
            config = DeploymentOptions(optimize="balanced")
            plan = plan_checkpoint(file, options=config)
            search = plan["memory"]["optimization"]
            self.assertEqual(search["candidates"][search["selected"]]["recurrent_block"], 2)
            ram = min(row["workspace_bytes"] for row in search["candidates"])
            tight = replace(config, ram_budget_bytes=ram)
            best = plan_checkpoint(file, options=tight)
            self.assertTrue(best["fits_budget"])
            self.assertEqual(best["options"]["recurrent_block"], 1)

    def test_arena_inclusive_reads_alias_and_transient_suffix(self):
        trace = ArenaTrace({0: 0, 1: 0, 2: 2}, {0: 1, 1: 2, 2: 3}, {0: 1, 1: 1, 2: 2},
                           {0: 4}, [Scratch("codes", 1, 2, 1)], {1: 1})
        slots = {0: 0, 1: 0, 2: 2}
        self.assertEqual(trace.verify(slots, 4)["peak_live_bytes"], 16)
        for invalid in ({**slots, 2: 0}, {**slots, 2: 1}, {**slots, 1: 1}):
            with self.assertRaises(ConversionError):
                trace.verify(invalid, 4)
        with self.assertRaises(ConversionError):
            trace.verify(slots, 3)
        conflict = replace(trace, requests=[Scratch("pack", 0, 0, 4, True)],
                           scratch={(0, "pack"): 3})
        with self.assertRaises(ConversionError):
            conflict.verify(slots, 4)

    def test_refinement_never_increases_row_mse(self):
        w = np.random.default_rng(71).normal(size=(40, 131)).astype(np.float32)
        w[0] = 0
        w[1] *= 1e-30
        w[2] *= 1e25
        for fmt in (INT8, INT16):
            def errors(policy):
                q, scale, sums, stats = quantize_rows(w, policy, mse_steps=7, numeric=fmt)
                np.testing.assert_array_equal(q.sum(axis=1), sums)
                delta = q.astype(np.float64) * scale[:, None] - w
                return np.mean(delta ** 2, axis=1), stats

            grid, _ = errors("mse")
            refined, stats = errors("refine")
            self.assertTrue(np.all(refined <= grid))
            self.assertGreater(stats["refined_rows"], 0)
            self.assertEqual(stats["refined_rows"], int(np.sum(refined < grid)))

    def test_coefficient_bound_includes_bias_and_skip(self):
        self.assertEqual(_affine_precision(np.array([[1, 0]], np.int64), 1, 0), 48)
        for b, skip in ((5 * 10**18, 0), (0, 4 * 10**16)):
            self.assertEqual(_affine_precision(np.array([[1, b]], np.int64), 1, skip), 28)

    def test_small_gain_at_integer_rounding_boundary_in_c(self):
        # The inner real output code equals the mean of 2048 input codes.
        n = 2048
        net = nn.Sequential(nn.Linear(n, 1, False), nn.Linear(1, 1, False)).eval()
        for weight in net.parameters():
            nn.init.ones_(weight)
        file = save_graph_checkpoint(net, torch.ones(1, n), self.root / "near_tie.pth")
        calibration = self.root / "ones.npy"
        np.save(calibration, np.ones((1, n), np.float32))
        results = []
        for adaptive in (False, True):
            folder = self.root / f"precision_{adaptive}"
            manifest = convert_checkpoint(file, folder, activation_policy="static",
                                          calibration_data=calibration, q28=True,
                                          adaptive_q28=adaptive)
            if adaptive:
                self.assertGreater(manifest["q28"]["affine_fraction_bits"], 28)
                self.assertEqual(previous["parameter_bytes"], manifest["parameter_bytes"])
                self.assertEqual(previous["workspace_members"], manifest["workspace_members"])
            previous = manifest
            model = ExportedModel(folder, load_session(file).spec)
            try:
                scores = []
                for count in (1023, 1024, 1025):
                    data = np.full(n, 100, np.float32)
                    data[:count] += 1
                    for sign in (1, -1):
                        y = model.run(data * sign / 127, "run_quantized")
                        scores.append(round(float(y[0]) * 127 / n))
                results.append(scores)
            finally:
                model.close()
        self.assertEqual(results[0], [100, -100] * 3)
        self.assertEqual(results[1], [100, -100, 100, -100, 101, -101])


if __name__ == "__main__":
    unittest.main()
