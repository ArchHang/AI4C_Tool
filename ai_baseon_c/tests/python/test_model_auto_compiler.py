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
        for goal in ("balanced", "speed", "ram", "flash"):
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
        manual = DeploymentOptions(optimize="manual")
        self.assertNotIn("optimization", plan_checkpoint(self.image, options=manual)["memory"])
        self.assertEqual(plan_checkpoint(self.image)["memory"]["optimization"]["goal"], "balanced")
        fixed = DeploymentOptions(optimize="ram", q28=True, depthwise_per_channel=False)
        plan = plan_checkpoint(self.image, options=fixed)
        self.assertTrue(all(o["q28"] for o in plan["memory"]["optimization"]["candidates"]))
        single = save_graph_checkpoint(nn.Sequential(nn.Linear(3, 2)).eval(),
                                       torch.ones(1, 3), self.root / "single.pth")
        report = plan_checkpoint(single, options=DeploymentOptions(optimize="ram"))
        self.assertNotIn("q28", report["memory"])
        self.assertEqual(report["memory"]["optimization"]["decision"], "no_integer_path")
        with self.assertRaises(ConversionError):
            plan_checkpoint(single, options=DeploymentOptions(q28=True))
        with self.assertRaises(ConversionError):
            plan_checkpoint(single, options=DeploymentOptions(adaptive_q28=True))
        invalid = (dict(optimize="faster"), dict(adaptive_q28=True, precision="fp32"),
                   dict(adaptive_q28=True, activation_policy="static", precision="int16"))
        for settings in invalid:
            with self.assertRaises(ConversionError):
                plan_checkpoint(self.image, options=DeploymentOptions(**settings))

    def test_transport_cut_keeps_other_integer_paths_when_rom_is_tight(self):
        model = nn.Sequential(nn.Conv1d(2, 12, 1), nn.ReLU(), nn.ZeroPad1d(1),
                              nn.Conv1d(12, 2, 3), nn.Conv1d(2, 1, 1)).eval()
        source = save_graph_checkpoint(model, torch.zeros(1, 2, 31), self.root / "pad.pth")
        options = DeploymentOptions(activation_policy="static")
        full = plan_checkpoint(source, options=options)
        self.assertEqual(len(full["memory"]["q28"]["scale_preserving_nodes"]), 1)
        limit = full["budget"]["parameter_bytes"] - 1
        limited = plan_checkpoint(source, options=replace(options, flash_budget_bytes=limit))
        self.assertTrue(limited["fits_budget"])
        self.assertEqual(limited["memory"]["optimization"]["decision"], "without_transport")
        self.assertFalse(limited["memory"]["q28"]["scale_preserving_nodes"])
        self.assertTrue(limited["memory"]["q28"]["paths"])

    def test_partial_integer_plan_keeps_independent_outputs(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(65438)
            net = nn.Sequential(nn.Conv1d(3, 6, 3, padding=1), nn.Tanh(),
                                nn.Conv1d(6, 6, 3, padding=1), nn.ReLU(), nn.Conv1d(6, 4, 1)).eval()
        source = save_graph_checkpoint(net, torch.zeros(1, 3, 64), self.root / "gate.pth")
        data = np.random.default_rng(139).normal(size=(12, 3, 64)).astype(np.float32)
        calib = self.root / "gate.npy"
        np.save(calib, data)
        for policy in ("dynamic", "static"):
            with self.subTest(policy=policy):
                options = DeploymentOptions(activation_policy=policy)
                total = plan_checkpoint(source, options=options)["budget"]["parameter_bytes"]
                limit = 314 if policy == "dynamic" else total - 1
                constrained = replace(options, flash_budget_bytes=limit)
                plan = plan_checkpoint(source, options=constrained)
                self.assertTrue(plan["fits_budget"])
                self.assertFalse(plan_checkpoint(source, options=replace(
                    constrained, q28=True))["fits_budget"])
                search = plan["memory"]["optimization"]
                self.assertEqual(search["decision"], "without_tables")
                self.assertEqual(list(search["projection_outputs"].values()),
                                 ["fp32", "q28", "fp32"])
                directory = self.root / ("gate_" + policy)
                args = dict(calibration_data=calib) if policy == "static" else {}
                result = convert_checkpoint(source, directory, flash_budget_bytes=limit,
                                            activation_policy=policy, **args)
                self.assertEqual(result["optimization"], search)
                self.assertLessEqual(result["parameter_bytes"], limit)
                lib = ExportedModel(directory, load_session(source).spec, "int8")
                try:
                    actual = lib.run(data[0], "run")
                    expected = net(torch.from_numpy(data[:1])).detach().numpy().ravel()
                    np.testing.assert_allclose(actual, expected, atol=0.04, rtol=0.03)
                finally:
                    lib.close()

    def test_mixed_and_integer_windows_match_scalar_at_padding_and_tails(self):
        for width in (4, 5, 7, 8, 9, 10):
            with self.subTest(width=width):
                first = nn.GELU() if width in (5, 8) else nn.ReLU()
                net = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), first,
                                    nn.Conv2d(6, 6, 3, padding=1, groups=6),
                                    nn.ReLU(), nn.Conv2d(6, 3, 1)).eval()
                path = self.root / f"window{width}"
                x = torch.zeros(1, 3, 5, width)
                source = save_graph_checkpoint(net, x, path.with_suffix(".pth"))
                report = convert_checkpoint(source, path)
                outputs = list(report["optimization"]["projection_outputs"].values())
                self.assertEqual(outputs[0], "fp32" if isinstance(first, nn.GELU) else "q28")
                code = (path / "model.c").read_text(encoding="utf-8")
                self.assertIn(f"#define GRAPH_PADDED_THREE {int(width <= 9)}", code)
                inputs = np.random.default_rng(width).normal(size=(3, x.numel())).astype(np.float32)
                inputs[0, :] = 0
                inputs[1, ::width] = -6
                inputs[1, width - 1::width] = 7
                results = []
                for flag in ("-DNN_FORCE_PORTABLE=1", "-DNN_GRAPH_PACKED_REFERENCE=1"):
                    lib = ExportedModel(path, load_session(source).spec, "int8", ("-O3", flag))
                    try:
                        results.append(np.stack([lib.run(frame, "run") for frame in inputs]))
                    finally:
                        lib.close()
                self.assertTrue(np.isfinite(results[0]).all())
                np.testing.assert_array_equal(results[0].view("u4"), results[1].view("u4"))

    def test_narrow_pooled_convolution_keeps_paired_rows(self):
        net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(8, 12, 3, padding=1), nn.ReLU(), nn.Flatten(),
                            nn.Linear(192, 24), nn.Tanh(), nn.Linear(24, 10)).eval()
        source = save_graph_checkpoint(net, torch.zeros(1, 1, 8, 8), self.root / "pool.pth")
        path = self.root / "pool"
        report = convert_checkpoint(source, path)
        self.assertEqual(report["optimization"]["decision"], "integer")
        code = (path / "model.c").read_text(encoding="utf-8")
        self.assertIn("#define GRAPH_PADDED_THREE 0", code)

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
            pinned = plan_checkpoint(file, options=replace(config, recurrent_block=1))
            self.assertEqual(pinned["options"]["recurrent_block"], 1)
            self.assertEqual(len(pinned["memory"]["optimization"]["candidates"]), 1)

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
        for name, options in (("manual", {"fraction_bits": 28}), ("auto", {}),
                              ("normalized", {"adaptive_q28": True})):
            folder = self.root / f"precision_{name}"
            manifest = convert_checkpoint(file, folder, activation_policy="static",
                                          calibration_data=calibration, q28=True, **options)
            if name != "manual":
                self.assertGreater(manifest["integer_rescale"]["fraction_bits"], 28)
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
        self.assertEqual(results[2], results[1])


if __name__ == "__main__":
    unittest.main()
