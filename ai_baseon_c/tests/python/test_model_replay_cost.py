"""Offline profiling, guarded replay and exact C99 export regressions."""

import io
import json
import shutil
import struct
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from model_converter import (
    ConversionError,
    cli,
    convert_checkpoint,
    graph_bounds,
    projects,
    replay_profile,
    save_graph_checkpoint,
)
from model_converter.loaders import load_checkpoint
from model_converter.schema import parse_spec
from test_model_converter import ExportedModel
from torch import nn


def measurement(backend: int = 2, large: tuple[int, ...] = (4000, 2000, 2000, 4000),
                *, version: int = 1) -> bytes:
    """Pack synthetic ticks independently of the production encoder and decoder."""
    arms = [(500, 850, 850, 500), large, (3800, 3700, 3700, 3800)]
    repeats = [5, 5, 5]
    if version == 2:
        arms.append((2000, 1500, 1500, 2000))
        repeats = [3, 5, 4, 3]
    ticks = [v for shape, count in zip(arms, repeats) for v in shape for _ in range(count)]
    raw = struct.pack("<63I", 0x41494352, version, backend, *ticks)
    checksum = 2166136261
    for byte in raw:
        checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
    return raw + struct.pack("<I", checksum)


class ReplayCostTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = self.root / "device.bin"
        self.profile.write_bytes(measurement())

    def graph(self, side: int = 24, stride: int = 1) -> Path:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(35)
            net = nn.Sequential(nn.Conv2d(3, 20, 1), nn.ReLU(),
                                nn.Conv2d(20, 20, 3, stride=stride, padding=1, groups=20),
                                nn.ReLU(), nn.Conv2d(20, 4, 1), nn.AdaptiveAvgPool2d(1),
                                nn.Flatten()).eval()
            return save_graph_checkpoint(net, torch.randn(1, 3, side, side), self.root / "fixture.pth")

    def test_noise_small_working_sets_and_unknown_targets_keep_the_buffer(self) -> None:
        profile = replay_profile.decode(measurement().hex())
        self.assertEqual(profile.predict(1, 69120, 13824)["decision"], "replay")
        self.assertEqual(profile.predict(1, 11520, 2304)["decision"], "retain")
        self.assertEqual(profile.predict(2, 55296, 6912)["decision"], "retain")
        for data in (measurement(0), measurement(large=(5000, 1000, 3000, 2000))):
            profile = replay_profile.decode(data.hex())
            self.assertEqual(profile.predict(1, 69120, 13824)["decision"], "retain")

    def test_invalid_record_and_mismatched_backend_fail_before_publication(self) -> None:
        valid = measurement()
        for data in (valid[:-1], valid + b"x", valid[1:] + b"x", measurement(3),
                     measurement(large=(0, 1, 2, 3)), bytes(256)):
            self.profile.write_bytes(data)
            with self.assertRaises(ConversionError):
                replay_profile.load_record(self.profile)
        self.profile.write_bytes(valid)
        graph = self.graph()
        for precision, target, goal in (("fp32", "auto", "manual"), ("int8", "portable", "manual"),
                                        ("int8", "auto", "flash")):
            with self.subTest(precision=precision, target=target, goal=goal), self.assertRaises(ConversionError):
                convert_checkpoint(graph, self.root / "bad", q28=True, replay_profile=self.profile,
                                   precision=precision, runtime_target=target, optimize=goal)
            self.assertFalse((self.root / "bad").exists())

    def test_middle_probe_preserves_strided_samples_and_rejects_bad_records(self) -> None:
        # Modest savings at the large anchor alone do not justify a second pass.
        large = (4000, 3000, 3000, 4000)
        old = replay_profile.decode(measurement(large=large).hex())
        record = measurement(large=large, version=2)
        new = replay_profile.decode(record.hex())
        self.assertEqual((old.version, new.version), (1, 2))
        self.assertEqual(new.anchors[:3], old.anchors)
        self.assertEqual(new.anchors[3].retain, 2000 / 6480)
        self.assertEqual(old.predict(1, 32400, 6480)["decision"], "retain")
        self.assertEqual(new.predict(1, 32400, 6480)["decision"], "replay")
        self.assertEqual(new.predict(1, 11520, 2304)["decision"], "retain")
        self.assertEqual(new.predict(2, 55296, 6912), old.predict(2, 55296, 6912))
        for data in (measurement(version=3), record[:-1], record[:213] + b"!" + record[214:]):
            with self.assertRaises(ConversionError):
                replay_profile.decode(data.hex())

    def test_complete_replay_reclaims_storage_without_changing_any_score(self) -> None:
        graph = self.graph(19)
        state, meta, _ = load_checkpoint(graph)
        spec = parse_spec(state, meta)
        x = np.random.default_rng(13).normal(size=(6, 3, 19, 19)).astype(np.float32)
        x[0].fill(0)
        x[1] *= 1024
        x[2] /= 1024
        outputs, manifests = [], []
        for version in (1, 2):
            self.profile.write_bytes(measurement(version=version))
            directory = self.root / str(version)
            manifests.append(convert_checkpoint(graph, directory, q28=True, ram_budget_bytes=700000,
                                                replay_profile=self.profile, instances=2))
            runner = ExportedModel(directory, spec, "int8")
            try:
                outputs.append([runner.run(row, "run_quantized").tobytes() for row in x])
            finally:
                runner.close()
        old, new = manifests
        self.assertGreater(old["head_gap_bytes"], 0)
        self.assertNotIn("head_gap_bytes", new)
        self.assertNotIn("arena + -", (directory / "model.c").read_text(encoding="utf-8"))
        self.assertEqual(*outputs)
        self.assertEqual(old["parameter_bytes"], new["parameter_bytes"])
        self.assertEqual(old["replay_cost"]["record_version"], 1)
        self.assertEqual(new["replay_cost"]["record_version"], 2)
        self.assertNotIn("reclaimed_bytes", old["replay_cost"])
        size = new["workspace_bytes_lower_bound"]
        self.assertGreaterEqual(new["replay_cost"]["reclaimed_bytes"],
                                0.05 * new["replay_cost"]["prior_workspace_bytes"])
        self.assertEqual(new["replay_cost"]["prior_workspace_bytes"] - size,
                         new["replay_cost"]["reclaimed_bytes"])
        self.assertEqual(new["q28"]["planning"]["workspace_bytes"], size)
        choice = new["optimization"]
        chosen = choice["candidates"][choice["selected"]]
        self.assertEqual(chosen["workspace_bytes"], size)
        self.assertEqual(chosen["ram_required_bytes"], 2 * size)
        self.assertEqual(chosen["ram_required_bytes"], new["deployment_budget"]["ram_required_bytes"])
        self.assertEqual(chosen["replay_macs"], 19 * 19 * 20 * 9)

    def test_partial_live_input_overlap_blocks_even_strong_timing_evidence(self) -> None:
        # The matched 52x52 graph places 13,520 output bytes only 8,112 bytes below the input.
        graph = self.graph(52, 2)
        result = convert_checkpoint(graph, self.root / "guard", q28=True, optimize="manual",
                                    ram_budget_bytes=700000, replay_profile=self.profile)
        item, = result["replay_cost"]["layers"].values()
        self.assertEqual(item.get("reason"), "live_input_overlap")

    def test_command_plan_and_project_preserve_the_same_observation(self) -> None:
        graph = self.graph()
        command = [str(graph), "--integer-rescale", "--optimize", "manual", "--replay-profile", str(self.profile)]
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(cli.main(command + ["--plan"]), 0)
        record = json.loads(buffer.getvalue())
        self.assertIn("replay_cost", json.dumps(record))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["--save-project", *command, "--output-dir", str(self.root / "project")]), 0)
        self.profile.unlink()
        project = projects.read(self.root / "project")
        self.assertEqual(project.policy.replay_profile, measurement().hex())
        projects.replay(self.root / "project", self.root / "reopened")
        saved = json.loads((self.root / "reopened/manifest.json").read_bytes())
        self.assertIn("replay_cost", saved)

    def test_profiled_export_is_bit_exact_and_keeps_the_workspace(self) -> None:
        graph = self.graph()
        state, meta, _ = load_checkpoint(graph)
        spec = parse_spec(state, meta)
        inputs = np.random.default_rng(782).normal(size=(5, 3, 24, 24)).astype(np.float32)
        inputs[0].fill(0)
        inputs[1] *= 1024
        results = []
        for name, profile in (("base", None), ("auto", self.profile)):
            path = self.root / name
            manifest = convert_checkpoint(graph, path, q28=True, optimize="manual", ram_budget_bytes=700000,
                                          replay_profile=profile)
            runner = ExportedModel(path, spec, "int8")
            try:
                outputs = np.stack([runner.run(x, "run_quantized") for x in inputs])
            finally:
                runner.close()
            self.assertTrue(np.isfinite(outputs).all())
            results.append((manifest["workspace_members"], manifest["parameter_bytes"], outputs.tobytes()))
            if profile:
                item, = manifest["replay_cost"]["layers"].values()
                self.assertEqual(item["decision"], "replay")
            else:
                self.assertNotIn("replay_cost", manifest)
        self.assertEqual(results[0], results[1])

    def test_private_replay_keeps_the_single_pass_kernel_and_handles_bn(self) -> None:
        normalization = nn.BatchNorm2d(28)
        net = nn.Sequential(nn.Conv2d(1, 28, 1), nn.ReLU(),
                            nn.Conv2d(28, 28, 3, padding=1, groups=28),
                            normalization, nn.ReLU(), nn.Conv2d(28, 8, 1),
                            nn.ReLU(), nn.AvgPool2d(6), nn.Flatten(), nn.Linear(128, 10)).eval()
        with torch.no_grad():
            normalization.weight[::2].neg_()
        graph = save_graph_checkpoint(net, torch.zeros(1, 1, 24, 24), self.root / "bn.pth")
        state, meta, _ = load_checkpoint(graph)
        spec = parse_spec(state, meta)
        inputs = np.random.default_rng(17).normal(size=(4, 1, 24, 24)).astype(np.float32)
        inputs[0].fill(0)
        outputs = []
        for v, file in (("base", None), ("profiled", self.profile)):
            path = self.root / v
            manifest = convert_checkpoint(graph, path, q28=True, ram_budget_bytes=700000, replay_profile=file)
            code = (path / "model.c").read_text(encoding="utf8")
            self.assertIn("#define GRAPH_Q28_REPLAY 0", code)
            if file is not None:
                self.assertEqual(manifest["replay_cost"]["private_layers"], [2])
                self.assertIn("graph_q28_depth_replay(", code)
                choice = manifest["optimization"]
                self.assertEqual(choice["candidates"][choice["selected"]]["replay_macs"], 28 * 24 * 24 * 9)
            else:
                self.assertNotIn("graph_q28_depth_replay(", code)
            runner = ExportedModel(path, spec, "int8")
            try:
                outputs.append([runner.run(row, "run_quantized").tobytes() for row in inputs])
            finally:
                runner.close()
        self.assertEqual(*outputs)

    def test_peak_limits_cover_all_vertices_and_exclude_wide_weights(self) -> None:
        rows = np.random.default_rng(372).integers(-127, 128, size=(64, 1, 3, 3), dtype=np.int8)
        rows[:3] = np.array([0, 127, -127], dtype=np.int8)[:, None, None, None]
        bits = (np.arange(512)[:, None] >> np.arange(9)) & 1
        dots = rows.reshape(-1, 9) @ (bits * 127).T
        endpoints = graph_bounds.depthwise_endpoints(rows).astype(np.int32) * 127
        np.testing.assert_array_equal(endpoints[:, 0], dots.min(axis=1))
        np.testing.assert_array_equal(endpoints[:, 1], dots.max(axis=1))
        rows[-1, 0, 0, 0] = -128
        for bad in (rows, rows[:, :, :2], rows[:0], rows.astype(np.float32)):
            with self.assertRaises(ConversionError):
                graph_bounds.depthwise_endpoints(bad)

    def test_peak_search_uses_final_weights_and_preserves_the_full_vector(self) -> None:
        # An odd rectangular plane exercises byte-aligned compression. The last
        # channel wins inside the scratch region, with a negative BN slope.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(731)
            norm = nn.BatchNorm2d(28)
            net = nn.Sequential(nn.Conv2d(1, 28, 1), nn.ReLU(),
                                nn.Conv2d(28, 28, 3, padding=1, groups=28), norm,
                                nn.ReLU(), nn.Conv2d(28, 8, 1), nn.ReLU(),
                                nn.AvgPool2d(6), nn.Flatten(), nn.Linear(96, 10)).eval()
            with torch.no_grad():
                norm.weight[1::2].neg_()
                norm.bias[-1] = 8
            graph = save_graph_checkpoint(net, torch.zeros(1, 1, 25, 23), self.root / "odd.pth")
        spec = parse_spec(*load_checkpoint(graph)[:2])
        self.profile.write_bytes(measurement(version=2))
        inputs = np.random.default_rng(321).normal(size=(16, 1, 25, 23)).astype(np.float32)
        inputs[0].fill(0)
        inputs[1] *= 2**12
        inputs[2] *= 2**-14
        results = []
        for tag, flash in (("free", None), ("limited", 500000)):
            path = self.root / tag
            manifest = convert_checkpoint(graph, path, q28=True, ram_budget_bytes=700000,
                                          optimize="manual", replay_profile=self.profile, peak_policy="certified",
                                          flash_budget_bytes=flash)
            cost = manifest["replay_cost"]
            code = (path / "model.c").read_text(encoding="utf8")
            if flash is None:
                self.assertEqual(cost["peak_layers"], [2])
                self.assertEqual(cost["bound_table_bytes"], 112)
                self.assertIn("graph_q28_depth_peak(", code)
                self.assertNotIn("graph_q28_depth_replay(", code)
                layer, = [r for r in manifest["q28"]["dynamic_buffers"].values() if "peak_search" in r]
                self.assertEqual(layer["peak_search"]["borrowed_output_bytes"], 4 * 25 * 23)
                self.assertEqual(layer["extra_macs"], 27 * 25 * 23 * 9)
            else:
                self.assertNotIn("peak_layers", cost)
                self.assertNotIn("graph_q28_depth_peak(", code)
            runner = ExportedModel(path, spec, "int8")
            try:
                results.append([runner.run(row, "run_quantized").tobytes() for row in inputs])
            finally:
                runner.close()
        self.assertEqual(*results)

    @unittest.skipUnless(shutil.which("gcc"), "host C compiler not installed")
    def test_suffix_replay_respects_scale_sign_layout_and_device(self) -> None:
        # Odd planes exercise unaligned scratch. A negative BN can reverse
        # the endpoint ordering, and an outlying last channel can win late.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(810)
            point = nn.Sequential(
                nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 20, 1), nn.ReLU(),
                nn.Conv2d(20, 20, 3, padding=1, groups=20), nn.ReLU(),
                nn.Conv2d(20, 8, 1), nn.BatchNorm2d(8), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 7))
            pool = nn.Sequential(
                nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(12, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
                nn.MaxPool2d(2), nn.Flatten(), nn.Linear(24 * 7 * 6, 7))
        fixtures = [(point, 24, 21, 20244, 6, "plane_bound"),
                    (point, 23, 21, 19404, 6, None),
                    (pool, 30, 26, 3600, 3, "positive_window")]
        for net, height, width, cap, index, expected in fixtures:
            with torch.no_grad():
                bn = net[index + 1]
                bn.weight[::2].fill_(-1)
                bn.weight[1] = 0
                bn.bias[-1] = 1
            rng = np.random.default_rng(983)
            x = rng.normal(size=(10, 1, height, width)).astype("f")
            x[0].fill(0)
            x[1] *= 1024
            x[2] *= 2**-14
            path = save_graph_checkpoint(net.eval(), torch.from_numpy(x[:1]),
                                         self.root / f"{index}_{height}.pth")
            spec = parse_spec(*load_checkpoint(path)[:2])
            reference = None
            for backend, flash, version in [(2, 500000, 2), (2, None, 2), (1, None, 2),
                                            (0, None, 2), (2, None, 1)]:
                self.profile.write_bytes(measurement(backend, version=version))
                target = self.root / f"run{height}_{index}_{backend}_{flash}_{version}"
                meta = convert_checkpoint(path, target, q28=True, optimize="manual",
                                          replay_profile=self.profile, input_scale=1 / 16, peak_policy="certified",
                                          ram_budget_bytes=cap, flash_budget_bytes=flash)
                self.assertLessEqual(meta["workspace_bytes_lower_bound"], cap)
                if flash or not backend or version == 1 or (backend == 2 and not expected):
                    self.assertNotIn("suffix_layers", meta["replay_cost"])
                else:
                    self.assertEqual(meta["replay_cost"]["suffix_layers"], [index])
                    row = next(v for v in meta["q28"]["dynamic_buffers"].values()
                               if "suffix_schedule" in v)["suffix_schedule"]
                    method = "repack" if backend == 1 and net is point else expected
                    self.assertEqual(row["method"], method)
                    self.assertEqual(row["additional_workspace_bytes"], 0)
                runner = ExportedModel(target, spec, "int8", extra_flags=("-fno-fast-math",))
                try:
                    scores = [runner.run(frame, "run_quantized").tobytes() for frame in x]
                finally:
                    runner.close()
                if reference is None:
                    reference = scores
                self.assertEqual(reference, scores)

            for policy in ("full", "certified", "predict"):
                target = self.root / f"{policy}_{height}"
                meta = convert_checkpoint(path, target, q28=True, optimize="manual",
                                          input_scale=1 / 16, ram_budget_bytes=cap,
                                          **({} if policy == "full" else {"peak_policy": policy}))
                self.assertEqual(meta["peak_policy"], policy)
                self.assertEqual(meta["peak_search"]["history_bytes"], 0)
                predicted = policy == "predict" and net is point
                self.assertEqual(meta["peak_search"]["predicted_layers"], [index] if predicted else [])
                self.assertEqual(meta["peak_search"]["certified_layers"],
                                 [index] if policy == "certified" and expected else [])
                if predicted:
                    buffer = meta["q28"]["dynamic_buffers"][meta["nodes"][index]["name"]]
                    self.assertEqual(buffer["suffix_schedule"]["max_retry_passes"], 1)
                    self.assertEqual(buffer["extra_macs"], height * width * 20 * 8)
                runner = ExportedModel(target, spec, "int8", extra_flags=("-fno-fast-math",))
                try:
                    self.assertEqual(reference, [runner.run(t, "run_quantized").tobytes() for t in x])
                    self.assertEqual(reference[::-1],
                                     [runner.run(t, "run_quantized").tobytes() for t in x[::-1]])
                finally:
                    runner.close()

    def test_long_plane_dsp_dispatch_keeps_full_range_and_respects_limits(self) -> None:
        # Same graph and per-position live budget on either side of the cutoff.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(87)
            model = nn.Sequential(
                nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 20, 1), nn.ReLU(),
                nn.Conv2d(20, 20, 3, padding=1, groups=20), nn.ReLU(),
                nn.Conv2d(20, 8, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(8, 7)).eval()
        for width in (21, 22):
            path = save_graph_checkpoint(model, torch.ones(1, 1, 24, width), self.root / f"{width}.pth")
            for target, goal, flash in (("cortex-m7", "speed", None), ("auto", "speed", None),
                                        ("cortex-m7", "balanced", None), ("cortex-m7", "speed", 65536),
                                        ("cortex-m4", "speed", None), ("portable", "speed", None)):
                with self.subTest(width=width, target=target, goal=goal, flash=flash):
                    meta = convert_checkpoint(path, self.root / f"{width}_{target}_{goal}_{flash}",
                                              runtime_target=target, optimize=goal, q28=True,
                                              ram_budget_bytes=40 * 24 * width + 84, flash_budget_bytes=flash)
                    expected = (width == 22 and target in ("auto", "cortex-m7")
                                and goal == "speed" and flash is None)
                    self.assertEqual(meta["peak_policy"], "full")
                    self.assertEqual(meta["peak_search"]["predicted_layers"], [])
                    self.assertEqual(meta.get("dynamic_pointwise", {}).get("m7_pair", []),
                                     [6] if expected else [])

    def test_dc_quantization_protects_row_and_constant_input_errors(self) -> None:
        from model_converter.quantization import INT8, INT16, quantize_rows

        rng = np.random.default_rng(73)
        for numeric in (INT8, INT16):
            rows = rng.normal(size=(43, 1537)).astype("f")
            rows[0] = 0
            rows[1] *= 1e-23
            errors = []
            for policy in ("maxabs", "dc"):
                codes, steps, sums, metrics = quantize_rows(rows, policy, numeric=numeric)
                delta = codes.astype("d") * steps[:, None] - rows
                self.assertTrue(np.all(steps > 0))
                np.testing.assert_array_equal(sums, codes.sum(axis=1))
                errors.append((np.square(delta).mean(axis=1), np.abs(delta.sum(axis=1))))
                self.assertAlmostEqual(metrics["mse"], errors[-1][0].mean())
            for after, before in zip(errors[1], errors[0]):
                self.assertTrue(np.all(after <= before + 1e-12))
                self.assertTrue(np.any(after < before))

    def test_standalone_probe_round_trip_and_counter_guard(self) -> None:
        path = self.root / "probe"
        self.assertEqual(cli.main(["--replay-probe", "--output-dir", str(path)]), 0)
        (path / "check.c").write_text("""
#include "probe.h"
#include <stdio.h>

static uint32_t clock_step;
static uint32_t now(void)
{
    static uint32_t ticks = 0xfffffffeu;

    ticks += clock_step;

    return ticks;
}

int main(void)
{
    static ai_model_workspace_t arena;
    uint32_t report[AI4C_PROBE_WORDS];
    FILE *output = NULL;

    if (ai4c_probe(&arena, now, report, 63u) >= 0 || ai4c_probe(&arena, now, report, 64u) >= 0) {
        return 1;
    }

    clock_step = 7u;
    if (ai4c_probe(&arena, now, report, 64u) != 0) {
        return 2;
    }

    output = fopen("out.bin", "wb");
    if (output == NULL || fwrite(report, sizeof(report), 1u, output) != 1u) {
        return 3;
    }

    return fclose(output);
}
""", encoding="ascii")
        exe = path / "probe.exe"
        subprocess.run(["gcc", "-std=c99", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", "-O3",
                        "model.c", "check.c", "-lm", "-o", str(exe)], cwd=path, check=True)
        subprocess.run([str(exe)], cwd=path, check=True, timeout=30)
        record = replay_profile.load_record(path / "out.bin")
        self.assertIsNotNone(record)
        self.assertEqual(replay_profile.decode(str(record)).version, 2)
        self.assertEqual(replay_profile.decode(str(record)).anchors[3].retain, 7 / 6480)
        self.assertEqual(replay_profile.decode(str(record)).anchors[1].retain, 7 / 13824)
