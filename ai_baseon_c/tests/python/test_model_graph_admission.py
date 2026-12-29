"""Checks for exact prefix admission and row-band workspace reuse."""

import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from model_converter import (
    convert_checkpoint,
    graph_admission,
    graph_handoff,
    graph_q28,
    save_graph_checkpoint,
)
from model_converter.graph_ir import capture_graph, parse_graph
from model_converter.graph_replay import Projection
from test_model_converter import ExportedModel
from torch import nn


class AdmissionTests(unittest.TestCase):
    def test_scan_needs_space_for_a_complete_uncompressed_plane(self) -> None:
        layer = Projection(12, 64, 576, False, True)
        fits = [True] * 12
        # Five wide reservations allow one wide and six narrow. The next
        # plane cannot be scanned even though its compressed record fits.
        self.assertEqual(graph_admission.simulate(layer, 7, fits, scan=True),
                         graph_admission.Admission(7, 6))
        self.assertEqual(graph_admission.simulate(layer, 7, [False] * 12, scan=True),
                         graph_admission.Admission(5, 0))

    def test_streaming_pool_stops_at_first_failed_record(self) -> None:
        layer = Projection(8, 16, 288, False, True, 3)
        fits = [True] * 3 + [False] + [True] * 4
        self.assertEqual(graph_admission.simulate(layer, 5, fits, scan=False),
                         graph_admission.Admission(3, 3))
        self.assertEqual(graph_admission.simulate(layer, 5, [True] * 8, scan=False),
                         graph_admission.Admission(4, 4))

    def test_proven_and_possible_admission_enclose_every_prefix(self) -> None:
        for scan in (True, False):
            layer = Projection(8, 16, 144, False, True, 4 if scan else 3)
            codes = np.full((8, 9), -127, dtype=np.int8)
            codes[1::2, :] = 2
            for suffix in range(1, 6):
                envelope = graph_admission.estimate(layer, suffix, codes, scan=scan, nonnegative=True)
                for unknown in itertools.product([True, False], repeat=4):
                    fits = [True] * 8
                    fits[::2] = unknown
                    saved = graph_admission.simulate(layer, suffix, fits, scan=scan)
                    self.assertLessEqual(envelope["min_replay"], 8 - saved.kept)
                    self.assertGreaterEqual(envelope["max_replay"], 8 - saved.kept)


class BandTests(unittest.TestCase):
    def test_resident_pool_is_target_specific_and_lossless(self) -> None:
        """Use a different graph, odd lengths, negative slopes and byte endpoints."""
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(831)
            net = nn.Sequential(nn.Conv1d(27, 36, 5), nn.BatchNorm1d(36),
                                nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(36, 6, 1),
                                nn.AdaptiveAvgPool1d(1), nn.Flatten()).eval()
            with torch.no_grad():
                net[1].weight[::2].neg_()
            example = torch.randn(1, 27, 71)
            spec = parse_graph(*capture_graph(net, example))
            path = save_graph_checkpoint(net, example, Path(tmp) / "net.pth")
            opts = dict(precision="int8", optimize="manual", q28=True,
                        input_scale=1 / 128, input_zero_point=128, ram_budget_bytes=64000)
            rng = np.random.default_rng(832)
            inputs = rng.integers(256, size=(9, 27, 71), dtype=np.uint8)
            for row, value in zip(inputs, (0, 128, 255)):
                row.fill(value)
            outputs = []
            for target in ("auto", "cortex-m7", "cortex-a35"):
                directory = Path(tmp) / target
                manifest = convert_checkpoint(path, directory, runtime_target=target, **opts)
                plan = manifest["q28"]["planning"]
                self.assertEqual("resident_pool" in plan, target == "cortex-a35")
                if target == "cortex-a35":
                    self.assertLess(plan["workspace_bytes"], plan["int32_workspace_bytes"])
                    self.assertEqual(plan["extra_macs"], 0)
                runner = ExportedModel(directory, spec, "int8", ("-DNN_FORCE_SCALAR=1",))
                try:
                    outputs.append([runner.run(row).tobytes() for row in inputs])
                finally:
                    runner.close()
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(outputs[0], outputs[2])

    def test_emission_refuses_invalid_offsets(self) -> None:
        for value in (-1, -(1 << 28), 1 << 29):
            with self.assertRaisesRegex(ValueError, "arena offset"):
                graph_q28.codes(value)
        self.assertIn("+ 0u", graph_q28.codes(0))

    def test_independent_store_proof_at_the_last_safe_byte(self) -> None:
        """Enumerate each channel instead of using the optimizer's drift formula."""
        for height, stride, channels in itertools.product(range(4, 21), (1, 2), (4, 7)):
            width = height + 3
            rows = (height - 1) // stride + 1
            cols = (width - 1) // stride + 1
            src, dst = [1, channels, height, width], [1, channels, rows, cols]
            for tail in range(3 * channels // 4 + 1):
                gap = 0
                for channel in range(channels - tail):
                    for step in (1, graph_handoff.DEPTH_ROWS):
                        for y in range(0, rows, step):
                            read = (channel * height + max(0, y * stride - 1)) * width
                            end = 4 * (channel * rows + min(y + step, rows)) * cols
                            gap = max(gap, end - read)
                if tail:
                    retained = channels - tail
                    gap = max(gap, max(channels, 4 * retained) * rows * cols
                              - retained * height * width)
                self.assertTrue(graph_handoff._bands_safe(src, dst, stride, 1, gap, tail))
                self.assertFalse(graph_handoff._bands_safe(src, dst, stride, 1, gap - 1, tail))

    def test_bad_band_schedule_falls_back_before_emission(self) -> None:
        """A corrupted search result cannot authorize an early free."""
        from dataclasses import replace

        net = nn.Sequential(nn.Conv2d(3, 12, 1), nn.ReLU(),
                            nn.Conv2d(12, 12, 3, padding=1, groups=12), nn.ReLU(),
                            nn.Conv2d(12, 6, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
        propose = graph_handoff.propose
        corrupted = []

        def invalid(*args, **kwargs):
            schedule = propose(*args, **kwargs)
            if schedule is not None and schedule.edges:
                corrupted.append(schedule)
                bad = replace(schedule.edges[0], prefix=0, rows=4096)
                return replace(schedule, edges=(bad, *schedule.edges[1:]))
            return schedule

        with tempfile.TemporaryDirectory() as tmp, patch.object(graph_handoff, "propose", invalid):
            path = save_graph_checkpoint(net, torch.zeros(1, 3, 17, 19), Path(tmp) / "net.pth")
            result = convert_checkpoint(path, Path(tmp) / "result", precision="int8",
                                        q28=True, optimize="manual", ram_budget_bytes=64000)
            self.assertTrue(corrupted)
            self.assertNotIn("forward_overwrites", result)

    def test_row_bound_covers_the_compiled_neon_tile(self) -> None:
        source = Path(graph_handoff.__file__).with_name("graph_dynamic_spatial.h")
        self.assertIn("GRAPH_DEPTH_HANDOFF_ROWS = @BAND_ROWS@", source.read_text("utf-8"))
        for h, step, k, pad, band in itertools.product(range(5, 66), (1, 2), (3, 5), range(4), (1, 8)):
            width = h + 2
            out = (h + 2 * pad - k) // step + 1
            cols = (width + 2 * pad - k) // step + 1
            src = [1, 8, h, width]
            dst = [1, 8, out, cols]
            guard = graph_handoff._stripe_guard(src, dst, step, pad, band)
            explicit = max(
                4 * cols * min(out, y + band) - width * min(h, max(0, y * step - pad))
                for y in range(0, out, band)
            )
            self.assertEqual(guard, explicit)

    def test_overlapping_depthwise_plane_cannot_use_full_patch_height(self) -> None:
        # 32x32, stride one, pad one. The final channel has only 3360 bytes
        # of separation. A 16-row tile overwrites the next column's input.
        shape = [1, 16, 32, 32]
        gap = 49440 - 15 * (4 - 1) * 32 * 32
        for rows in (1, graph_handoff.DEPTH_ROWS):
            self.assertLessEqual(graph_handoff._stripe_guard(shape, shape, 1, 1, rows), gap)
        self.assertGreater(graph_handoff._stripe_guard(shape, shape, 1, 1, 16), gap)

    def test_redirect_must_be_disjoint_from_sums_and_have_no_other_reader(self) -> None:
        edge = graph_handoff.Transfer(1, 2, 0, "redirect")
        for start, last, tail in ((1, 1, 0), (0, 3, 0), (0, 1, 1)):
            layout = graph_handoff.Schedule({0: 0, 1: 0, 2: start}, {2: tail}, (edge,))
            self.assertIsNone(graph_handoff.bind(layout, {0: 0, 1: 0, 2: 2},
                                                {0: last, 1: 2, 2: 3},
                                                {0: 8, 1: 8, 2: 8}, {2: 32}))

    def test_odd_planes_against_disjoint_c(self) -> None:
        for kernel, budget in ((3, 17829), (5, 16666)):
            with self.subTest(kernel=kernel), torch.random.fork_rng(devices=[]):
                torch.manual_seed(531)
                x = torch.randn(1, 3, 17, 19)
                net = nn.Sequential(nn.Conv2d(3, 12, 1), nn.ReLU(),
                                    nn.Conv2d(12, 12, kernel, padding=kernel // 2, groups=12),
                                    nn.ReLU(), nn.Conv2d(12, 6, 1),
                                    nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
                self._compare(net, x, budget)

    def _compare(self, net: nn.Module, x: torch.Tensor, budget: int) -> None:
        spec = parse_graph(*capture_graph(net, x))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_graph_checkpoint(net, x, root / "net.pth")
            options = {"precision": "int8", "q28": True, "optimize": "manual",
                       "ram_budget_bytes": budget, "runtime_target": "auto"}
            with patch.object(graph_handoff, "candidates", return_value=()):
                convert_checkpoint(path, root / "before", **options)
            after = convert_checkpoint(path, root / "after", **options)
            self.assertLessEqual(after["workspace_bytes_lower_bound"], budget)
            self.assertGreater(after["forward_overwrites"][0]["suffix"], 0)
            probes = [x.numpy(), -x.numpy(), np.zeros_like(x.numpy()), x.numpy() * 1000]
            results = []
            for name in ("before", "after"):
                runner = ExportedModel(root / name, spec, "int8", ("-O3", "-ffp-contract=off"))
                try:
                    results.append([runner.run(row, "run_quantized").tobytes() for row in probes])
                finally:
                    runner.close()
            self.assertEqual(*results)
