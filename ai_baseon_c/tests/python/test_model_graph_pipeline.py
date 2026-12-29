"""Regression checks for scheduling across dynamic nonlinear INT8 boundaries."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_converter import (
    api,
    graph_bounds,
    graph_ir,
    graph_kernels,
    graph_memory,
    graph_pipeline,
)
from test_model_converter import TEST_BUILD_DIR, ExportedModel


class _Gate(nn.Module):
    """Keep a residual live across the pair and reverse the broadcast operands."""

    def __init__(self, *, reverse: bool, fork: bool, gated: bool = True) -> None:
        super().__init__()
        self.reverse = reverse
        self.fork = fork
        self.gated = gated
        self.head = nn.Conv2d(3, 20, 1)
        self.expand = nn.Sequential(nn.Conv2d(20, 129, 1), nn.BatchNorm2d(129), nn.Hardswish())
        self.depth = nn.Sequential(
            nn.Conv2d(129, 129, 5, groups=129, padding=2),
            nn.BatchNorm2d(129),
            nn.Hardswish(),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(129, 9, 1), nn.ReLU(),
            nn.Conv2d(9, 129, 1), nn.Hardsigmoid(),
        )
        self.project = nn.Conv2d(129, 20, 1)
        self.final = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(20, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        keep = self.head(x)
        if not self.gated:
            keep = torch.relu(keep)
        value = self.expand(keep)
        depth = self.depth(value)
        if self.fork:
            depth = depth + value
        if not self.gated:
            return self.final(keep + self.project(depth))
        gate = self.gate(depth)
        gated = gate * depth if self.reverse else depth * gate
        return self.final(keep + self.project(gated))


class _GatedInput(nn.Module):
    """Produce a broadcast edge with a controllable channel count and optional fan-out."""

    def __init__(self, channels: int, outputs: int, *, fork: bool = False) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, channels, 1), nn.ReLU())
        self.gain = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, 16, 1), nn.ReLU(),
            nn.Conv2d(16, channels, 1), nn.Hardsigmoid(),
        )
        self.project = nn.Conv2d(channels, outputs, 1)
        self.head = nn.Sequential(
            nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(outputs, 4),
        )
        self.fork = fork

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature = self.stem(x)
        gated = self.gain(feature) * feature
        projected = self.project(gated)
        if self.fork:
            projected = projected + gated
        return self.head(projected)


class DirectLayoutTest(unittest.TestCase):
    """Check both ends of the generated layout contract on unseen operator graphs."""

    def _convert(self, net: nn.Module, shape: tuple, target: str = "auto") -> tuple[dict, str]:
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as directory:
            path = Path(directory)
            ck = graph_ir.save_graph_checkpoint(net.eval(), torch.ones(shape), path / "gate.pth")
            meta = api.convert_checkpoint(
                ck, path / "out", precision="int8", q28=True, optimize="manual",
                input_zero_point=0, input_scale=1 / 255, ram_budget_bytes=403724,
                runtime_target=target,
            )
            return meta, (path / "out" / "model.c").read_text(encoding="utf8")

    def test_gate_storage_and_tail(self) -> None:
        """Hold complete vectors only, keeping the tail in its original slot."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7917)
            for n, layout in [(13, "in_place"), (19, "contiguous")]:
                meta, source = self._convert(_GatedInput(128, 48), (1, 3, n, n))
                reuse = meta["dynamic_neon"]["input_reuse"]
                edge, = reuse["direct_layouts"]
                full = 128 * (n * n // 16 * 16)
                self.assertEqual(edge["layout"], layout)
                self.assertEqual(edge["paired_bytes"], full)
                self.assertEqual(edge["tail_bytes"], 128 * n * n - full)
                self.assertEqual(edge["four_row_groups"], 12)
                self.assertNotIn(meta["nodes"][edge["consumer"]]["name"], reuse["candidates"])
                if layout == "contiguous":
                    end = edge["arena_offset_bytes"] + full
                    self.assertLessEqual(end, meta["arena"]["capacity_bytes"])
                    self.assertEqual(edge["borrowed_bytes"], full)
                else:
                    self.assertIsNone(edge["arena_offset_bytes"])
                    self.assertEqual(edge["borrowed_bytes"], 0)
                self.assertIn("NN_GRAPH_USE_DIRECT_LAYOUT", source)
                self.assertIn("GRAPH_PAIR_ROUTE(0, 1,", source)
                self.assertIn("GRAPH_PAIR_ROUTE(1, 0,", source)

    def test_layout_rejects_shared_and_partial_groups(self) -> None:
        """Do not rewrite shared data, incomplete channel groups or a small gate."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7918)
            for channels, outputs, fork, n in (
                (48, 48, True, 24), (50, 48, False, 24),
                (48, 47, False, 24), (48, 48, False, 8),
            ):
                meta, source = self._convert(
                    _GatedInput(channels, outputs, fork=fork), (1, 3, n, n),
                )
                sites = meta.get("dynamic_neon", {}).get("candidates", {})
                self.assertNotIn("paired_input", sites)
                self.assertNotIn("#define GRAPH_DYNAMIC_PAIRED_GATE", source)

    def test_two_affine_pairs_require_complete_tiles(self) -> None:
        """A shared middle layer can read one paired edge and produce another."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7919)
            net = nn.Sequential(
                nn.Conv2d(3, 48, 1), nn.ReLU(), nn.Conv2d(48, 64, 1), nn.ReLU(),
                nn.Conv2d(64, 32, 1), nn.ReLU6(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 4),
            )
            full, code = self._convert(net, (1, 3, 16, 20))
            edges = full["dynamic_neon"]["input_reuse"]["direct_layouts"]
            self.assertEqual(len(edges), 2)
            self.assertEqual(edges[0]["consumer"], edges[1]["producer"])
            self.assertIn("GRAPH_PAIR_ROUTE(1, 1, 0)", code)
            odd, _ = self._convert(net, (1, 3, 17, 19))
            self.assertNotIn("paired_input", odd["dynamic_neon"]["candidates"])

    def test_four_channel_layout_requires_one_private_chain(self) -> None:
        """Only full consecutive projections may read the compacted four-channel tiles."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8061)
            net = nn.Sequential(
                nn.Conv2d(3, 64, 1), nn.ReLU(), nn.Conv2d(64, 48, 1), nn.ReLU6(),
                nn.Conv2d(48, 32, 1), nn.ReLU(), nn.Conv2d(32, 64, 1),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 4),
            )
            meta, code = self._convert(net, (1, 3, 16, 20))
            sites = meta["dynamic_neon"]["candidates"]
            edges = meta["dynamic_neon"]["input_reuse"]["direct_layouts"]
            self.assertEqual(len(edges), 3)
            self.assertEqual([e["consumer"] for e in edges], sites["grouped_input"])
            self.assertTrue(all(e["channel_block"] == 4 and not e["borrowed_bytes"] for e in edges))
            self.assertIn("#define GRAPH_DYNAMIC_GROUPED_INPUT 1", code)
            for shape in [(1, 3, 17, 19), (1, 3, 13, 15)]:
                odd, _ = self._convert(net, shape)
                self.assertNotIn("grouped_input", odd["dynamic_neon"]["candidates"])

    def test_short_gate_feeds_require_multiple_safe_edges(self) -> None:
        """Use a shared peak only when both the reader and its whole panel are private."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8063)
            first = _GatedInput(256, 48)
            first.head = nn.ReLU()
            second = _GatedInput(256, 48)
            second.stem[0] = nn.Conv2d(48, 256, 1)
            net = nn.Sequential(first, second)
            meta, source = self._convert(net, (1, 3, 14, 14))
            edges = meta["m7_direct_layout"]["edges"]
            self.assertEqual(len(edges), 2)
            self.assertEqual(source.count("if (graph_gate_panel("), 2)
            for edge in edges:
                self.assertEqual(edge["consumer"], edge["producer"] + 1)
                self.assertEqual(edge["panel_bytes"], 256 * 14 * 14)
                end = edge["offset_bytes"] + edge["panel_bytes"]
                self.assertLessEqual(end, meta["arena"]["capacity_bytes"])
            isolated, _ = self._convert(_GatedInput(256, 48), (1, 3, 14, 14))
            self.assertNotIn("m7_direct_layout", isolated)

    def test_disjoint_dsp_and_neon_borrowing(self) -> None:
        """A long DSP panel must fit the frozen arena without displacing the gate layout."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8062)
            meta, _ = self._convert(_GatedInput(128, 48), (1, 3, 20, 20))
            panel, = meta["dynamic_neon"]["input_reuse"]["direct_layouts"]
            self.assertEqual(panel["layout"], "contiguous")
            self.assertEqual(panel["channel_block"], 2)
            m7 = meta["dynamic_m7"]["transpose_offsets_bytes"]
            end = m7[str(panel["consumer"])] + 128 * 400
            self.assertLessEqual(end, meta["arena"]["capacity_bytes"])
            self.assertNotIn("m7_direct_layout", meta)

    def test_tiled_downsample_handoff(self) -> None:
        """Do not confuse per-channel projection scales with the shared depthwise range."""
        class Block(nn.Module):
            def __init__(self, expanded: int) -> None:
                super().__init__()
                self.start = nn.Sequential(
                    nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(),
                    nn.Conv2d(16, 16, 3, 2, 1, groups=16, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                )
                self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(16, 16, 1), nn.Hardsigmoid())
                self.end = nn.Sequential(
                    nn.Conv2d(16, 16, 1), nn.Conv2d(16, expanded, 1), nn.BatchNorm2d(expanded),
                    nn.ReLU6(), nn.Conv2d(expanded, expanded, 3, 2, 1, groups=expanded, bias=False),
                    nn.BatchNorm2d(expanded), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                    nn.Linear(expanded, 4),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = self.start(x)
                return self.end(y * self.gate(y))

        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as d:
            torch.manual_seed(8421)
            model = Block(88).eval()
            with torch.no_grad():
                model.end[2].weight[::3].neg_()
                model.end[4].weight[1].zero_()
            shape = (1, 3, 160, 160)
            example = torch.ones(shape)
            spec = graph_ir.parse_graph(*graph_ir.capture_graph(model, example))
            ck = graph_ir.save_graph_checkpoint(model, example, Path(d) / "tile.pth")
            args = {"precision": "int8", "q28": True, "optimize": "manual", "input_zero_point": 0,
                        "input_scale": 1 / 255, "ram_budget_bytes": 403724}
            ref, out = Path(d) / "ref", Path(d) / "test"
            with patch.object(graph_pipeline, "_contract_downsample", return_value=False):
                baseline = api.convert_checkpoint(ck, ref, **args)
            meta = api.convert_checkpoint(ck, out, **args)
            pairs = meta["dynamic_pipeline"]["channel_pairs"]
            tile, = [p for p in pairs if p.get("downsample")]
            self.assertEqual(tile["tile_bytes"], 24 * 1600 + 88 * (4 + 400 * 5 // 2))
            self.assertLess(meta["resources"]["workspace_bytes"], baseline["resources"]["workspace_bytes"])
            self.assertEqual(meta["q28"]["planning"]["extra_macs"], 0)
            rng = np.random.default_rng(71)
            batch = [np.full(shape, i, dtype=np.uint8) for i in (0, 127, 255)]
            batch.append(rng.integers(0, 256, shape, dtype=np.uint8))
            expected = []
            for path, flags in ((ref, []), (out, []), (out, ["-Os", "-DNN_GRAPH_USE_PIPELINE=0"])):
                native = ExportedModel(path, spec, "int8", extra_flags=flags)
                try:
                    scores = [native.run(x).tobytes() for x in batch]
                finally:
                    native.close()
                if not expected:
                    expected = scores
                self.assertEqual(scores, expected)
            _, code = self._convert(Block(87), shape)
            self.assertNotIn("graph_downsample_run", code)

    def test_first_write_loan(self) -> None:
        """A prefix can be borrowed only before the depthwise reader starts."""
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(),
            nn.Conv2d(16, 16, 3, 1, 1, groups=16, bias=False), nn.BatchNorm2d(16),
            nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 4),
        )
        shape = (1, 3, 96, 96)
        meta, source = self._convert(model, shape)
        self.assertEqual(meta["head_gap_bytes"], 3 * 48 * 48)
        self.assertIn("memmove(", source)
        with patch.object(graph_pipeline, "borrow_head", side_effect=lambda s, p, o, t, m, l: (p, t, m)):
            ref, _ = self._convert(model, shape)
        saved = ref["resources"]["workspace_bytes"] - meta["resources"]["workspace_bytes"]
        self.assertEqual(saved, meta["head_gap_bytes"])


class PipelineTest(unittest.TestCase):
    def test_depth_record_signed_limits(self) -> None:
        """A positive power of two needs a sign bit even for negative weights."""
        for taps, bits in ((0, 17), (511, 17), (512, 18), (1023, 18), (1024, 19), (1152, 19)):
            codes = np.zeros((2, 1, 3, 3), dtype=np.int8)
            count, tail = divmod(taps, 128)
            codes[1].flat[:count] = -128
            if tail:
                codes[1].flat[count] = -tail
            self.assertEqual(graph_bounds.depth_record_bits(codes), bits)
        for invalid in (codes.astype(np.int16), codes[:0], codes.reshape(2, 9)):
            with self.assertRaises(ValueError):
                graph_bounds.depth_record_bits(invalid)

    def test_row_capacity_guards(self) -> None:
        """A larger prefix must never reach live source rows or the decode plane."""
        _, tail = graph_pipeline._front_band(96, 64)
        capacity = graph_pipeline._row_capacity
        self.assertGreater(capacity(96, 64, 12, 1, tail), 0)
        self.assertEqual(capacity(96, 64, 13, 1, tail), 0)
        self.assertEqual(capacity(30, 64, 20, 2, tail), 0)
        self.assertEqual(capacity(65536, 65536, 20, 2, tail), 0)
        self.assertEqual(graph_pipeline._stream_rows(32), 30)
        self.assertEqual(graph_pipeline._stream_rows(34), 32)

    def test_minimum_middle_records(self) -> None:
        """Stop as soon as another peak dominates or the output needs the space."""
        count = graph_pipeline._middle_count
        self.assertEqual(count(9, -1, 12), 0)
        self.assertEqual(count(9, 17, 0), 0)
        self.assertEqual(count(9, 24, 12), 2)
        self.assertEqual(count(9, 25, 12), 3)
        self.assertEqual(count(2, 25, 12), 2)

    def test_scalar_alignment_is_graph_wide(self) -> None:
        """A singleton has a separate kernel. One misaligned spatial consumer vetoes seven lanes."""
        nodes = [
            {"name": name, "shape": (1, 16, side, side), "op": "conv2d"}
            for name, side in (("a", 14), ("b", 1), ("c", 5))
        ]
        spec = SimpleNamespace(metadata={"nodes": nodes})
        pair = SimpleNamespace(middle_records=2)
        plan = SimpleNamespace(channel_pairs={1: pair}, q28=range(len(nodes)))
        aligned = graph_kernels._aligned_scalar_projection
        self.assertTrue(aligned(spec, plan, {"a", "b"}))
        self.assertFalse(aligned(spec, plan, {"a", "b", "c"}))
        self.assertFalse(aligned(spec, plan, {"b"}))
        pair.middle_records = 0
        self.assertFalse(aligned(spec, plan, {"a"}))

    def test_double_stride_layout(self) -> None:
        """Prove a non-RGB handoff and reject odd edges, wide kernels."""
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as d:
            torch.manual_seed(1919)
            model = nn.Sequential(
                nn.Conv2d(2, 20, 3, stride=2, padding=1), nn.BatchNorm2d(20), nn.Hardswish(),
                nn.Conv2d(20, 20, 3, stride=2, padding=1, groups=20), nn.ReLU(),
                nn.Conv2d(20, 8, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4),
            ).eval()
            with torch.no_grad():
                model[1].weight[::2].neg_()
                model[3].weight[0].zero_()
                model[3].bias[0] = -10
            shape = (1, 2, 192, 128)
            example = torch.zeros(shape)
            spec = graph_ir.parse_graph(*graph_ir.capture_graph(model, example))
            ck = graph_ir.save_graph_checkpoint(model, example, Path(d) / "test.pth")
            settings = {"precision": "int8", "q28": True, "optimize": "manual",
                        "input_zero_point": 0, "input_scale": 1 / 255}
            reference, target = Path(d) / "separate", Path(d) / "compact"
            with patch.object(graph_pipeline, "front_tile", return_value=0):
                old = api.convert_checkpoint(ck, reference, **settings, ram_budget_bytes=403724)
            meta = api.convert_checkpoint(ck, target, **settings)
            pair, = meta["dynamic_pipeline"]["channel_pairs"]
            self.assertTrue(pair["stride_two"])
            self.assertEqual(pair["sum_bits"], [16, 20])
            self.assertIn("#define GRAPH_FRONT_PLANES 2", (target / "model.c").read_text("utf-8"))
            self.assertGreater(meta["pipeline_saved_bytes"], 0)
            self.assertEqual(
                old["workspace_bytes_lower_bound"] - meta["workspace_bytes_lower_bound"],
                meta["pipeline_saved_bytes"],
            )
            rows = pair["band_rows"]
            self.assertGreater(rows, 0)
            self.assertLess(rows, 96)
            tail = 96 * 64 * 5 // 2 + 4 * ((96 + rows - 1) // rows) + 4 * rows * 64
            record = 4 + 48 * 32 * 18 // 8
            self.assertEqual(pair["depth_bits"], [16, 18])
            # Simulate a mismatch between the planner and the final weight encoder.
            mismatch = patch.object(graph_pipeline, "_depth_bits", return_value=17)
            with mismatch, self.assertRaisesRegex(ValueError, "Depthwise weights exceed"):
                api.convert_checkpoint(ck, Path(d) / "undersized", **settings)
            self.assertEqual(pair["depth_slot_bytes"], record)
            self.assertEqual(pair["tail_bytes"], tail)
            self.assertEqual(pair["retire_planes"], 2)
            self.assertEqual(pair["stream_rows"], 32)
            self.assertEqual(pair["tile_bytes"], max(tail + 17 * record, 20 * record + 34 * 64 + 256))
            self.assertLess(tail, 4 * 96 * 64)
            self.assertLess(meta["workspace_bytes_lower_bound"], old["workspace_bytes_lower_bound"])
            # The budget-free search can also gain from changing the placement.
            # Only compare local savings with the same initial handoff.
            limit = meta["workspace_bytes_lower_bound"]
            for size in (None, 403724, limit):
                plan = api.convert_checkpoint(
                    ck, Path(d) / str(size), **settings, ram_budget_bytes=size,
                )
                self.assertEqual(plan["workspace_members"], meta["workspace_members"])
            rng = np.random.default_rng(42)
            batch = [np.zeros(shape, dtype=np.uint8), np.full(shape, 255, dtype=np.uint8),
                     rng.integers(0, 256, shape, dtype=np.uint8)]
            frames = [rng.normal(size=shape).astype(np.float32) * v for v in (0, 1e-12, 1, 1e4)]
            outputs = []
            for path, flags in ((reference, []), (target, []), (target, ["-Os"]),
                                (target, ["-DNN_GRAPH_USE_PIPELINE=0", "-DNN_GRAPH_USE_POINTWISE=0"])):
                native = ExportedModel(path, spec, "int8", extra_flags=flags)
                try:
                    values = [native.run(x).tobytes() for x in batch]
                    values += [native.run(x, "run_quantized").tobytes() for x in frames]
                    outputs.append(values)
                finally:
                    native.close()
            for result in outputs[1:]:
                self.assertEqual(result, outputs[0])

            for index, width in enumerate((127, 130)):
                path = Path(d) / f"edge{index}"
                source = graph_ir.save_graph_checkpoint(
                    model, torch.ones(1, 2, 192, width), path.with_suffix(".pth"),
                )
                result = api.convert_checkpoint(source, path, **settings, ram_budget_bytes=403724)
                self.assertNotIn("pipeline_saved_bytes", result)
            model[3] = nn.Conv2d(20, 20, 5, stride=2, padding=2, groups=20)
            other = graph_ir.save_graph_checkpoint(model.eval(), example, Path(d) / "wide.pth")
            wide = api.convert_checkpoint(other, Path(d) / "wide", **settings, ram_budget_bytes=403724)
            self.assertNotIn("pipeline_saved_bytes", wide)

    def test_short_last_band_and_sign_extremes(self) -> None:
        """The global extremum can occur on either side of a partial last band."""
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as d:
            torch.manual_seed(341)
            model = nn.Sequential(
                nn.Conv2d(3, 20, 3, 2, 1, bias=False), nn.BatchNorm2d(20), nn.ReLU6(),
                nn.Conv2d(20, 20, 3, 2, 1, groups=20), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(20, 4),
            ).eval()
            with torch.no_grad():
                model[0].weight[-2].fill_(1 / 32)
                model[0].weight[-1].fill_(-1 / 32)
                model[1].weight[-1] = -1
                model[3].weight[-1].fill_(1 / 8)
            shape = (1, 3, 148, 96)
            x = torch.zeros(shape)
            spec = graph_ir.parse_graph(*graph_ir.capture_graph(model, x))
            source = graph_ir.save_graph_checkpoint(model, x, Path(d) / "tail.pth")
            settings = {"precision": "int8", "q28": True, "optimize": "manual",
                        "ram_budget_bytes": 403724}
            ref, target = Path(d) / "ref", Path(d) / "target"
            with patch.object(graph_pipeline, "front_tile", return_value=0):
                api.convert_checkpoint(source, ref, **settings)
            meta = api.convert_checkpoint(source, target, **settings)
            pair, = meta["dynamic_pipeline"]["channel_pairs"]
            self.assertTrue(74 % pair["band_rows"])
            self.assertEqual(pair["retire_planes"], 3)
            self.assertEqual(74 % pair["stream_rows"], 10)
            self.assertGreaterEqual(pair["tail_bytes"], 74 * 48 + 4 + 37 * 24 * 5 // 2)
            signal = np.ones(shape, dtype="f")
            signal[..., :3, :] = -1
            signal[..., -3:, :] = -2
            batch = (signal, -signal, signal[..., ::-1, :].copy(), signal * 0)
            expected = None
            for path in (ref, target):
                unit = ExportedModel(path, spec, "int8")
                try:
                    out = [unit.run(frame, "run_quantized").tobytes() for frame in batch]
                finally:
                    unit.close()
                if expected is not None:
                    self.assertEqual(expected, out)
                expected = out

    def test_interval_respects_intervening_writes(self) -> None:
        """A slot free at both ends can still collide in the middle."""
        trace = graph_memory.ArenaTrace({1: 1}, {1: 1}, {1: 2}, {1: 4}, [], {})
        first = graph_memory.Scratch("peaks", 0, 2, 5, optional=True)
        second = graph_memory.Scratch("panel", 2, 2, 4, optional=True)
        self.assertEqual(trace.borrow({1: 0}, 5, [first]), {})
        self.assertEqual(trace.borrow({1: 0}, 7, [first, second]), {0: 4, 2: 0})

    def test_reuse_disjoint_suffix(self) -> None:
        """The first bytes of the old intermediate alias the depthwise accumulator."""
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as d:
            torch.manual_seed(7013)
            model = _Gate(reverse=False, fork=False, gated=False).eval()
            x = torch.ones(1, 3, 17, 21)
            path = Path(d) / "tail"
            spec = graph_ir.parse_graph(*graph_ir.capture_graph(model, x))
            ck = graph_ir.save_graph_checkpoint(model, x, path.with_suffix(".pth"))
            meta = api.convert_checkpoint(
                ck, path, precision="int8", q28=True, optimize="manual",
                input_zero_point=0, input_scale=1 / 255, ram_budget_bytes=403724,
            )
            pipeline = meta["dynamic_pipeline"]
            self.assertFalse(pipeline["gate_statistics"])
            self.assertIn("#define GRAPH_PIPE_KERNEL 5", (path / "model.c").read_text("utf-8"))
            pair, = pipeline["channel_pairs"]
            producer = meta["nodes"][pair["producer"]]["name"]
            panel = meta["dynamic_neon"]["input_reuse"]["candidates"][producer]
            self.assertEqual(panel["owner"], "depthwise")
            self.assertEqual(panel["offset_in_output_bytes"], (4 * 129 - 20) * 17 * 21)
            self.assertEqual(panel["packed_bytes"], 20 * (17 * 21 // 16 * 16))
            self.assertEqual(panel["four_row_groups"], 31)
            self.assertEqual(pair["tile_bytes"], 16 * 17 * 21 + 28 * 21)
            self.assertLessEqual(
                pair["tile_offset_bytes"] + pair["tile_bytes"], meta["arena"]["capacity_bytes"],
            )
            frames = np.random.default_rng(71).integers(0, 256, (8, 1, 3, 17, 21), dtype=np.uint8)
            outputs = []
            for flags in ([], ["-DNN_GRAPH_USE_PIPELINE=0"]):
                native = ExportedModel(path, spec, "int8", extra_flags=flags)
                try:
                    outputs.append([native.run(frame).tobytes() for frame in frames])
                finally:
                    native.close()
            self.assertEqual(*outputs)

    def test_nonlinear_codes(self) -> None:
        """Odd tails, both broadcast orders, signed BN, a fork and a disabled build."""
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as d:
            torch.manual_seed(7018)
            values = np.random.default_rng(7018).integers(0, 256, (17, 1, 3, 17, 21), dtype=np.uint8)
            for row, fill in enumerate((0, 127, 255)):
                values[row].fill(fill)
            for reverse, fork in ((False, False), (True, False), (True, True)):
                model = _Gate(reverse=reverse, fork=fork).eval()
                with torch.no_grad():
                    model.expand[1].weight[::3].neg_()
                    model.depth[1].weight[::5].neg_()
                path = Path(d) / f"gate_{int(reverse)}_{int(fork)}"
                x = torch.ones(1, 3, 17, 21)
                spec = graph_ir.parse_graph(*graph_ir.capture_graph(model, x))
                ck = graph_ir.save_graph_checkpoint(model, x, path.with_suffix(".pth"))
                meta = api.convert_checkpoint(
                    ck, path, precision="int8", q28=True, optimize="manual",
                    input_zero_point=127, input_scale=2 / 255,
                )
                if fork:
                    self.assertNotIn("dynamic_pipeline", meta)
                    self.assertIn("model_expand_0", meta["q28"]["float_boundaries"])
                    continue
                schedule = meta["dynamic_pipeline"]
                self.assertTrue(schedule["gate_statistics"])
                pair, = schedule["channel_pairs"]
                self.assertEqual((pair["producer"], pair["consumer"]), (1, 4))
                self.assertEqual(pair["tile_offset_bytes"] % 4, 0)
                results = []
                for flags in ([], ["-DNN_GRAPH_USE_PIPELINE=0"], ["-Os"],
                              ["-DNN_GRAPH_USE_POINTWISE=0"]):
                    native = ExportedModel(path, spec, "int8", extra_flags=flags)
                    try:
                        results.append([native.run(frame).tobytes() for frame in values])
                    finally:
                        native.close()
                for output in results[1:]:
                    self.assertEqual(results[0], output)
