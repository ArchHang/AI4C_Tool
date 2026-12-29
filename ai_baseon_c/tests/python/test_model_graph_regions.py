"""Graph-generic affine rewrites must preserve the real-valued function and its axes."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_converter import (
    api,
    graph_algebra,
    graph_calibration,
    graph_ir,
    graph_regions,
)
from test_model_converter import TEST_BUILD_DIR, ExportedModel


class _Sum(nn.Module):
    def __init__(self, left, right=None):
        super().__init__()
        self.left = left
        self.right = right

    def forward(self, x):
        if self.right is None:
            return x + self.left(x)
        return self.left(x) + self.right(x)


class RegionTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.manual_seed(6955)

    def check_region(self, model, x, families):
        model.eval()
        spec = graph_ir.parse_graph(*graph_ir.capture_graph(model, x))
        before = {k: v.copy() for k, v in spec.arrays.items()}
        result, changes = graph_regions.prepare(spec)
        self.assertEqual([row["family"] for row in changes], families)
        if not families:
            self.assertIs(result, spec)
        for k, v in before.items():
            np.testing.assert_array_equal(spec.arrays[k], v)

        # Evaluate the rebuilt graph with the PyTorch operators, including every bias.
        result = graph_algebra.compose(result, graph_algebra.PROJECTIONS).spec
        arrays = {k: torch.from_numpy(v) for k, v in result.arrays.items()}
        values = {-1: x}
        for i, node in enumerate(result.metadata["nodes"]):
            args = [values[j] for j in node["inputs"]]
            values[i] = graph_calibration._evaluate(node, args, arrays)
        torch.testing.assert_close(values[result.metadata["output"]], model(x))
        return result

    def test_grouped_residual_and_mean(self):
        for rank in (1, 2):
            conv = nn.Conv1d if rank == 1 else nn.Conv2d
            norm = nn.BatchNorm1d if rank == 1 else nn.BatchNorm2d
            pool = nn.AdaptiveAvgPool1d if rank == 1 else nn.AdaptiveAvgPool2d
            for groups in (1, 2, 6):
                bn = norm(6)
                bn.running_mean.copy_(torch.randn(6))
                bn.weight.data.copy_(torch.linspace(-1, 1, 6))
                branch = nn.Sequential(conv(6, 6, 5, padding=2, groups=groups, bias=False), bn)
                pair = _Sum(conv(6, 6, 1, groups=groups), branch)
                net = nn.Sequential(_Sum(pair), nn.ReLU(), conv(6, 12, 1, groups=groups),
                                    pool(1), nn.Flatten(), nn.Linear(12, 20), nn.Linear(20, 3))
                x = torch.randn(1, 6, *[9, 7][:rank])
                result = self.check_region(net, x, ["parallel", "parallel", "global_mean"])
                self.assertEqual([n["op"] for n in result.metadata["nodes"]],
                                 [f"conv{rank}d", "relu", f"adaptiveavgpool{rank}d",
                                  f"conv{rank}d", "flatten", "linear"])

    def test_bias_free_linear_sum_and_chain(self):
        pair = _Sum(nn.Linear(9, 9, bias=False), nn.Linear(9, 9, bias=False))
        result = self.check_region(nn.Sequential(pair, nn.Linear(9, 3)), torch.randn(1, 9),
                                   ["parallel"])
        self.assertEqual(len(result.metadata["nodes"]), 1)

    def test_preserve_non_affine_and_shared_paths(self):
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.op = nn.Linear(8, 8)

            def forward(self, x):
                a = self.op(x)
                return (a + x) * a

        class Constant(nn.Module):
            def forward(self, x):
                return x + 2.0

        shared = nn.Linear(8, 8)
        for net in (Shared(), Constant(), _Sum(shared, shared),
                    _Sum(nn.Sequential(shared, nn.SiLU()))):
            self.check_region(net, torch.randn(1, 8), [])

    def test_preserve_sampling_geometry(self):
        x = torch.randn(1, 6, 9)
        for net in (_Sum(nn.Conv1d(6, 6, 3, padding=2, dilation=2), nn.Conv1d(6, 6, 1)),
                    _Sum(nn.Conv1d(6, 6, 3, padding=1, groups=2), nn.Conv1d(6, 6, 1)),
                    nn.Sequential(nn.Conv1d(6, 4, 1), nn.AdaptiveAvgPool1d(2)),
                    nn.Sequential(nn.Conv1d(6, 4, 1, stride=2), nn.AdaptiveAvgPool1d(1)),
                    nn.Sequential(nn.Conv1d(6, 4, 1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))):
            self.check_region(net, x, [])

    def test_refuse_overflow_and_growth(self):
        pair = _Sum(nn.Linear(2, 2), nn.Linear(2, 2))
        spec = graph_ir.parse_graph(*graph_ir.capture_graph(pair.eval(), torch.ones(1, 2)))
        for node in spec.metadata["nodes"][:2]:
            spec.arrays[node["params"]["weight"]].fill(np.finfo(np.float32).max)
        self.assertIs(graph_regions.prepare(spec)[0], spec)
        before = {"parameters": 500, "workspace": 2048, "macs_with_replay": 5000, "fits": True}
        for changes, reason in (({"workspace": 2049}, "resource_growth"),
                                ({"parameters": 501}, "resource_growth"),
                                ({"macs_with_replay": 5001}, "more_computation"),
                                ({"fits": False}, "budget"), ({}, "small_saving"),
                                ({"parameters": 450}, "structural_savings")):
            self.assertEqual(graph_algebra._decision(before, dict(before, **changes), 5), reason)

    def test_saved_mean_matches_replay(self):
        """Exercise odd planes, a negative sum, both clipping policies and the no-gap fallback."""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            root = Path(tmp)
            values = np.random.default_rng(241).integers(0, 256, (24, 1, 1, 19, 13), dtype=np.uint8)
            values[0].fill(0)
            values[1].fill(255)
            values[2].fill(127)
            for start in ("identity", "relu"):
                layers = [nn.Conv2d(1, 7, 1), nn.AdaptiveAvgPool2d(1)]
                if start == "relu":
                    layers.append(nn.ReLU())
                net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(7, 3)).eval()
                x = torch.ones(1, 1, 19, 13)
                ck = graph_ir.save_graph_checkpoint(net, x, root / (start + ".pth"))
                spec = graph_ir.parse_graph(*graph_ir.capture_graph(net, x))
                settings = {"precision": "int8", "q28": True, "optimize": "manual",
                                "input_zero_point": 127, "input_scale": 2/255}
                saved, replay = root / (start + "s"), root / (start + "r")
                chosen = api.convert_checkpoint(ck, saved, **settings)
                with patch("model_converter.graph_memory.ArenaTrace.borrow", return_value={}):
                    plain = api.convert_checkpoint(ck, replay, **settings)

                self.assertEqual(chosen["workspace_members"], plain["workspace_members"])
                self.assertNotIn("global_mean_sums", plain["q28"])
                allocated = list(chosen["q28"]["global_mean_sums"].values())
                self.assertEqual([v["bytes"] for v in allocated], [28])
                outputs = []
                for folder in (saved, replay):
                    native = ExportedModel(folder, spec, "int8")
                    try:
                        outputs.append([native.run(frame).tobytes() for frame in values])
                    finally:
                        native.close()
                self.assertEqual(*outputs)

    def test_end_to_end_opt_in(self):
        """Check C export and reference verification after merging private branches."""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            root = Path(tmp)
            net = nn.Sequential(_Sum(nn.Conv2d(4, 8, 3, padding=1), nn.Conv2d(4, 8, 1)),
                                nn.ReLU(), nn.Conv2d(8, 25, 1), nn.AdaptiveAvgPool2d(1),
                                nn.Flatten(), nn.Linear(25, 40), nn.Linear(40, 3)).eval()
            values = torch.randn(9, 4, 9, 11)
            ck = graph_ir.save_graph_checkpoint(net, values[:1], root / "test.pth")
            np.save(root / "input.npy", values.numpy())
            settings = {"precision": "int8", "q28": True, "optimize": "manual"}
            original = api.convert_checkpoint(ck, root / "default", **settings)
            self.assertNotIn("projection_fusion", original)
            merged = api.convert_checkpoint(ck, root / "merged", projection_fusion=True,
                                            verify_data=root / "input.npy", **settings)
            report = merged["projection_fusion"]
            self.assertTrue(report["selected"])
            self.assertEqual(report["evidence"], "unlabelled")
            self.assertEqual([c["family"] for c in report["changes"]],
                             ["parallel", "global_mean", "linear"])
