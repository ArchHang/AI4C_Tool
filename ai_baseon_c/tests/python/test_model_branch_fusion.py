"""Check topology-based fusion against the original C99 schedule."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from model_converter import (
    DeploymentOptions,
    convert_checkpoint,
    plan_checkpoint,
    save_graph_checkpoint,
)
from test_model_converter import TEST_BUILD_DIR, ExportedModel
from torch import nn


class _Fork(nn.Module):
    """Two unequal channels, fan-out and a non-square or 1D output."""

    def __init__(self, rank: int, *, split: bool, padding: int = 0) -> None:
        super().__init__()
        conv = nn.Conv1d if rank == 1 else nn.Conv2d
        pool = nn.MaxPool1d if rank == 1 else nn.MaxPool2d
        self.start = conv(3, 32, 3, padding=1, bias=False)
        self.shrink = pool(3, stride=2, ceil_mode=True, padding=padding)
        self.left = conv(32, 19, 1)
        self.right = conv(32, 12, 1)
        self.pool = pool(3, stride=2, ceil_mode=True) if split else None
        self.project = conv(31, 9, 1)
        self.read = conv(9, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shrink(self.start(x).relu())
        branches = torch.cat((self.right(x), self.left(x)), dim=1)
        if self.pool is not None:
            branches = self.pool(branches)
        return self.read(self.project(branches))


class _ChannelProduct(nn.Module):
    """No two-dimensional projection or residual kernel should be needed here."""

    def __init__(self) -> None:
        super().__init__()
        self.data = nn.Conv1d(3, 12, 1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.coefficients = nn.Conv1d(12, 12, 1)
        self.output = nn.Conv1d(12, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        data = self.data(x)
        return self.output(self.coefficients(self.pool(data)) * data)


class BranchFusionTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "fork.pth"

    def _capture(self, shape, *, split=False, padding=0):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7125)
            x = torch.randn(*shape)
            model = _Fork(len(shape) - 2, split=split, padding=padding).eval()
        save_graph_checkpoint(model, x, self.path)
        return x

    def _compare(self, x):
        modules = []
        for policy in ("manual", "balanced"):
            dst = self.root / policy
            manifest = convert_checkpoint(
                self.path, dst, precision="int8", q28=True, optimize=policy
            )
            spec = SimpleNamespace(dimensions=manifest["dimensions"])
            binary = ExportedModel(dst, spec, "int8")
            self.addCleanup(binary.close)
            modules.append(binary)
        report = manifest["optimization"]["branch_fusion"]
        self.assertTrue(report["selected"], report)
        trial = report["baseline_routes_and_trials"][0]
        self.assertLessEqual(trial["candidate_bytes"], trial["original_bytes"] * 0.95)
        for values in (x, -x, torch.zeros_like(x), x.sign() * 127):
            flat = values.numpy().reshape(-1)
            a, b = (model.run(flat, "run_quantized") for model in modules)
            self.assertEqual(a.tobytes(), b.tobytes())
        return trial

    def test_odd_branch_lengths_share_one_step(self) -> None:
        trial = self._compare(self._capture((1, 3, 255)))
        self.assertEqual(len(trial["encode_edges"]), 1)

    def test_distributed_pool_visits_unequal_branches_in_order(self) -> None:
        trial = self._compare(self._capture((1, 3, 27, 39), split=True))
        self.assertEqual([row["block"] for row in trial["pools"]], [8, 0])

    def test_padded_pool_and_explicit_limits(self) -> None:
        self._capture((1, 3, 31, 41), padding=1)

        def schedule(**options):
            plan = plan_checkpoint(self.path, options=DeploymentOptions(q28=True, **options))
            return plan["memory"]["optimization"]["branch_fusion"]

        trial = schedule()["baseline_routes_and_trials"][0]
        self.assertEqual(trial["pools"], [])
        for target in ("cortex-m4", "portable"):
            self.assertFalse(schedule(runtime_target=target)["selected"])
        self.assertFalse(schedule(flash_budget_bytes=1048576)["selected"])

    def test_gate_dispatch_is_independent_of_neon_and_other_kernels(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(914)
            x = torch.randn(1, 3, 1409)
            save_graph_checkpoint(_ChannelProduct().eval(), x, self.path)

        for target in ("cortex-m7", "cortex-m7-no-dsp", "cortex-m4", "portable"):
            dst = self.root / target
            result = convert_checkpoint(
                self.path, dst, precision="int8", runtime_target=target, q28=True
            )
            self.assertEqual("dynamic_m7_gate" in result, target == "cortex-m7")
            text = (dst / "model.c").read_text(encoding="utf-8")
            self.assertEqual("#define GRAPH_M7_GATE 1" in text, target == "cortex-m7")
