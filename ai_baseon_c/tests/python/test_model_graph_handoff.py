"""Regression checks for lifetime-aware INT8 scheduling on the exported C runtime."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from model_converter import convert_checkpoint, graph_handoff, save_graph_checkpoint
from model_converter.graph_ir import capture_graph, parse_graph
from model_converter.graph_resources import plan_layout
from test_model_converter import ExportedModel
from torch import nn


class HandoffTests(unittest.TestCase):
    def test_private_relu_grid(self) -> None:
        """Both signs of correction must restore real zero, including a clipped ReLU6."""
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            sample = torch.ones(1, 2, 3, 5)
            for activation in (nn.ReLU(), nn.ReLU6()):
                net = nn.Sequential(
                    nn.Conv2d(2, 2, 1, bias=False), activation,
                    nn.Conv2d(2, 2, 1, bias=False), nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(), nn.Linear(2, 2, bias=False),
                ).eval()
                with torch.no_grad():
                    net[0].weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
                    net[2].weight.copy_(torch.diag(torch.tensor([1., -1.])).reshape(2, 2, 1, 1))
                    net[-1].weight.copy_(torch.eye(2))
                spec = parse_graph(*capture_graph(net, sample))
                name = activation.__class__.__name__
                checkpoint = save_graph_checkpoint(net, sample, root / (name + ".pth"))
                options = {"precision": "int8", "q28": True, "optimize": "manual", "runtime_target": "portable"}
                base = convert_checkpoint(checkpoint, root / (name + "_base"), **options)
                meta = convert_checkpoint(checkpoint, root / name, full_range_relu=True, **options)
                self.assertEqual(meta["parameter_bytes"] - base["parameter_bytes"], 8)
                self.assertEqual(meta["full_range_relu"]["stored_zero_point"], -128)
                for flags in (("-O0",), ("-O3", "-DNN_FORCE_SCALAR=1")):
                    runner = ExportedModel(root / name, spec, "int8", flags)
                    try:
                        for value in (0., -2., 0.5, 6., 10.):
                            x = sample * value
                            result = runner.run(x.numpy(), "run_quantized")
                            np.testing.assert_allclose(result, net(x).detach().numpy()[0], atol=1e-5)
                    finally:
                        runner.close()

    def test_full_range_rejects_unproven_boundary(self) -> None:
        """A nonzero padding width would make the folded weight sum position-dependent."""
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            net = nn.Sequential(
                nn.Conv2d(2, 4, 1), nn.ReLU6(), nn.Conv2d(4, 2, 3, padding=1),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2, 2),
            ).eval()
            checkpoint = save_graph_checkpoint(net, torch.ones(1, 2, 5, 5), root / "pad.pth")
            with self.assertRaisesRegex(ValueError, "No private"):
                convert_checkpoint(checkpoint, root / "reject", precision="int8",
                                   q28=True, full_range_relu=True)
            self.assertFalse((root / "reject").exists())

    def test_reject_short_gap_live_views_and_replayed_reader(self) -> None:
        edge = graph_handoff.Transfer(0, 2, 4, "depthwise")
        for start, last_view, replay in ((3, 1, {}), (4, 3, {}), (4, 1, {2: 1})):
            schedule = graph_handoff.Schedule({0: start, 1: start, 2: 0}, replay, (edge,))
            records = graph_handoff.bind(schedule, {0: 0, 1: 0, 2: 2},
                                         {0: 2, 1: last_view, 2: 3},
                                         {0: 16, 1: 16, 2: 4}, {2: 16})
            self.assertIsNone(records)

    def test_only_single_input_planes_can_be_handed_over(self) -> None:
        x = torch.zeros(1, 3, 15, 17)
        for groups, outputs in ((1, 24), (6, 24), (24, 48)):
            net = nn.Sequential(nn.Conv2d(3, 24, 1), nn.ReLU(),
                                nn.Conv2d(24, outputs, 3, padding=1, groups=groups),
                                nn.ReLU(), nn.Conv2d(outputs, 8, 1)).eval()
            spec = parse_graph(*capture_graph(net, x))
            layout = plan_layout(spec, "int8", q28=True, ram_budget_bytes=65536)
            self.assertFalse(graph_handoff.candidates(spec, layout.plan))

    def test_padded_pool_uses_only_a_verified_float_prefix(self) -> None:
        x = torch.zeros(1, 3, 20, 20)
        net = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
                            nn.Conv2d(16, 16, 1), nn.ReLU(), nn.Conv2d(16, 5, 1)).eval()
        spec = parse_graph(*capture_graph(net, x))
        for mode, precision in (("dynamic", "int8"), ("static", "int8"),
                                ("dynamic", "both"), ("dynamic", "fp32")):
            layout = plan_layout(spec, precision, activation_policy=mode, q28=precision == "int8",
                                 ram_budget_bytes=65536)
            if precision == "int8":
                self.assertNotIn("forward_overwrites", layout.locations)
                continue
            event, = layout.locations["forward_overwrites"]
            self.assertEqual((event["source"], event["reader"], event["kind"]), (1, 2, "float_pool"))
            self.assertLessEqual(event["base_bytes"], event["input_bytes"])
            self.assertEqual(event["union_bytes"], 4 * 16 * 18 * 18)

    def test_exported_c_matches_disjoint_graph(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(427)
            for side, step in ((15, 1), (17, 2), (16, 2)):
                with self.subTest(side=side, stride=step):
                    net = nn.Sequential(
                        nn.Conv2d(3, 24, 1), nn.ReLU(),
                        nn.Conv2d(24, 24, 5, stride=step, padding=2, groups=24),
                        nn.ReLU6(), nn.Conv2d(24, 12, 1), nn.AdaptiveAvgPool2d(1),
                        nn.Flatten(), nn.Linear(12, 10),
                    ).eval()
                    x = torch.randn(1, 3, side, side)
                    self._compare(net, x, step)

    def test_overlapping_maxpool_ceil_mode(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(54)
            net = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(),
                                nn.MaxPool2d(3, 2, ceil_mode=True),
                                nn.Conv2d(16, 16, 1), nn.ReLU(), nn.Conv2d(16, 5, 1)).eval()
            self._compare(net, torch.randn(1, 3, 18, 18), None)

    def _compare(self, net: nn.Module, x: torch.Tensor, step: int | None) -> None:
        spec = parse_graph(*capture_graph(net, x))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = save_graph_checkpoint(net, x, root / "net.pth")
            options = {"precision": "int8", "q28": True, "optimize": "manual",
                       "ram_budget_bytes": 65536, "runtime_target": "portable"}
            with patch.object(graph_handoff, "candidates", return_value=()):
                old = convert_checkpoint(checkpoint, root / "before", **options)
            new = convert_checkpoint(checkpoint, root / "after", **options)
            self.assertLess(new["workspace_bytes_lower_bound"], old["workspace_bytes_lower_bound"])
            event = new["forward_overwrites"][0]
            if step is None:
                self.assertEqual(event["kind"], "maxpool")
                self.assertLessEqual(event["base_bytes"], event["input_bytes"])
            else:
                side = x.shape[-1]
                output_area = ((side + step - 1) // step) ** 2
                for channel in range(24):
                    end = event["base_bytes"] + 4 * output_area * (channel + 1)
                    first = event["input_bytes"] + channel * side * side
                    self.assertLessEqual(end, first)

            vectors = [x.numpy(), -x.numpy(), x.numpy() * 1000, np.zeros_like(x.numpy())]
            scores = []
            for name in ("before", "after"):
                runner = ExportedModel(root / name, spec, "int8", ("-O3", "-ffp-contract=off"))
                try:
                    scores.append([runner.run(row, "run_quantized").tobytes() for row in vectors])
                finally:
                    runner.close()
            self.assertEqual(*scores)
