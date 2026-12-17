"""Host checks for the generated graph schedule, including its diagnostic fallbacks."""

import ctypes as ct
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from test_model_converter import ExportedModel
from model_converter import convert_checkpoint, save_graph_checkpoint, ConversionError
from model_converter.graph_ir import capture_graph, parse_graph
from model_converter.graph_plan import compact_intervals, make_plan
from model_converter.graph_resources import graph_resources


@contextmanager
def package(model, x, precision="both", **options):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        checkpoint = save_graph_checkpoint(model, x, path / "input.pth")
        spec = parse_graph(*capture_graph(model, x))
        # This suite compares the floating rescale kernel with unfused C.
        report = convert_checkpoint(checkpoint, path / "export", precision=precision,
                                    optimize="manual", **options)
        resource_options = {k: options[k] for k in ("depthwise_per_channel", "fp32_depthwise") if k in options}
        _, allocation = graph_resources(spec, precision, **resource_options)
        assert report["workspace_members"] == allocation["workspace_members"]
        for key in ("workspace_peak_node", "quant_scratch_node"):
            assert report[key] == allocation[key]
        native = ExportedModel(path / "export", spec, precision, ("-std=c11", "-fno-fast-math"))
        try:
            yield native, report
        finally:
            native.close()


def unoptimized(*args):
    plan = make_plan(*args)
    return replace(plan, direct_input=False, fused={}, reused={}, peaks={})


def depthwise_reference(x, layer):
    axes = tuple(range(2, x.ndim))
    sx = (x.abs().amax(axes, keepdim=True) / 127).clamp_min(1e-12)
    sw = (layer.weight.abs().amax(axes, keepdim=True) / 127).clamp_min(1e-12)
    codes = (x / sx).round().clamp(-127, 127).double()
    weights = (layer.weight / sw).round().clamp(-127, 127).double()
    conv = F.conv1d if x.ndim == 3 else F.conv2d
    dots = conv(codes, weights, stride=layer.stride, padding=layer.padding,
                dilation=layer.dilation, groups=layer.groups).float()
    result = dots * sw.transpose(0, 1) * sx.repeat_interleave(layer.out_channels // layer.groups, dim=1)
    if layer.bias is not None:
        result += layer.bias.view(1, -1, *([1] * len(axes)))
    return result


class Branches(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(9, 9)
        self.b = nn.Linear(9, 9)
        self.c = nn.Linear(9, 9)

    def forward(self, x):
        first = self.a(x)
        second = self.b(x.reshape(1, 9))
        overwrite = self.c(first)
        return first + second + overwrite + self.a(x)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 1)
        self.bn = nn.BatchNorm2d(4)

    def forward(self, x):
        y = self.conv(x)
        z = self.bn(y)
        return F.relu6(z) + y + z


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(334)

    def test_budget_locations_exclude_direct_input_and_track_largest_codes(self):
        model = nn.Sequential(nn.Conv1d(2, 2, 1), nn.Conv1d(2, 1, 1)).eval()
        spec = parse_graph(*capture_graph(model, torch.randn(1, 2, 5)))
        first, second = spec.metadata["nodes"]
        _, memory = graph_resources(spec, "int8")
        self.assertEqual(memory["workspace_peak_node"], second["name"])
        self.assertEqual(memory["quant_scratch_node"], first["name"])
        _, memory = graph_resources(spec, "fp32")
        self.assertIsNone(memory["quant_scratch_node"])
        single = parse_graph(*capture_graph(model[:1].eval(), torch.randn(1, 2, 5)))
        _, memory = graph_resources(single, "fp32")
        self.assertEqual(memory["workspace_peak_node"], single.metadata["nodes"][0]["name"])

    @torch.no_grad()
    def test_depthwise_multiplier_independent_steps_and_fused_bn(self):
        for dim in (1, 2):
            cls = nn.Conv1d if dim == 1 else nn.Conv2d
            bn = nn.BatchNorm1d if dim == 1 else nn.BatchNorm2d
            conv = cls(3, 6, 3, padding=2, dilation=2, stride=2, groups=3, bias=dim == 2)
            model = nn.Sequential(conv, bn(6), nn.Hardswish()).eval()
            model[1].running_mean.uniform_(-2, 2)
            model[1].running_var.uniform_(.5, 3)
            x = torch.randn(1, 3, *([9] * dim))
            x[:, 0] *= 200
            x[:, 1] *= .001
            x[:, 2].zero_()
            with self.subTest(dim=dim), package(model, x, depthwise_per_channel=True) as (c, report):
                members = {m["name"]: m["elements"] for m in report["workspace_members"]}
                self.assertEqual(members["codes"], 9**dim)
                self.assertEqual(len(report["graph_optimizations"]["conv_epilogues"][0]), 3)
                self.assertEqual(len(report["depthwise_per_channel_nodes"]), 1)
                for values in (x, -x, x * 0, x * 1e-15, x):
                    actual = c.run(values.numpy(), "run_quantized")
                    expected = model[1:](depthwise_reference(values, conv))
                    np.testing.assert_allclose(actual, expected.numpy().ravel(), rtol=5e-6, atol=3e-5)
                    np.testing.assert_allclose(c.run(values.numpy(), "run_fp32"),
                                               model(values).numpy().ravel(), rtol=5e-6, atol=3e-5)

    @torch.no_grad()
    def test_shared_codes_do_not_outlive_a_write(self):
        x = torch.randn(1, 9)
        model = Branches().eval()
        with package(model, x) as (c, report):
            self.assertEqual(len(report["graph_optimizations"]["shared_input_codes"]), 1)
            with patch("model_converter.graph_resources.make_plan", unoptimized), package(model, x) as (base, _):
                for values in (x, 127 * x, -x, x * 0, x):
                    np.testing.assert_array_equal(c.run(values.numpy(), "run_quantized"),
                                                  base.run(values.numpy(), "run_quantized"))

    @torch.no_grad()
    def test_private_fusion_and_direct_entry_are_bit_exact(self):
        model = nn.Sequential(nn.Conv2d(3, 7, 1), nn.BatchNorm2d(7), nn.ReLU6(),
                              nn.Conv2d(7, 7, 3, padding=1, groups=7), nn.BatchNorm2d(7),
                              nn.Hardswish(), nn.Conv2d(7, 3, 1)).eval()
        x = torch.randn(1, 3, 9, 13)
        opts = dict(input_scale=.03125, input_zero_point=107, depthwise_per_channel=False)
        with package(model, x, **opts) as (c, report):
            schedule = report["graph_optimizations"]
            self.assertTrue(schedule["direct_input"])
            self.assertEqual(len(schedule["conv_epilogues"]), 1)
            self.assertEqual(len(schedule["contiguous_post_passes"]), 1)
            self.assertEqual(len(schedule["producer_scales"]), 2)
            with patch("model_converter.graph_resources.make_plan", unoptimized), package(model, x, **opts) as (base, _):
                for values in (x, -x, x * 0, x * 19):
                    for entry in ("run_fp32", "run_quantized"):
                        np.testing.assert_array_equal(c.run(values.numpy(), entry), base.run(values.numpy(), entry))
                for data in (np.arange(x.numel()).astype(np.uint8),
                             np.full(x.numel(), 107, np.uint8), np.full(x.numel(), 255, np.uint8)):
                    expected = c.run((data.astype(np.float32) - 107) * np.float32(.03125), "run_quantized")
                    np.testing.assert_array_equal(c.run(data), expected)
                    np.testing.assert_array_equal(c.run(data), base.run(data))

    @torch.no_grad()
    def test_branch_rejects_destructive_fusion(self):
        x = torch.randn(1, 4, 5, 5)
        model = Residual().eval()
        with package(model, x) as (c, report):
            self.assertFalse(report["graph_optimizations"]["conv_epilogues"])
            np.testing.assert_allclose(c.run(x.numpy(), "run_fp32"), model(x).numpy().ravel(), atol=1e-6)

    @torch.no_grad()
    def test_fused_activation_cannot_hide_overflow(self):
        x = torch.ones(1, 1, 1)
        model = nn.Sequential(nn.Conv1d(1, 1, 1, bias=False), nn.BatchNorm1d(1), nn.ReLU6()).eval()
        model[0].weight.fill_(2)
        with package(model, x, input_scale=float(np.finfo(np.float32).max)) as (c, report):
            self.assertTrue(report["graph_optimizations"]["conv_epilogues"])
            for name, values in (("run_fp32", np.full(1, -np.finfo(np.float32).max, np.float32)),
                                 ("run_int8", np.full(1, 2, np.uint8)),
                                 ("run_quantized", np.full(1, np.nan, np.float32))):
                out = np.array([13], np.float32)
                rc = getattr(c.library, "ai_model_" + name)(values.ctypes.data, 1, out.ctypes.data, 1,
                                                            ct.byref(c.workspace))
                self.assertEqual(rc, 3)
                self.assertEqual(out[0], 13)

    def test_interval_packing_preserves_all_overlapping_ranges(self):
        rng = np.random.default_rng(60)
        for size in (3, 8, 31, 80):
            counts = {i: int(rng.integers(1, 200)) for i in range(size)}
            ends = {i: int(rng.integers(i, size)) for i in counts}
            naive = {i: sum(counts[k] for k in range(i)) for i in counts}
            offsets, capacity = compact_intervals(naive, {i: i for i in counts}, ends,
                                                  counts, sum(counts.values()))
            self.assertLessEqual(capacity, sum(counts.values()))
            for i in counts:
                self.assertLessEqual(offsets[i] + counts[i], capacity)
                for j in range(i + 1, ends[i] + 1):
                    self.assertTrue(offsets[i] + counts[i] <= offsets[j]
                                    or offsets[j] + counts[j] <= offsets[i])

    def test_transient_write_lifetimes_and_aliases(self):
        """Simulate every write and read, including aliases extending their owner's life."""
        rng = np.random.default_rng(1215)
        for _ in range(120):
            n = int(rng.integers(3, 38))
            aliases = {i: i for i in range(n)}
            ends = {i: int(rng.integers(i, n)) for i in range(n)}
            spans = dict(ends)
            for i in range(1, n):
                if rng.random() < .25:
                    owner = aliases[i] = aliases[i - 1]
                    spans[owner] = max(spans[owner], ends[i])
                    del spans[i]
            live = {i: int(rng.integers(1, 39)) for i in spans}
            writes = {i: live[i] * int(rng.integers(1, 5)) for i in spans}
            naive = {i: sum(writes[j] for j in spans if j < root)
                     for i, root in aliases.items()}
            offsets, size = compact_intervals(naive, aliases, ends, writes,
                                              sum(writes.values()), live=live)
            for i, root in aliases.items():
                self.assertEqual(offsets[i], offsets[root])
                ranges = sorted((offsets[j], offsets[j] + (writes[j] if j == i else live[j]))
                                for j in spans if j <= i <= spans[j])
                self.assertLessEqual(ranges[-1][1], size)
                self.assertTrue(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])))

    def test_invalid_channel_policy(self):
        x = torch.rand(1, 2, 4)
        model = nn.Conv1d(2, 2, 1, groups=2).eval()
        spec = parse_graph(*capture_graph(model, x))
        for precision, fp, value in (("int8", False, 1), ("fp32", False, True), ("both", True, True)):
            with self.assertRaises(ConversionError):
                graph_resources(spec, precision, fp, value)

    def test_scheduling_rejects_missing_or_forward_references(self):
        model = nn.Conv2d(2, 3, 1).eval()
        spec = parse_graph(*capture_graph(model, torch.ones(1, 2, 3, 3)))
        for sources in ([], [0], [-2], [False]):
            spec.metadata["nodes"][0]["inputs"] = sources
            with self.assertRaisesRegex(ConversionError, "previously computed"):
                graph_resources(spec, "int8")
