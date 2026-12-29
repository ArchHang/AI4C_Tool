"""Structural, numerical and resource checks for the pointwise compression paths."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from test_model_converter import ExportedModel
from model_converter import (
    ConversionError, convert_checkpoint, pointwise_mask, prune_bottlenecks, save_graph_checkpoint,
)
from model_converter.graph_indexed import encode
from model_converter.graph_ir import parse_graph
from model_converter.loaders import load_checkpoint


class _Bottleneck(nn.Module):
    def __init__(self, *, branch=False):
        super().__init__()
        self.expand = nn.Sequential(nn.Conv2d(8, 192, 1), nn.BatchNorm2d(192), nn.Hardswish())
        self.spatial = nn.Sequential(nn.Conv2d(192, 192, 3, padding=1, groups=192),
                                     nn.BatchNorm2d(192), nn.Hardswish())
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(192, 16, 1), nn.ReLU(),
                                  nn.Conv2d(16, 192, 1), nn.Hardsigmoid())
        self.out = nn.Sequential(nn.Conv2d(192, 8, 1), nn.BatchNorm2d(8))
        self.branch = branch

    def forward(self, x):
        expanded = self.expand(x)
        values = self.spatial(expanded)
        result = self.out(self.gate(values) * values) + x
        return result + expanded[:, :8] if self.branch else result


def _tower(pattern):
    layers = [nn.Conv2d(1, 64, 3, padding=1), nn.ReLU()]
    for _ in range(4):
        layer = nn.Conv2d(64, 64, 1)
        with torch.no_grad():
            layer.weight.mul_(pointwise_mask(layer.weight, pattern=pattern))
        layers.extend((layer, nn.ReLU()))
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 4)).eval()


class ConvPruningTests(unittest.TestCase):
    def test_masks_and_explicit_zero_padding(self):
        for pattern, count in (("2:4", 32), ("3:4", 48), ("block25", 48), ("block50", 32)):
            weights = torch.ones(8, 64, 1, 1)
            mask = pointwise_mask(weights, pattern=pattern)
            self.assertTrue((mask.sum(1) == count).all())
            self.assertTrue(mask[0].equal(mask[3]))
            self.assertTrue(weights.eq(1).all())
            if pattern.startswith("block"):
                self.assertTrue((mask.reshape(8, -1, 4).sum(2) % 4 == 0).all())
            else:
                self.assertTrue((mask.reshape(8, -1, 4).sum(2) == count // 16).all())
            codes = (mask.numpy() * np.int8(-127)).astype(np.int8)
            codes[:4] = 0
            packed, indices = encode(codes, count)
            unpacked = np.zeros((8, 64), np.int8)
            np.put_along_axis(unpacked, indices.repeat(4, axis=0), packed, axis=1)
            np.testing.assert_array_equal(unpacked, codes.reshape(8, 64))

    def test_reject_bad_pitch_and_nonfinite_weights(self):
        for shape in ((8, 32), (4, 4, 3, 3), (3, 4, 1, 1), (8, 9, 1, 1)):
            with self.assertRaises(ConversionError):
                pointwise_mask(torch.ones(shape))
        with self.assertRaises(ConversionError):
            pointwise_mask(torch.full((4, 4, 1, 1), float("nan")))
        codes = np.ones((8, 64, 1, 1), np.int8)
        for kept in (-1, 0, 2, 31, 64):
            with self.assertRaises(ConversionError):
                encode(codes, kept)
        codes[:] = 0
        codes[0, 0] = -128
        with self.assertRaises(ConversionError):
            encode(codes, 32)

    def test_export_matches_same_weight_dense_with_boundary_inputs(self):
        opts = dict(bundle_runtime=True, precision="int8", optimize="flash", q28=True)
        rng = np.random.default_rng(182)
        for pattern, side in (("2:4", 8), ("block50", 7)):
            example = torch.zeros(1, 1, side, side)
            count = side * side
            inputs = [np.zeros(count), np.full(count, -1.0), np.linspace(-12, 12, count),
                      rng.standard_normal(count), rng.standard_normal(count) * 1e-8]
            with self.subTest(pattern=pattern), TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
                torch.manual_seed(49)
                root = Path(tmp)
                checkpoint = root / "image.pth"
                save_graph_checkpoint(_tower(pattern), example, checkpoint)
                packed = convert_checkpoint(checkpoint, root / "packed", **opts)
                with patch("model_converter.graph_indexed.select", side_effect=lambda _, v, o: v):
                    dense = convert_checkpoint(checkpoint, root / "dense", **opts)
                self.assertEqual(dense["parameter_bytes"] - packed["parameter_bytes"], 6144)
                self.assertEqual(packed["indexed_pointwise"]["saved_bytes"], 6144)
                self.assertEqual(dense["workspace_bytes_lower_bound"], packed["workspace_bytes_lower_bound"])
                results = []
                for name in ("packed", "dense"):
                    lib = ExportedModel(root / name, SimpleNamespace(dimensions={"num_classes": 4}), "int8")
                    try:
                        results.append([lib.run(x.astype("f"), "run_quantized").tobytes() for x in inputs])
                    finally:
                        lib.close()
                self.assertEqual(*results)

    def test_underfilled_savings_and_nonintegral_planes_keep_dense_layout(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(50)
            root = Path(tmp)
            for pattern, size in (("3:4", 8), ("block25", 8), ("2:4", 9)):
                save_graph_checkpoint(_tower(pattern), torch.zeros(1, 1, size, size), root / "net.pth")
                manifest = convert_checkpoint(root / "net.pth", root / f"out{size}{pattern[-1]}",
                                              precision="int8", optimize="flash", q28=True)
                self.assertNotIn("indexed_pointwise", manifest)

    def test_se_rewrite_validates_edges_and_preserves_io(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(51)
            path = Path(tmp)
            example = torch.randn(1, 8, 4, 4)
            np.save(path / "fit.npy", example.repeat(3, 1, 1, 1).numpy())
            ck = path / "a.pth"
            out = path / "b.pth"
            save_graph_checkpoint(_Bottleneck().eval(), example, ck)
            sha = ck.read_bytes()
            info = prune_bottlenecks(ck, out, path / "fit.npy")
            self.assertEqual(info["blocks"][0]["after"], 168)
            self.assertEqual(sha, ck.read_bytes())
            state, graph, _ = load_checkpoint(out)
            self.assertEqual(parse_graph(state, graph).dimensions["output_shape"], list(example.shape))
            self.assertEqual(graph["nodes"][3]["attrs"]["groups"], 168)
            with self.assertRaises(ConversionError):
                prune_bottlenecks(ck, out, path / "fit.npy")
            save_graph_checkpoint(_Bottleneck(branch=True).eval(), example, ck)
            with self.assertRaises(ConversionError):
                prune_bottlenecks(ck, path / "unsafe.pth", path / "fit.npy")
            self.assertFalse((path / "unsafe.pth").exists())
