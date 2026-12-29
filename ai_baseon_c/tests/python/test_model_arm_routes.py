"""Check local Arm schedule bounds and C99 fallback equivalence on independent graphs."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_converter import api, arm_routes, graph_ir
from model_converter.errors import ConversionError
from test_model_converter import ExportedModel, TEST_BUILD_DIR


class LayerRouteTests(unittest.TestCase):
    """Use fresh, unnamed paths so no network identity can affect admission."""

    def _capture(self, height: int, width: int, step: int = 1):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(481)
            model = nn.Sequential(
                nn.Conv2d(23, 17, 1), nn.ReLU(),
                nn.Conv2d(17, 19, 3, stride=step, padding=1), nn.Softsign(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(19, 7),
            ).eval()
        data = torch.ones(1, 23, height, width)
        spec = graph_ir.parse_graph(*graph_ir.capture_graph(model, data))
        root = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(root.cleanup)
        folder = Path(root.name) / "out"
        ck = graph_ir.save_graph_checkpoint(model, data, folder.parent / "input.pth")
        meta = api.convert_checkpoint(ck, folder, precision="int8", optimize="manual",
                                      q28=True, bundle_runtime=True)
        return spec, folder, meta, (folder / "model.c").read_bytes()

    def test_source_geometry_and_core(self):
        """Reject a stale shape and never pass names or user flags to a compiler."""
        _, _, meta, source = self._capture(2, 2)
        plans = arm_routes.variants(meta, source, "a35")
        self.assertIn("shortvec", plans)
        self.assertIn("-DNN_GRAPH_PATCH_SHARED=1", plans["shared"]["switches"])
        self.assertIn("-DNN_GRAPH_PATCH_C=1", plans["localc"]["switches"])
        self.assertNotIn("shortvec", arm_routes.variants(meta, source, "m4"))
        self.assertEqual(plans["patch"]["switches"], ["-DNN_GRAPH_PATCH_TERMS=153"])
        self.assertNotIn("shortvec", arm_routes.variants(meta, source, "m7"))
        self.assertFalse(arm_routes.variants(meta, source, "a9"))
        self.assertFalse(arm_routes.variants(meta, b"", "a35"))
        stale = deepcopy(meta)
        stale["nodes"][0]["name"] = "untrusted -DOTHER=1"
        self.assertEqual(arm_routes.variants(stale, source, "a35"), plans)
        stale["nodes"][0]["shape"] = [1, 17, 3, 2]
        with self.assertRaises(ConversionError):
            arm_routes.variants(stale, source, "a35")

    def test_strided_and_oversized_windows_are_not_substituted(self):
        """Do not treat a downsampler as a unit-stride patch producer."""
        _, _, meta, source = self._capture(3, 3, 2)
        self.assertNotIn("patch", arm_routes.variants(meta, source, "m7"))
        _, _, meta, source = self._capture(3, 3)
        marker = b"NN_GRAPH_PATCH_TERMS >= 153"
        self.assertIn(marker, source)
        with self.assertRaises(ConversionError):
            arm_routes.variants(meta, source.replace(marker, b"NN_GRAPH_PATCH_TERMS >= 999"), "a35")

    def test_patch_and_short_plane_bit_exact(self):
        """Cover one-pixel corners, incomplete vector groups and an undersized patch."""
        rng = np.random.default_rng(917)
        for height, width in ((1, 1), (1, 4), (3, 3)):
            spec, folder, _, _ = self._capture(height, width)
            shape = (1, 23, height, width)
            batch = [np.full(shape, value, np.uint8) for value in (0, 127, 255)]
            batch.append(rng.integers(0, 256, size=shape, dtype=np.uint8))
            expected = None
            for switches in ([], ["-DNN_GRAPH_SHORT_DOT=1", "-DNN_GRAPH_PATCH_TERMS=153"],
                             ["-DNN_GRAPH_PATCH_TERMS=153", "-DNN_GRAPH_PATCH_SHARED=1"],
                             ["-DNN_GRAPH_PATCH_TERMS=153", "-DNN_GRAPH_PATCH_SHARED=1",
                              "-DNN_GRAPH_PATCH_C=1"],
                             ["-DNN_GRAPH_PATCH_TERMS=152", "-DNN_FORCE_SCALAR=1"]):
                guest = ExportedModel(folder, spec, "int8", extra_flags=switches)
                try:
                    scores = [guest.run(x).tobytes() for x in batch]
                finally:
                    guest.close()
                if expected is None:
                    expected = scores
                self.assertEqual(scores, expected)
