"""End-to-end imports without training code, layout projections and ownership guards."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import prepare_graph
import test_model_converter as native
import torch
from model_converter import ConversionError, convert_checkpoint, graph_handoff, graph_ir
from model_converter.graph_recipe import bind_recipe, read_recipe, vision_names
from model_converter.graph_resources import plan_layout
from model_converter.loaders import load_checkpoint, tensor_state
from torch import nn


class Partitions(nn.Module):
    def forward(self, x):
        left, right = x.chunk(2, 1)
        shuffled = torch.channel_shuffle(torch.cat([right, left], 1), 2)
        n, c, h, w = shuffled.size()
        view = shuffled.view(n, 2, c // 2, h, w)
        y = view.transpose(2, 1).contiguous().view(n, c, h, w)
        parts = torch.split(y, [1, 3, 4], dim=-3)
        short = torch.chunk(parts[1], 2, dim=1)
        return torch.cat([parts[-1], short[1], short[0], parts[0]], dim=1)


class RecipeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=native.TEST_BUILD_DIR)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.graph = {"input_shape": [1, 3], "output": 1, "nodes": [
            {"op": "linear", "inputs": [-1], "params": {"weight": "model.weight"}},
            {"op": "relu", "inputs": [0]},
        ]}
        self.tensor = torch.tensor([[1., 2., -3.], [-0.5, 0., 1.]])

    def exported(self, path, folder, *, target="auto", flags=()):
        spec = graph_ir.parse_graph(*load_checkpoint(path)[:2])
        dest = self.root / folder
        manifest = convert_checkpoint(path, dest, precision="fp32", runtime_target=target,
                                      optimize="manual", bundle_runtime=True)
        binary = native.ExportedModel(dest, spec, "fp32", flags)
        self.addCleanup(binary.close)
        return binary, manifest

    def test_nonexecuting_recipe(self):
        recipe = self.root / "manual.json"
        recipe.write_text(json.dumps(self.graph), encoding="utf-8")
        for wrapper in ("net", "model", "weights", "model_state_dict"):
            checkpoint, output = self.root / (wrapper + ".ckpt"), self.root / (wrapper + ".pth")
            torch.save({wrapper: {"model.weight": self.tensor}}, checkpoint)
            with patch.object(prepare_graph, "_construct", side_effect=AssertionError):
                prepare_graph.prepare(checkpoint, None, None, output, graph_json=recipe)
            state, meta, _ = load_checkpoint(output)
            self.assertTrue(torch.equal(state["p0"], self.tensor))
            self.assertEqual(meta["nodes"][-1]["shape"], [1, 2])
        self.assertIn("mobilenet_v3_small", vision_names())
        net, _ = self.exported(output, "manual")
        result = net.run(np.array([0, 1, 1], np.float32), "run_fp32")
        np.testing.assert_array_equal(result, [0, 1])

    def test_safe_format_and_ambiguity(self):
        from safetensors.torch import save_file

        path = self.root / "other.safetensors"
        save_file({"weight": self.tensor}, str(path))
        state, metadata, _ = load_checkpoint(path)
        self.assertTrue(torch.equal(state["weight"], self.tensor))
        self.assertNotIn("schema", metadata)
        with self.assertRaisesRegex(ConversionError, "Ambiguous"):
            tensor_state({"net": state, "state_dict": state})
        path.write_bytes(b"invalid")
        with patch("torch.load", side_effect=AssertionError), self.assertRaises(ConversionError):
            load_checkpoint(path, trusted_module=True)

    def test_no_forward_guess(self):
        path = self.root / "mobilenet_v3_small-047dcff4.pth"
        torch.save({"weight": self.tensor}, path)
        _, metadata, _ = load_checkpoint(path)
        self.assertNotIn("schema", metadata)
        recipe = self.root / "bad.json"
        recipe.write_text('{"output":0,"output":1}', encoding="utf-8")
        with self.assertRaisesRegex(ConversionError, "Duplicate"):
            read_recipe(recipe)
        for weights in ({}, {"model.weight": self.tensor.T},
                        {"model.weight": self.tensor, "extra": self.tensor}):
            with self.assertRaises(ConversionError):
                bind_recipe(weights, self.graph)
        self.graph["nodes"][1]["inputs"] = [1]
        with self.assertRaises(ConversionError):
            bind_recipe({"model.weight": self.tensor}, self.graph)

    def test_permutations_and_splits(self):
        net = nn.Sequential(nn.Conv2d(8, 8, 1), Partitions(), nn.ChannelShuffle(4),
                            nn.PixelUnshuffle(2), nn.ChannelShuffle(8), nn.PixelShuffle(2)).eval()
        x = torch.arange(8 * 6 * 4).float().reshape(1, 8, 6, 4) / 64
        path = graph_ir.save_graph_checkpoint(net, x, self.root / "partitions.pth")
        binary, _ = self.exported(path, "portable", target="portable")
        np.testing.assert_allclose(binary.run(x.numpy(), "run_fp32"),
                                   net(x).detach().flatten().numpy(), atol=2e-6, rtol=2e-6)

    def test_grouped_view_is_not_a_general_rank_five_tensor(self):
        class Invalid(nn.Module):
            def forward(self, x):
                return x.view(1, 2, 3, 4, 5).transpose(1, 3).contiguous().view(1, 6, 4, 5)

        with self.assertRaises(ConversionError):
            graph_ir.capture_graph(Invalid().eval(), torch.ones(1, 6, 4, 5))

    def test_float_handoff_and_border(self):
        x = torch.linspace(-1, 1, 3 * 35 * 37).reshape(1, 3, 35, 37)
        for i, reduce in enumerate((nn.MaxPool2d(3, 2, 1),
                                    nn.Conv2d(8, 8, 3, stride=2, padding=1, groups=8))):
            model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), reduce).eval()
            path = graph_ir.save_graph_checkpoint(model, x, self.root / f"shrink{i}.pth")
            binary, meta = self.exported(path, str(i))
            self.assertTrue(meta["forward_overwrites"])
            for values in (x, x.flip(-1), -x):
                np.testing.assert_allclose(binary.run(values.numpy(), "run_fp32"),
                                           model(values).detach().flatten().numpy(),
                                           atol=3e-6, rtol=3e-6)

    def test_reject_shared_inputs_and_overlapping_padding(self):
        class Skip(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 8, 1)
                self.pool = nn.MaxPool2d(3, 2, 1)

            def forward(self, x):
                y = self.conv(x)
                pooled = self.pool(y)
                return pooled + y[:, :, ::2, ::2]

        for net in (Skip(), nn.Sequential(nn.Conv2d(3, 8, 1), nn.MaxPool2d(5, 2, 2))):
            state, graph = graph_ir.capture_graph(net.eval(), torch.ones(1, 3, 11, 13))
            spec = graph_ir.parse_graph(state, graph)
            layout = plan_layout(spec, "fp32")
            self.assertNotIn("forward_overwrites", layout.locations)
            if not isinstance(net, Skip):
                self.assertEqual(graph_handoff.spatial_candidates(spec, layout.plan), ())
