"""Forward graph capture, safe file round-trips and fail-closed operator contracts."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_converter import ConversionError, save_graph_checkpoint
from model_converter.graph_ir import capture_graph, parse_graph
from model_converter.loaders import load_checkpoint


class _SharedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter = nn.Conv2d(4, 4, (3, 5), groups=4, padding=(1, 2), bias=False)

    def forward(self, x):
        branch = self.filter(x)
        branch = self.filter(F.relu6(branch, inplace=True))
        return branch + x


class _ImageHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _SharedBlock()
        self.pool = nn.AdaptiveAvgPool2d((1, 2))
        self.classifier = nn.Linear(8, 3)

    def forward(self, x):
        x = self.pool(self.block(x))
        return self.classifier(x.reshape(x.shape[0], -1))


class GraphCaptureTests(unittest.TestCase):
    def test_nested_residual_graph_and_shared_weights_round_trip(self):
        model = _ImageHead().eval()
        sample = torch.randn(1, 4, 7, 11)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "image.pth"
            self.assertEqual(path, save_graph_checkpoint(model, sample, path))
            state, metadata, _ = load_checkpoint(path)
            spec = parse_graph(state, metadata)
            self.assertEqual(spec.dimensions["input_shape"], [1, 4, 7, 11])
            self.assertEqual(spec.dimensions["output_shape"], list(model(sample).shape))
            nodes = metadata["nodes"]
            self.assertEqual([n["op"] for n in nodes],
                             ["conv2d", "relu6", "conv2d", "add", "adaptiveavgpool2d", "reshape", "linear"])
            self.assertEqual(nodes[0]["params"], nodes[2]["params"])
            self.assertEqual(nodes[3]["inputs"], [2, -1])
            self.assertEqual(len(state), 3)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_functional_operators_and_static_shape_queries(self):
        class Functional(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(4, 1, 3))
                self.output_weight = nn.Parameter(torch.randn(3, 8))

            def forward(self, x):
                x = F.conv1d(x, self.weight, groups=2, dilation=2, padding="same")
                x = F.max_pool1d(x, 3, 2, 1, ceil_mode=True)
                x = F.avg_pool1d(x, 3, 1, 1, count_include_pad=False)
                x = F.adaptive_avg_pool1d(x, 2)
                return F.linear(x.view(x.size(0), -1), self.output_weight)

        state, metadata = capture_graph(Functional().eval(), torch.randn(1, 2, 18))
        self.assertEqual(parse_graph(state, metadata).dimensions["output_shape"], [1, 3])
        self.assertEqual(metadata["nodes"][0]["attrs"]["padding"], [2])
        self.assertEqual(metadata["nodes"][1]["shape"], [1, 4, 10])

    def test_static_branches_and_shape_arithmetic_disappear(self):
        class Features(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(3, 5, 3, padding=1)
                self.norm = nn.BatchNorm1d(5)

            def forward(self, x):
                if x.dim() != 3 or x.ndim != x.ndimension():
                    return x
                y = self.norm(self.conv(x))
                n, c, width = y.size()
                if (y.size(-1) % 2 == 0 and len(y) == n
                        and torch.numel(y) == y.numel() == y.nelement()):
                    return y.reshape(n, c * width // 2, 2)
                return y.view(*y.shape[:2], width - 1 + 1)

        model = Features().eval()
        for width, expected in ((8, [1, 20, 2]), (9, [1, 5, 9])):
            x = torch.randn(1, 3, width)
            state, graph = capture_graph(model, x)
            self.assertEqual(len(graph["nodes"]), 3)
            spec = parse_graph(state, graph)
            self.assertEqual(spec.dimensions["output_shape"], expected)

    def test_shape_queries_after_recurrent_and_functional_calls(self):
        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.LSTM(3, 4, batch_first=True)
                self.head = nn.Linear(4, 3)

            def forward(self, x):
                y, _ = self.rnn(x)
                if y.size(-1) == self.head.weight.shape[1]:
                    y = F.linear(y, self.head.weight, self.head.bias)
                return y.reshape(y.shape[0], torch.numel(input=y))

        _, graph = capture_graph(Network().eval(), torch.randn(1, 5, 3))
        self.assertEqual(graph["nodes"][-1]["shape"], [1, 15])

    def test_paired_results_keep_only_values_and_recheck_future_users(self):
        class Features(nn.Module):
            def forward(self, x):
                pair = x.max(dim=-1)
                hi = pair.values
                n, width = hi.size()
                lo, _ = torch.min(x, -1)
                return (hi + pair[-2] - lo).view(n, width)

        state, graph = capture_graph(Features().eval(), torch.randn(1, 3, 6))
        ops = [node["op"] for node in graph["nodes"]]
        self.assertEqual(ops.count("adaptivemaxpool1d"), 1)
        self.assertEqual(ops.count("amin"), 1)
        self.assertEqual(parse_graph(state, graph).dimensions["output_shape"], [1, 3])

    def test_unsafe_overloads_indices_mutation_and_data_branches_fail(self):
        class Check(nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def forward(self, x):
                return self.fn(x)

        def uses_index(x):
            pair = x.max(1)
            values = pair[0]
            if values.shape[0] == 1:
                return values + pair.indices
            return values

        def aliases(x):
            pair = x.min(dim=1)
            a = pair.values
            return a.relu_() + pair[0]

        bad = (uses_index, aliases, lambda x: x.max(1),
               lambda x: x.min(1)[-1], lambda x: x.max(),
               lambda x: torch.max(x, -x),
               lambda x: F.max_pool1d(x, 2, return_indices=True)[1],
               lambda x: x.reshape(x.size(3), -1),
               lambda x: x.reshape(x.sum().item(), -1),
               lambda x: x if x.mean() > 0 else -x)
        for fn in bad:
            with self.subTest(fn=fn), self.assertRaises(ConversionError):
                capture_graph(Check(fn).eval(), torch.zeros(1, 3, 6))

    def test_malformed_graphs_and_tensors(self):
        state, metadata = capture_graph(nn.Sequential(nn.Conv2d(2, 4, 3), nn.ReLU()).eval(),
                                        torch.randn(1, 2, 5, 7))
        for field, bad in (("shape", [1, 4, 3, 4]), ("inputs", [1]), ("inputs", [False]),
                           ("op", "unknown"), ("params", {"weight": "missing"}), ("attrs", {})):
            item = deepcopy(metadata)
            item["nodes"][0][field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaisesRegex(ConversionError, "model_0"):
                parse_graph(state, item)
        for key, bad in (("groups", True), ("stride", [0, 1]), ("padding", [0, 2**31]),
                         ("dilation", [1]), ("mode", "circular")):
            item = deepcopy(metadata)
            item["nodes"][0]["attrs"][key] = bad
            with self.subTest(key=key), self.assertRaises(ConversionError):
                parse_graph(state, item)
        for changes in ({"output": -1}, {"output": 0}, {"input_shape": [1, 2, 2**31, 1]}):
            with self.subTest(changes=changes), self.assertRaises(ConversionError):
                parse_graph(state, {**metadata, **changes})
        for bad in (torch.zeros(1), torch.full_like(state["p0"], float("nan")),
                    state["p0"].to(torch.float16), state["p0"].to_sparse()):
            with self.subTest(dtype=bad.dtype), self.assertRaises(ConversionError):
                parse_graph({**state, "p0": bad}, metadata)
        with self.assertRaisesRegex(ConversionError, "unused weights"):
            parse_graph({**state, "unreferenced": torch.ones(2)}, metadata)

    def test_aliases_and_untraceable_behavior_rejected_before_publication(self):
        class Alias(nn.Module):
            def forward(self, x):
                value = x.relu()
                alias = value
                value += x
                return alias

        class Specialized(nn.Module):
            def forward(self, x):
                return x.relu() if isinstance(x, torch.Tensor) else x.sigmoid()

        cases = ((Alias().eval(), "aliases"), (Specialized().eval(), "FX trace differs"),
                 (nn.Softshrink().eval(), "Softshrink"), (nn.ReLU(), "eval mode"),
                 (nn.BatchNorm1d(2, track_running_stats=False).eval(), "statistics"))
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "model.pth"
            destination.write_bytes(b"previous checkpoint")
            for model, error in cases:
                with self.subTest(model=model), self.assertRaisesRegex(ConversionError, error):
                    save_graph_checkpoint(model, torch.ones(1, 2), destination)
                self.assertEqual(destination.read_bytes(), b"previous checkpoint")
            self.assertEqual(list(Path(directory).iterdir()), [destination])

    def test_identity_only_and_time_first_rnn(self):
        state, metadata = capture_graph(nn.Identity().eval(), torch.ones(1, 4))
        self.assertEqual(state, {})
        self.assertEqual(parse_graph(state, metadata).dimensions["num_classes"], 4)

        class TimeFirst(nn.Module):
            def __init__(self):
                super().__init__()
                self.recurrent = nn.RNN(3, 5, num_layers=2, bidirectional=True)

            def forward(self, x):
                sequence, _ = self.recurrent(x)
                return sequence[-1]

        state, metadata = capture_graph(TimeFirst().eval(), torch.randn(6, 1, 3))
        spec = parse_graph(state, metadata)
        self.assertEqual(spec.dimensions["output_shape"], [1, 10])
        self.assertEqual([n["op"] for n in metadata["nodes"]], ["rnn", "recurrent_view", "tensor_slice"])

    def test_image_to_sequence_axis_order_and_squeeze(self):
        class ImageSequence(nn.Module):
            def __init__(self):
                super().__init__()
                self.filter = nn.Conv2d(2, 4, 1)
                self.sequence = nn.LSTM(4, 3, batch_first=True)

            def forward(self, x):
                x = self.filter(x).permute(0, 2, 3, 1).contiguous().view(1, -1, 4)
                x, _ = self.sequence(x)
                x = torch.transpose(x, 1, -1)
                return x.unsqueeze(2).squeeze((0, 2))

        state, metadata = capture_graph(ImageSequence().eval(), torch.randn(1, 2, 3, 5))
        spec = parse_graph(state, metadata)
        self.assertEqual(spec.dimensions["output_shape"], [3, 15])
        perms = [n["attrs"]["dims"] for n in metadata["nodes"] if n["op"] == "permute"]
        self.assertEqual(perms, [[0, 2, 3, 1], [0, 2, 1]])
        for op, attrs in (("permute", dict(dims=[0, 1, 1, 3])), ("reshape", dict(shape=[1, 61]))):
            item = deepcopy(metadata)
            next(n for n in item["nodes"] if n["op"] == op)["attrs"] = attrs
            with self.subTest(op=op), self.assertRaises(ConversionError):
                parse_graph(state, item)

    def test_invalid_noncontiguous_views_and_mutating_aliases(self):
        class BadView(nn.Module):
            def forward(self, x):
                return x.transpose(2, 3).view(1, -1)

        class Mutating(nn.Module):
            def forward(self, x):
                y = x.relu()
                y.permute(0, 1, 3, 2).relu_()
                return y

        class GoodReshape(nn.Module):
            def forward(self, x):
                return torch.permute(x, (0, 1, -1, 2)).reshape(1, -1)

        sample = torch.randn(1, 2, 3, 5)
        for model, message in ((BadView(), "stride"), (Mutating(), "aliases")):
            with self.subTest(model=model), self.assertRaisesRegex(ConversionError, message):
                capture_graph(model.eval(), sample)
        state, metadata = capture_graph(GoodReshape().eval(), sample)
        self.assertEqual(parse_graph(state, metadata).dimensions["output_shape"], [1, 30])

    def test_capture_rejects_mutating_statistics_and_random_python_branch(self):
        class MutableStats(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm1d(2)

            def forward(self, x):
                self.bn.running_mean.add_(0.5)
                return self.bn(x)

        class RandomBranch(nn.Module):
            def forward(self, x):
                if torch.rand(()).item() < 1:
                    return x.tanh()
                return x.relu()

        sample = torch.ones(1, 2)
        model = MutableStats().eval()
        with self.assertRaisesRegex(ConversionError, "modified a model parameter or buffer"):
            capture_graph(model, sample)
        torch.testing.assert_close(model.bn.running_mean, torch.zeros(2))
        state_before = torch.get_rng_state()
        with self.assertRaisesRegex(ConversionError, "random numbers"):
            capture_graph(RandomBranch().eval(), sample)
        self.assertTrue(torch.equal(torch.get_rng_state(), state_before))

    def test_finite_input_producing_infinity_is_rejected(self):
        model = nn.Linear(1, 1, bias=False).eval()
        with torch.no_grad():
            model.weight.fill_(2)
        sample = torch.full((1, 1), torch.finfo(torch.float32).max)
        with self.assertRaisesRegex(ConversionError, "non-finite output"):
            capture_graph(model, sample)


if __name__ == "__main__":
    unittest.main()
