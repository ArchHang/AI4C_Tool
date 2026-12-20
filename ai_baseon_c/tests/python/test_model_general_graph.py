"""End-to-end graph exports for ordinary image/sequence models and training weights."""

from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from test_model_converter import ExportedModel
from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.loaders import load_checkpoint
from model_converter.schema import parse_spec
import prepare_graph


class SequenceHead(nn.Module):
    def __init__(self, kind, batch_first, bias=True):
        super().__init__()
        self.batch_first = batch_first
        self.lstm = kind == "lstm"
        rnn = nn.LSTM if self.lstm else nn.RNN
        options = {"nonlinearity": "relu" if kind == "relu" else "tanh"} if not self.lstm else {}
        self.encoder = rnn(3, 4, num_layers=2, bidirectional=True, batch_first=batch_first,
                           bias=bias, **options)
        self.readout = nn.Linear(4, 3)

    def forward(self, x):
        sequence, state = self.encoder(x)
        if self.lstm:
            hidden, cell = state
            selected = hidden[-2] + cell[-1]
        else:
            selected = state[-2] + state[-1]
        if self.batch_first:
            selected = selected + sequence[:, -1, ::2]
        else:
            selected = selected + sequence[-1, :, ::2]
        return self.readout(selected)


@contextmanager
def compiled(model, example, directory, precision="both", extra_flags=(), *, fixed_gates=None):
    checkpoint = save_graph_checkpoint(model.eval(), example, directory / "deployment.pth")
    package = directory / "package"
    convert_checkpoint(checkpoint, package, precision=precision, input_zero_point=128,
                       input_scale=1/64, fixed_gates=fixed_gates)
    state, metadata, _ = load_checkpoint(checkpoint)
    spec = parse_spec(state, metadata)
    binary = ExportedModel(package, spec, precision, extra_flags=extra_flags)
    try:
        yield binary
    finally:
        binary.close()


def _q(x, axis=None):
    """Quantize independently of converter code, keeping broadcast scales for matrix rows."""
    scale = np.maximum(np.max(np.abs(x), axis=axis, keepdims=True) / np.float32(127), np.float32(1e-12))
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int32), scale


def _affine(x, weights, bias=None):
    qx, sx = _q(x)
    qw, sw = _q(weights, axis=1)
    value = (qw @ qx).astype(np.float32) * sw[:, 0] * sx
    return value if bias is None else value + bias


def reference(model, x):
    """Separate step-by-step NumPy oracle. Keep sequence rows in physical time order."""
    params = {k: v.detach().numpy() for k, v in model.encoder.named_parameters()}
    h = model.encoder.hidden_size
    seq = x.reshape(-1, model.encoder.input_size)
    states, cells = [], []
    for layer in range(model.encoder.num_layers):
        rows = [[], []]
        for direction in (0, 1):
            suffix = f"_l{layer}" + ("_reverse" if direction else "")
            hidden, cell = np.zeros(h, np.float32), np.zeros(h, np.float32)
            for vector in seq[::-1] if direction else seq:
                gates = (_affine(vector, params["weight_ih" + suffix], params.get("bias_ih" + suffix))
                         + _affine(hidden, params["weight_hh" + suffix], params.get("bias_hh" + suffix)))
                if model.lstm:
                    i, f, g, o = np.split(gates, 4)
                    cell = cell / (1 + np.exp(-f)) + np.tanh(g) / (1 + np.exp(-i))
                    hidden = np.tanh(cell) / (1 + np.exp(-o))
                elif model.encoder.nonlinearity == "relu":
                    hidden = np.maximum(gates, 0)
                else:
                    hidden = np.tanh(gates)
                rows[direction].append(hidden)
            states.append(hidden)
            cells.append(cell)
        seq = np.concatenate((rows[0], rows[1][::-1]), axis=1)
    selected = states[-2] + (cells[-1] if model.lstm else states[-1]) + seq[-1, ::2]
    return _affine(selected, model.readout.weight.detach().numpy(), model.readout.bias.detach().numpy())


class GeneralGraphTests(unittest.TestCase):
    def test_deep_graph_helpers_propagate_late_failure_without_writing_output(self):
        model = nn.Sequential(*(nn.Conv2d(1, 1, 1, bias=False) for _ in range(20))).eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            for layer in model:
                layer.weight.fill_(1.0)
            model[-1].weight.fill_(4.0)
            sample = torch.ones(1, 1, 1, 1)
            with compiled(model, sample, Path(tmp)) as binary:
                source = (Path(tmp) / "package/model.c").read_text(encoding="utf-8")
                for mode, entry in (("fp32", "run_fp32"), ("int8", "run_quantized")):
                    self.assertIn(f"ai_model_{mode}_part_1(", source)
                    bad = np.array([1e38], dtype=np.float32)
                    output = np.array([123.0], dtype=np.float32)
                    run = getattr(binary.library, "ai_model_" + entry)
                    status = run(bad.ctypes.data, 1, output.ctypes.data, 1, ct.byref(binary.workspace))
                    self.assertEqual(status, 3)
                    self.assertEqual(output.item(), 123.0)
                    np.testing.assert_allclose(binary.run(sample.numpy(), entry), [4.0], rtol=3e-6)

    def test_wide_concat_preserves_offsets_across_outer_rows(self):
        class Wide(nn.Module):
            def __init__(self):
                super().__init__()
                self.relu = nn.ReLU()

            def forward(self, x):
                return torch.cat([x, self.relu(x)] * 13, dim=2)

        sample = torch.arange(-3, 3, dtype=torch.float32).reshape(1, 2, 3)
        model = Wide().eval()
        with tempfile.TemporaryDirectory() as tmp:
            with compiled(model, sample, Path(tmp), "fp32") as binary:
                np.testing.assert_array_equal(binary.run(sample.numpy(), "run_fp32"),
                                              model(sample).numpy().ravel())

    def test_spatial_tiles_and_size_build_match_at_both_padded_edges(self):
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = nn.Conv2d(4, 4, (1, 3), padding=(0, 1), groups=2)
            signs = torch.tensor([-1.0, 1.0])
            model.weight.copy_(signs.repeat(model.weight.numel() // 2).reshape_as(model.weight))
            model.bias.zero_()
            sample = ((torch.arange(4 * 2 * 11).reshape(1, 4, 2, 11) % 3) - 1).float()
            expected = model(sample).numpy().ravel()
            for name, flags in (("speed", ()), ("size", ("-Os",))):
                directory = root / name
                directory.mkdir()
                with self.subTest(build=name), compiled(model, sample, directory,
                                                       extra_flags=flags) as binary:
                    np.testing.assert_array_equal(binary.run(sample.numpy(), "run_fp32"), expected)
                    np.testing.assert_allclose(binary.run(sample.numpy(), "run_quantized"), expected,
                                               atol=3e-7, rtol=1e-7)

    def test_dilated_conv_padding_only_and_partial_windows(self):
        # With dilation 3, several padded windows never touch the single input row.
        # Unit weights/codes make the independent FP32 result exact in both modes.
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            model = nn.Conv2d(2, 2, (2, 3), stride=(1, 2), padding=(4, 5),
                              dilation=(3, 2), groups=2)
            model.weight.fill_(1.0)
            model.bias.copy_(torch.tensor([2.0, -3.0]))
            sample = torch.tensor([[[[1.0, -1.0, 0.0]], [[-1.0, 1.0, 1.0]]]])
            expected = model(sample).numpy().ravel()
            with compiled(model, sample, Path(tmp)) as binary:
                np.testing.assert_array_equal(binary.run(sample.numpy(), "run_fp32"), expected)
                np.testing.assert_allclose(binary.run(sample.numpy(), "run_quantized"), expected,
                                           rtol=0, atol=3e-7)

    def test_extreme_weight_and_small_input_keep_a_finite_int8_dot_product(self):
        layers = (nn.Linear(1, 1, bias=False), nn.Conv1d(1, 1, 1, bias=False),
                  nn.Conv2d(1, 1, 1, bias=False))
        shapes = ((1, 1), (1, 1, 1), (1, 1, 1, 1))
        for net, shape in zip(layers, shapes):
            with torch.no_grad(), self.subTest(layer=type(net).__name__), tempfile.TemporaryDirectory() as tmp:
                net.weight.fill_(1e38)
                sample = torch.full(shape, -2e-5)
                with compiled(net, sample, Path(tmp)) as binary:
                    actual = binary.run(sample.numpy(), "run_quantized")
                    np.testing.assert_allclose(actual, net(sample).numpy().ravel(), atol=0, rtol=3e-7)
                    overflow = np.full(shape, 10, np.float32)
                    out = np.array([123], dtype=np.float32)
                    status = binary.library.ai_model_run_quantized(
                        overflow.ctypes.data, 1, out.ctypes.data, 1, ct.byref(binary.workspace))
                    self.assertEqual(status, 3)
                    self.assertEqual(out.item(), 123)

    def test_large_recurrent_weights_do_not_overflow_finite_gate_projections(self):
        class Sequence(nn.Module):
            def __init__(self, kind):
                super().__init__()
                self.cell = kind(1, 1, bias=False, batch_first=True)

            def forward(self, x):
                return self.cell(x)[0]

        for kind in (nn.RNN, nn.LSTM):
            with self.subTest(kind=kind), torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
                model = Sequence(kind).eval()
                model.cell.weight_ih_l0.fill_(1e38)
                model.cell.weight_hh_l0.zero_()
                sample = torch.full((1, 1, 1), 2e-5)
                with compiled(model, sample, Path(tmp) / "float", fixed_gates=False) as binary:
                    actual = binary.run(sample.numpy(), "run_quantized")
                    np.testing.assert_allclose(actual, model(sample).numpy().ravel(), atol=2e-7)
                # All gates saturate to one. LSTM's final tanh(1) is exactly
                # a table knot, so its nearest Q20 code is known independently.
                expected = 1.0 if kind is nn.RNN else round(np.tanh(1.0) * (1 << 20)) / (1 << 20)
                with compiled(model, sample, Path(tmp) / "auto") as binary:
                    actual = binary.run(sample.numpy(), "run_quantized")
                    np.testing.assert_array_equal(actual, [expected])

    def test_padded_empty_max_window_and_signed_average_divisors(self):
        empty = nn.Sequential(nn.MaxPool1d(2, 1, padding=1, dilation=2), nn.ReLU()).eval()
        sample = torch.ones(1, 1, 1)
        self.assertEqual(empty(sample).item(), 0)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ConversionError, "only padding"):
            save_graph_checkpoint(empty, sample, Path(tmp) / "unsupported.pth")
        for divisor in (-3, 2**62 + 2**38 + 1, -(2**63)):
            with self.subTest(divisor=divisor), tempfile.TemporaryDirectory() as tmp:
                model = nn.AvgPool2d(2, divisor_override=divisor)
                sample = torch.ones(1, 1, 4, 4)
                with compiled(model, sample, Path(tmp), "fp32") as binary:
                    np.testing.assert_array_equal(binary.run(sample.numpy(), "run_fp32"),
                                                  model(sample).numpy().ravel())

    def test_stacked_layers_return_all_time_steps_across_helper_boundaries(self):
        class FullSequence(nn.Module):
            def __init__(self, layers):
                super().__init__()
                self.stack = nn.LSTM(2, 3, num_layers=layers, bidirectional=True)

            def forward(self, x):
                return self.stack(x)[0]

        torch.manual_seed(46)
        for layers in (3, 4):
            model = FullSequence(layers).eval()
            sample = torch.randn(7, 1, 2)
            with self.subTest(layers=layers), torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
                with compiled(model, sample, Path(tmp)) as binary:
                    if layers == 4:
                        source = (Path(tmp) / "package/model.c").read_text(encoding="utf-8")
                        self.assertIn("ai_model_advance_int8_part_1(", source)
                        self.assertIn("ai_model_advance_int8_part_1(workspace, chunk)", source)
                    frame = np.arange(14, dtype=np.uint8) * 19
                    decoded = (frame.astype(np.float32) - 128) * np.float32(1 / 64)
                    np.testing.assert_array_equal(
                        binary.run(frame, "run_int8").view(np.uint32),
                        binary.run(decoded, "run_quantized").view(np.uint32),
                    )
                    expected = model(sample).numpy().reshape(-1)
                    np.testing.assert_allclose(binary.run(sample.numpy(), "run_fp32"), expected, atol=2e-6)
                    np.testing.assert_allclose(binary.run(sample.numpy(), "run_quantized"), expected, atol=.01)

    def test_recurrent_native_fp32_and_independent_int8_gates(self):
        torch.manual_seed(1237)
        rng = np.random.default_rng(413)
        for kind, layout, bias in (("relu", True, True), ("tanh", False, False),
                                   ("lstm", True, False), ("lstm", False, True)):
            model = SequenceHead(kind, layout, bias).eval()
            shape = (1, 5, 3) if layout else (5, 1, 3)
            example = torch.randn(*shape)
            with self.subTest(kind=kind, batch_first=layout, bias=bias), tempfile.TemporaryDirectory() as tmp:
                with compiled(model, example, Path(tmp)) as binary, torch.no_grad():
                    samples = [rng.integers(0, 256, shape, dtype=np.uint8), np.full(shape, 128, np.uint8)]
                    # Repeat the first frame after zeros to exercise reset and scratch reuse.
                    for codes in [*samples, samples[0]]:
                        x = (codes.astype(np.float32) - 128) / 64
                        eager = model(torch.from_numpy(x)).numpy().ravel()
                        actual = binary.run(x, "run_fp32")
                        quantized = binary.run(x, "run_quantized")
                        np.testing.assert_allclose(actual, eager, rtol=1e-5, atol=2e-6)
                        np.testing.assert_allclose(quantized, reference(model, x), rtol=1e-5, atol=3e-6)
                        np.testing.assert_array_equal(quantized, binary.run(codes, "run_int8"))
                        np.testing.assert_allclose(quantized, eager, rtol=0, atol=.025)

    def test_separate_fp32_and_int8_packages(self):
        torch.manual_seed(103)
        model = SequenceHead("lstm", True).eval()
        x = torch.randn(1, 5, 3)
        for precision in ("fp32", "int8"):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as tmp:
                with compiled(model, x, Path(tmp), precision) as binary:
                    expected = model(x).detach().numpy().ravel() if precision == "fp32" else reference(model, x.numpy())
                    np.testing.assert_allclose(binary.run(x.numpy(), "run"), expected, atol=3e-6)

    def test_prepare_lists_all_mismatch_categories_and_reports_forward_location(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / "weights.pth", root / "result.pth"
            module = "ai4c_test_import_checks"
            code = root / (module + ".py")
            code.write_text(
                "from torch import nn\n"
                "class Classifier(nn.Linear):\n"
                "    def forward(self, x):\n"
                "        if x.sum() > 0: return x\n"
                "def build(): return Classifier(3, 4)\n"
                "def helper(x): return x.max(dim=1).indices\n"
                "def stack(): return nn.Sequential(nn.Linear(3,4), nn.Linear(4,2))\n",
                encoding="utf-8")
            sys.path.insert(0, folder)
            self.addCleanup(sys.path.remove, folder)
            self.addCleanup(sys.modules.pop, module, None)
            torch.save({"0.weight": torch.ones(2, 3), "0.bias": torch.ones(4, dtype=torch.float64),
                        "extra": torch.ones(1)}, source)
            report = {}
            with self.assertRaisesRegex(ConversionError, "does not match"):
                prepare_graph.prepare(source, module + ":stack", [1, 3], output, report=report)
            self.assertEqual([row["status"] for row in report["checks"]],
                             ["passed", "passed", "passed", "failed", "not_run"])
            self.assertEqual([item["count"] for item in report["checks"][3]["issues"]], [2, 1, 1, 1])
            torch.save(nn.Linear(3, 4).state_dict(), source)
            with self.assertRaisesRegex(ConversionError, "control flow"):
                prepare_graph.prepare(source, module + ":build", [1, 3], output, report=report)
            self.assertEqual(report["checks"][4]["location"], code.name + ":4")
            self.assertIn("FX", report["action"])
            self.assertEqual([row["status"] for row in report["path_checks"]],
                             ["blocked", "potential"])
            np.save(root / "bad.npy", np.array([[np.nan]], dtype=np.float32))
            with self.assertRaisesRegex(ConversionError, "finite"):
                prepare_graph.prepare(source, module + ":build", None, output,
                                      example_input=root / "bad.npy", report=report)
            self.assertEqual(report["checks"][0]["status"], "failed")
            self.assertNotIn("path_checks", report)
            self.assertFalse(output.exists())

    def test_source_review_matches_import_and_resolved_paths_only(self):
        """An import through an alias must not pick up another file of the same name."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "alias").mkdir()
            source = root / "alias" / ".." / "model.py"
            source.write_text("def build(): return None\n", encoding="utf-8")
            module = SimpleNamespace(__file__=str(source))
            with patch.dict(sys.modules, {"ai4c_path_alias": module}):
                _, trace = prepare_graph._source_review("ai4c_path_alias:build")
            self.assertIsNotNone(trace)

            # Drive the trace callbacks directly so this also runs under a debugger.
            frame = SimpleNamespace(f_code=SimpleNamespace(), f_lineno=1)
            for filename in (source, source.resolve()):
                with self.subTest(filename=filename):
                    frame.f_code.co_filename = str(filename)
                    on_line = trace._on_call(frame, "call", None)
                    self.assertIsNotNone(on_line)
                    self.assertEqual(trace.location, "model.py:1")
                    on_line(frame, "return", None)
                    self.assertIsNone(trace.location)

            frame.f_code.co_filename = str(root / "other" / source.name)
            self.assertIsNone(trace._on_call(frame, "call", None))

    def test_compatibility_reports_only_confirmed_forward_blockers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / "weights.pth", root / "graph.pth"
            module = "ai4c_path_example"
            code = root / (module + ".py")
            code.write_text(
                "from torch import nn\n"
                "class Classifier(nn.Linear):\n"
                "    def forward(self, x):\n"
                "        if x.dim() == 2:\n"
                "            return x.max(dim=1, keepdim=True).values\n"
                "        return x.min(dim=1).indices\n"
                "def unused(x): return x.max(dim=0).indices\n"
                "def build(): return Classifier(3, 4)\n", encoding="utf-8")
            sys.path.insert(0, folder)
            self.addCleanup(sys.path.remove, folder)
            self.addCleanup(sys.modules.pop, module, None)
            torch.save(nn.Linear(3, 4).state_dict(), source)
            report = {}
            before = sys.gettrace()
            prepare_graph.prepare(source, module + ":build", [1, 3], output,
                                  report=report)
            self.assertIs(sys.gettrace(), before)
            statuses = {row["location"]: row["status"]
                        for row in report["path_checks"]}
            if before is None:
                for line, status in ((4, "info"), (5, "info"),
                                     (6, "inactive"), (7, "inactive")):
                    self.assertEqual(statuses[f"{code.name}:{line}"], status)
            else:
                self.assertEqual(set(statuses.values()), {"potential"})
            original = output.read_bytes()
            with self.assertRaisesRegex(ConversionError, "indices"):
                prepare_graph.prepare(source, module + ":build", [1, 3, 4],
                                      output, report=report)
            self.assertEqual(original, output.read_bytes())
            self.assertIs(sys.gettrace(), before)
            rows = [row for row in report["path_checks"]
                    if row["status"] == "blocked"]
            self.assertEqual(len(rows), 1)
            if before is None:
                self.assertEqual(rows[0]["location"], f"{code.name}:6")
            # A debugger owns the current trace callback. Conversion still
            # works, but the report must not claim which lines were skipped.
            def debugger(frame, event, arg):
                return None

            if before is None:
                try:
                    sys.settrace(debugger)
                    prepare_graph.prepare(source, module + ":build", [1, 3],
                                          output, report=report)
                    self.assertIs(sys.gettrace(), debugger)
                finally:
                    sys.settrace(before)
                self.assertFalse(report["path_observed"])
                self.assertEqual({row["status"] for row in report["path_checks"]},
                                 {"potential"})

    def test_factory_roundtrip_and_strict_state_matching(self):
        torch.manual_seed(494)
        model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, saved, example = root / "weights.pth", root / "graph.pth", root / "input.npy"
            np.save(example, np.ones((1, 3, 6, 7), np.float32))
            module = "ai4c_test_image_factory"
            (root / (module + ".py")).write_text(
                "from torch import nn\ndef build():\n    return nn.Sequential(nn.Conv2d(3,4,3), "
                "nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4,2))\n", encoding="utf-8")
            torch.save({"model_state_dict": {"module." + k: v for k, v in model.state_dict().items()}}, source)
            sys.path.insert(0, tmp)
            try:
                args = [str(source), "--factory", module + ":build", "--output", str(saved)]
                self.assertEqual(prepare_graph.main([*args, "--example-input", str(example)]), 0)
                state, metadata, _ = load_checkpoint(saved)
                spec = parse_spec(state, metadata)
                self.assertEqual(spec.dimensions["input_shape"], [1, 3, 6, 7])
                package = root / "c"
                convert_checkpoint(saved, package, precision="fp32")
                binary = ExportedModel(package, spec, "fp32")
                try:
                    x = np.load(example)
                    out = model(torch.from_numpy(x)).detach().numpy().ravel()
                    np.testing.assert_allclose(binary.run(x, "run"), out, atol=2e-6)
                finally:
                    binary.close()
                wrapped = {"module._orig_mod." + key: value for key, value in model.state_dict().items()}
                torch.save({"epoch": 3, "model": wrapped}, source)
                self.assertEqual(set(load_checkpoint(source)[0]), set(model.state_dict()))
                alternate = root / "compiled.pth"
                prepare_graph.prepare(source, module + ":build", [1, 3, 6, 7], alternate)
                recovered, _, _ = load_checkpoint(alternate)
                for key, expected in state.items():
                    torch.testing.assert_close(recovered[key], expected, rtol=0, atol=0)
                torch.save({"model": wrapped, "state_dict": model.state_dict()}, source)
                with self.assertRaisesRegex(ConversionError, "Ambiguous"):
                    prepare_graph.prepare(source, module + ":build", [1, 3, 6, 7], saved)
                before = saved.read_bytes()
                torch.save({"unrelated.weight": torch.zeros(1)}, source)
                with self.assertRaisesRegex(ConversionError, "does not match"):
                    prepare_graph.prepare(source, module + ":build", [1, 3, 6, 7], saved)
                self.assertEqual(before, saved.read_bytes())
                with self.assertRaisesRegex(ConversionError, "different output"):
                    prepare_graph.prepare(source, module + ":build", [1, 3, 6, 7], source)
            finally:
                sys.path.remove(tmp)
                sys.modules.pop(module, None)


if __name__ == "__main__":
    unittest.main()
