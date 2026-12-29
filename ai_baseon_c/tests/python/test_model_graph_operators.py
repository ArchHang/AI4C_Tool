"""Exercise real FX captures, data-only reloads and standalone C kernels."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import test_model_converter as native
from model_converter import ConversionError, convert_checkpoint
from model_converter import graph_ir, graph_ir_ops
from model_studio.analysis import analyze_session, load_session


class _Statistics(nn.Module):
    """A small image classifier that crosses both float and integer regions."""

    def __init__(self):
        super().__init__()
        self.register_buffer("shift", torch.tensor([1., -2., .5]).view(3, 1, 1))
        self.features = nn.Conv2d(3, 4, (2, 3), padding="same",
                                  padding_mode="reflect")
        self.norm = nn.InstanceNorm2d(4, affine=True)
        self.project = nn.Conv2d(4, 5, 1)
        self.head = nn.Linear(5, 3)

    def forward(self, x):
        x = self.shift - (x - x.mean((-1, -2), keepdim=True))
        x = F.hardtanh(-x, min_val=-2.0, max_val=0.25)
        x = self.norm(self.features(1 - torch.clip(x, max=.9)))
        x = F.adaptive_max_pool2d(x, (3, None))
        x = self.project(x.clamp(0, 6))
        return torch.softmax(self.head(torch.mean(x, (2, 3))), dim=1)


class OperatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        directory = tempfile.TemporaryDirectory(dir=native.TEST_BUILD_DIR)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.index = 0

    def export(self, model, x, precision="fp32", flags=(), **options):
        self.index += 1
        checkpoint = self.root / f"network{self.index}.pth"
        folder = self.root / f"package{self.index}"
        graph_ir.save_graph_checkpoint(model.eval(), x, checkpoint)
        session = load_session(checkpoint)
        info = convert_checkpoint(checkpoint, folder, precision=precision,
                                  **options)
        native.CLayoutTests().check_layout(folder / "model.c")
        binary = native.ExportedModel(folder, session.spec, precision,
                                      tuple(flags))
        self.addCleanup(binary.close)
        return binary, info, session

    def compare(self, model, x, *, atol=3e-6, flags=()):
        binary, _, _ = self.export(model, x, flags=flags)
        for frame in (x, x.flip(-1), torch.zeros_like(x)):
            ref = model(frame).detach().flatten().numpy()
            actual = binary.run(frame.numpy(), "run_fp32")
            np.testing.assert_allclose(actual, ref, atol=atol, rtol=3e-6)

    def test_pointwise_activation_variants(self):
        class Activations(nn.Module):
            def forward(self, x):
                return torch.stack((F.mish(x), F.softsign(x), F.logsigmoid(x),
                                    F.elu(x, 0.3), F.selu(x)), -1)

        x = torch.tensor([[-1e6, -40., -1., -1e-7, 0., 1e-7, 1., 21., 1e6]])
        self.compare(Activations(), x)
        self.compare(nn.Sequential(nn.ELU(0.7), nn.SELU(), nn.Mish(), nn.Softsign(),
                                   nn.LogSigmoid()), x)

    def test_quantized_activation_variants(self):
        x = torch.linspace(-2, 2, 60).reshape(1, 2, 5, 6)
        data = self.root / "frames.npy"
        np.save(data, np.concatenate([x.numpy(), -x.numpy()]))
        for activation in (nn.ELU(0.3), nn.SELU(), nn.Mish(), nn.Softsign(), nn.LogSigmoid()):
            first = nn.Conv2d(2, 2, 1, bias=False)
            last = nn.Conv2d(2, 2, 1, bias=False)
            for layer in (first, last):
                nn.init.dirac_(layer.weight)
            net = nn.Sequential(first, activation, last)
            for mode in ("int8", "int16", "static"):
                opts = dict(activation_policy="static", calibration_data=data) if mode == "static" else {}
                binary, _, _ = self.export(net, x, "int8" if mode == "static" else mode, **opts)
                for frame in (x, -x, torch.zeros_like(x)):
                    reference = net(frame).detach().flatten().numpy()
                    result = binary.run(frame.numpy(), "run_quantized")
                    np.testing.assert_allclose(result, reference, rtol=0, atol=0.001 if mode == "int16" else 0.05)

    def test_probability_axes_extreme_logits_and_live_branch(self):
        class Branches(nn.Module):
            def forward(self, x):
                return torch.stack((x.log_softmax(-2),
                                    torch.log_softmax(x, 1),
                                    F.log_softmax(x, dim=1),
                                    x.softmax(1), F.softmax(x, 1), x), -1)

        values = torch.tensor([[[1000., -2000., 3.], [-2000., -2001., 3.],
                                [999., -1998., 3.]]])
        self.compare(Branches(), values)
        self.compare(nn.LogSoftmax(1), values, flags=("-O0",))
        self.compare(nn.Softmax(-1), values, flags=("-DNN_FAST_ACTIVATIONS=1",))
        self.compare(nn.Softmax2d(), values.unsqueeze(2))
        self.compare(nn.Softmax(0), torch.ones(1, 9))

    def test_reductions_nonadjacent_axes_and_stack(self):
        class Statistics(nn.Module):
            def forward(self, x):
                lo = x.amin(dim=(3, 1))
                hi = torch.amax(x, dim=[-1, -3])
                avg = torch.mean(x, dim=(1, 3), dtype=torch.float32)
                total = x.sum(dim=(1, 3))
                return torch.stack((lo, avg, hi, total, lo), dim=-2)

        class All(nn.Module):
            def forward(self, x):
                a = torch.amin(x, dim=None, keepdim=True)
                return x.amax((-1, -2), True) + torch.sum(x, (1, 2, 3), True) - a

        x = -torch.rand(1, 3, 7, 5)
        self.compare(Statistics(), x)
        self.compare(All(), x)

    def test_indexed_pools_and_extrema_match_pytorch_and_canonical_q28(self):
        class Features(nn.Module):
            def __init__(self, indexed):
                super().__init__()
                self.conv = nn.Sequential(nn.Conv2d(2, 4, 1), nn.ReLU(),
                                          nn.Conv2d(4, 3, 1))
                self.pool = nn.MaxPool2d(2, return_indices=indexed)
                self.head = nn.Linear(6, 3)
                self.indexed = indexed

            def forward(self, x):
                y = self.conv(x)
                if self.indexed and y.dim() == 4:
                    y, _ = self.pool(y)
                    y = F.adaptive_max_pool2d(y, (2, 2), return_indices=True)[0]
                    n, c, h, w = y.shape
                    y = y.reshape(n, c, h * w).swapaxes(1, 2)
                    hi = torch.max(y, dim=1).values
                    lo, _ = y.min(-2)
                else:
                    y = F.adaptive_max_pool2d(self.pool(y), (2, 2))
                    y = y.flatten(2).transpose(1, 2)
                    hi, lo = y.amax(1), torch.amin(y, -2)
                return self.head(torch.cat((hi, lo), dim=1))

        a, b = Features(True), Features(False)
        b.load_state_dict(a.state_dict())
        x = torch.randn(1, 2, 8, 12)
        floating, _, _ = self.export(a, x)
        indexed, _, _ = self.export(a, x, "int8", q28=True)
        plain, _, _ = self.export(b, x, "int8", q28=True)
        for frame in (x, -x.abs(), x.flip(-1), torch.zeros_like(x),
                      torch.ones_like(x), *[torch.randn_like(x) for _ in range(27)]):
            reference = a(frame).detach().flatten().numpy()
            actual = floating.run(frame.numpy(), "run_fp32")
            np.testing.assert_allclose(actual, reference, atol=3e-6, rtol=3e-6)
            np.testing.assert_array_equal(
                indexed.run(frame.numpy(), "run_quantized"),
                plain.run(frame.numpy(), "run_quantized"))

    def test_indexed_1d_pool_and_keepdim(self):
        class Windows(nn.Module):
            def forward(self, x):
                y, _ = F.max_pool1d(x, 3, 2, return_indices=True)
                y = F.adaptive_max_pool1d(y, 3, return_indices=True)[0]
                y = torch.swapdims(y, -1, 1)
                a = y.max(dim=-1, keepdim=True)[0]
                b = torch.min(y, dim=-1, keepdim=True).values
                return a - b

        self.compare(Windows(), -torch.rand(1, 3, 13))

    def test_padding_and_adaptive_max_exact_even_for_negative_values(self):
        class Border(nn.Module):
            def forward(self, x):
                return torch.cat((
                    F.pad(x, (3, 2, 1, 2), mode="reflect"),
                    F.pad(x, (3, 2, 1, 2), mode="replicate"),
                    F.pad(x, (3, 2, 1, 2), mode="circular"),
                    F.pad(x, (3, 2, 1, 2), value=-2.5),
                ), 1)

        x = -torch.arange(1, 25, dtype=torch.float32).view(1, 2, 3, 4)
        for model in (Border(), nn.AdaptiveMaxPool2d((5, 3))):
            binary, _, _ = self.export(model, x)
            np.testing.assert_array_equal(binary.run(x.numpy(), "run_fp32"),
                                          model(x).flatten().numpy())
        self.compare(nn.Sequential(nn.CircularPad1d((4, 1)), nn.ZeroPad1d(1),
                                   nn.ReflectionPad1d(2), nn.ReplicationPad1d(1),
                                   nn.AdaptiveMaxPool1d(7)), x[:, 0].contiguous())

    @torch.no_grad()
    def test_byte_transport_preserves_signed_codes_and_float_entry(self):
        class Rearrange(nn.Module):
            def __init__(self, mode):
                super().__init__()
                self.mode = mode
                self.first = nn.Conv2d(2, 2, 1, bias=False)
                self.last = nn.Conv2d(5, 5, 1, bias=False)
                for layer in (self.first, self.last):
                    nn.init.dirac_(layer.weight)

            def forward(self, x):
                y = F.pad(self.first(x), (2, 1, 1, 1), mode=self.mode)
                return self.last(-y.transpose(1, 2))

        # Identity projections expose every transported value, including both
        # endpoints. Transposing the middle axes copies a seven-byte suffix.
        x = torch.linspace(-127, 127, 24).round().reshape(1, 2, 3, 4)
        data = self.root / "cal.npy"
        np.save(data, x.numpy())
        for mode in ("constant", "reflect", "replicate", "circular"):
            net = Rearrange(mode)
            for static in (False, True):
                opts = dict(activation_policy="static", calibration_data=data) if static else {}
                binary, info, _ = self.export(net, x, "both" if static else "int8",
                                              q28=True, **opts)
                self.assertEqual(len(info["q28"]["scale_preserving_nodes"]), 3)
                for frame in (x, -x, torch.zeros_like(x)):
                    reference = net(frame).flatten().numpy()
                    actual = binary.run(frame.numpy(), "run_quantized")
                    np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-6)
                    if static:
                        np.testing.assert_array_equal(binary.run(frame.numpy(), "run_fp32"),
                                                      reference)

    @torch.no_grad()
    def test_transport_scale_fork_and_unsafe_boundaries(self):
        class Fork(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Conv1d(1, 2, 1)
                self.left = nn.Conv1d(2, 2, 1)
                self.right = nn.Conv1d(2, 2, 1)

            def forward(self, x):
                y = self.first(x)
                return self.left(-(-y)) + self.right(y)

        x = torch.randn(1, 1, 17)
        model = Fork()
        binary, info, _ = self.export(model, x, "int8", q28=True)
        self.assertEqual(len(info["q28"]["scale_preserving_nodes"]), 2)
        for frame in (x, x * 20, x * .001, -x):
            ref = model(frame).flatten().numpy()
            np.testing.assert_allclose(binary.run(frame.numpy(), "run_quantized"), ref,
                                       rtol=.02, atol=.015 * max(1, np.abs(ref).max()))

        # A nonzero fill can exceed the producer's range. A final pad has to
        # remain float because the application receives a float tensor.
        net = nn.Sequential(nn.Conv1d(1, 2, 1), nn.ConstantPad1d(2, 8.5),
                            nn.Conv1d(2, 2, 1), nn.Conv1d(2, 1, 1), nn.ZeroPad1d(1))
        binary, info, _ = self.export(net, x, "int8", q28=True)
        self.assertFalse(info["q28"]["scale_preserving_nodes"])
        np.testing.assert_allclose(binary.run(x.numpy(), "run_quantized"),
                                   net(x).flatten().numpy(), atol=.04)

    @torch.no_grad()
    def test_gate_transport_and_channel_scale_boundary(self):
        x = torch.randn(1, 2, 13)
        for gate in (nn.Sigmoid(), nn.Tanh()):
            model = nn.Sequential(nn.Conv1d(2, 3, 1), gate, nn.ReplicationPad1d(1),
                                  nn.Conv1d(3, 2, 3))
            binary, info, _ = self.export(model, x, "int8", q28=True)
            self.assertEqual(len(info["q28"]["scale_preserving_nodes"]), 1)
            np.testing.assert_allclose(binary.run(x.numpy(), "run_quantized"),
                                       model(x).flatten().numpy(), atol=.025)

        # A single step is insufficient when the next convolution asks for a
        # vector of independent activation scales. Keep the other edge integer.
        net = nn.Sequential(nn.Conv1d(2, 3, 1), nn.ReflectionPad1d(1),
                            nn.Conv1d(3, 3, 3, groups=3), nn.Conv1d(3, 2, 1))
        binary, info, _ = self.export(net, x, "int8", q28=True, depthwise_per_channel=True)
        self.assertFalse(info["q28"]["scale_preserving_nodes"])
        np.testing.assert_allclose(binary.run(x.numpy(), "run_quantized"),
                                   net(x).flatten().numpy(), atol=.03)

    def test_aligned_adaptive_pool_reuses_q28_without_changing_codes(self):
        x = torch.randn(1, 2, 6, 8)
        conv = nn.Conv2d(2, 3, 3, padding=1)
        head = nn.Linear(36, 3)
        adaptive = nn.Sequential(conv, nn.AdaptiveMaxPool2d((3, 4)),
                                 nn.Flatten(), head)
        ordinary = nn.Sequential(conv, nn.MaxPool2d(2), nn.Flatten(), head)
        file = self.root / "calibration.npy"
        np.save(file, torch.cat((x, -x)).numpy())
        for options in ({}, dict(activation_policy="static", calibration_data=file)):
            a, _, session = self.export(adaptive, x, "int8", q28=True, **options)
            b, _, _ = self.export(ordinary, x, "int8", q28=True, **options)
            self.assertEqual(session.spec.metadata["nodes"][1]["op"], "maxpool2d")
            for frame in (x, -x, x.flip(-1)):
                np.testing.assert_array_equal(
                    a.run(frame.numpy(), "run_quantized"),
                    b.run(frame.numpy(), "run_quantized"))

    @torch.no_grad()
    def test_dynamic_gate_codes_and_small_ranges(self):
        """An identity projection on each side exposes every signed input code."""
        codes = torch.arange(-127, 128, dtype=torch.float32).view(1, 1, -1)
        for act in (nn.Sigmoid(), nn.Tanh()):
            model = nn.Sequential(nn.Conv1d(1, 1, 1, bias=False), act,
                                  nn.Conv1d(1, 1, 1, bias=False))
            model[0].weight.fill_(1)
            model[2].weight.fill_(1)
            quantized, info, _ = self.export(model, codes, "int8", q28=True)
            self.assertEqual(info["q28"]["dynamic_gates"]["table_bytes"], 386)
            ref, _, _ = self.export(model, codes, "int8")
            frames = [codes * (peak / 127) for peak in (0, 1e-5, .031, .032, 1, 6, 12, 80)]
            frames.extend([codes / 64 - 4, codes / 64 - 10, codes * 1e6])
            for x in frames:
                y = quantized.run(x.numpy(), "run_quantized")
                base = ref.run(x.numpy(), "run_quantized")
                # Compare the range separately. One code has a different real
                # value when the peak itself was evaluated by interpolation.
                peak, ref_peak = float(np.max(np.abs(y))), float(np.max(np.abs(base)))
                bound = 6.5e-5 if isinstance(act, nn.Sigmoid) else 1.3e-4
                self.assertLessEqual(abs(peak - ref_peak), bound)
                q = np.rint(y / max(peak / 127, 1e-12))
                ref_q = np.rint(base / max(ref_peak / 127, 1e-12))
                self.assertLessEqual(float(np.max(np.abs(q - ref_q))), 1)
                self.assertLessEqual(float(np.max(np.abs(y - base))),
                                     ref_peak / 127 + abs(peak - ref_peak) + 1e-7)
                self.assertTrue(np.all(np.diff(y) >= 0))
                if isinstance(act, nn.Tanh) and x[0, 0, 127] == 0:
                    np.testing.assert_allclose(y, -y[::-1], atol=1e-9)

    @torch.no_grad()
    def test_shared_gate_table_and_byte_adaptive_windows(self):
        """Negative BN, odd overlapping windows, and a shared table in a dual package."""
        x = torch.randn(1, 2, 7, 11)
        bn = nn.BatchNorm2d(4)
        bn.weight[::2] = -1
        model = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), bn, nn.Sigmoid(),
                              nn.AdaptiveMaxPool2d((4, 6)), nn.Conv2d(4, 4, 1),
                              nn.Tanh(), nn.MaxPool2d(2), nn.Conv2d(4, 3, 1))
        for precision in ("both", "int8"):
            binary, info, session = self.export(model, x, precision, q28=True, flags=("-Os",))
            report = analyze_session(session, precision=precision, q28=True)
            gates = info["q28"]["dynamic_gates"]
            self.assertEqual(set(gates["nodes"].values()), {"sigmoid", "tanh"})
            self.assertEqual(gates["table_bytes"], 386)
            self.assertEqual(report["deployment"]["q28"]["dynamic_gates"], gates)
            source = (self.root / f"package{self.index}" / "model.c").read_text(encoding="utf8")
            self.assertEqual(source.count("static const uint16_t graph_gate_tail["), 1)
            self.assertIn("graph_adaptive_max_s8(&", source)
            for sample in (x, -x, torch.zeros_like(x)):
                expected = model(sample).numpy().ravel()
                result = binary.run(sample.numpy(), "run_quantized")
                np.testing.assert_allclose(result, expected, atol=.017)
                if precision == "both":
                    fp32 = binary.run(sample.numpy(), "run_fp32")
                    np.testing.assert_allclose(fp32, expected, atol=1e-6)

    @torch.no_grad()
    def test_per_channel_gates_and_pool_view(self):
        """Keep per-plane and per-tensor steps distinct across a signed gate."""
        x = torch.randn(1, 2, 19)
        model = nn.Sequential(nn.Conv1d(2, 4, 1), nn.Sigmoid(),
                              nn.Conv1d(4, 4, 3, padding=1, groups=4), nn.Tanh(),
                              nn.Conv1d(4, 3, 1), nn.ReLU(), nn.AdaptiveMaxPool1d(7),
                              nn.Flatten(), nn.Linear(21, 4))
        model[0].bias.copy_(torch.tensor([-10., -4., .5, 9.]))
        binary, info, session = self.export(model, x, "int8", q28=True, depthwise_per_channel=True)
        self.assertTrue(info["q28"]["channel_links"])
        report = analyze_session(session, precision="int8", q28=True, depthwise_per_channel=True)
        self.assertEqual(report["summary"]["deployed_parameter_bytes"], info["parameter_bytes"])
        self.assertIn("graph_adaptive_max_s8(&", (self.root / "package1" / "model.c")
                      .read_text(encoding="utf8"))
        for sample in (x, x * 0, x * 100):
            y = binary.run(sample.numpy(), "run_quantized")
            np.testing.assert_allclose(y, model(sample).numpy().ravel(), atol=.017)

    @torch.no_grad()
    def test_dynamic_gate_preserves_branch_precision(self):
        """Do not independently round both branches before a float multiply."""
        class Product(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv1d(2, 4, 1)
                self.b = nn.Conv1d(2, 4, 1)
                self.head = nn.Sequential(nn.Conv1d(4, 3, 1), nn.ReLU(), nn.Conv1d(3, 1, 1))

            def forward(self, x):
                return self.head(self.a(x) * self.b(x).sigmoid())

        x = torch.randn(1, 2, 43)
        model = Product()
        binary, info, _ = self.export(model, x, "int8", q28=True)
        self.assertNotIn("dynamic_gates", info["q28"])
        np.testing.assert_allclose(binary.run(x.numpy(), "run_quantized"),
                                   model(x).numpy().ravel(), atol=.012)

    def test_convolution_padding_modes_and_functional_normalization(self):
        class Norm(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm1d(2)
                self.bn.running_mean.copy_(torch.tensor([0.25, -0.75]))
                self.bn.running_var.copy_(torch.tensor([0.5, 1.25]))

            def forward(self, x):
                bn = self.bn
                fixed = F.instance_norm(x, bn.running_mean, bn.running_var,
                                        bn.weight, bn.bias, use_input_stats=False)
                dynamic = F.instance_norm(x)
                y = F.batch_norm(x, bn.running_mean, bn.running_var)
                return torch.max_pool1d(dynamic + fixed + y, 2)

        x = torch.randn(1, 2, 9)
        self.compare(Norm(), x)
        self.compare(nn.InstanceNorm1d(2, affine=True), x)
        stats = nn.InstanceNorm1d(2, track_running_stats=True, affine=True)
        stats.running_mean.copy_(torch.tensor([-1., 1.]))
        self.compare(stats, x)
        for mode in ("zeros", "circular", "reflect", "replicate"):
            self.compare(nn.Conv1d(2, 3, 4, padding="same", padding_mode=mode), x)

    def test_clipping_reversed_subtraction_and_aliases(self):
        class Clip(nn.Module):
            def forward(self, x):
                a = torch.sub(2.0 - x, x.mean(1, True))
                b = torch.subtract(a, x.negative())
                return torch.stack((b.clip(-0.3, 0.5), b.clamp(2., 1.),
                                    torch.neg(b), b.sub(2.)), -1)

        self.compare(Clip(), torch.randn(1, 3, 2))
        self.compare(nn.Hardtanh(), torch.randn(1, 7))

    def test_dynamic_static_q28_and_int16(self):
        model = _Statistics().eval()
        frames = torch.randn(6, 3, 5, 8)
        data = self.root / "calibration.npy"
        np.save(data, frames[:4].numpy())
        for precision, options in (
                ("both", {"q28": True}),
                ("int8", {"q28": True, "activation_policy": "static",
                          "calibration_data": data}),
                ("int16", {})):
            with self.subTest(precision=precision):
                binary, info, session = self.export(model, frames[:1],
                                                    precision, **options)
                if precision != "int16":
                    self.assertTrue(info["q28"]["paths"])
                report = analyze_session(session, precision=precision)
                self.assertTrue(report["supported"])
                self.assertTrue(report["layers"][-1]["notes"])
                for frame in frames[4:].split(1):
                    ref = model(frame).detach().flatten().numpy()
                    if precision == "both":
                        fp = binary.run(frame.numpy(), "run_fp32")
                        np.testing.assert_allclose(fp, ref, atol=3e-6)
                    result = binary.run(frame.numpy(), "run_quantized")
                    self.assertAlmostEqual(float(result.sum()), 1.0, places=6)
                    tolerance = .0003 if precision == "int16" else .025
                    np.testing.assert_allclose(result, ref, atol=tolerance)

    def test_private_pointwise_chain_and_live_intermediate(self):
        class Chain(nn.Module):
            def forward(self, x):
                first = (-x).clamp(-1.5, 2.0)
                second = (1.25 - first).clamp(2.0, -1.0)
                return torch.stack((first, second, x), -1)

        class Overflow(nn.Module):
            def forward(self, x):
                return (3e38 - (-x).clamp(min=-3e38)).clamp(-1., 1.)

        self.compare(Chain(), torch.randn(1, 3, 9))
        x = torch.zeros(1, 5)
        binary, _, _ = self.export(Overflow(), x)
        code = (self.root / f"package{self.index}" / "model.c").read_text(encoding="utf8")
        self.assertIn("neg + clamp + rsub + clamp", code)
        for pos in (0, -1):
            bad = x.clone()
            bad[0, pos] = 3e38
            with self.assertRaisesRegex(AssertionError, "returned status 3"):
                binary.run(bad.numpy(), "run_fp32")
        np.testing.assert_array_equal(binary.run(x.numpy(), "run_fp32"), np.ones(5))

    def test_m_profile_finite_check_and_pool_windows(self):
        # Exercise the two plain-C M4 branches on the host, without any DSP intrinsics.
        flags = ("-D__ARM_ARCH_7EM__=1", "-D__ARM_FP=4")
        x = -torch.rand(1, 2, 5, 7)
        pool = nn.MaxPool2d((3, 2), stride=2, padding=1, dilation=(1, 2), ceil_mode=True)
        binary, _, _ = self.export(pool, x, flags=flags)
        for bits in (0x7f800000, 0xff800000, 0x7fc00001, 0xff800001):
            for pos in (0, 3, x.numel() - 1):
                bad = x.numpy().copy()
                bad.view(np.uint32).flat[pos] = bits
                with self.assertRaisesRegex(AssertionError, "returned status 3"):
                    binary.run(bad, "run_fp32")
        valid = x.numpy().copy()
        valid.view(np.uint32).flat[:5] = [0, 0x80000000, 1, 0x7f7fffff, 0xff7fffff]
        expected = pool(torch.from_numpy(valid)).flatten().numpy()
        np.testing.assert_array_equal(binary.run(valid, "run_fp32"), expected)

    def test_unchanged_width_and_overlapping_adaptive_windows(self):
        class Windows(nn.Module):
            def forward(self, x):
                return torch.cat((F.adaptive_max_pool2d(x, (7, None)),
                                  F.adaptive_avg_pool2d(x, (7, 5)),
                                  F.adaptive_max_pool2d(x, (7, 5))), dim=1)

        self.compare(Windows(), -torch.rand(1, 2, 3, 5))
        self.compare(nn.AdaptiveAvgPool2d((3, 7)), torch.randn(1, 2, 8, 4))
        self.compare(nn.AdaptiveMaxPool2d((3, None)), -torch.rand(1, 2, 8, 4))
        self.compare(nn.GroupNorm(3, 6), torch.randn(1, 6, 3, 5))

    def test_adaptive_average_endpoint_product_selects_index_width(self):
        # Both tensors fit in the arena, but 65536 * 65536 needs a 33rd bit.
        x = torch.linspace(-2., 1., 65536).reshape(1, 1, -1)
        for width in (65535, 65536, 65537):
            model = nn.AdaptiveAvgPool1d(width)
            binary, _, _ = self.export(model, x)
            path = self.root / f"package{self.index}" / "model.c"
            self.assertIn(f"#define GRAPH_ADAPTIVE_32 {int(width < 65536)}",
                          path.read_text(encoding="utf8"))
            np.testing.assert_array_equal(binary.run(x.numpy(), "run_fp32"),
                                          model(x).flatten().numpy())

    def test_bad_axes_padding_stats_and_mutations_fail_closed(self):
        class Bad(nn.Module):
            def __init__(self, call):
                super().__init__()
                self.call = call

            def forward(self, x):
                return self.call(x)

        cases = (
            nn.Softmax(), nn.AdaptiveMaxPool2d(1, return_indices=True),
            Bad(lambda x: x.mean()), Bad(lambda x: x.sum((1, -3))),
            Bad(lambda x: x.softmax(1, dtype=torch.float64)),
            Bad(lambda x: x.mean(dim=-1, dtype=torch.float64)),
            Bad(lambda x: torch.stack((x, x))),
            Bad(lambda x: F.pad(x, (-1, 1, 0, 0))),
            Bad(lambda x: F.pad(x, (5, 1, 1, 1), "reflect")),
            Bad(lambda x: F.pad(x, (6, 0, 0, 1), "circular")),
            Bad(lambda x: F.batch_norm(x, None, None, training=True)),
            Bad(lambda x: x.sub_(1.0)),
        )
        for model in cases:
            with self.subTest(model=model), self.assertRaises(ConversionError):
                graph_ir.capture_graph(model.eval(), torch.randn(1, 2, 3, 5))

    def test_inconsistent_serialized_metadata(self):
        for op, attrs in (
            ("mean", {"dim": [True], "keepdim": True}),
            ("amin", {"dim": [2, 1], "keepdim": False}),
            ("sum", {"dim": [1, 1], "keepdim": False}),
            ("softmax", {"dim": -1}),
            ("log_softmax", {"dim": True}),
            ("clamp", {"min": None, "max": float("nan")}),
            ("pad", {"pad": [0, 2**30], "mode": "constant", "value": 1}),
            ("pad", {"pad": [2, 1], "mode": "reflect", "value": 1}),
            ("adaptivemaxpool1d", {"output_size": [0]}),
        ):
            with self.subTest(op=op), self.assertRaises(ConversionError):
                graph_ir_ops.infer_shape(op, [[1, 2, 3]], attrs, {})
