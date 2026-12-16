"""Cross-check fixed interpolation, private convolution edges and budget fallbacks."""

import ctypes as ct
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.graph_ir_ops import infer_shape
from model_studio.analysis import analyze_session, load_session
from test_model_converter import ExportedModel, TEST_BUILD_DIR


class _Skip(nn.Module):
    """Only the spatial part of the skip shape is a constant, never its values."""

    def forward(self, x):
        low = F.avg_pool2d(x, 2)
        return x + F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=True)


class _Fork(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(3, 4, 1)
        self.project = nn.Conv1d(4, 4, 1)
        self.last = nn.Conv1d(4, 2, 1)

    def forward(self, x):
        y = self.stem(x)
        high = F.interpolate(y, scale_factor=2, mode="nearest-exact")
        return self.last(self.project(high) + high)


class _Residual(_Fork):
    """A high-resolution skip must be added at its own spatial coordinates."""

    def forward(self, x):
        y = self.stem(x)
        low = F.max_pool1d(y, 2)
        high = F.interpolate(low, scale_factor=2)
        return self.last(y + self.project(high))


class GraphResizeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1215)
        directory = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.index = 0

    def export(self, model, x, precision="fp32", *, static=False, flags=(), **options):
        """Always pass through FX capture, disk import, deployment and a real C compiler."""
        self.index += 1
        file = self.root / f"{self.index}.pth"
        folder = self.root / f"case{self.index}"
        save_graph_checkpoint(model.eval(), x, file)
        if static:
            path = file.with_suffix(".npy")
            np.save(path, torch.cat([x, -x, torch.zeros_like(x)]).numpy())
            options.update(activation_policy="static", calibration_data=path)
        info = convert_checkpoint(file, folder, precision=precision, **options)
        session = load_session(file)
        native = ExportedModel(folder, session.spec, precision, ("-std=c11", *flags))
        self.addCleanup(native.close)
        return native, info, session

    @torch.no_grad()
    def test_coordinates_and_endpoints(self):
        cases = [
            ((1, 2, 5), nn.Upsample(scale_factor=2.1, mode="nearest")),
            ((1, 2, 5), nn.Upsample(size=8, mode="nearest-exact")),
            ((1, 2, 5), nn.Upsample(scale_factor=1.7, mode="linear", align_corners=False)),
            ((1, 1, 7), nn.Upsample(size=1, mode="linear", align_corners=True)),
            ((1, 2, 3, 5), nn.Upsample(scale_factor=(1.1, 1.3))),
            ((1, 2, 3, 5), nn.Upsample(scale_factor=2.1)),
            ((1, 2, 39, 20), nn.Upsample(scale_factor=(3.3, 2.048))),
            ((1, 1, 3, 5), nn.Upsample(size=(5, 8), mode="nearest-exact")),
            ((1, 1, 1, 7), nn.UpsamplingBilinear2d(size=(3, 11))),
            ((1, 1, 7, 1), nn.UpsamplingNearest2d(scale_factor=2)),
            ((1, 3, 7, 9), _Skip()),
        ]
        for recompute in (False, True):
            cases.append(((1, 2, 5, 7), nn.Upsample(scale_factor=(1.7, 2.3), mode="bilinear",
                                                     recompute_scale_factor=recompute,
                                                     align_corners=False)))
        for shape, layer in cases:
            with self.subTest(shape=shape, op=layer):
                x = torch.randn(shape)
                model = nn.Sequential(layer)
                c, info, session = self.export(model, x)
                resize = next(iter(info["resize"].values()))
                self.assertEqual(info["parameter_bytes"], resize["table_bytes"])
                analysis = analyze_session(session, precision="fp32")
                self.assertEqual(sum(layer["weight_bytes"] for layer in analysis["layers"]),
                                 info["parameter_bytes"])
                for frame in (x, -x, torch.ones_like(x)):
                    expected = model(frame).numpy().ravel()
                    out = c.run(frame.numpy(), "run_fp32")
                    if resize["mode"].startswith("nearest"):
                        np.testing.assert_array_equal(out.view("u4"), expected.view("u4"))
                    else:
                        np.testing.assert_allclose(out, expected, rtol=1e-6, atol=6e-7)

    @torch.no_grad()
    def test_signed_codes_and_halfway_rounding(self):
        """Unit projections and unit steps expose every Q28 interpolation code."""
        for rank, mode in ((1, "linear"), (2, "bilinear"), (2, "nearest-exact")):
            conv = nn.Conv1d if rank == 1 else nn.Conv2d
            shape = (1, 1, 255) if rank == 1 else (1, 1, 15, 17)
            x = torch.arange(-127., 128.)[torch.randperm(255)].reshape(shape)
            scale = 2 if rank == 1 else (2, 4)
            model = nn.Sequential(conv(1, 1, 1, bias=False), nn.Upsample(scale_factor=scale, mode=mode),
                                  conv(1, 1, 1, bias=False))
            model[0].weight.fill_(1)
            model[2].weight.fill_(1)
            for static in (False, True):
                with self.subTest(mode=mode, static=static):
                    native, info, _ = self.export(model, x, "int8", static=static, q28=True)
                    resize = next(iter(info["resize"].values()))
                    self.assertTrue(resize["integer_edge"])
                    self.assertEqual(resize["table_bytes"], 0)
                    for frame in (x, -x, torch.zeros_like(x)):
                        expected = model(frame).round().numpy().ravel()
                        np.testing.assert_array_equal(native.run(frame.numpy(), "run_quantized"),
                                                      expected)

    @torch.no_grad()
    def test_large_dyadic_weights_round_once(self):
        """An FP32 intermediate can turn a near half into an exact half."""
        x = torch.tensor([[[[-127., 43., 78.], [23., 82., -99.]]]])
        m = nn.Sequential(nn.Conv2d(1, 1, 1, bias=False),
                          nn.Upsample(scale_factor=(512, 256), mode="bilinear"),
                          nn.Conv2d(1, 1, 1, bias=False))
        m[0].weight.fill_(1)
        m[2].weight.fill_(1)
        c, info, _ = self.export(m, x, "int8", q28=True)
        self.assertTrue(next(iter(info["resize"].values()))["integer_edge"])
        # Binary64 represents every weighted sum for this signed input exactly.
        expected = m[1](x.double()).round()
        self.assertEqual(expected[0, 0, 284, 259].item(), -35)
        np.testing.assert_array_equal(c.run(x.numpy(), "run_quantized"), expected.numpy().ravel())

    @torch.no_grad()
    def test_reorder_and_fused_windows(self):
        """The optimized paths must match materialization, including repeated calls."""
        x = torch.randn(1, 3, 3, 5)
        model = nn.Sequential(
            nn.Conv2d(3, 6, 1), nn.Upsample(scale_factor=2),
            nn.Conv2d(6, 4, 1, groups=2), nn.BatchNorm2d(4), nn.ReLU(),
            nn.Upsample(scale_factor=(1, 2), mode="nearest-exact"),
            nn.Conv2d(4, 6, 3, padding=1, groups=2), nn.Conv2d(6, 3, 1),
        )
        for precision, q28, static in (("both", False, False), ("int16", False, False),
                                       ("both", True, False), ("int8", True, True)):
            with self.subTest(precision=precision, q28=q28, static=static):
                args = dict(precision=precision, q28=q28, static=static)
                optimized, info, _ = self.export(model, x, **args, resize_policy="compact")
                plain, _, _ = self.export(model, x, **args, resize_policy="off")
                first, second = info["resize"].values()
                self.assertEqual(first["strategy"], "pointwise_first")
                self.assertEqual(first["saved_macs"], 3 * 5 * 3 * 4 * 3)
                self.assertEqual(second["strategy"], "fused_window")
                for frame in (x, -x, 0 * x, x * 0.05, x):
                    expected = model(frame).numpy().ravel()
                    entries = ["run_quantized", "run_fp32"] if precision == "both" else ["run_quantized"]
                    for entry in entries:
                        out = optimized.run(frame.numpy(), entry)
                        reference = plain.run(frame.numpy(), entry)
                        np.testing.assert_array_equal(out.view("u4"), reference.view("u4"))
                        limit = 2e-6 if entry == "run_fp32" else (0.0002 if precision == "int16" else 0.05)
                        np.testing.assert_allclose(out, expected, atol=limit, rtol=1e-6)

    @torch.no_grad()
    def test_budget_and_depthwise(self):
        x = torch.randn(1, 3, 4, 7)
        model = nn.Sequential(
            nn.Upsample(scale_factor=(2, 4)),
            nn.Conv2d(3, 6, (3, 5), stride=(1, 2), padding=(2, 2), dilation=(2, 1), groups=3),
            nn.Conv2d(6, 2, 1),
        )
        plain, _, _ = self.export(model, x, "int8", resize_policy="off")
        compact, _, _ = self.export(model, x, "int8", resize_policy="compact", flags=("-Os",))
        budget = ct.sizeof(compact.workspace)
        self.assertLess(budget, ct.sizeof(plain.workspace))
        auto, info, _ = self.export(model, x, "int8", ram_budget_bytes=budget)
        self.assertEqual(next(iter(info["resize"].values()))["strategy"], "fused_window")
        for c in (compact, auto):
            for entry, frame in (("run_quantized", x.numpy()),
                                 ("run_int8", np.arange(x.numel(), dtype=np.uint8))):
                np.testing.assert_array_equal(c.run(frame, entry), plain.run(frame, entry))

    @torch.no_grad()
    def test_pointwise_and_replay_fit_the_real_output(self):
        """Retain enough room to expand the completed low-resolution byte prefix."""
        from model_converter.budget import aligned_workspace
        from model_converter.graph_resources import graph_resources

        x = torch.randn(1, 3, 12, 16)
        model = nn.Sequential(nn.Conv2d(3, 24, 1), nn.Upsample(scale_factor=2),
                              nn.Conv2d(24, 8, 1), nn.Conv2d(8, 4, 1))
        plain, _, session = self.export(model, x, "int8", q28=True, resize_policy="off")
        _, minimum = graph_resources(session.spec, "int8", q28=True, ram_budget_bytes=0)
        cap = aligned_workspace(minimum["workspace_members"])
        c, info, _ = self.export(model, x, "int8", q28=True, ram_budget_bytes=cap)
        self.assertEqual(ct.sizeof(c.workspace), cap)
        self.assertLess(cap, ct.sizeof(plain.workspace))
        self.assertGreater(info["q28"]["planning"]["extra_macs"], 0)
        report = analyze_session(session, precision="int8", q28=True, ram_budget_bytes=cap)
        self.assertEqual(report["deployment"]["resize"], info["resize"])
        self.assertEqual(report["layers"][2]["macs"], 12 * 16 * 24 * 8)

        # Exercise the exact public ABI with guards surrounding the complete workspace.
        size = c.library.ai_model_workspace_size()
        storage = (ct.c_ubyte * (size + 64))()
        ct.memset(storage, 0xA5, len(storage))
        address = ct.addressof(storage) + 32
        self.assertEqual(c.library.ai_model_init(address, size), 0)
        for frame in (x, -x, 0 * x, x):
            expected = plain.run(frame.numpy(), "run_quantized")
            out = np.empty_like(expected)
            self.assertEqual(c.library.ai_model_run_quantized(
                frame.data_ptr(), frame.numel(), out.ctypes.data, out.size, address), 0)
            np.testing.assert_array_equal(out, expected)
            self.assertEqual(storage[:32] + storage[-32:], [0xA5] * 64)

    @torch.no_grad()
    def test_q28_non_dyadic_interpolation_stays_float(self):
        x = torch.randn(1, 3, 11)
        m = nn.Sequential(nn.Conv1d(3, 4, 1), nn.Conv1d(4, 4, 1),
                          nn.Upsample(scale_factor=1.7, mode="linear", align_corners=False),
                          nn.Conv1d(4, 3, 1))
        c, info, _ = self.export(m, x, "both", q28=True, resize_policy="compact")
        item = next(iter(info["resize"].values()))
        self.assertFalse(item["integer_edge"])
        self.assertEqual(item["strategy"], "materialize")
        self.assertGreater(item["table_bytes"], 0)
        expected = m(x).numpy().ravel()
        np.testing.assert_allclose(c.run(x.numpy(), "run_fp32"), expected, atol=1e-6)
        np.testing.assert_allclose(c.run(x.numpy(), "run_quantized"), expected, atol=0.05)

    @torch.no_grad()
    def test_branch_and_residual_guards(self):
        x = torch.randn(1, 3, 18)
        for m, static in ((_Fork(), False), (_Residual(), True)):
            c, info, _ = self.export(m, x, "both", q28=True, static=static, resize_policy="compact")
            resize = next(iter(info["resize"].values()))
            self.assertEqual(resize["strategy"], "materialize")
            plain, _, _ = self.export(m, x, "both", q28=True, static=static, resize_policy="off")
            np.testing.assert_allclose(c.run(x.numpy(), "run_fp32"), m(x).numpy().ravel(),
                                       rtol=2e-6, atol=2e-6)
            np.testing.assert_array_equal(c.run(x.numpy(), "run_quantized"),
                                          plain.run(x.numpy(), "run_quantized"))

    def test_reject_malformed_graph(self):
        attrs = dict(size=None, scale_factor=[2, 2], mode="nearest", align_corners=None,
                     recompute_scale_factor=None, antialias=False)
        for change in (dict(mode="bicubic"), dict(mode="linear"), dict(antialias=True),
                       dict(align_corners=False), dict(size=[2, 3]), dict(scale_factor=None),
                       dict(scale_factor=[2]), dict(scale_factor=[1e9, 1]),
                       dict(scale_factor=[float("inf"), 1]), dict(scale_factor=[0.1, 1]),
                       dict(scale_factor=[True, 1]), dict(scale_factor=[float("nan"), 1])):
            with self.subTest(change=change), self.assertRaises(ConversionError):
                infer_shape("resize", [[1, 1, 3, 5]], {**attrs, **change}, {})
