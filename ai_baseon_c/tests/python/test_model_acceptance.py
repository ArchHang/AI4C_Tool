"""End-to-end checks for host replay, per-instance RAM and channel codes."""

import ctypes
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

import model_converter as mc
from model_converter import graph_q28
from model_studio import analysis
from model_studio import services
from test_model_converter import ExportedModel, TEST_BUILD_DIR, make_cnn, make_recurrent


class _Sequence(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.core = kind(3, 5, batch_first=True)

    def forward(self, x):
        return self.core(x)[0][:, -1, :]


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "weights.pth"
        self.out = self.root / "package"
        self.data = self.root / "eval.npz"
        self.x = torch.eye(3)
        self.net = nn.Linear(3, 3, bias=False).eval()
        with torch.no_grad():
            self.net.weight.copy_(self.x)
        mc.save_graph_checkpoint(self.net, self.x[:1], self.src)

    def test_signed_scores_and_reference(self):
        x = -self.x.numpy()
        np.savez(self.data, inputs=x, reference=x)
        result = mc.convert_checkpoint(
            self.src, self.out, prefix="custom", verify_data=self.data,
            verify_max_abs=1e-5,
        )["host_check"]
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["entry"], "run_quantized")
        self.assertNotIn("accuracy", result["candidate"])
        self.assertEqual(result["vs_fp32_c"]["argmax_changed"], 0)

    def test_studio_labels_and_uint8(self):
        np.savez(self.data, inputs=self.x.numpy().astype("u1"),
                 labels=np.arange(3))
        report = services.export_session(
            analysis.load_session(self.src), self.out, precision="both",
            input_scale=1.0, verify_data=self.data,
        )["manifest"]
        self.assertEqual(report["quality_status"], "host_c_replayed")
        result = report["host_check"]
        self.assertEqual(result["entry"], "run_int8")
        self.assertEqual(result["candidate"]["macro_recall"], 1)
        self.assertEqual(result["samples"], 3)
        self.assertFalse((self.out / "host.exe").exists())

    def test_failed_replay_preserves_export(self):
        mc.convert_checkpoint(self.src, self.out)
        original = (self.out / "model.c").read_bytes()
        np.savez(self.data, inputs=self.x.numpy(), labels=[1, 2, 0])
        with self.assertRaisesRegex(mc.ConversionError, "accuracy"):
            mc.convert_checkpoint(
                self.src, self.out, precision="int16",
                verify_data=self.data, verify_min_accuracy=0.5,
            )
        self.assertEqual(original, (self.out / "model.c").read_bytes())

    def test_invalid_input_and_unavailable_compiler(self):
        for invalid in ({"inputs": [[1, 2]]},
                        {"inputs": self.x.numpy(), "reference": np.eye(2)},
                        {"inputs": self.x.numpy(), "labels": [3, 0, 1]},
                        {"inputs": self.x.numpy() * np.nan}):
            np.savez(self.data, **invalid)
            with self.assertRaises(mc.ConversionError):
                mc.convert_checkpoint(self.src, self.out, verify_data=self.data)
        np.savez(self.data, inputs=self.x.numpy())
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(mc.ConversionError, "GCC"):
                mc.convert_checkpoint(self.src, self.out, verify_data=self.data)
        self.assertFalse(self.out.exists())

    def test_template_replay_and_bundled_runtime(self):
        for arch in ("cnn", "rnn", "lstm"):
            if arch == "cnn":
                state, metadata = make_cnn().state_dict(), {"input_length": 64}
                shape = (3, 1, 64)
            else:
                state, _, _ = make_recurrent(arch)
                schema = "rnn_tanh_v1" if arch == "rnn" else "lstm_ifgo_v1"
                metadata = dict(schema=schema, seq_length=7)
                shape = (3, 7, 3)
            torch.save(dict(state_dict=state, metadata=metadata), self.src)
            np.savez(self.data, inputs=np.zeros(shape, dtype="u1"))
            result = mc.convert_checkpoint(self.src, self.root / arch, precision="int8",
                                           bundle_runtime=True, verify_data=self.data)
            self.assertEqual(result["host_check"]["samples"], 3)
            self.assertEqual(result["host_check"]["status"], "measured")

    def test_protected_recall_rejects_class_loss_or_missing_support(self):
        labels = np.array([0, 1, 0])
        inputs = self.x.numpy()
        np.savez(self.data, inputs=inputs, reference=inputs[labels], labels=labels)
        for group in (0, 2):
            with self.assertRaisesRegex(mc.ConversionError, "protected class"):
                mc.convert_checkpoint(self.src, self.out, verify_data=self.data,
                                      verify_protect=(group,))
        accepted = mc.convert_checkpoint(self.src, self.out, verify_data=self.data,
                                         verify_protect=(1,))
        self.assertEqual(accepted["host_check"]["vs_reference"]["first_lost"], [2])

    def test_stream_abi_and_limits(self):
        for kind in (nn.RNN, nn.LSTM):
            net = _Sequence(kind).eval()
            mc.save_graph_checkpoint(net, torch.rand(1, 5, 3), self.src)
            limits = dict(usage="stream", instances=2)
            plan = mc.plan_checkpoint(
                self.src, options=mc.DeploymentOptions(**limits)
            )
            size = plan["memory"]["streaming"]["total_bytes"]
            target = self.root / kind.__name__
            mc.convert_checkpoint(self.src, target, **limits,
                                  ram_budget_bytes=size * 2)
            model = ExportedModel(target, analysis.load_session(self.src).spec,
                                  precision="int8")
            try:
                model.library.ai_model_stream_size.restype = ctypes.c_size_t
                self.assertEqual(model.library.ai_model_stream_size(), size)
            finally:
                model.close()
            for n in (1, 2, 4):
                for delta in (-1, 0):
                    options = mc.DeploymentOptions(
                        usage="stream", instances=n,
                        ram_budget_bytes=size * n + delta,
                    )
                    report = mc.plan_checkpoint(self.src, options=options)
                    self.assertEqual(report["fits_budget"], delta == 0)
                    self.assertEqual(report["budget"]["ram_shortfall_bytes"],
                                     -delta)

    def test_capacity_does_not_span_two_regions(self):
        size = mc.plan_checkpoint(self.src)["budget"]["context_bytes"]
        for regions, fits in (((size - 1, size - 1), False), ((size,), True)):
            plan = mc.plan_checkpoint(
                self.src, options=mc.DeploymentOptions(ram_regions=regions)
            )
            self.assertEqual(plan["fits_budget"], fits)
        for bad in ({"instances": 0}, {"instances": True}, {"usage": "stream"},
                    {"ram_regions": (0,)}, {"usage": "other"}):
            with self.assertRaises(mc.ConversionError):
                mc.convert_checkpoint(self.src, self.out, **bad)

    def test_static_tiles_odd_planes_and_tail_blocks(self):
        torch.manual_seed(143)
        for rank, conv, shape in ((1, nn.Conv1d, (1, 3, 135)), (2, nn.Conv2d, (1, 3, 13, 17))):
            net = nn.Sequential(
                conv(3, 17, 3, padding=1), nn.ReLU(),
                conv(17, 17, 3, stride=2, padding=1, groups=17), nn.ReLU6(),
                conv(17, 2, 1),
            ).eval()
            x = torch.randn(*shape)
            mc.save_graph_checkpoint(net, x, self.src)
            np.savez(self.data, inputs=torch.randn(8, *shape[1:]).numpy())
            opts = dict(q28=True, activation_policy="static")
            plan = mc.plan_checkpoint(self.src, options=mc.DeploymentOptions(
                **opts, ram_budget_bytes=1))
            size = plan["budget"]["ram_required_bytes"]
            self.assertTrue(plan["memory"]["q28"]["channel_tiles"])
            peak = plan["memory"]["arena"]
            self.assertEqual(sum(v["bytes"] for v in peak["largest_peak_buffers"]),
                             peak["peak_live_bytes"])
            families = plan["memory"]["q28"]["kernel_candidates"]["families"]
            if rank == 2:
                self.assertTrue(families["depthwise_3x3"])
            spec = analysis.load_session(self.src).spec
            models = []
            for index, limit in enumerate((None, size)):
                target = self.root / f"rank_{rank}_{index}"
                info = mc.convert_checkpoint(self.src, target, **opts,
                                             calibration_data=self.data,
                                             ram_budget_bytes=limit)
                self.assertEqual(bool(info["q28"]["channel_tiles"]), bool(index))
                model = ExportedModel(target, spec, precision="int8")
                self.addCleanup(model.close)
                models.append(model)
            self.assertEqual(ctypes.sizeof(models[1].workspace), size)
            for values in (x.numpy(), -x.numpy(), x.numpy() * 1e4,
                           np.zeros(shape, "u1"), np.full(shape, 255, "u1")):
                entry = "run_int8" if values.dtype == np.uint8 else "run_quantized"
                a, b = (model.run(values, entry) for model in models)
                np.testing.assert_array_equal(a.view("u4"), b.view("u4"))
            with self.assertRaises(mc.ConversionError):
                mc.convert_checkpoint(self.src, self.root / "miss", **opts,
                                      ram_budget_bytes=size - 1, calibration_data=self.data)

    def test_direct_planes_match_materialized_reference(self):
        torch.manual_seed(395)
        net = nn.Sequential(
            nn.Conv2d(3, 5, 3, 2, 1), nn.BatchNorm2d(5), nn.Hardswish(),
            nn.Conv2d(5, 5, 3, 1, 1, groups=5), nn.ReLU(),
            nn.Conv2d(5, 3, 1),
        ).eval()
        with torch.no_grad():
            net[1].weight[0] = -1
            net[1].weight[1] = 0
        x = torch.randn(8, 3, 17, 21)
        mc.save_graph_checkpoint(net, x[:1], self.src)
        np.savez(self.data, inputs=x.numpy())
        opts = dict(q28=True, activation_policy="static",
                    calibration_data=self.data)
        spec = analysis.load_session(self.src).spec
        base = self.root / "reference"
        with mock.patch.object(graph_q28, "_static_boundaries", return_value={}):
            mc.convert_checkpoint(self.src, base, **opts)
        info = mc.convert_checkpoint(self.src, self.out, **opts)
        self.assertTrue(info["q28"]["direct_plane_outputs"])
        for folder in (base, self.out):
            runner = ExportedModel(folder, spec, precision="int8")
            self.addCleanup(runner.close)
            if folder == base:
                standard = runner
        self.assertLess(ctypes.sizeof(runner.workspace),
                        ctypes.sizeof(standard.workspace))
        samples = [x[0].numpy() * n for n in (0, 1, -1, 1e-7, 1e4)]
        samples += [np.full((3, 17, 21), n, "u1") for n in (0, 1, 128, 255)]
        for item in samples:
            mode = "run_int8" if item.dtype == np.uint8 else "run_quantized"
            np.testing.assert_array_equal(runner.run(item, mode),
                                          standard.run(item, mode))
