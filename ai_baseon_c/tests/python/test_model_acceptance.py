"""End-to-end checks for host replay, per-instance RAM and channel codes."""

import ctypes
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch
from torch import nn

import model_converter as mc
from model_converter import calibration_groups
from model_converter import device_profile
from model_converter import feedback_fit, graph_matching
from model_converter import graph_q28
from model_converter import output_calibration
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

    def test_decision_guard_never_swaps_equal_accuracy_errors(self):
        before = dict(fit_rmse=1., holdout_rmse=1.,
                      _correct=np.packbits([1, 0, 1, 0]))
        after = dict(fit_rmse=.5, holdout_rmse=.5,
                     _correct=np.packbits([1, 1, 0, 0]))
        self.assertEqual(graph_matching._winner([before, after], 1),
                         (1, 0, "lost_correct_label"))
        scores = np.array([[1., 1.], [2., 1.], [3., 1.]])
        signal = scores - np.array([2., 0.])
        step = output_calibration._decision_step(
            scores, signal, signal, np.zeros(3, dtype=int))
        np.testing.assert_array_equal(step, [0., 0.])
        corrected = output_calibration._decision_step(
            np.array([[1., .999], [1., .999]]), np.ones((2, 2)),
            np.array([[-1., 1.], [-1., 1.]]), np.array([1, 1]))
        self.assertGreater(corrected[1] - corrected[0], .001)

    def test_decision_protection_requires_labels_and_omits_predictions(self):
        x = np.tile(self.x.numpy(), (8, 1))
        options = dict(calibration_method="match", calibration_data=self.data,
                       protect_decisions=True)
        np.savez(self.data, inputs=x)
        with self.assertRaisesRegex(mc.ConversionError, "labels"):
            mc.convert_checkpoint(self.src, self.out, **options)
        np.savez(self.data, inputs=x, labels=np.arange(len(x)) % 3)
        doc = mc.convert_checkpoint(self.src, self.out, **options)
        report = doc["weight_matching"]
        self.assertTrue(report["protect_correct_labels"])
        self.assertTrue(all("_correct" not in v for v in report["trials"]))
        self.assertEqual(report["trials"][report["selected"]]["task"]["holdout"], 0)

    def test_condition_split_requires_distinct_complete_recordings(self):
        from model_converter.stream_samples import StreamSamples

        controls = np.ones((32, 2), dtype=np.uint32)
        controls[:, 0] = np.arange(32) % 4 == 0
        sequence = StreamSamples(controls)
        groups = np.repeat([0, 7], 16)
        np.savez(self.data, calibration_groups=groups)
        actual = calibration_groups.load(self.data, 32, sequence)
        self.assertEqual(calibration_groups.describe(actual, sequence.holdout()),
                         [dict(id=k, fit=12, holdout=4) for k in (0, 7)])
        with self.assertRaisesRegex(mc.ConversionError, "held-out"):
            calibration_groups.describe(sequence.holdout().astype(np.uint8),
                                        sequence.holdout())
        for invalid in (groups.astype(float), groups.astype(bool), groups - 1,
                        groups * 100, groups[:-1], np.roll(groups, 1)):
            np.savez(self.data, calibration_groups=invalid)
            with self.assertRaises(mc.ConversionError):
                calibration_groups.load(self.data, 32, sequence)

    def test_group_projection_checks_every_condition_and_keeps_inputs(self):
        x = np.tile(np.eye(2), (8, 1))
        groups = np.repeat([0, 1], 8)
        target = x @ np.array([[1.], [2.]])
        q = np.array([[1, 1]], np.int8)
        scales = np.array([1.], np.float32)
        fitted, step = calibration_groups.refine_rows(
            x, q, scales, target, groups, (scales, scales))
        np.testing.assert_array_equal(fitted, [[1, 2]])
        np.testing.assert_array_equal(q, [[1, 1]])
        np.testing.assert_array_equal(step, scales)
        target[:8] = 1
        guarded, _ = calibration_groups.refine_rows(
            x, q, scales, target, groups, (scales, scales))
        np.testing.assert_array_equal(guarded, q)

    def test_device_selection_bounds_latency_memory_and_error(self):
        trials = [
            dict(fit_rmse=.8, holdout_rmse=.85),
            dict(fit_rmse=.1, holdout_rmse=.1),
            dict(fit_rmse=.11, holdout_rmse=.11),
        ]
        report = dict(selected=1, trials=trials)
        rows = {i: dict(p95_cycles=c, stack_bytes=256, image_bytes=4000)
                for i, c in enumerate((100, 1000, 800))}
        data = dict(max_rmse_ratio=1.2, min_speedup_percent=.5,
                    limits=dict(stack_bytes=256, image_bytes=4000))
        def approve(a, b):
            return graph_matching._winner([a, b], 1)[1] == 1

        device_profile._choose(report, data.copy(), rows, approve)
        self.assertEqual(report["selected"], 2)
        report["selected"] = 1
        trials[2]["holdout_rmse"] = .13
        device_profile._choose(report, data.copy(), rows, approve)
        self.assertEqual(report["selected"], 1)
        self.assertEqual(report["device_profile"]["veto"], "quality")
        rows[2]["p95_cycles"] = 999
        device_profile._choose(report, data.copy(), rows, approve)
        self.assertEqual(report["device_profile"]["veto"], "latency_margin")
        data["limits"]["stack_bytes"] = 255
        with self.assertRaisesRegex(mc.ConversionError, "limits"):
            device_profile._choose(report, data, rows, approve)

    def test_profile_kit_replays_exact_program_and_rejects_stale_data(self):
        torch.manual_seed(31)
        x = torch.rand(32, 2, 3)
        mc.save_graph_checkpoint(_Sequence(nn.RNN).eval(), x[:1], self.src)
        np.savez(self.data, inputs=x.numpy())
        options = dict(calibration_method="sensitivity", calibration_data=self.data)
        result = mc.convert_checkpoint(self.src, self.out, **options,
                                       profile_candidates=True)
        with zipfile.ZipFile(self.out / "benchmark.zip") as archive:
            data = json.loads(archive.read("profile.json"))
            data.update(device="test", build="simulated", clock_hz=1000)
            before = result["weight_matching"]["selected"]
            for row in data["measurements"]:
                i = row["trial"]
                row.update(image_bytes=1024, stack_bytes=64,
                           p95_cycles=10 if i == before else 20)
                for ext in ("c", "h"):
                    src = archive.read(f"{i}/model.{ext}")
                    self.assertEqual(hashlib.sha256(src).hexdigest(),
                                     row[f"model_{ext}_sha256"])
        path = self.root / "costs.json"
        path.write_text(json.dumps(data), encoding="utf8")
        output = self.root / "selected"
        doc = mc.convert_checkpoint(self.src, output, **options, device_profile=path)
        self.assertEqual(doc["weight_matching"]["selected"], before)
        self.assertEqual((output / "model.c").read_bytes(),
                         (self.out / "model.c").read_bytes())
        self.assertFalse((output / "benchmark.zip").exists())
        for bad in (dict(signature="obsolete"), dict(max_rmse_ratio=float("nan")),
                    dict(limits={}), dict(measurements=[]), dict(clock_hz=True)):
            path.write_text(json.dumps({**data, **bad}), encoding="utf8")
            with self.assertRaises(mc.ConversionError):
                device_profile._load(path, result["weight_matching"],
                                     result["weight_matching"]["profiling"]["trials"],
                                     data["signature"])
        with self.assertRaises(mc.ConversionError):
            mc.convert_checkpoint(self.src, self.out, **options, profile_candidates=True)

    def test_dynamic_fit_traces_c_inputs_and_keeps_dynamic_ranges(self):
        """Holdout peaks may reject candidates, never change their weights."""
        torch.manual_seed(971)
        model = nn.Sequential(nn.Conv2d(1, 3, 3, padding=1), nn.ReLU(),
                              nn.MaxPool2d(2), nn.Flatten(), nn.Linear(27, 3)).eval()
        x = torch.randn(24, 1, 6, 6)
        mc.save_graph_checkpoint(model, x[:1], self.src)
        params = dict(calibration_method="dynamic_fit", calibration_data=self.data,
                      profile_candidates=True, runtime_target="cortex-m7-project")
        np.savez(self.data, inputs=x.numpy())
        result = mc.convert_checkpoint(self.src, self.out, **params)
        report = result["weight_matching"]
        self.assertTrue(report["joint"]["dynamic_only"])
        self.assertEqual(report["joint"]["projection"]["trace_nodes"], [0, 4])
        trials = report["trials"]
        self.assertTrue(all(t["activation_policy"] == "dynamic" for t in trials))
        self.assertTrue(any(t["unsigned_head"] == 0 for t in trials))
        self.assertTrue(any("dynamic_replay" in t["methods"].values() for t in trials))
        self.assertNotIn("ai4c_trace_input", (self.out / "model.c").read_text("utf8"))
        with zipfile.ZipFile(self.out / "benchmark.zip") as archive:
            for index in report["profiling"]["trials"]:
                self.assertNotIn(b"ai4c_trace_input", archive.read(f"{index}/model.c"))
                doc = json.loads(archive.read(f"{index}/manifest.json"))
                self.assertEqual(doc["parameter_bytes"], result["parameter_bytes"])
                if "unsigned_relu" in doc:
                    self.assertEqual(doc["unsigned_relu"]["logical_range"], [0, 255])
        x[3::4] *= 256
        np.savez(self.data, inputs=x.numpy())
        other = mc.convert_checkpoint(self.src, self.root / "peaks", **params)
        self.assertEqual([t["model_c_sha256"] for t in trials],
                         [t["model_c_sha256"] for t in other["weight_matching"]["trials"]])

    def test_dynamic_fit_signed_input_and_odd_width(self):
        """An activation that can be negative must not use the unsigned head."""
        torch.manual_seed(320)
        model = nn.Sequential(nn.Linear(3, 7), nn.Tanh(), nn.Linear(7, 2)).eval()
        mc.save_graph_checkpoint(model, self.x[:1], self.src)
        np.savez(self.data, inputs=np.tile(self.x.numpy().astype("u1"), (8, 1)))
        result = mc.convert_checkpoint(
            self.src, self.out, calibration_method="dynamic_fit",
            calibration_data=self.data, input_zero_point=1, precision="both")
        trials = result["weight_matching"]["trials"]
        self.assertTrue(all(t["unsigned_head"] is None for t in trials))
        self.assertNotIn("unsigned_relu", result)
        self.assertEqual(result["weight_matching"]["entry"], "run_int8")

    def test_joint_static_fit_ignores_reserved_peaks_and_replays_studio(self):
        """A cheaper equal-error static export must retain its exact training ranges."""
        x = np.tile(self.x.numpy(), (8, 1))
        labels = x.argmax(1)
        np.savez(self.data, inputs=x, labels=labels)
        options = dict(calibration_method="joint", calibration_data=self.data,
                       bundle_runtime=True, runtime_target="cortex-m4")
        doc = mc.convert_checkpoint(self.src, self.out, **options, profile_candidates=True)
        matching = doc["weight_matching"]
        self.assertTrue(matching["protect_correct_labels"])
        self.assertEqual(matching["joint"]["fit_samples"], 18)
        with zipfile.ZipFile(self.out / "benchmark.zip") as archive:
            profile = json.loads(archive.read("profile.json"))
            profile.update(device="unit test", build="synthetic", clock_hz=1000)
            for row in profile["measurements"]:
                trial = matching["trials"][row["trial"]]
                static = trial["activation_policy"] == "static"
                row.update(p95_cycles=10 if static else 100, image_bytes=128, stack_bytes=16)
                if static:
                    expected = archive.read(f"{row['trial']}/model.c")
        path = self.root / "profile.json"
        path.write_text(json.dumps(profile), encoding="utf8")
        folder = self.root / "studio"
        doc = services.export_session(analysis.load_session(self.src), folder, **options,
                                      device_profile=path)["manifest"]
        self.assertEqual(doc["activation_policy"], "static")
        self.assertEqual(doc["activation_calibration"]["samples"], 18)
        self.assertEqual(doc["target_performance"], "supplied_device_profile")
        self.assertEqual((folder / "model.c").read_bytes(), expected)
        x[3::4] *= 500
        np.savez(self.data, inputs=x, labels=labels)
        changed = mc.convert_checkpoint(self.src, self.root / "changed", **options)
        self.assertEqual([t["model_c_sha256"] for t in matching["trials"]],
                         [t["model_c_sha256"] for t in changed["weight_matching"]["trials"]])
        with self.assertRaisesRegex(mc.ConversionError, "signature"):
            mc.convert_checkpoint(self.src, self.root / "stale", **options, device_profile=path)

    def test_joint_recurrent_resets_each_sequence(self):
        """A one-shot training batch has no cross-example feedback."""
        torch.manual_seed(42)
        x = torch.randn(24, 4, 3)
        mc.save_graph_checkpoint(_Sequence(nn.GRU).eval(), x[:1], self.src)
        np.savez(self.data, inputs=x.numpy())
        report = mc.convert_checkpoint(
            self.src, self.out, calibration_data=self.data,
            calibration_method="joint")["weight_matching"]
        trace = report["joint"]["projection"]
        self.assertEqual((trace["fit_sequences"], trace["fit_steps"]), (18, 72))
        self.assertTrue(all(t["activation_policy"] == "dynamic" for t in report["trials"]))
        approved = report["trials"][report["selected"]]
        self.assertLessEqual(approved["holdout_rmse"], report["trials"][0]["holdout_rmse"])
        self.assertEqual(report["sensitivity"]["selected_workspace_bytes"],
                         approved["workspace_bytes"])

    def test_joint_resource_and_quality_gates(self):
        """An attractive latency cannot bypass stack, group, or tail checks."""
        ref = dict(fit_rmse=1., holdout_rmse=1., holdout_tail_rmse=1., ram_bytes=80,
                   groups=dict(fit=[1., 2.], holdout=[1., 2.]))
        other = dict(ref, ram_bytes=110)
        report = dict(selected=0, trials=[ref, other], joint=dict(goal="balanced"))
        rows = {i: dict(p95_cycles=100 - 70 * i, image_bytes=100, stack_bytes=20)
                for i in range(2)}
        data = dict(max_rmse_ratio=1., min_cost_reduction_percent=.5,
                    limits={"context_plus_stack_bytes": 110})
        device_profile._choose(report, data, rows, lambda a, b: True)
        self.assertEqual(report["selected"], 0)
        self.assertEqual(data["feasible"], [0])
        self.assertEqual(graph_matching._joint_veto(ref, dict(other, holdout_tail_rmse=2.)),
                         "tail")
        other["groups"] = dict(fit=[1., 2.], holdout=[1.1, 1.2])
        self.assertEqual(graph_matching._joint_veto(ref, other), "groups_holdout")
        data["limits"]["context_plus_stack_bytes"] = 130
        device_profile._choose(report, data, rows, lambda a, b: True)
        self.assertEqual((report["selected"], data["veto"]), (0, "quality"))

    def test_joint_grouped_rows_and_odd_width(self):
        """Sample kernel inputs by group. A partial tile needs the generic scanner."""
        torch.manual_seed(7)
        net = nn.Sequential(nn.Conv2d(1, 3, 3, padding=1), nn.ReLU(),
                            nn.Conv2d(3, 3, 3, padding=1, groups=3), nn.ReLU(),
                            nn.Conv2d(3, 3, 1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Flatten(), nn.Linear(36, 4)).eval()
        x = torch.randn(24, 1, 8, 7)
        mc.save_graph_checkpoint(net, x[:1], self.src)
        np.savez(self.data, inputs=x.numpy())
        doc = mc.convert_checkpoint(
            self.src, self.out, calibration_method="joint", calibration_data=self.data,
            depthwise_per_channel=True, profile_candidates=True, runtime_target="cortex-m4")
        match = doc["weight_matching"]
        layers = match["joint"]["projection"]["layers"].values()
        self.assertTrue(any(layer.get("scale_domains") == 3 for layer in layers))
        with zipfile.ZipFile(self.out / "benchmark.zip") as archive:
            for item in match["profiling"]["trials"]:
                source = archive.read(f"{item}/model.c")
                self.assertNotIn(b"#define GRAPH_COMPACT_POOL_ROWS 1", source)
                self.assertNotIn(b"#define GRAPH_SEPARABLE_ROWS 1", source)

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

    @torch.no_grad()
    def test_continuous_gate_check_honors_resets_and_partial_blocks(self):
        torch.manual_seed(145)
        model = _Sequence(nn.LSTM).eval()
        blocks = torch.randn(6, 5, 3)
        starts = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        steps = np.array([5, 3, 1, 3, 2, 5])
        reference, recording = [], []
        for i, n in enumerate(steps):
            if starts[i]:
                recording.clear()
            recording.append(blocks[i, :n])
            reference.append(model(torch.cat(recording)[None])[0].numpy())
            blocks[i, n:] = 1000.0
        mc.save_graph_checkpoint(model, blocks[:1], self.src)
        np.savez(self.data, inputs=blocks.numpy(), stream_start=starts,
                 stream_steps=steps, reference=np.stack(reference))
        opts = dict(precision="int16", prefix="tracker", usage="stream",
                    fixed_gates=True, verify_data=self.data)
        result = mc.convert_checkpoint(self.src, self.out, **opts)
        check = result["host_check"]
        self.assertEqual(check["evaluation_mode"], "stream")
        self.assertEqual(check["entry"], "stream_run_quantized")
        self.assertEqual(check["stream"]["sequences"], 2)
        self.assertEqual(check["stream"]["total_steps"], 19)
        self.assertEqual(check["stream"]["longest_steps"], 10)
        self.assertLess(check["fp32_vs_reference"]["max_abs"], 2e-6)
        self.assertLess(check["vs_reference"]["max_abs"], 1e-4)
        # The head exposes exactly the last hidden vector, including short blocks.
        self.assertAlmostEqual(check["hidden_vs_fp32_c"]["rmse"],
                               check["vs_fp32_c"]["rmse"], places=10)
        self.assertGreater(check["q20_vs_default_gates"]["rmse"], 0)
        self.assertLess(check["q20_vs_default_gates"]["max_abs"], 1e-4)
        self.assertIn("default_gates_vs_fp32_c", check)
        original = (self.out / "manifest.json").read_bytes()
        with self.assertRaisesRegex(mc.ConversionError, "max_abs"):
            mc.convert_checkpoint(self.src, self.out, verify_max_abs=0, **opts)
        self.assertEqual((self.out / "manifest.json").read_bytes(), original)

    def test_reject_malformed_stream_metadata_before_publication(self):
        mc.save_graph_checkpoint(_Sequence(nn.RNN).eval(),
                                 torch.randn(1, 5, 3), self.src)
        good = [1, 0]
        for starts, steps in ((None, None), ([0, 1], None), ([1, 2], None),
                              ([1], None), (good, [1, 0]), (good, [1, 6]),
                              (good, [1, 1.5]), (good, [5, 2**32+1])):
            fields = dict(inputs=np.zeros((2, 15), np.float32))
            if starts is not None:
                fields["stream_start"] = starts
            if steps is not None:
                fields["stream_steps"] = steps
            np.savez(self.data, **fields)
            with self.subTest(starts=starts, steps=steps):
                with self.assertRaises(mc.ConversionError):
                    mc.convert_checkpoint(self.src, self.out, usage="stream",
                                          verify_data=self.data)
                self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(mc.ConversionError, "usage"):
            mc.convert_checkpoint(self.src, self.out, verify_data=self.data)

    def test_stream_weight_search_reserves_recordings_not_rows(self):
        torch.manual_seed(19)
        model = _Sequence(nn.GRU).eval()
        mc.save_graph_checkpoint(model, torch.randn(1, 5, 3), self.src)
        samples = np.arange(20 * 15, dtype=np.uint8).reshape(20, 15)
        # A single long holdout must not leak any states back into fitting.
        flags = np.zeros(20, dtype=bool)
        flags[[0, 3, 7, 12]] = True
        np.savez(self.data, inputs=samples, stream_start=flags,
                 labels=np.arange(len(samples)) % 5)
        opts = dict(precision="both", usage="stream", fixed_gates=True,
                    calibration_method="match", calibration_data=self.data)
        with self.assertRaisesRegex(mc.ConversionError, "truncate"):
            mc.convert_checkpoint(self.src, self.out, calibration_samples=16,
                                  **opts)
        self.assertFalse(self.out.exists())
        result = mc.convert_checkpoint(self.src, self.out, **opts)
        info = result["weight_matching"]
        self.assertEqual(info["entry"], "stream_run_int8")
        self.assertEqual(info["task_metric"], "class_error")
        self.assertEqual(info["split"], "every_fourth_sequence_reserved")
        self.assertEqual(info["holdout_samples"], 8)
        self.assertEqual(info["stream"]["longest_steps"], 40)
        self.assertEqual(info["feedback_fit"]["fit_states_per_layer"], 9)
        self.assertEqual(info["feedback_fit"]["code_limits"], [127, 126, 124])
        self.assertEqual({trial["hidden_code_limit"] for trial in info["trials"]},
                         {124, 126, 127})
        best = info["trials"][info["selected"]]
        for field in ("holdout_rmse", "holdout_tail_rmse"):
            self.assertLessEqual(best[field], info["trials"][0][field])
            self.assertLessEqual(best["hidden"][field], info["trials"][0]["hidden"][field])
        for field in ("fit", "holdout", "holdout_tail"):
            self.assertLessEqual(best["task"][field], info["trials"][0]["task"][field])

    @torch.no_grad()
    def test_sensitivity_uses_measured_workspace_and_respects_stream_budget(self):
        """A small hidden coordinate must survive to the following time step."""
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.cell = nn.RNN(1, 2, nonlinearity="relu", batch_first=True)
                self.head = nn.Linear(2, 2, bias=False)
                self.cell.weight_ih_l0.copy_(torch.tensor([[1.0], [0.0]]))
                self.cell.weight_hh_l0.copy_(torch.tensor([[0., 100.], [0., 0.]]))
                self.cell.bias_ih_l0.copy_(torch.tensor([0., 0.002]))
                self.cell.bias_hh_l0.zero_()
                self.head.weight.copy_(torch.eye(2))

            def forward(self, x):
                return self.head(self.cell(x)[0][:, -1])

        sample = torch.tensor([[[1.0], [0.0]]])
        mc.save_graph_checkpoint(Model().eval(), sample, self.src)
        frames = np.tile([[255, 0]], (16, 1)).astype(np.uint8)
        control = dict(inputs=frames, stream_start=np.arange(16) % 4 == 0)
        np.savez(self.data, **control)
        check = self.root / "verify.npz"
        np.savez(check, **dict(control, inputs=frames[:8], stream_start=control["stream_start"][:8]))
        opts = dict(precision="int8", usage="stream", recurrent_block=1, instances=2,
                    calibration_method="sensitivity", recurrent_policy="dynamic")
        base = mc.plan_checkpoint(self.src, options=mc.DeploymentOptions(**opts))
        self.assertTrue(base["calibration_required"])
        limit = base["budget"]["ram_required_bytes"]
        for ram in (limit + 64, limit):
            result = mc.convert_checkpoint(self.src, self.out, calibration_data=self.data,
                                           verify_data=check, ram_budget_bytes=ram, **opts)
            report = result["weight_matching"]
            selection = report["sensitivity"]
            trial = report["trials"][report["selected"]]
            keys = selection["selected_matrices"]
            self.assertEqual(len(selection["matrices"]), 3)
            self.assertEqual(result["deployment_budget"]["context_bytes"], result["streaming"]["total_bytes"])
            self.assertLessEqual(result["deployment_budget"]["ram_required_bytes"], ram)
            self.assertEqual(selection["selected_workspace_bytes"], result["workspace_bytes_lower_bound"])
            self.assertEqual(trial["int16_activations"], keys)
            for ext in ("c", "h"):
                digest = hashlib.sha256((self.out / ("model." + ext)).read_bytes()).hexdigest()
                self.assertEqual(digest, trial[f"model_{ext}_sha256"])
            selected = {selection["matrices"][k]["kind"] for k in keys}
            if ram > limit:
                self.assertIn("feedback", selected)
                self.assertLess(trial["holdout_rmse"], report["trials"][0]["holdout_rmse"])
            else:
                self.assertNotIn("feedback", selected)
                self.assertTrue(selection["excluded"])

    def test_sensitivity_veto_keeps_preapproved_weight_only_model(self):
        """Do not try another mixed candidate when the reserved task loss grows."""
        metrics = [dict(fit_rmse=loss, holdout_rmse=loss, methods={}, int16_activations=[],
                        workspace_bytes=32, task=dict(fit=loss, holdout=loss))
                   for loss in (1., 0.6)]

        def measure(*unused):
            metrics.append(dict(metrics[1], fit_rmse=0.2, holdout_rmse=0.2,
                                task=dict(fit=0.1, holdout=0.8)))

        with mock.patch("model_converter.graph_sensitivity.candidates", return_value=[None]):
            best, chosen, veto, report = graph_matching._select_precision(
                None, metrics, [None, None], measure)
        self.assertEqual((best, chosen, veto), (2, 1, "mixed_task_holdout"))
        self.assertEqual(report["approved_weight_trial"], 1)

    def test_training_guard_preserves_each_stage_without_using_holdout(self):
        """Prefer a smaller output error only within the prior training loss."""
        trials = [
            dict(fit_rmse=1., task={"fit": .3}, workspace_bytes=8),
            dict(fit_rmse=.8, task={"fit": .2}, workspace_bytes=8),
            dict(fit_rmse=.5, task={"fit": .21}, workspace_bytes=8,
                 coordinate_refinement=True),
            dict(fit_rmse=.6, task={"fit": .2}, workspace_bytes=8,
                 coordinate_refinement=True),
        ]
        original = graph_matching._fit_choice(trials, original_only=True)
        self.assertEqual(original, 1)
        self.assertEqual(graph_matching._fit_choice(trials, original), 3)
        trials.append(dict(trials[3], workspace_bytes=16, holdout_rmse=0.))
        self.assertEqual(graph_matching._fit_choice(trials, 3), 3)
        trials.append(dict(trials[2], fit_rmse=.1, holdout_rmse=0.))
        self.assertEqual(graph_matching._fit_choice(trials, 3), 3)

    def test_projection_refinement_respects_code_bounds_and_regularized_loss(self):
        """Cross-check the integer search with explicit per-sample errors."""
        rng = np.random.default_rng(513)
        x = rng.standard_normal((64, 9)).astype("f4")
        x[:, 1] = x[:, 0]
        # Correlated features make independent nearest rounding suboptimal.
        x[:, 2:4] = x[:, 0, None] * np.array([3., .4]) + .02 * x[:, 2:4]
        x[:, 4] = 0
        weights = rng.standard_normal((35, 9)).astype("f4")
        weights[0] = 0
        for limit in (124, 127, 32767):
            step = np.max(np.abs(x), axis=1, keepdims=True) / np.float32(limit)
            decoded = np.rint(x / step).astype("f8") * step
            ridge = feedback_fit._RIDGE * np.mean(decoded ** 2)
            target = x.astype("f8") @ weights.T
            losses = []
            for refine in (False, True):
                with np.errstate(all="raise"):
                    codes, scales = feedback_fit._fit_rows(
                        weights, x, limit, .5, refine=refine)
                self.assertTrue(np.all((codes >= -127) & (codes <= 127)))
                self.assertTrue(np.all(np.isfinite(scales) & (scales > 0)))
                actual = codes.astype("f8") * scales[:, None]
                mse = np.mean((decoded @ actual.T - target) ** 2, axis=0)
                penalty = ridge * np.sum((weights - actual) ** 2, axis=1)
                losses.append(mse + penalty)
            self.assertTrue(np.all(losses[1] <= losses[0] + 1e-14))
            self.assertTrue(np.any(losses[1] < losses[0] - 1e-10))

    def test_refinement_keeps_exactly_representable_rows(self):
        """An optimum needs no change, including fully silent weight rows."""
        weights = np.array([[1., 0.], [0., 1.], [0., 0.]], dtype="f4")
        x = np.eye(2, dtype="f4")
        plain = feedback_fit._fit_rows(weights, x, 32767, .5)
        refined = feedback_fit._fit_rows(weights, x, 32767, .5, refine=True)
        for original, result in zip(plain, refined):
            np.testing.assert_array_equal(original, result)

    def test_stream_targets_are_distinct_from_model_predictions(self):
        blocks = np.eye(3, dtype=np.float32)
        np.savez(self.data, inputs=blocks, reference=blocks, task_targets=-blocks)
        result = mc.convert_checkpoint(self.src, self.out, verify_data=self.data,
                                       precision="int8")
        report = result["host_check"]
        self.assertEqual(report["vs_reference"]["rmse"], 0.)
        self.assertAlmostEqual(report["task_regression"]["candidate_rmse"], (4 / 3) ** .5)
        original = (self.out / "model.c").read_bytes()
        for bad in (blocks[1:], blocks.astype("f8"), np.full_like(blocks, np.nan)):
            np.savez(self.data, inputs=blocks, task_targets=bad)
            with self.assertRaisesRegex(mc.ConversionError, "task_targets"):
                mc.convert_checkpoint(self.src, self.out, verify_data=self.data)
        np.savez(self.data, inputs=blocks, task_targets=blocks, labels=np.arange(3))
        with self.assertRaisesRegex(mc.ConversionError, "either labels or task_targets"):
            mc.convert_checkpoint(self.src, self.out, verify_data=self.data)
        self.assertEqual((self.out / "model.c").read_bytes(), original)

    def test_projection_fit_uses_only_valid_training_rows(self):
        steps = np.array([2, 1, 3, 2, 1], dtype=np.uint32)
        fit = np.array([False, True, True, False, True])
        x = np.arange(30, dtype=np.float32).reshape(5, 3, 2)
        expected = x.reshape(-1, 2)[[3, 6, 7, 8, 12]]
        actual = feedback_fit._input_rows(x, steps, fit, 2)
        np.testing.assert_array_equal(actual, expected)

    def test_projection_conditioning_and_silent_rows(self):
        x = np.linspace(-1, 1, 100, dtype=np.float32)
        states = np.stack((x, -x, x, 0 * x), axis=1)
        weights = np.array([[0.33, -0.36, 0.057, 0.2], [0, 0, 0, 0]], dtype=np.float32)
        with np.errstate(all="raise"):
            self.assertIsNone(feedback_fit._fit_rows(weights, 0 * states, 127, 0.5))
            for limit in (124, 126, 127):
                codes, scales = feedback_fit._fit_rows(weights, states, limit, 0.5)
                self.assertEqual(codes.dtype, np.int8)
                self.assertTrue(np.all(np.isfinite(scales) & (scales > 0)))
                self.assertTrue(np.all(codes >= -127))
                self.assertTrue(np.all(codes[1] == 0))

    def test_holdout_can_veto_but_cannot_choose_a_second_candidate(self):
        base = dict(fit_rmse=1., holdout_rmse=1., holdout_tail_rmse=1.,
                    hidden=dict(holdout_rmse=1., holdout_tail_rmse=1.))
        second = dict(base, fit_rmse=.8, holdout_rmse=.8)
        best = dict(second, fit_rmse=.5, holdout_rmse=.7)
        self.assertEqual(graph_matching._winner([base, second, best]), (2, 2, None))
        for key in ("holdout_rmse", "holdout_tail_rmse"):
            veto = dict(best, hidden={**base["hidden"], key: 1.2})
            self.assertEqual(graph_matching._winner([base, second, veto]),
                             (2, 0, "hidden_" + key))
        task = dict(fit=1., holdout=1., holdout_tail=1.)
        for key in task:
            veto = dict(best, task={**task, key: 1.1})
            self.assertEqual(graph_matching._winner([dict(base, task=task), veto]),
                             (1, 0, "task_" + key))

    def test_stacked_feedback_uses_independent_layer_states(self):
        torch.manual_seed(51)
        model = _Sequence(nn.LSTM)
        model.core = nn.LSTM(3, 5, 2, batch_first=True, bias=False)
        model.eval()
        mc.save_graph_checkpoint(model, torch.randn(1, 5, 3), self.src)
        rng = np.random.default_rng(915)
        blocks = rng.normal(size=(24, 5, 3)).astype(np.float32)
        starts = np.arange(24) % 6 == 0
        steps = np.tile([5, 3, 2, 4, 5, 1], 4)
        targets = np.zeros((len(blocks), 5), dtype=np.float32)
        np.savez(self.data, inputs=blocks, stream_start=starts, stream_steps=steps,
                 task_targets=targets)
        result = mc.convert_checkpoint(
            self.src, self.out, precision="int8", usage="stream", fixed_gates=True,
            recurrent_block=2, calibration_method="match", calibration_data=self.data)
        info = result["weight_matching"]
        dist = info["feedback_fit"]["hidden_distribution"]
        self.assertEqual(info["task_metric"], "regression_rmse")
        self.assertEqual(len(dist), 2)
        self.assertEqual(info["feedback_fit"]["fit_states_per_layer"], 15)
        self.assertTrue(all(d["peak_p95"] > 0 for d in dist.values()))
        self.assertTrue(any(list(row["methods"].values()).count("stream_projection") == 4
                            for row in info["trials"]))

    def test_balanced_output_has_the_minimax_solution(self):
        # Unit signal, proportional residuals a and b. The optimum where the
        # relative losses agree is their harmonic mean, not the average.
        signal = np.ones((16, 2), dtype=np.float64)
        signal[:, 1] = 0.0
        teacher = 0.001 * signal
        target = 0.003 * signal
        step = output_calibration._balanced_step(signal, teacher, target)
        np.testing.assert_allclose(step, [0.0015, 0.0], rtol=1e-11)
        for error in (teacher, target):
            self.assertLess(np.linalg.norm(error - signal * step),
                            np.linalg.norm(error))
        opposed = output_calibration._balanced_step(signal, teacher, -target)
        np.testing.assert_allclose(opposed, 0, atol=1e-15)
        exact = output_calibration._balanced_step(signal, teacher, 0 * target)
        np.testing.assert_array_equal(exact, 0)
        limit = output_calibration._balanced_step(signal, signal)
        np.testing.assert_allclose(limit, [0.5 / 127, 0])

    def test_trajectory_fits_measured_codes_and_skips_silence(self):
        samples = np.eye(3, dtype=np.float32).repeat(12, axis=0)
        observed = samples * np.float32(0.96)
        current = feedback_fit._fit_rows(self.x.numpy(), samples, 127, .5)
        aligned = feedback_fit._fit_rows(
            self.x.numpy(), samples, 127, .5, observed=observed, refine=True)

        def error(result):
            codes, steps = result
            return np.linalg.norm((observed @ codes.T) * steps - samples)

        self.assertLess(error(aligned), error(current))
        self.assertIsNone(feedback_fit._fit_rows(
            self.x.numpy(), samples, 127, .5, observed=0 * observed))
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            feedback_fit._fit_rows(
                self.x.numpy(), samples, 127, .5, observed=observed[:-1])

    def test_output_trace_uses_only_paired_training_rows(self):
        reference = np.arange(120, dtype=np.float32).reshape(40, 3)
        fit = np.arange(len(reference)) % 4 != 3
        actual = reference + 3
        measured = output_calibration.observations(
            fit, reference + 1, reference, reference + 2, reference, actual)
        actual.fill(np.nan)
        np.testing.assert_array_equal(measured.scores, reference[fit] + 1)
        np.testing.assert_array_equal(measured.reference, reference[fit])
        np.testing.assert_array_equal(measured.targets, reference[fit] + 2)
        np.testing.assert_array_equal(measured.deployed, reference[fit] + 3)
        np.testing.assert_array_equal(measured.floating, reference[fit])

    def test_output_veto_preserves_the_approved_parent(self):
        trials = [dict(fit_rmse=a, holdout_rmse=b, workspace_bytes=32)
                  for a, b in [(1., 1.), (.8, .7), (.6, .75), (.7, .55)]]
        # The challenger beats the baseline but loses to its parent. Do not
        # pick trial 3 on holdout, even though it happens to look better.
        result = graph_matching._accept_output(trials, 2, (1, 1, None))
        self.assertEqual(result, (2, 1, "output_holdout"))

    def test_independent_output_uses_targets_and_never_fits_holdout(self):
        torch.manual_seed(402)
        net = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 2)).eval()
        mc.save_graph_checkpoint(net, self.x[:1], self.src)
        inputs = torch.randn(20, 3)
        targets = net(inputs).detach().numpy()
        signatures = []
        for offset in (0., 12.):
            # Change both the reserved input and target, preserving fit rows.
            changed = inputs.numpy().copy()
            changed[3::4] += offset
            y = targets.copy()
            y[3::4] -= offset
            np.savez(self.data, inputs=changed, task_targets=y)
            result = mc.convert_checkpoint(
                self.src, self.root / str(offset), precision="both",
                calibration_method="match", calibration_data=self.data)
            self.assertNotIn("recurrent", result)
            report = result["weight_matching"]
            stage = report["output_reconstruction"]
            self.assertTrue(stage["task_balanced"])
            self.assertEqual(stage["samples"], 15)
            self.assertEqual(report["task_metric"], "regression_rmse")
            trials = report["trials"]
            self.assertLessEqual(len(trials) - stage["first_trial"], 1)
            signatures.append([(v["model_c_sha256"], v["fit_rmse"])
                               for v in trials])
        self.assertEqual(*signatures)

    def test_output_skips_shared_weights_and_non_affine_results(self):
        shared = nn.Linear(3, 3)
        np.savez(self.data, inputs=np.tile(self.x.numpy(), (6, 1)),
                 labels=np.tile(np.arange(3), 6))
        for i, net in enumerate((nn.Sequential(shared, shared),
                                 nn.Sequential(shared, nn.Sigmoid()))):
            mc.save_graph_checkpoint(net.eval(), self.x[:1], self.src)
            result = mc.convert_checkpoint(
                self.src, self.root / f"skip{i}", precision="int8",
                calibration_method="match", calibration_data=self.data)
            report = result["weight_matching"]
            self.assertEqual(report["task_metric"], "class_error")
            self.assertNotIn("output_reconstruction", report)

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
