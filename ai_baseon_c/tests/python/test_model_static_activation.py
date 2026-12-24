"""Compile calibrated CNNs and check deployed integer arithmetic and dataset admission."""

import ctypes as ct
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from test_model_converter import ExportedModel, LIBRARY, make_cnn, make_recurrent, reference_eca_codes
from model_converter.emitter import _fold_input_zero_point, emit_model, quantize_parameters
from model_converter.graph_integer import compact_coefficients
from model_converter.schema import ConversionError, parse_spec


def reference(spec, frame, manifest):
    """Direct Python int arithmetic, scalar windows, and Python ties-even rounding."""
    qweights, _ = quantize_parameters(spec)
    feature = frame.reshape(spec.dimensions["input_channels"], -1).astype(np.int64)
    scale = np.float32(manifest["input_quantization"]["scale"])
    zp = manifest["input_quantization"]["zero_point"]
    for name, layer in manifest["activation_calibration"]["layers"].items():
        if name == "fc1":
            feature = reference_eca_codes(feature, spec, scale)
        if name == "fc1" and spec.schema == "cnn_voice_gap_v1":
            feature = np.rint(feature.mean(axis=1)).astype(np.int64)
        weights = qweights[name + "_weight_q"].astype(np.int64)
        rows = []
        for i, weight in enumerate(weights):
            a = round(float(scale * qweights[name + "_weight_scale"][i]) / layer["scale"] * 2**28)
            b = round(float(spec.arrays[name + "_bias"][i]) / layer["scale"] * 2**28)
            def requant(acc):
                raw = (int(acc) * a + b + layer["zero_point"] * 2**28) / 2**28
                return min(255, max(0, round(raw)))
            if name == "fc1":
                rows.append(requant((feature.ravel() - zp) @ weight))
            else:
                width = feature.shape[1] - weight.shape[1] + 1
                values = [requant(np.sum((feature[:, j:j + weight.shape[1]] - zp) * weight))
                          for j in range(width)]
                rows.append([max(values[j], values[j + 1]) for j in range(0, width - 1, 2)])
        feature = np.array(rows, np.int64)
        scale, zp = np.float32(layer["scale"]), layer["zero_point"]
    dots = qweights["fc2_weight_q"].astype(np.int64) @ (feature - zp)
    bias = spec.arrays["fc2_bias"]
    correction = manifest["activation_calibration"].get("classifier_bias_adjustment")
    if correction:
        bias = bias + np.asarray(correction["offsets"], np.float32)
    logits = dots.astype(np.float32) * (qweights["fc2_weight_scale"] * scale) + bias
    return feature, logits


class OfflineConstantTests(unittest.TestCase):
    def test_fold_extreme_codes_and_reject_unsafe_bias(self):
        weights = np.array([[-128, 127, -127], [127, 127, 127]], dtype=np.int8)
        rows = np.array([[8, -91], [123, 47]], dtype=np.int64)
        for zp in (0, 1, 73, 128, 254, 255):
            result = _fold_input_zero_point(rows, weights, zp)
            for codes in ([0, 0, 0], [255, 255, 255], [0, 127, 255]):
                x = np.asarray(codes, dtype=np.int64)
                expected = (weights @ (x - zp)) * rows[:, 0] + rows[:, 1]
                actual = (weights @ x) * result[:, 0] + result[:, 1]
                np.testing.assert_array_equal(expected, actual)
        rows[0, 1] = (1 << 62) - 1
        self.assertIsNone(_fold_input_zero_point(rows, weights, 1))

    def test_signed_columns_keep_extremes_and_word_order(self):
        limits = {32: (-(1 << 31), (1 << 31) - 1), 64: (-(1 << 63), (1 << 63) - 1)}
        for left in limits:
            for right in limits:
                table = np.array([limits[left], limits[right]], dtype=np.int64).T
                data, widths = compact_coefficients(table.ravel())
                self.assertEqual(widths, (left, right))
                self.assertEqual(data.nbytes, 2 * (left + right) // 8)
                if widths == (64, 64):
                    np.testing.assert_array_equal(data, table)
                    continue
                offset = 0
                for index, bits in enumerate(widths):
                    values = data[:, offset].astype(np.int64)
                    if bits == 64:
                        values = (values & 0xffffffff) + data[:, offset + 1].astype(np.int64) * 2**32
                    np.testing.assert_array_equal(values, table[:, index])
                    offset += bits // 32


class StaticActivationTests(unittest.TestCase):
    def setUp(self):
        self.root_tmp = tempfile.TemporaryDirectory(dir=LIBRARY / "tests" / "python")
        self.addCleanup(self.root_tmp.cleanup)
        self.root = Path(self.root_tmp.name)
        self.width = 65
        self.spec = parse_spec(make_cnn(self.width).state_dict(),
                               {"schema": "cnn_voice_v1", "input_length": self.width})
        self.frames = np.random.default_rng(247).integers(25, 185, (8, self.width), dtype=np.uint8)
        self.path = self.root / "training.npz"
        np.savez(self.path, inputs=self.frames, labels=np.arange(8) % 3)

    def fitted_head_fixture(self):
        from model_converter.calibration import calibrate_cnn
        from model_converter.calibration_head import make_static_head_profile
        from model_studio.analysis import load_session

        checkpoint = self.root / "model.pth"
        torch.save({"state_dict": make_cnn(self.width).state_dict(),
                    "metadata": {"schema": "cnn_voice_v1", "input_length": self.width}}, checkpoint)
        calibration_rows = np.tile(self.frames, (3, 1))
        np.savez(self.path, inputs=calibration_rows, labels=np.arange(len(calibration_rows)) % 3)
        session = load_session(checkpoint, allow_inventory=False)
        q, _ = quantize_parameters(session.spec)
        scale = np.float32(1 / 255)
        calibration, tables = calibrate_cnn(session.spec, q, self.path, 24, scale, 0, "balanced")
        # Exact multiples of power-of-two scales make the fitted-head reference independent
        # of the exporter's weight quantization implementation. Each row reaches +127.
        codes = np.array([[127, -91, 13, 4, -7], [24, 127, -99, 61, 18], [0, -5, 127, -63, 32]], np.int32)
        row_scales = np.array([1 / 128, 1 / 256, 1 / 512], np.float32)
        bias = np.array([1.25, -2.5, 3.75], np.float32)
        profile = make_static_head_profile(session.spec, session.sha256, calibration, tables, q, scale, 0,
                                           codes.astype(np.float32) * row_scales[:, None], bias)
        path = self.root / "head.json"
        path.write_text(json.dumps(profile), encoding="utf-8")
        options = dict(activation_policy="static", calibration_method="balanced",
                       calibration_data=self.path, calibration_samples=24)
        return session, path, options, codes, row_scales, bias

    @unittest.skipUnless(shutil.which("gcc"), "GCC is required for native profile checks")
    def test_static_head_profile_cli_and_studio_preserve_fp32_and_use_only_fitted_static_head(self):
        from model_converter.cli import convert_checkpoint
        from model_studio.services import export_session

        session, path, options, codes, row_scales, bias = self.fitted_head_fixture()
        original = self.root / "base"
        base = convert_checkpoint(session.source, original, precision="both", **options)
        standalone = self.root / "int8"
        command = [sys.executable, str(LIBRARY / "tools" / "convert_model.py"), str(session.source),
                   "--output-dir", str(standalone), "--precision", "int8", "--activation-policy", "static",
                   "--calibration-method", "balanced", "--calibration-samples", "24",
                   "--calibration-data", str(self.path), "--static-head-profile", str(path)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        dual = self.root / "both"
        result = export_session(session, dual, precision="both", static_head_profile=path, **options)
        self.assertEqual(base["parameter_bytes"], result["manifest"]["parameter_bytes"])
        self.assertEqual(base["workspace_members"], result["manifest"]["workspace_members"])
        grid = base["activation_calibration"]["layers"]["fc1"]
        hidden_scale, zero = np.float32(grid["scale"]), grid["zero_point"]
        libraries = []
        try:
            for folder, precision in ((original, "both"), (dual, "both"), (standalone, "int8")):
                libraries.append(ExportedModel(folder, session.spec, precision))
            baseline, both, int8 = libraries
            for frame in (self.frames[0], self.frames[3], np.zeros(self.width, np.uint8),
                          np.full(self.width, 255, np.uint8)):
                hidden, old_scores = reference(session.spec, frame, base)
                dots = codes @ (hidden.astype(np.int32) - zero)
                expected = dots.astype(np.float32) * (row_scales * hidden_scale) + bias
                self.assertFalse(np.array_equal(expected, old_scores))
                np.testing.assert_array_equal(baseline.run(frame), old_scores)
                for model in (both, int8):
                    np.testing.assert_array_equal(model.run(frame), expected)
                    np.testing.assert_array_equal(np.ctypeslib.as_array(model.workspace.fc_hidden_q), hidden)
                x = frame.astype(np.float32) / 255
                np.testing.assert_array_equal(baseline.run(x, "run_fp32"), both.run(x, "run_fp32"))
        finally:
            for library in libraries:
                library.close()
        # Re-export without a profile to the previously fitted CLI location.
        # Both default exports must contain precisely the same deployable source.
        subprocess.run(command[:-2], check=True, capture_output=True, text=True)
        pristine = self.root / "default-int8"
        convert_checkpoint(session.source, pristine, precision="int8", **options)
        for name in ("model.c", "model.h"):
            self.assertEqual((standalone / name).read_bytes(), (pristine / name).read_bytes())

    def test_static_head_profile_rejects_invalid_and_mismatched_inputs_without_publication(self):
        from model_converter.cli import convert_checkpoint
        from model_studio.services import export_session

        session, path, options, _, _, _ = self.fitted_head_fixture()
        original = json.loads(path.read_text(encoding="utf-8"))
        destination = self.root / "published"
        convert_checkpoint(session.source, destination, **options)
        saved = {p.name: p.read_bytes() for p in destination.iterdir() if p.is_file()}
        for key, value in (("format", "unknown"), ("weight", [[1.0]]), ("bias", [1, 2]),
                           ("bias", [0, True, 0.5]), ("graph_sha256", [original["graph_sha256"]]),
                           ("bias", [float("inf"), 0, 0]), ("bias", [1.e300, 0, 0]),
                           ("checkpoint_sha256", "0" * 64),
                           ("activation_sha256", "0" * 64), ("graph_sha256", "0" * 64),
                           ("input_u8_sha256", "0" * 64)):
            with self.subTest(field=key, value=value):
                path.write_text(json.dumps({**original, key: value}), encoding="utf-8")
                with self.assertRaises(ConversionError):
                    convert_checkpoint(session.source, destination, static_head_profile=path, **options)
                for name, content in saved.items():
                    self.assertEqual((destination / name).read_bytes(), content)
        valid = json.dumps(original)
        for malformed in ('{"format":"shadow",' + valid[1:], " " * 65536 + valid):
            path.write_text(malformed, encoding="utf-8")
            with self.assertRaises(ConversionError):
                export_session(session, self.root / "rejected", static_head_profile=path, **options)
            self.assertFalse((self.root / "rejected").exists())
        path.write_text(json.dumps(original), encoding="utf-8")
        for config in ({}, {"activation_policy": "static", "calibration_data": self.path},
                       {**options, "calibration_samples": 12}):
            with self.subTest(config=config), self.assertRaises(ConversionError):
                export_session(session, self.root / "rejected", static_head_profile=path, **config)
            self.assertFalse((self.root / "rejected").exists())

    def test_fitted_quantization_is_bound_even_when_original_quantizers_are_equivalent(self):
        from model_converter.calibration import calibrate_cnn
        from model_converter.calibration_head import make_static_head_profile

        spec = self.spec
        for name, value in spec.arrays.items():
            if name.endswith("_weight"):
                value.fill(0.015625)
        frames = np.tile(self.frames, (3, 1))
        np.savez(self.path, inputs=frames, labels=np.arange(len(frames)) % 3)
        q, _ = quantize_parameters(spec)
        q_mse, _ = quantize_parameters(spec, "mse")
        for key, array in q.items():
            np.testing.assert_array_equal(array, q_mse[key])
        scale = np.float32(1 / 255)
        calibration, tables = calibrate_cnn(spec, q, self.path, 24, scale, 0, "balanced")
        fitted = np.tile(np.array([127, 126.51, 65.51, -125.51, 16.51], np.float32), (3, 1))
        bias = np.zeros(3, np.float32)
        digest = "a" * 64
        arguments = (spec, digest, calibration, tables, q, scale, 0, fitted, bias)
        profile_path = self.root / "fitted.json"
        options = dict(checkpoint_sha256=digest, activation_policy="static", calibration_method="balanced",
                       calibration_data=self.path, calibration_samples=24, static_head_profile=profile_path)
        for method, expected_format in (("maxabs", "ai4c_static_head_v1"), ("mse", "ai4c_static_head_v2")):
            with self.subTest(method=method):
                profile = make_static_head_profile(*arguments, weight_scaling=method)
                self.assertEqual(profile["format"], expected_format)
                profile_path.write_text(json.dumps(profile), encoding="utf-8")
                manifest = emit_model(spec, self.root / method, weight_scaling=method, **options)
                self.assertEqual(manifest["weight_quantization_error"]["fc2_weight"]["scale_selection"], method)
                mismatched = "maxabs" if method == "mse" else "mse"
                with self.assertRaisesRegex(ConversionError, "classifier"):
                    emit_model(spec, self.root / "invalid", weight_scaling=mismatched, **options)
                self.assertFalse((self.root / "invalid").exists())

    def test_balanced_calibration_preserves_fp32_and_bounds_the_intercept(self):
        rows = np.tile(self.frames, (3, 1))
        np.savez(self.path, inputs=rows, labels=np.arange(len(rows)) % 3)
        options = dict(precision="both", activation_policy="static", calibration_data=self.path)
        static = emit_model(self.spec, self.root / "balanced", calibration_method="balanced", **options)
        emit_model(self.spec, self.root / "plain", **options)
        tuned = ExportedModel(self.root / "balanced", self.spec, "both")
        self.addCleanup(tuned.close)
        plain = ExportedModel(self.root / "plain", self.spec, "both")
        self.addCleanup(plain.close)
        correction = static["activation_calibration"]["classifier_bias_adjustment"]
        self.assertLessEqual(max(map(abs, correction["offsets"])), correction["class_balancing_bound"] + 1e-6)
        for frame in self.frames:
            _, expected = reference(self.spec, frame, static)
            np.testing.assert_array_equal(tuned.run(frame), expected)
            fp32 = frame.astype(np.float32) / 255
            np.testing.assert_array_equal(tuned.run(fp32, "run_fp32"), plain.run(fp32, "run_fp32"))
        for classes in ((3,), (True,), (0,0), (0,1,2), "0"):
            with self.subTest(classes=classes), self.assertRaises(ConversionError):
                emit_model(self.spec, self.root / "invalid_classes", calibration_method="balanced",
                           calibration_protected_classes=classes, **options)
        np.savez(self.path, inputs=rows, labels=np.zeros(len(rows), dtype=np.int32))
        with self.assertRaisesRegex(ConversionError, "every class"):
            emit_model(self.spec, self.root / "missing_class", calibration_method="balanced", **options)

    def test_margin_protection_uses_teacher_correct_rows_and_one_group_offset(self):
        from model_converter.calibration import _recall_guard
        labels = np.repeat(np.arange(3), 5)
        teacher = np.eye(3)[labels].astype(np.float32) * 4
        student = teacher + np.array([0, -0.5, -1.0], np.float32)
        guard = _recall_guard(teacher, student, labels, [1, 2])
        self.assertEqual(guard["per_class_margin_shortfall"], [0.5, 1.0])
        self.assertEqual(guard["common_positive_offset"], 1.0)
        teacher[labels == 1, 0] = 9
        with self.assertRaisesRegex(ConversionError, "correctly predicted"):
            _recall_guard(teacher, student, labels, [1, 2])

    def test_balanced_sampling_reads_all_label_groups_in_npz_and_manifest(self):
        from model_converter.calibration import _read_frames
        frames = np.tile(self.frames, (3,1))
        labels = np.repeat(np.arange(3), 8)
        np.savez(self.path, inputs=frames, labels=labels)
        csv_path = self.root / "manifest.csv"
        entries = ["feat_bin,label_id,frames"]
        for cls in range(3):
            path = self.root / f"block-{cls}.bin"
            path.write_bytes(frames[labels == cls].tobytes())
            entries.append(f"{path.name},{cls},8")
        csv_path.write_text("\n".join(entries), encoding="utf-8")
        for path in (self.path, csv_path):
            values, chosen, _ = _read_frames(path, self.spec, 12, balanced=True)
            np.testing.assert_array_equal(np.bincount(chosen), [4,4,4])
            expected = frames[np.concatenate([np.array([0,2,4,7]) + i*8 for i in range(3)])]
            np.testing.assert_array_equal(values.reshape(12,-1), expected)

    def test_protected_calibration_teacher_matches_compiled_dynamic_c(self):
        from model_converter.calibration import _dynamic_teacher
        q, _ = quantize_parameters(self.spec)
        directory = self.root / "teacher"
        emit_model(self.spec, directory, input_zero_point=79)
        model = ExportedModel(directory, self.spec, "int8")
        self.addCleanup(model.close)
        for frame in (*self.frames, np.zeros(self.width, np.uint8), np.full(self.width, 255, np.uint8)):
            logits = _dynamic_teacher(frame.reshape(1, -1), self.spec, q, np.float32(1/255), 79)
            np.testing.assert_array_equal(logits, model.run(frame))

    @unittest.skipUnless(shutil.which("gcc"), "GCC is needed for the native oracle")
    def test_q28_matches_independent_oracle_including_out_of_distribution_and_copy(self):
        for precision, policy in (("int8", "none"), ("both", "copy"), ("int8", "packed")):
            directory = self.root / (precision + "_" + policy)
            manifest = emit_model(self.spec, directory, precision=precision, activation_policy="static",
                                  calibration_data=self.path, calibration_samples=7, cache_policy=policy,
                                  input_zero_point=81)
            self.assertEqual(manifest["activation_calibration"]["label_counts"], [3, 2, 2])
            self.assertEqual(manifest["activation_calibration"]["layers"]["conv0"]
                             ["folded_input_zero_point"], 81)
            model = ExportedModel(directory, self.spec, precision, cache_policy=policy)
            try:
                for frame in [*self.frames, np.zeros(self.width, np.uint8),
                              np.full(self.width, 255, np.uint8)]:
                    hidden, logits = reference(self.spec, frame, manifest)
                    np.testing.assert_array_equal(model.run(frame), logits)
                    np.testing.assert_array_equal(hidden, np.ctypeslib.as_array(model.workspace.fc_hidden_q))
                    floats = (frame.astype(np.float32) - 81) * np.float32(1/255)
                    np.testing.assert_array_equal(model.run(floats, "run_quantized"), logits)
                self.assertFalse(hasattr(model.workspace, "accumulators"))
                self.assertFalse(hasattr(model.workspace, "fc_hidden"))
                class Coef(ct.Structure):
                    _fields_ = [("multiplier", ct.c_int64), ("bias", ct.c_int64)]
                dense = model.library.linear_int8_q28
                dense.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_void_p,
                                  ct.c_uint32, ct.c_void_p]
                inp, weight, result = ct.c_uint8(5), ct.c_int8(1), ct.c_uint8(88)
                for coefficient, expected in ((Coef(1 << 27, 0), 2), (Coef(1 << 27, 1 << 28), 4),
                                              (Coef(0, -1), 0), (Coef(0, 300 << 28), 255)):
                    self.assertEqual(dense(ct.byref(inp), 1, ct.byref(weight), ct.byref(coefficient),
                                           1, ct.byref(result)), 0)
                    self.assertEqual(result.value, expected)
                self.assertNotEqual(dense(ct.byref(inp), 1, ct.byref(weight), ct.byref(Coef(2**62, 0)),
                                          1, ct.byref(result)), 0)
                self.assertEqual(result.value, 255)
                if policy == "packed":
                    self.check_packed_kernel(model.library)
            finally:
                model.close()

    def check_packed_kernel(self, library):
        # Call the packed kernel directly on the host, including its odd row/width tails.
        ptr = ct.c_void_p
        class Quant(ct.Structure):
            _fields_ = [("scale", ct.c_float), ("zp", ct.c_int)]
        class Feature(ct.Structure):
            _fields_ = [("h", ct.c_uint32), ("w", ct.c_uint32), ("c", ct.c_uint32), ("data", ptr)]
        class Filter(ct.Structure):
            _fields_ = Feature._fields_[:3] + [("n", ct.c_uint32), ("data", ptr), ("scale", ptr), ("bias", ptr)]
        class Config(ct.Structure):
            _fields_ = [("stride", ct.c_uint32), ("pad", ct.c_uint32), ("filter", ptr),
                        ("input", Quant), ("dynamic", ct.c_int), ("output", ptr)]
        class Params(ct.Structure):
            _fields_ = [("coeffs", ptr), ("rows", ct.c_size_t), ("packed", ptr), ("bytes", ct.c_size_t)]
        rng = np.random.default_rng(12345)
        frame = rng.integers(0, 256, (2, 21), np.uint8)
        weights = rng.integers(-128, 128, (3, 2, 5), np.int8)
        coeffs = np.array([[1 << 19, 127 << 28]] * 3, np.int64)
        packed = np.zeros((3, 12), np.int16)
        result = np.full((3, 8), 77, np.uint8)
        tensor = Feature(1, 21, 2, frame.ctypes.data)
        output = Feature(0, 0, 0, result.ctypes.data)
        filt = Filter(1, 5, 2, 3, weights.ctypes.data, None, None)
        out_q = Quant(1., 0)
        config = Config(1, 0, ct.addressof(filt), Quant(1., 23), 0, ct.addressof(out_q))
        params = Params(coeffs.ctypes.data, 3, packed.ctypes.data, packed.nbytes)
        pack = library.conv2d_int8_pack_weights
        pack.argtypes = [ptr, ptr, ct.c_size_t]
        self.assertEqual(pack(ct.byref(filt), packed.ctypes.data, packed.nbytes), 0)
        run = library.conv2d_int8_maxpool2_run_static
        run.argtypes = [ptr, ptr, ptr, ct.c_size_t, ptr]
        def compute(size):
            return run(ct.byref(tensor), ct.byref(config), ct.byref(output), size, ct.byref(params))
        self.assertNotEqual(compute(result.size - 1), 0)
        self.assertTrue(np.all(result == 77))
        self.assertEqual(compute(result.size), 0)
        expected = []
        for row in weights:
            sums = [np.sum((frame[:, j:j+5].astype(np.int32) - 23) * row) for j in range(17)]
            expected.append([np.clip(round(max(sums[j:j+2]) / 512 + 127), 0, 255)
                             for j in range(0, 16, 2)])
        np.testing.assert_array_equal(expected, result)
        packed[0, 0] = 130
        self.assertNotEqual(compute(result.size), 0)

    def test_valid_formats_and_explicit_training_input(self):
        expected = emit_model(self.spec, self.root / "npz", activation_policy="static",
                              calibration_data=self.path)["activation_calibration"]
        floats = self.root / "training.npy"
        np.save(floats, self.frames.astype(np.float32) * np.float32(1/255))
        (self.root / "frames.bin").write_bytes(self.frames.tobytes())
        manifest = self.root / "manifest.csv"
        manifest.write_text("feat_bin,label_id,frames\nframes.bin,1,8\n", encoding="utf-8")
        for path in (floats, manifest):
            calibrated = emit_model(self.spec, self.root / path.stem, activation_policy="static",
                                    calibration_data=path)["activation_calibration"]
            self.assertEqual(calibrated["input_u8_sha256"], expected["input_u8_sha256"])
            self.assertEqual(calibrated["layers"], expected["layers"])
        bad = self.root / "invalid"
        for options in ({"calibration_data": self.path}, {"activation_policy": "unknown"},
                        {"activation_policy": "static"}, {"activation_policy": "static", "precision": "fp32"},
                        {"activation_policy": "static", "calibration_data": self.path, "calibration_samples": 0}):
            with self.subTest(options=options), self.assertRaises(ConversionError):
                emit_model(self.spec, bad, **options)
        for inputs in (np.full((1, self.width), np.nan), np.ones((1, self.width - 1)),
                       np.full((1, self.width), 1e20), np.empty((0, self.width), np.uint8)):
            np.save(floats, inputs)
            with self.assertRaises(ConversionError):
                emit_model(self.spec, bad, activation_policy="static", calibration_data=floats)
        for kind, schema in (("rnn", "rnn_tanh_v1"), ("lstm", "lstm_ifgo_v1")):
            spec = parse_spec(make_recurrent(kind)[0], {"schema": schema, "seq_length": 2})
            with self.assertRaisesRegex(ConversionError, "CNN"):
                emit_model(spec, bad, activation_policy="static", calibration_data=self.path)
        self.assertFalse(bad.exists())
        np.save(floats, np.zeros((1, self.width), np.uint8))
        warning = emit_model(self.spec, self.root / "constant", activation_policy="static",
                             calibration_data=floats)["activation_calibration"]["warnings"]
        self.assertTrue(any("same uint8" in entry for entry in warning))

    def test_cortex_m4_static_packed_instructions(self):
        self.check_cortex_m4_static(self.spec, "packed")

    def test_cortex_m4_static_windows_with_odd_tails_and_fallback(self):
        # The first convolution has 5 weights/row, 5 outputs and an odd width.
        # The last has 3 output channels and must go through the generic fallback.
        spec = parse_spec(make_cnn(self.width, (5, 5, 3)).state_dict(),
                          {"schema": "cnn_voice_v1", "input_length": self.width})
        self.check_cortex_m4_static(spec, "none")

    def check_cortex_m4_static(self, spec, cache_policy):
        arm = os.environ.get("ARM_NONE_EABI_GCC") or shutil.which("arm-none-eabi-gcc")
        if not arm:
            self.skipTest("Set ARM_NONE_EABI_GCC to run the optional Cortex-M4 instruction test")
        try:
            import unicorn
            from unicorn import arm_const as regs
        except ImportError:
            self.skipTest("Unicorn 2 is required for the optional instruction test")
        target = self.root / "m4"
        manifest = emit_model(spec, target, precision="int8", activation_policy="static",
                              calibration_data=self.path, cache_policy=cache_policy, input_zero_point=81)
        frames = [*self.frames, np.zeros(self.width, np.uint8), np.full(self.width, 255, np.uint8)]
        expected = [reference(spec, row, manifest)[1].view(np.uint32) for row in frames]
        def array(values):
            return ",\n".join("{" + ",".join(str(int(n)) + "u" for n in row) + "}" for row in values)
        harness = target / "check.c"
        harness.write_text(f'''#include "model.h"
#include <string.h>
static ai_model_workspace_t workspace;
static const uint8_t input[][{self.width}] = {{{array(frames)}}};
static const uint32_t expected[][3] = {{{array(expected)}}};
int main(void) {{
    float logits[3];
    if (ai_model_init(&workspace, sizeof(workspace))) return 1;
    for (unsigned i = 0; i < {len(frames)}; ++i) {{
        if (ai_model_run_int8(input[i], {self.width}, logits, 3, &workspace)) return 2;
        if (memcmp(logits, expected[i], sizeof(logits))) return 3;
    }}
    return 0;
}}
''', encoding="utf-8")
        elf, binary = target / "check.elf", target / "check.bin"
        subprocess.run([arm, "-g", "-std=c99", "-O3", "-ffp-contract=off", "-mthumb", "-mcpu=cortex-m4",
                        "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-ffunction-sections", "-fdata-sections",
                        "-nostartfiles", "--specs=nosys.specs", "-Wl,--gc-sections,-e,main,-Ttext=0x10000",
                        "-I" + str(LIBRARY / "include"), str(target / "model.c"), str(harness),
                        str(LIBRARY / "src/cnn.c"), "-lm", "-o", str(elf)], check=True, capture_output=True)
        compiler = Path(arm)
        def binutil(name):
            return str(compiler.with_name("arm-none-eabi-" + name + compiler.suffix))
        subprocess.run([binutil("objcopy"), "-O", "binary", str(elf), str(binary)], check=True)
        asm = subprocess.check_output([binutil("objdump"), "-d", str(elf)], text=True)
        entry = int(re.search(r"^([\da-f]+) <main>:", asm, re.M)[1], 16)
        smlad = {int(address, 16) for address in re.findall(r"^\s*([\da-f]+):.*\bsmlad\b", asm, re.M)}
        self.assertTrue(smlad)
        if cache_policy == "none":
            # GCC may inline the specialization. Debug locations distinguish its
            # multiply-accumulates from unrelated generic/dense kernels in this ELF.
            locations = subprocess.check_output([binutil("addr2line"), "-a", "-f", "-i", "-e", str(elf),
                                                 *(hex(address) for address in sorted(smlad))], text=True)
            smlad = {int(address, 16) for address, trace in re.findall(
                r"^0x([\da-f]+)\r?\n(.*?)(?=^0x[\da-f]+\r?$|\Z)", locations, re.M | re.S)
                if "nn_conv_patch_compute" in trace}
            self.assertTrue(smlad, "The uncached static two-window kernel must contain SMLAD")
        engine = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_THUMB | unicorn.UC_MODE_MCLASS)
        engine.ctl_set_cpu_model(regs.UC_CPU_ARM_CORTEX_M4)
        engine.mem_map(0x10000, 0x100000)
        engine.mem_write(0x10000, binary.read_bytes())
        engine.reg_write(regs.UC_ARM_REG_C1_C0_2, 0xF << 20)
        engine.reg_write(regs.UC_ARM_REG_FPEXC, 1 << 30)
        engine.reg_write(regs.UC_ARM_REG_SP, 0x10F000)
        sentinel = 0x10FFE0
        engine.reg_write(regs.UC_ARM_REG_LR, sentinel | 1)
        executed = set()
        def visit(uc, address, size, data):
            executed.add(address)
        for address in smlad:
            engine.hook_add(unicorn.UC_HOOK_CODE, visit, begin=address, end=address)
        engine.emu_start(entry | 1, sentinel, count=50000000)
        self.assertEqual(engine.reg_read(regs.UC_ARM_REG_PC), sentinel)
        self.assertEqual(engine.reg_read(regs.UC_ARM_REG_R0), 0)
        self.assertTrue(executed)


if __name__ == "__main__":
    unittest.main()
