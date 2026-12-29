"""Verify offline workspace plans, fixed scales and transactional deployment limits."""

import ctypes as ct
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from test_model_converter import ExportedModel, TEST_BUILD_DIR
from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.budget import aligned_workspace
from model_converter.device import DeviceBudget
from model_converter.graph_memory import ArenaTrace, Scratch, place_scratch
from model_studio.analysis import analyze_session, load_session
from model_studio.services import export_session


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "train.npy"
        self.file = self.root / "model.pth"
        self.package = self.root / "package"
        torch.manual_seed(450)

    def capture(self, model, example):
        save_graph_checkpoint(model.eval(), example, self.file)
        return load_session(self.file)

    def native(self, folder, session, precision="int8", opt="-O3"):
        native = ExportedModel(folder, session.spec, precision, (opt,))
        self.addCleanup(native.close)
        return native

    def test_dynamic_specialization_respects_target_and_resources(self) -> None:
        """Keep dynamic quantization and arena placement identical across ISA choices."""
        torch.manual_seed(941)
        model = nn.Sequential(
            nn.Conv2d(3, 19, 3, stride=2, padding=1), nn.Hardswish(),
            nn.Conv2d(19, 19, 5, groups=19, padding=2), nn.ReLU(),
            nn.Conv2d(19, 23, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(23, 5),
        )
        session = self.capture(model, torch.randn(1, 3, 33, 27))
        settings = dict(precision="int8", q28=True, input_zero_point=113)
        info = convert_checkpoint(self.file, self.package, **settings)
        paths = info["dynamic_neon"]["candidates"]
        self.assertEqual(paths, {"spatial": [0, 2], "pointwise": [4], "hswish": [0]})

        for key, policy in (
            ("portable", {"runtime_target": "portable"}),
            ("m7", {"runtime_target": "cortex-m7"}),
            ("size", {"optimize": "flash"}),
            ("budget", {"flash_budget_bytes": 1000000}),
            ("stack", {"device": DeviceBudget(device_ram_bytes=65536, stack_bytes=512)}),
        ):
            with self.subTest(profile=key):
                limited = convert_checkpoint(self.file, self.root / key, **settings, **policy)
                self.assertNotIn("dynamic_neon", limited)
                self.assertEqual(limited["parameter_bytes"], info["parameter_bytes"])

        for target in ("cortex-a35", "cortex-a53"):
            arm = convert_checkpoint(self.file, self.root / target, runtime_target=target,
                                     **settings)
            self.assertEqual(arm["dynamic_neon"], info["dynamic_neon"])
            self.assertEqual(arm["workspace_members"], info["workspace_members"])

        auto = self.native(self.package, session)
        portable = self.native(self.root / "portable", session)
        for code in (0, 1, 112, 113, 114, 254, 255):
            frame = np.full(3 * 33 * 27, code, dtype=np.uint8)
            self.assertEqual(auto.run(frame).tobytes(), portable.run(frame).tobytes())

    def test_borrow_respects_aliases_wide_writes_and_inclusive_last_use(self) -> None:
        """A temporary row must fit a verified hole without moving a single tensor."""
        trace = ArenaTrace(
            aliases={0: 0, 1: 0, 2: 2}, ends={0: 1, 1: 2, 2: 3},
            counts={0: 2, 1: 2, 2: 2}, writes={2: 4},
            requests=[Scratch("codes", 1, 2, 8)], scratch={1: 6},
        )
        offsets = {0: 0, 1: 0, 2: 2}
        request = Scratch("transpose", 2, 2, 5, optional=True)
        self.assertEqual(trace.borrow(offsets, 9, [request]), {})
        self.assertEqual(trace.borrow(offsets, 10, [request]), {2: 8})
        self.assertEqual(trace.scratch, {1: 6})
        with self.assertRaises(ConversionError):
            trace.borrow(offsets, 10, [request, request])

    def test_micro_planes_and_seven_tap_tiles_are_shape_driven(self):
        """No checkpoint names or architecture templates enter the site decision."""
        model = nn.Sequential(
            nn.Conv2d(19, 32, 1), nn.ReLU6(), nn.Conv2d(32, 32, 7, padding=3, groups=32),
            nn.ReLU(), nn.Conv2d(32, 16, 1), nn.Flatten(), nn.Linear(144, 7),
        )
        self.capture(model, torch.randn(1, 19, 3, 3))
        settings = dict(precision="int8", q28=True)
        info = convert_checkpoint(self.file, self.package, **settings)
        candidates = info["dynamic_neon"]["candidates"]
        self.assertEqual(candidates["fringe"], [2])
        self.assertIn(0, candidates["micro"])
        limited = convert_checkpoint(self.file, self.root / "portable", runtime_target="portable",
                                     **settings)
        self.assertNotIn("dynamic_neon", limited)
        self.assertEqual(info["arena"], limited["arena"])

    def test_m7_projection_uses_only_verified_holes_and_respects_device_limits(self) -> None:
        """An eligible panel needs a free range and a compatible target."""
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(), nn.MaxPool2d(4),
            nn.Conv2d(16, 96, 1), nn.ReLU(), nn.Conv2d(96, 96, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 7),
        )
        self.capture(model, torch.randn(1, 3, 64, 64))
        settings = {"precision": "int8", "q28": True}
        auto = convert_checkpoint(self.file, self.package, **settings)
        slots = auto["dynamic_m7"]["transpose_offsets_bytes"]
        self.assertEqual(set(slots), {"3", "5"})
        for index, channels in (("3", 16), ("5", 96)):
            self.assertEqual(slots[index] % 4, 0)
            self.assertLessEqual(slots[index] + 64 * channels, auto["workspace_bytes_lower_bound"])

        for label, options in (
            ("m4", {"runtime_target": "cortex-m4"}),
            ("scalar", {"runtime_target": "portable"}),
            ("limited", {"device": DeviceBudget(device_ram_bytes=131072, stack_bytes=2048)}),
            ("flash", {"flash_budget_bytes": 100000}),
        ):
            with self.subTest(profile=label):
                other = convert_checkpoint(self.file, self.root / label, **settings, **options)
                self.assertNotIn("dynamic_m7", other)
                self.assertEqual(auto["workspace_members"], other["workspace_members"])
                self.assertEqual(auto["parameter_bytes"], other["parameter_bytes"])

    def test_dynamic_quad_is_optional_and_keeps_the_memory_plan(self) -> None:
        """Only even, ungrouped inputs can share four accumulator planes."""
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 21, 1), nn.Hardswish(),
            nn.Conv2d(21, 21, 3, padding=1, groups=21), nn.ReLU(),
            nn.Conv2d(21, 32, 1), nn.ReLU(),
            nn.Conv2d(32, 16, 1, groups=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 7),
        )
        self.capture(model, torch.randn(1, 3, 13, 21))
        settings = dict(precision="int8", activation_policy="dynamic", q28=True)
        arm = convert_checkpoint(self.file, self.package, runtime_target="cortex-a35", **settings)
        candidates = arm["dynamic_neon"]["candidates"]
        self.assertEqual(candidates["quad"], [2])
        self.assertNotIn("residual", candidates)
        name = arm["nodes"][2]["name"]
        groups = arm["dynamic_pointwise"]["planned_groups"]
        self.assertEqual(groups["a64"][name], {"4": 3, "3": 1, "2": 1, "1": 4})
        self.assertEqual(groups["m7"], {})
        panel = arm["dynamic_neon"]["quad_panel_bytes"][name]
        self.assertEqual(panel, 4 * 4 * 13 * 21)
        self.assertFalse(arm["dynamic_neon"]["input_reuse"]["candidates"])
        self.assertLessEqual(panel, arm["q28"]["dynamic_buffers"][name]["peak_write_bytes"])
        self.assertIn("#define GRAPH_DYNAMIC_QUAD 1", (self.package / "model.c").read_text("utf8"))

        for target in ("portable", "cortex-m7"):
            with self.subTest(target=target):
                folder = self.root / target
                other = convert_checkpoint(self.file, folder, runtime_target=target, **settings)
                self.assertNotIn("static void graph_neon_project(", (folder / "model.c").read_text("utf8"))
                for key in ("parameter_bytes", "workspace_members", "q28"):
                    self.assertEqual(arm[key], other[key])

    def test_neon_input_panel_lifetime(self) -> None:
        """A four-row projection must stop before touching the borrowed input."""
        for terms, outputs, groups in ((16, 31, 0), (16, 32, 1), (16, 36, 2), (18, 40, 0)):
            with self.subTest(terms=terms, outputs=outputs):
                model = nn.Sequential(
                    nn.Conv2d(3, terms, 3, padding=1), nn.ReLU(),
                    nn.Conv2d(terms, outputs, 1), nn.Hardswish(),
                    nn.Conv2d(outputs, outputs, 3, padding=1, groups=outputs), nn.ReLU(),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(outputs, 7),
                )
                self.capture(model, torch.randn(1, 3, 13, 21))
                meta = convert_checkpoint(
                    self.file, self.package, runtime_target="cortex-a35", precision="int8",
                    activation_policy="dynamic", q28=True,
                )
                reuse = meta["dynamic_neon"]["input_reuse"]
                self.assertFalse(reuse["enabled_by_default"])
                panels = reuse["candidates"]
                if not groups:
                    self.assertFalse(panels)
                    continue

                item = panels[meta["nodes"][2]["name"]]
                self.assertEqual(item["owner"], "projection")
                self.assertEqual(item["four_row_groups"], groups)
                plane = 13 * 21
                offset = item["offset_in_output_bytes"]
                self.assertEqual(offset, ((groups - 1) * 4 + 16) * plane)
                self.assertEqual(item["packed_bytes"], terms * (plane // 16 * 16))
                self.assertLessEqual(offset + item["packed_bytes"], outputs * plane)

    def test_partial_panel_on_shared_projection(self) -> None:
        """Test the spatial threshold on an unrelated graph with two candidate projections."""
        model = nn.Sequential(
            nn.Conv2d(3, 128, 1), nn.ReLU(), nn.Conv2d(128, 1024, 1), nn.ReLU(),
            nn.Conv2d(1024, 96, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(96, 6),
        )
        for height, width, deferred in ((7, 7, True), (7, 9, True), (5, 13, False)):
            self.capture(model, torch.ones(1, 3, height, width))
            meta = convert_checkpoint(self.file, self.package, precision="int8", q28=True,
                                      optimize="manual")
            reuse = meta["dynamic_neon"]["input_reuse"]
            self.assertGreater(reuse["repeated_interleave_bytes"], reuse["threshold_bytes"])
            self.assertEqual(reuse["prefer_planar"], deferred)
            self.assertEqual(reuse["enabled_by_default"], not deferred)
            self.assertEqual(meta["backend_schedule"]["measured_arm"], "compare-kernels")
            code = (self.package / "model.c").read_text("utf8")
            self.assertEqual("#define GRAPH_INPUT_REUSE_TRIAL 1" in code, deferred)

    def test_neon_large_shared_scale_uses_the_unwritten_sum_planes(self) -> None:
        """A shared step keeps a full INT32 plane for every completed output."""
        model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 224, 1), nn.Hardswish(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(224, 7),
        )
        self.capture(model, torch.randn(1, 3, 30, 30))
        meta = convert_checkpoint(
            self.file, self.package, runtime_target="cortex-a35", precision="int8", q28=True,
        )
        reuse = meta["dynamic_neon"]["input_reuse"]
        panel = reuse["candidates"][meta["nodes"][2]["name"]]
        groups = (224 - 32 // 4) // 4
        self.assertEqual(panel["four_row_groups"], groups)
        self.assertEqual(panel["offset_in_output_bytes"], groups * 16 * 900)
        self.assertEqual(reuse["repeated_interleave_bytes"], (groups - 1) * 32 * 896)
        self.assertTrue(reuse["enabled_by_default"])
        self.assertIn("#define GRAPH_INPUT_REUSE 1", (self.package / "model.c").read_text("utf8"))

    def test_dynamic_pair_requires_eligible_work_and_a_compatible_budget(self) -> None:
        """The largest retained projection controls the cost of adding a second kernel."""
        model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3),
        )
        settings = dict(precision="int8", activation_policy="dynamic", q28=True)
        self.capture(model, torch.randn(1, 3, 15, 16))
        small = convert_checkpoint(self.file, self.package, runtime_target="cortex-m7", **settings)
        self.assertNotIn("dynamic_pointwise", small)

        self.capture(model, torch.randn(1, 3, 16, 16))
        for target, policy, enabled in (
            ("cortex-m7", {}, True),
            ("auto", {}, True),
            ("cortex-m4", {}, False),
            ("portable", {}, False),
            ("auto", {"optimize": "ram"}, False),
            ("auto", {"flash_budget_bytes": 1000000}, False),
            ("auto", {"device": DeviceBudget(device_ram_bytes=262144, stack_bytes=2048)}, False),
            ("auto", {"optimize": "speed", "flash_budget_bytes": 1000000,
                      "device": DeviceBudget(device_ram_bytes=262144, stack_bytes=8192)}, True),
            ("auto", {"optimize": "speed",
                      "device": DeviceBudget(device_ram_bytes=262144, stack_bytes=8191)}, False),
            ("auto", {"optimize": "speed", "device": DeviceBudget(device_flash_bytes=1000000)}, False),
            ("portable", {"optimize": "speed", "flash_budget_bytes": 1000000}, False),
        ):
            with self.subTest(target=target, policy=policy):
                dest = self.root / target
                info = convert_checkpoint(self.file, dest, runtime_target=target, **settings, **policy)
                code = (dest / "model.c").read_text("utf8")
                self.assertEqual("graph_dsp_project_pair(graph_panel_t" in code, enabled)
                if enabled:
                    meta = info["dynamic_pointwise"]
                    self.assertEqual(meta["m7_pair"], [2])
                    self.assertEqual(meta["workspace_extra_bytes"], 0)
                    counts = meta["planned_groups"]["m7"][info["nodes"][2]["name"]]
                    self.assertEqual(sum(int(k) * n for k, n in counts.items()), 64)
                    self.assertIn("2", counts)
                else:
                    self.assertNotIn("dynamic_pointwise", info)

    def test_dynamic_output_panel_stops_before_unwritten_bytes_are_consumed(self) -> None:
        """The last legal pair can end at the transpose, never inside it."""
        settings = dict(precision="int8", activation_policy="dynamic", q28=True)
        for inputs, outputs, side, expected in (
            (32, 48, 19, 10), (32, 49, 19, 10), (32, 50, 19, 12),
            (32, 47, 19, 0), (34, 50, 19, 0), (32, 64, 16, 0),
        ):
            with self.subTest(inputs=inputs, outputs=outputs, side=side):
                model = nn.Sequential(
                    nn.Conv2d(3, inputs, 3, padding=1), nn.ReLU(),
                    nn.Conv2d(inputs, outputs, 1), nn.Hardswish(),
                    nn.Conv2d(outputs, outputs, 3, padding=1, groups=outputs), nn.ReLU(),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(outputs, 3),
                )
                self.capture(model, torch.randn(1, 3, side, side))
                arm = convert_checkpoint(self.file, self.package, runtime_target="cortex-m7", **settings)
                ref = convert_checkpoint(self.file, self.root / "ref", runtime_target="portable", **settings)
                self.assertEqual(arm["workspace_members"], ref["workspace_members"])
                self.assertEqual(arm["q28"]["dynamic_buffers"], ref["q28"]["dynamic_buffers"])
                panels = arm["dynamic_pointwise"]["m7_output_panels"]
                code = (self.package / "model.c").read_text("utf8")
                self.assertEqual("#define GRAPH_M7_OUTPUT_PANEL 1" in code, bool(expected))
                if not expected:
                    self.assertEqual(panels, {})
                    continue

                entry = panels[arm["nodes"][2]["name"]]
                area = side * side
                self.assertEqual(entry["paired_channels"], expected)
                self.assertEqual(entry["transpose_bytes"], inputs * area)
                start = entry["offset_in_output_bytes"]
                self.assertEqual(start + entry["transpose_bytes"], outputs * area)
                self.assertLessEqual((expected - 2 + 8) * area, start)
                self.assertGreater((expected + 8) * area, start)

    def test_static_arm_sites_use_encoded_planes_and_honor_constraints(self):
        """A nonzero external zero point must not leak into signed convolution taps."""
        samples = np.random.default_rng(18).normal(size=(6, 3, 8, 8)).astype(np.float32)
        model = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 5, padding=2, groups=8), nn.ReLU(),
            nn.Conv2d(8, 12, 1), nn.ReLU(), nn.Flatten(), nn.Linear(12 * 64, 5),
        )
        session = self.capture(model, torch.from_numpy(samples[:1]))
        np.save(self.data, samples)
        opts = dict(precision="int8", q28=True, activation_policy="static",
                    calibration_data=self.data, input_zero_point=73, input_scale=1 / 64)
        info = convert_checkpoint(self.file, self.package, **opts)
        self.assertEqual(info["arm_convolutions"]["candidates"],
                         {"0": "patch", "2": "rows", "4": "panel"})
        source = (self.package / "model.c").read_text(encoding="utf-8")
        self.assertIn("#define GRAPH_PATCH_TAPS 27", source)
        self.assertIn("#define GRAPH_RING_PITCH5 32", source)
        self.assertIn("#define GRAPH_RING_BYTES 160", source)
        self.assertIn("GRAPH_LAYER_AUTO(2)", source)
        for key, policy in (
            ("portable", {"runtime_target": "portable"}),
            ("size", {"optimize": "flash"}),
            ("stack", {"device": DeviceBudget(device_ram_bytes=65536, stack_bytes=512)}),
            ("m4", {"runtime_target": "cortex-m4-no-dsp"}),
        ):
            with self.subTest(key=key):
                result = convert_checkpoint(self.file, self.root / key, **opts, **policy)
                self.assertNotIn("arm_convolutions", result)
                self.assertEqual(result["parameter_bytes"], info["parameter_bytes"])

        native = self.native(self.package, session)
        portable = self.native(self.root / "portable", session)
        zero_path = self.root / "zero"
        convert_checkpoint(self.file, zero_path, **{**opts, "input_zero_point": 0})
        zero = self.native(zero_path, session)
        for value in range(256):
            frame = np.full(samples[0].size, value, dtype=np.uint8)
            decoded = frame.astype(np.float32) / 64
            result = native.run(frame, "run_int8")
            np.testing.assert_array_equal(result, portable.run(frame, "run_int8"))
            np.testing.assert_array_equal(result, native.run(decoded - 73 / 64, "run_quantized"))
            np.testing.assert_array_equal(zero.run(frame, "run_int8"), zero.run(decoded, "run_quantized"))

        # Shift the interface bytes, keeping the decoded pixels and padded edges identical.
        pixels = np.arange(samples[0].size, dtype=np.uint8) % 183
        np.testing.assert_array_equal(zero.run(pixels, "run_int8"),
                                      native.run(pixels + 73, "run_int8"))

    def test_static_channel_gate_uses_only_complete_planes(self):
        """An odd seven-column tail must not read the next channel or change the layout."""
        class Gate(nn.Module):
            def __init__(self, reverse):
                super().__init__()
                self.reverse = reverse
                self.features = nn.Conv2d(3, 8, 1)
                self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(8, 8, 1),
                                          nn.Hardsigmoid())
                self.project = nn.Conv2d(8, 4, 1)

            def forward(self, x):
                y = self.features(x)
                g = self.gate(y)
                return self.project(y * g if self.reverse else g * y)

        samples = torch.randn(4, 3, 7, 7)
        np.save(self.data, samples.numpy())
        opts = dict(precision="int8", activation_policy="static", q28=True,
                    calibration_data=self.data)
        for reverse in (False, True):
            session = self.capture(Gate(reverse), samples[:1])
            path = self.root / f"gate-{reverse}"
            plain = self.root / f"plain-{reverse}"
            info = convert_checkpoint(self.file, path, **opts)
            portable = convert_checkpoint(self.file, plain, runtime_target="portable", **opts)
            gates = info["arm_channel_gates"]["broadcast_input"]
            self.assertEqual(len(gates), 1)
            index, source = next(iter(gates.items()))
            self.assertEqual(info["nodes"][int(index)]["op"], "mul")
            self.assertEqual(info["nodes"][source]["shape"], [1, 8, 1, 1])
            self.assertNotIn("arm_channel_gates", portable)
            self.assertEqual(portable["channel_gates"]["broadcast_input"], gates)
            self.assertIn("graph_channel_gate(&gate", (path / "model.c").read_text("utf-8"))
            self.assertIn("graph_channel_gate(&gate", (plain / "model.c").read_text("utf-8"))
            a = self.native(path, session, opt="-DNN_GRAPH_SPECIALIZE=0")
            b = self.native(plain, session)
            for frame in samples.numpy():
                np.testing.assert_array_equal(a.run(frame, "run_quantized"),
                                              b.run(frame, "run_quantized"))

    def test_portable_window_edges(self):
        """Compare C99 column blocks and size builds against the original traversal."""
        for width, kernel, step, dilation, groups in (
            (4, 3, 1, 1, 1), (7, 5, 2, 1, 4), (9, 5, 2, 1, 2),
            (13, 3, 1, 2, 4), (17, 3, 3, 1, 1), (3, 1, 1, 1, 2),
        ):
            with self.subTest(width=width, kernel=kernel, step=step):
                samples = torch.randn(4, 4, 5, width)
                model = nn.Sequential(
                    nn.Conv2d(4, 8, kernel, stride=step, padding=dilation * (kernel // 2),
                              dilation=dilation, groups=groups),
                    nn.Hardswish(), nn.Conv2d(8, 3, 1),
                )
                session = self.capture(model, samples[:1])
                np.save(self.data, samples.numpy())
                paths = []
                for mode, flag in (("reference", "-DNN_GRAPH_USE_Q28_TILES=0"),
                                   ("speed", "-O3"), ("size", "-Os")):
                    dest = self.root / f"{mode}-{width}"
                    convert_checkpoint(self.file, dest, precision="int8", q28=True,
                                       runtime_target="portable", calibration_data=self.data,
                                       activation_policy="static", input_zero_point=137)
                    paths.append(self.native(dest, session, opt=flag))
                ramp = np.arange(samples[0].numel(), dtype=np.uint8)
                for frame in (ramp, 255 - ramp, np.full_like(ramp, 0), np.full_like(ramp, 255)):
                    expected = paths[0].run(frame, "run_int8").tobytes()
                    for candidate in paths[1:]:
                        self.assertEqual(candidate.run(frame, "run_int8").tobytes(), expected)

    def test_portable_projection_respects_stack_and_tail_cost(self):
        """Long rows can use sixteen columns unless the stack or the tail rules them out."""
        for width, limited, wide in ((16, False, True), (16, True, False), (15, False, False)):
            with self.subTest(width=width, limited=limited):
                samples = torch.randn(4, 64, 1, width)
                session = self.capture(nn.Sequential(nn.Conv2d(64, 32, 1), nn.ReLU(),
                                                      nn.Conv2d(32, 2, 1)), samples[:1])
                np.save(self.data, samples.numpy())
                destination = self.root / f"plane-{width}-{limited}"
                device = DeviceBudget(device_ram_bytes=65536, stack_bytes=512) if limited else None
                options = dict(precision="int8", q28=True, activation_policy="static",
                               calibration_data=self.data, device=device)
                info = convert_checkpoint(self.file, destination, runtime_target="portable",
                                          **options)
                source = (destination / "model.c").read_text("utf-8")
                self.assertEqual("#define GRAPH_SCALAR_WIDE 1" in source, wide)
                self.assertGreater(info["coefficient_storage"]["saved_bytes"], 0)
                native = self.native(destination, session)
                reference = self.root / f"auto-{width}-{limited}"
                convert_checkpoint(self.file, reference, **options)
                oracle = self.native(reference, session, opt="-DNN_GRAPH_USE_POINTWISE=0")
                for frame in samples.numpy():
                    self.assertEqual(native.run(frame, "run_quantized").tobytes(),
                                     oracle.run(frame, "run_quantized").tobytes())

    def test_compact_scalar_rows_require_contiguous_taps_in_every_layer(self):
        """A single dilated reader must keep the checked indexing for the shared kernel."""
        for dilation in (1, 2):
            samples = torch.randn(4, 2, 6, 7)
            model = nn.Sequential(nn.Conv2d(2, 8, 5, padding=2), nn.ReLU(),
                                  nn.Conv2d(8, 4, 3, padding=dilation, dilation=dilation, groups=2))
            session = self.capture(model, samples[:1])
            np.save(self.data, samples.numpy())
            packages = []
            for flag in ("-O3", "-Os"):
                path = self.root / f"clip-{dilation}-{flag}"
                convert_checkpoint(self.file, path, precision="int8", q28=True,
                                   runtime_target="portable", calibration_data=self.data,
                                   activation_policy="static")
                source = (path / "model.c").read_text("utf-8")
                self.assertEqual("#define GRAPH_SCALAR_CLIP 1" in source, dilation == 1)
                packages.append(self.native(path, session, opt=flag))
            for frame in samples.numpy():
                self.assertEqual(packages[0].run(frame, "run_quantized").tobytes(),
                                 packages[1].run(frame, "run_quantized").tobytes())

    def test_static_arm_sites_reject_unproved_shapes(self):
        """Check the width limit, a channel multiplier, dilation and odd edges."""
        for width, stride, dilation, multiplier, route in (
            (8, 1, 1, 1, "rows"), (9, 2, 1, 1, "rows_m7"),
            (56, 2, 1, 1, "rows_m7"), (57, 2, 1, 1, None),
            (8, 1, 2, 1, None), (8, 1, 1, 2, None),
        ):
            with self.subTest(width=width, dilation=dilation, multiplier=multiplier):
                inputs = torch.randn(4, 8, 7, width)
                model = nn.Sequential(
                    nn.Conv2d(8, 8 * multiplier, 5, stride=stride, padding=2 * dilation,
                              dilation=dilation, groups=8),
                    nn.ReLU(), nn.Conv2d(8 * multiplier, 8, 1), nn.ReLU(), nn.Flatten(),
                )
                self.capture(model, inputs[:1])
                np.save(self.data, inputs.numpy())
                dest = self.root / f"w{width}_d{dilation}_m{multiplier}"
                info = convert_checkpoint(self.file, dest, precision="int8", q28=True,
                                          activation_policy="static", calibration_data=self.data)
                sites = info.get("arm_convolutions", {}).get("candidates", {})
                self.assertEqual(sites.get("0"), route)

    def test_lp3_range_search_is_bounded_and_repeatable(self):
        x = torch.randn(1, 12, 5, 7)
        model = nn.Sequential(nn.Conv2d(12, 20, 1), nn.ReLU(), nn.Conv2d(20, 9, 1),
                              nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(9, 4))
        session = self.capture(model, x)
        samples = np.random.default_rng(6).normal(size=(18, 12, 5, 7)).astype(np.float32)
        samples[0] = 0
        samples[1, 0, 0, 0] = 50
        np.save(self.data, samples)
        opts = dict(precision="int8", q28=True, activation_policy="static",
                    calibration_data=self.data)
        baseline = convert_checkpoint(self.file, self.root / "minmax", **opts)
        opts["calibration_method"] = "lp3"
        info = convert_checkpoint(self.file, self.package, **opts)
        original = (self.package / "model.c").read_bytes()
        again = convert_checkpoint(self.file, self.root / "second", **opts)
        self.assertEqual(original, (self.root / "second/model.c").read_bytes())
        self.assertEqual(info["workspace_members"], baseline["workspace_members"])
        self.assertEqual(info["parameter_bytes"], baseline["parameter_bytes"])
        profile = info["activation_calibration"]
        self.assertEqual(profile, again["activation_calibration"])
        self.assertEqual(profile["method"], "lp3")
        for before, after in profile["lp3"]["range_before_after"].values():
            self.assertTrue(0.5 * before <= after <= before)
        panel = info["q28"]["kernel_candidates"]["dsp_panel"]
        self.assertIn("Cortex-M4", panel["automatic_target"])
        self.assertIn("Cortex-M7", panel["automatic_target"])
        self.assertEqual(panel["temporary_stack_arrays_bytes"], 512)
        self.assertIn(b"static void graph_panel_conv(", original)
        portable = self.root / "scalar"
        convert_checkpoint(self.file, portable, runtime_target="portable", **opts)
        self.assertNotIn(b"static void graph_panel_conv(", (portable / "model.c").read_bytes())
        a = self.native(self.package, session)
        b = self.native(portable, session)
        for frame in (samples[0], samples[1], samples[2], samples[3] * 100):
            first = a.run(frame.ravel(), "run_quantized")
            self.assertTrue(np.isfinite(first).all())
            np.testing.assert_array_equal(first, b.run(frame.ravel(), "run_quantized"))

    def test_compact_static_rows_match_wide_package_and_flash_accounting(self):
        model = nn.Sequential(nn.Conv2d(4, 1024, 1), nn.ReLU(), nn.Conv2d(1024, 3, 1))
        samples = torch.randn(5, 4, 2, 3)
        session = self.capture(model, samples[:1])
        np.save(self.data, samples.numpy())
        options = dict(precision="int8", activation_policy="static", q28=True,
                       calibration_data=self.data, flash_budget_bytes=500000)
        fitted = convert_checkpoint(self.file, self.package, **options)
        other = self.root / "wide"
        with patch("model_converter.graph_integer.compact_coefficients",
                   side_effect=lambda rows: (rows, (64, 64))):
            wide = convert_checkpoint(self.file, other, **options)

        savings = fitted["coefficient_storage"]["saved_bytes"]
        self.assertGreaterEqual(savings, 4096)
        self.assertEqual(wide["parameter_bytes"] - fitted["parameter_bytes"], savings)
        for field in ("deployment_budget", "resources", "model_budget"):
            self.assertEqual(fitted[field]["parameter_bytes"], fitted["parameter_bytes"])
        compact = self.native(self.package, session)
        original = self.native(other, session)
        for x in (*samples.numpy(), samples[0].numpy() * 100):
            np.testing.assert_array_equal(compact.run(x.ravel(), "run_quantized"),
                                          original.run(x.ravel(), "run_quantized"))

    def test_pointwise_full_blocks_without_a_tail(self):
        # GCC 15 checks the bounds of the inlined scalar tail with -O3 -Werror.
        model = nn.Sequential(nn.Conv2d(32, 64, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                              nn.Flatten(), nn.Linear(64, 7))
        frames = torch.randn(4, 32, 8, 8)
        session = self.capture(model, frames[:1])
        np.save(self.data, frames.numpy())
        convert_checkpoint(self.file, self.package, precision="int8", q28=True,
                           activation_policy="static", calibration_data=self.data)
        a = self.native(self.package, session)
        debug = self.root / "debug"
        convert_checkpoint(self.file, debug, precision="int8", q28=True,
                           activation_policy="static", calibration_data=self.data)
        b = self.native(debug, session, opt="-O0")
        for x in frames.numpy():
            np.testing.assert_array_equal(a.run(x.ravel(), "run_quantized"),
                                          b.run(x.ravel(), "run_quantized"))

    def test_lp3_rejects_incompatible_modes_and_data(self):
        self.capture(nn.Sequential(nn.Linear(7, 5), nn.ReLU(), nn.Linear(5, 3)),
                     torch.ones(1, 7))
        opts = dict(precision="int8", activation_policy="static", calibration_method="lp3")
        for change in ({"activation_policy": "dynamic"}, {"precision": "int16"},
                       {"precision": "fp32"}, {}):
            with self.subTest(change=change), self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, **{**opts, **change})
        for fill in (0.0, np.nan, np.inf):
            np.save(self.data, np.full((5, 7), fill, dtype=np.float32))
            with self.subTest(fill=fill), self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, calibration_data=self.data, **opts)

    def test_reclaim_transient_suffixes_at_the_live_bound(self):
        """Leave space for a later wide producer and respect extra alias readers."""
        from model_converter.graph_memory import ArenaTrace, place_at_live_peak

        aliases = {0: 0, 1: 0, 2: 2, 3: 2, 4: 4}
        ends = {0: 2, 1: 1, 2: 4, 3: 3, 4: 5}
        live = {0: 1024, 1: 1024, 2: 1920, 3: 1920, 4: 480}
        writes = {0: 4096, 2: 2112, 4: 1920}
        offsets, bound = place_at_live_peak(aliases, ends, live, writes, 4864)
        report = ArenaTrace(aliases, ends, live, writes, [], {}).verify(offsets, bound)
        self.assertEqual(report["capacity_bytes"], 16384)
        self.assertEqual(report["peak_live_bytes"], 16384)
        self.assertIsNone(place_at_live_peak(aliases, ends, live, writes, bound))

        # An alias keeping the first result alive through node 4 closes the gap.
        ends[1] = 4
        self.assertIsNone(place_at_live_peak(aliases, ends, live, writes, 4864))
        self.assertIsNone(place_at_live_peak(aliases, ends, live, {**writes, 1: 1300}, 5000))

    def test_scratch_respects_inclusive_lifetimes_and_shared_branches(self):
        members = [("float", "arena", 32), ("int8_t", "codes", 24),
                   ("int8_t", "silu_table", 16)]
        owners = {0: 0, 1: 1, 2: 1, 3: 3}
        ends = {0: 2, 1: 2, 2: 3, 3: 3}
        offsets = {0: 0, 1: 12, 2: 12, 3: 0}
        counts = {key: 10 for key in owners}
        requests = [Scratch("codes", 1, 3, 24), Scratch("silu_table", 2, 2, 16)]
        fields, places = place_scratch(members, requests, owners, ends, offsets, counts)
        self.assertEqual(fields, members[:1])
        self.assertEqual(places, {1: 22, 2: 28})
        # No gap: keep the byte array instead of rounding the arena up.
        base = [("float", "arena", 10), ("int8_t", "codes", 1)]
        self.assertEqual(place_scratch(base, [Scratch("codes", 0, 0, 1)],
                                       {0: 0}, {0: 1}, {0: 0}, {0: 10}), (base, {}))

    def test_optional_strip_never_expands_or_overlaps_the_arena(self):
        """Reserve full INT32 writes, live aliases and mandatory input codes first."""
        members = [("float", "arena", 24), ("int8_t", "codes", 12)]
        requests = [Scratch("codes", 1, 3, 12), Scratch("packed", 1, 1, 16, optional=True),
                    Scratch("packed", 2, 2, 16, optional=True)]
        fields, slots = place_scratch(
            members, requests, {0: 0, 1: 1, 2: 0}, {0: 1, 1: 2, 2: 3},
            {0: 0, 1: 8, 2: 0}, {0: 8, 1: 4, 2: 8}, writes={1: 12},
        )
        self.assertEqual(fields, members[:1])
        self.assertEqual(slots, {1: 20, (2, "packed"): 12})

    def _compare_q28_kernels(self, model, x, case):
        """Use fresh libraries so both paths run on an identical exported graph."""
        session = self.capture(model, x)
        folder = self.root / case
        manifest = convert_checkpoint(self.file, folder, precision="int8", q28=True)
        frames = [
            (x.numpy(), "run_quantized"),
            (-x.numpy(), "run_quantized"),
            (np.zeros(x.shape, np.uint8), "run_int8"),
            (np.full(x.shape, 255, np.uint8), "run_int8"),
            (np.arange(x.numel(), dtype=np.uint8), "run_int8"),
        ]
        reference = None
        for flags in (("-DNN_FORCE_PORTABLE=1",), ("-DNN_GRAPH_PACKED_REFERENCE=1",),
                      ("-DNN_GRAPH_PACKED_REFERENCE=1", "-DNN_GRAPH_STRIP_COLUMNS=4",
                       "-DNN_GRAPH_PACK_CHANNELS=8")):
            lib = ExportedModel(folder, session.spec, "int8", ("-Wundef", *flags))
            try:
                actual = [lib.run(frame, entry).tobytes() for frame, entry in frames]
            finally:
                lib.close()
            if reference is None:
                reference = actual
            else:
                self.assertEqual(actual, reference)
        return manifest["q28"]["dynamic_buffers"]

    @torch.no_grad()
    def test_dynamic_q28_strip_groups_negative_bn_and_tail(self):
        """Cross a 16-filter block and exercise an unpaired input per group."""
        for width, length, pool in ((3, 27, True), (5, 27, False), (7, 24, True)):
            with self.subTest(width=width):
                bn = nn.BatchNorm1d(34)
                bn.weight[::2].fill_(-1.25)
                layers = [nn.Conv1d(6, 34, width, groups=2), bn, nn.ReLU()]
                if pool:
                    layers.append(nn.MaxPool1d(2))
                # The later larger tensor leaves a gap for the first filter bank.
                layers.extend([nn.Conv1d(34, 128, 1), nn.ReLU(), nn.Conv1d(128, 3, 1)])
                buffers = self._compare_q28_kernels(
                    nn.Sequential(*layers), torch.randn(1, 6, length), f"conv{width}",
                )
                first = next(iter(buffers.values()))
                self.assertEqual(first["packed_capacity_bytes"], 8 * (16 * width + 7 + width))

    def test_dynamic_q28_multirow_window_and_dense_tail(self):
        model = nn.Sequential(nn.Conv2d(3, 7, (2, 5)), nn.ReLU(), nn.Conv2d(7, 64, 1),
                              nn.ReLU(), nn.Conv2d(64, 2, 1))
        buffers = self._compare_q28_kernels(model, torch.randn(1, 3, 6, 25), "conv2d")
        self.assertEqual(next(iter(buffers.values()))["packed_capacity_bytes"], 4 * 4 * (35 + 12))
        dense = nn.Sequential(nn.Linear(35, 7), nn.ReLU(), nn.Linear(7, 3))
        self._compare_q28_kernels(dense, torch.randn(1, 5, 35), "dense")

    def _static_strips(self, net, sample, tag, precision="int8"):
        """Compare the exact same fixed coefficients with and without strip packing."""
        session = self.capture(net, sample)
        np.save(self.data, torch.cat([sample, -sample, sample * 0.3]).numpy())
        folder = self.root / tag
        report = convert_checkpoint(
            self.file, folder, precision=precision, q28=True,
            activation_policy="static", calibration_data=self.data,
        )
        inputs = [
            (x.numpy(), "run_quantized") for x in
            (sample, -sample, torch.zeros_like(sample), sample * 500)
        ]
        inputs.extend((np.full(sample.shape, x, np.uint8), "run_int8") for x in (0, 128, 255))
        inputs.append((np.arange(sample.numel(), dtype=np.uint8), "run_int8"))
        scores = []
        for flags in (("-DNN_FORCE_PORTABLE=1",), ("-DNN_GRAPH_PACKED_REFERENCE=1",),
                      ("-DNN_GRAPH_PACKED_REFERENCE=1", "-DNN_GRAPH_STRIP_COLUMNS=4")):
            native = ExportedModel(folder, session.spec, precision, ("-Wundef", *flags))
            try:
                scores.append([native.run(x, entry).tobytes() for x, entry in inputs])
            finally:
                native.close()
        self.assertEqual(scores[0], scores[1])
        self.assertEqual(scores[0], scores[2])
        return report["q28"]

    @torch.no_grad()
    def test_static_conv1d_arena_groups_and_odd_pool_tail(self):
        norm = nn.BatchNorm1d(34)
        norm.weight[::2].fill_(-1.25)
        norm.weight[1] = 0
        net = nn.Sequential(
            nn.Conv1d(6, 34, 5, groups=2), norm, nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(34, 128, 1), nn.ReLU(), nn.Conv1d(128, 3, 1),
        )
        q28 = self._static_strips(net, torch.randn(1, 6, 73), "arena")
        self.assertTrue(q28["fused_max_pools"])
        plan = q28["kernel_candidates"]["static_conv1d"]
        row, = plan["nodes"].values()
        self.assertEqual(row["output_block"], 16)
        self.assertEqual(row["scratch_bytes"], 8 * (16 * 5 + 12))
        self.assertIsNotNone(row["arena_offset_bytes"])
        self.assertEqual(plan["temporary_stack_arrays_bytes"], 0)
        self.assertEqual(plan["short_strip_stack_bytes"], 0)

    def test_static_conv1d_stack_mixed_widths_and_lookup(self):
        net = nn.Sequential(
            nn.Conv1d(4, 8, 5), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(8, 16, 3), nn.SiLU(), nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Linear(16, 3),
        )
        x = torch.randn(1, 4, 83)
        for precision in ("int8", "both"):
            with self.subTest(precision=precision):
                q28 = self._static_strips(net, x, precision, precision)
                self.assertTrue(q28["lookup_entries"])
                plan = q28["kernel_candidates"]["static_conv1d"]
                self.assertEqual(len(plan["nodes"]), 2)
                self.assertLessEqual(plan["temporary_stack_arrays_bytes"], 512)
                self.assertGreater(plan["temporary_stack_arrays_bytes"], 0)
                self.assertLess(plan["short_strip_stack_bytes"], plan["temporary_stack_arrays_bytes"])

    def test_static_conv1d_direct_pool_eligibility(self):
        """A narrow first layer can use direct windows without a packing array."""
        for k, pad, eligible in ((3, 0, True), (5, 0, True), (7, 0, False), (5, 2, False)):
            with self.subTest(width=k, padding=pad):
                net = nn.Sequential(nn.Conv1d(1, 4, k, padding=pad), nn.MaxPool1d(2),
                                    nn.Conv1d(4, 3, 1))
                x = torch.randn(1, 1, 39)
                self.capture(net, x)
                np.save(self.data, x.numpy())
                report = convert_checkpoint(
                    self.file, self.root / f"direct-{k}-{pad}", precision="int8", q28=True,
                    activation_policy="static", calibration_data=self.data,
                )
                kernels = report["q28"]["kernel_candidates"]
                self.assertNotIn("static_conv1d", kernels)
                self.assertEqual("direct_conv1d_max" in kernels, eligible)

    def test_static_conv1d_residual_target(self):
        class Residual(nn.Module):
            def __init__(self):
                super().__init__()
                self.branch = nn.Conv1d(5, 9, 7)
                self.skip = nn.Conv1d(5, 9, 7)
                self.head = nn.Conv1d(9, 3, 1)

            def forward(self, x):
                return self.head(torch.relu(self.skip(x) + self.branch(x)))

        q28 = self._static_strips(Residual(), torch.randn(1, 5, 37), "skip")
        self.assertIn("static_conv1d", q28["kernel_candidates"])
        self.assertTrue(q28["fused_residuals"])

    def test_static_conv1d_no_pack_for_ineligible_windows(self):
        for index, (channels, width, kernel, kwargs) in enumerate((
            (2, 19, 3, {}), (3, 39, 5, {}), (4, 13, 3, {}), (4, 61, 5, {"padding": 2}),
            (4, 51, 3, {"stride": 2}), (4, 49, 3, {"dilation": 2}), (12, 67, 7, {}),
        )):
            with self.subTest(index=index):
                model = nn.Sequential(nn.Conv1d(channels, 8, kernel, **kwargs),
                                      nn.ReLU(), nn.Conv1d(8, 3, 1))
                x = torch.randn(1, channels, width)
                self.capture(model, x)
                np.save(self.data, x.numpy())
                report = convert_checkpoint(
                    self.file, self.root / f"fallback-{index}", precision="int8", q28=True,
                    activation_policy="static", calibration_data=self.data,
                )
                self.assertNotIn("static_conv1d", report["q28"]["kernel_candidates"])

    def test_neon_triples_prove_extrema_and_group_boundaries(self):
        from itertools import product
        from model_converter import graph_groups

        # The negative INT16 endpoint is representable. Its positive mirror is not.
        rows = np.zeros((12, 16, 1), dtype=np.int8)
        rows[3, 8:11, 0] = [127, 127, 2]
        rows[7, 8:11, 0] = [-127, -127, -2]
        rows[11, :3, 0] = [127, 127, 3]
        safe = graph_groups._safe_triples(rows)
        np.testing.assert_array_equal(safe[0], [True, False, False])

        # Independent corner enumeration checks all four rows and both input blocks.
        corners = np.array(list(product((-128, 127), repeat=3)), dtype=np.int64)
        rng = np.random.default_rng(246)
        rows = rng.integers(-127, 128, size=(20, 16, 1, 1), dtype=np.int8)
        blocks = rows.reshape(5, -1, 8)
        safe = graph_groups._safe_triples(rows)
        for triple, actual in zip(graph_groups._TRIPLES, safe, strict=True):
            dots = blocks[:, :, triple] @ corners.T
            expected = np.all((dots >= -32768) & (dots <= 32767), axis=(1, 2))
            np.testing.assert_array_equal(actual, expected)

    def test_neon_triples_search_falls_back_per_quartet(self):
        from model_converter import graph_groups

        rows = np.zeros((36, 16, 1, 1), dtype=np.int8)
        rows[:, :3] = 127
        rows[7, 8:] = -127
        work = {"p": 1024}
        plan = graph_groups.select({"p": rows}, work)
        self.assertEqual(plan.describe()["partitions"], 280)
        self.assertEqual(plan.describe()["mask_bytes"], 2)
        self.assertEqual(sorted(plan.order), list(range(8)))
        self.assertEqual(plan.contiguous, 0)
        self.assertEqual(plan.hits, 8 * 2 * 1024)
        np.testing.assert_array_equal(plan.masks["p"], [True, False] + [True] * 7)
        self.assertEqual(plan.order, graph_groups.select({"p": rows}, work).order)

        self.assertIsNone(graph_groups.select({"p": rows}, {"p": 1}))
        for invalid in (rows[:-1], rows[:, :-1], rows.astype(np.int16),
                        np.full_like(rows, -128), np.full_like(rows, 127)):
            self.assertIsNone(graph_groups.select({"p": invalid}, work))

    def test_neon_pointwise_schedule_is_optional_and_budget_aware(self):
        model = nn.Sequential(nn.Conv2d(64, 64, 1, groups=2), nn.ReLU(),
                              nn.Conv2d(64, 64, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        with torch.no_grad():
            for layer in (model[0], model[2]):
                layer.weight.zero_()
                layer.weight[:, :3] = 0.5
                layer.weight[4:8] = -0.5

        frames = torch.randn(4, 64, 15, 19)
        self.capture(model, frames[:1])
        np.save(self.data, frames.numpy())
        common = dict(precision="int8", activation_policy="static",
                      q28=True, calibration_data=self.data)
        report = convert_checkpoint(self.file, self.package, **common)
        self.assertGreater(report["neon_pointwise"]["selected_tiles"], 0)
        self.assertEqual(report["neon_pointwise"]["mask_bytes"], 4)
        source = (self.package / "model.c").read_text(encoding="utf-8")
        self.assertIn("static void graph_neon_grouped4(", source)
        self.assertIn("graph_can_merge(", source)

        for i, setting in enumerate((dict(optimize="flash"), dict(flash_budget_bytes=1000000))):
            dest = self.root / f"limited{i}"
            constrained = convert_checkpoint(self.file, dest, **common, **setting)
            self.assertNotIn("neon_pointwise", constrained)
            self.assertNotIn("static void graph_neon_grouped4(",
                             (dest / "model.c").read_text(encoding="utf-8"))

    def test_int8_dot_bounds_cover_partial_sums_and_zero_correction(self):
        """Check the interval proof independently at every corner of a short dot."""
        import itertools

        from model_converter import graph_bounds

        rows = np.array([[127, -127, -7], [-127, -127, -127], [127, 0, 127]], dtype=np.int8)
        proof, correction = graph_bounds.prove(rows, unsigned=True)
        corners = np.array(list(itertools.product((-128, 0, 127), repeat=3)), dtype=np.int64)
        raw = corners @ rows.T
        actual = (corners + 128) @ rows.T
        np.testing.assert_array_equal(raw + correction, actual)
        self.assertEqual(proof.raw, (raw.min(), raw.max()))
        self.assertEqual(proof.centered, (actual.min(), actual.max()))
        self.assertEqual(proof.pair, (-32512, 32512))
        self.assertTrue(proof.pair_safe)
        self.assertEqual(correction.dtype, np.int32)

        # The halfword proof must reject two (-128)*(-128) products.
        unsafe, _ = graph_bounds.prove(np.array([[-128, -128]], dtype=np.int8))
        self.assertEqual(unsafe.pair[1], 32768)
        self.assertFalse(unsafe.pair_safe)
        limit = (2**31 - 1) // (255 * 127)
        boundary = np.full((1, limit + 1), 127, dtype=np.int8)
        graph_bounds.prove(boundary[:, :limit], unsigned=True)
        with self.assertRaisesRegex(ConversionError, "INT32"):
            graph_bounds.prove(boundary, unsigned=True)

    def test_unsigned_readout_respects_budget_and_compilation_target(self):
        """Only a profitable AArch64 candidate may reserve the correction array."""
        from model_converter import api, deployment, dynamic_trace, graph_emit, graph_resources

        model = nn.Sequential(nn.Linear(7, 135), nn.ReLU(), nn.Linear(135, 17)).eval()
        save_graph_checkpoint(model, torch.randn(1, 7), self.file)

        def prepare(**settings):
            options = deployment.DeploymentOptions(
                precision="int8", q28=True, activation_policy="dynamic", **settings)
            base, _ = api._prepare(self.file, "auto", None, None, False, options)
            return base, dynamic_trace.full_range_head(base)

        base, candidate = prepare(runtime_target="auto")
        extra = 4 * 17
        size = base.budget["parameter_bytes"]
        self.assertEqual(candidate.budget["parameter_bytes"], size + extra)
        self.assertEqual(sum(candidate.payload.values()), size + extra)
        self.assertEqual(candidate.budget["ram_required_bytes"], base.budget["ram_required_bytes"])
        self.assertEqual(candidate.layout.memory["parameter_array_bytes"], size + extra)
        self.assertIsNone(base.layout.plan.unsigned_head)
        for layout in graph_resources.joint_layouts(
                candidate.spec, candidate.layout, candidate.budget["workspace_bytes_aligned"]):
            self.assertEqual(layout.memory["parameter_array_bytes"], size + extra)
            self.assertEqual(sum(layout.payload.values()), size + extra)

        report = graph_emit.emit_graph(candidate, self.package)
        self.assertEqual(report["unsigned_relu"]["correction_bytes"], extra)
        self.assertEqual(report["parameter_bytes"], size + extra)
        self.assertTrue(report["int8_dot_bounds"])
        for settings in (dict(flash_budget_bytes=size + extra - 1), dict(optimize="flash"),
                         dict(runtime_target="portable")):
            _, compact = prepare(**settings)
            self.assertEqual(compact.layout.plan.head_offset_bytes, 0)
            self.assertEqual(compact.budget["parameter_bytes"], size)
            self.assertIsNotNone(compact.layout.plan.unsigned_head)

    @torch.no_grad()
    def test_integer_shift_policy_uses_fitted_weights_and_preserves_replay(self):
        from model_converter.graph_integer import dot_bound, preferred_shift

        for n, k in ((130, 28), (131, 32), (4096, 33)):
            weights = np.full((2, n), -127, dtype=np.int8)
            self.assertEqual(preferred_shift(dot_bound(weights)), k)
        model = nn.Sequential(nn.Linear(160, 9), nn.ReLU(), nn.Linear(9, 3))
        x = torch.linspace(-1, 1, 160).reshape(1, 160)
        model[0].weight.fill_(.125)
        session = self.capture(model, x)
        doc = convert_checkpoint(self.file, self.package, q28=True)
        self.assertEqual(doc["integer_rescale"]["fraction_bits"], 32)
        self.assertEqual(doc["integer_rescale"]["signed_dot_bound"], 160 * 127**2)
        model[0].weight[:, 4:].zero_()
        session = self.capture(model, x)
        sparse = convert_checkpoint(self.file, self.root / "sparse", q28=True)
        self.assertEqual(sparse["integer_rescale"]["fraction_bits"], 28)
        for bad in (0, 15, 49, 23.1, True, "24"):
            with self.assertRaisesRegex(ConversionError, "fraction_bits"):
                convert_checkpoint(self.file, self.root / "invalid", fraction_bits=bad)
        with self.assertRaisesRegex(ConversionError, "fraction_bits"):
            convert_checkpoint(self.file, self.root / "invalid", adaptive_q28=True, fraction_bits=23)
        self.assertFalse((self.root / "invalid").exists())

        np.save(self.data, x.numpy())
        for k in (16, 23, 28, 32, 48):
            package = self.root / f"manual{k}"
            m = export_session(session, package, fraction_bits=k, precision="int8")["manifest"]
            self.assertEqual(m["integer_rescale"]["fraction_bits"], k)
            self.assertEqual(m["q28"]["dynamic_affine"]["policy"], "manual")
            y = self.native(package, session).run(x.numpy(), "run_quantized")
            np.testing.assert_allclose(y, model(x).numpy().ravel(), atol=.03)
            if k == 23:
                stats = analyze_session(session, fraction_bits=k, ram_budget_bytes=0)
                budget = aligned_workspace(stats["deployment"]["workspace_members"])
                small = self.root / "small"
                convert_checkpoint(self.file, small, fraction_bits=k, ram_budget_bytes=budget)
                z = self.native(small, session).run(x.numpy(), "run_quantized")
                self.assertEqual(z.tobytes(), y.tobytes())
            if k in (16, 23, 32):
                static = self.root / f"static{k}"
                report = convert_checkpoint(self.file, static, fraction_bits=k,
                                            activation_policy="static", calibration_data=self.data)
                self.assertEqual(report["activation_calibration"]["affine_bounds"]["fraction_bits"], k)
                z = self.native(static, session).run(x.numpy(), "run_quantized")
                np.testing.assert_allclose(z, model(x).numpy().ravel(), atol=.03)

    def test_small_signal_gate_codes(self):
        # Both modes are probed below. Single-gate exports prune the other mode.
        model = nn.Sequential(nn.Linear(4, 8), nn.Sigmoid(), nn.Linear(8, 4),
                              nn.Tanh(), nn.Linear(4, 3))
        session = self.capture(model, torch.randn(1, 4))
        convert_checkpoint(self.file, self.package, q28=True)
        with (self.package / "model.c").open("a", encoding="utf-8") as source:
            source.write("""
int32_t gate_test(float peak, float x, int32_t tanh_mode)
{
    const float weights[1] = {1.0f};
    const float biases[1] = {x};
    graph_q28_filter_t f = {0};
    graph_q28_scale_t scale = {.input = 1.0f, .terms = 1};

    f.activation = tanh_mode ? GRAPH_DYN_TANH : GRAPH_DYN_SIGMOID;
    f.scales = weights;
    f.bias = biases;
    graph_q28_scale(&scale, peak, &f);

    const graph_q28_row_t row = graph_q28_prepare(&f, 0, &scale);

    if (row.bits == NN_AFFINE_INVALID) {
        return -999;
    }

    return graph_q28_encode(&f, &scale, &row, 0, 0);
}
""")
        fn = self.native(self.package, session).library.gate_test
        fn.argtypes = (ct.c_float, ct.c_float, ct.c_int32)
        fn.restype = ct.c_int32
        for peak in (-80, -33, -28, -23, -18, -12, -8, -4, -3.45):
            step = max(1e-12, 1 / (127 * (1 + np.exp(-peak))))
            for x in np.linspace(peak - 8, peak, 257):
                expected = round(1 / (step * (1 + np.exp(-x))))
                self.assertLessEqual(abs(fn(peak, x, 0) - expected), 1)
        for peak in (0, 1e-13, 1e-10, 1e-6, .01, .031):
            step = max(1e-12, np.tanh(peak) / 127)
            for x in np.linspace(-peak, peak, 257):
                expected = round(np.tanh(x) / step)
                self.assertLessEqual(abs(fn(peak, x, 1) - expected), 1)

    def test_dynamic_affine_exponents_and_zero_rows(self):
        """Check the generated C directly, including negative K and the scale floor."""
        model = nn.Sequential(nn.Linear(5, 7), nn.ReLU(), nn.Linear(7, 2))
        session = self.capture(model, torch.randn(1, 5))
        doc = convert_checkpoint(self.file, self.package, precision="int8", adaptive_q28=True)
        self.assertEqual(doc["q28"]["dynamic_affine"]["policy"], "normalize")
        with (self.package / "model.c").open("a", encoding="utf-8") as source:
            source.write("""
int32_t check_row(float gain, float bias, int32_t sum, int32_t *bits)
{
    const nn_affine_t row = nn_affine_rescale(gain, bias, 0x1p28f);

    *bits = row.bits;

    return nn_affine_code(&row, sum);
}

int32_t check_zero(float peak, int32_t wide)
{
    graph_q28_filter_t filter = {0};
    int8_t out[5] = {9, 9, 9, 9, 9};

    filter.activation = wide ? GRAPH_DYN_RELU_U8 : GRAPH_DYN_RELU;
    const int32_t cleared = graph_zero_relu(&filter, peak, out + 1, 3);

    if (out[0] != 9 || out[4] != 9 || out[1] != out[2] || out[1] != out[3]) {
        return -999;
    }

    return cleared ? out[1] : 100 + out[1];
}
""")
        library = self.native(self.package, session).library
        check = library.check_row
        check.argtypes = (ct.c_float, ct.c_float, ct.c_int32, ct.POINTER(ct.c_int32))
        check.restype = ct.c_int32
        bits = ct.c_int32()
        for exp in (-36, -18, -3, 2, 3, 14, 30, 31, 120):
            for sign in (-1, 1):
                gain = sign * 2.0**exp
                for acc in (-(1 << 31), -3, -1, 0, 1, 3, (1 << 31) - 1):
                    actual = check(gain, 2.5, acc, ct.byref(bits))
                    expected = round(Fraction(gain) * acc + Fraction(5, 2))
                    self.assertEqual(actual, min(255, max(-255, expected)))
                    self.assertEqual(bits.value, min(48, 30 - exp))
        self.assertEqual(check(0.0, -(2.0**120), 0, ct.byref(bits)), -255)
        self.assertEqual(bits.value, -59)
        gain = ct.c_float(1e12).value
        bias = ct.c_float(-255 * gain).value
        for sign in (-1, 1):
            for delta in (-1, 0, 1):
                actual = check(sign * gain, sign * bias, 255 + delta, ct.byref(bits))
                self.assertEqual(actual, sign * delta * 255)
        zero = library.check_zero
        zero.argtypes = (ct.c_float, ct.c_int32)
        zero.restype = ct.c_int32
        for wide in (0, 1):
            self.assertEqual(zero(0.0, wide), -128 * wide)
            self.assertEqual(zero(1e-14, wide), 109)

    def test_dynamic_q28_split_rounding_and_guards(self):
        """An arbitrary precision oracle covers negative gains and ties to even."""
        model = nn.Sequential(nn.Linear(5, 7), nn.ReLU(), nn.Linear(7, 2))
        session = self.capture(model, torch.randn(1, 5))
        convert_checkpoint(self.file, self.package, precision="int8", q28=True)
        with (self.package / "model.c").open("a", encoding="utf-8") as source:
            source.write("""
int32_t check_split(int64_t gain, int64_t bias, int32_t sum, int32_t limit)
{
    const graph_q28_row_t row = {gain, bias, 28, 0};

    if (!graph_q28_can_split(&row, limit)) {
        return -1;
    }

    const graph_q28_split_t parts = graph_q28_split(&row);

    return graph_q28_split_relu(&parts, sum);
}
""")
        lib = ExportedModel(self.package, session.spec, "int8", ("-DNN_GRAPH_PACKED_REFERENCE=1",))
        self.addCleanup(lib.close)
        check = lib.library.check_split
        check.argtypes = (ct.c_int64, ct.c_int64, ct.c_int32, ct.c_int32)
        check.restype = ct.c_int32
        bound = (1 << 21) - 1
        for gain, bias, limit in ((1, 0, bound + 1), (1, 0, 0), (1, -(1 << 63), 1),
                                  (1 << 31, 0, 1), (1 << 30, 0, bound), (1, 1 << 48, 1)):
            self.assertEqual(check(gain, bias, 0, limit), -1)

        step = 1 << 28
        for gain in (-65535, -1023, 0, 1024, 65535):
            for acc in (-bound, -1, 0, 1, bound):
                for integer in range(-2, 130):
                    for delta in (-1, 0, 1):
                        target = integer * step + step // 2 + delta
                        expected = integer + (delta > 0 or (delta == 0 and integer % 2))
                        self.assertEqual(check(gain, target - gain * acc, acc, bound),
                                         min(127, max(0, expected)))

    def test_int16_rejects_missing_projection_and_unsupported_formats(self):
        session = self.capture(nn.SiLU(), torch.randn(1, 4))
        for precision in ("int16", "int4"):
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, precision=precision)
            with self.assertRaises(ConversionError):
                analyze_session(session, precision=precision)
            self.assertFalse(self.package.exists())

    @torch.no_grad()
    def test_int16_full_scale_signed_dot_and_byte_entry(self):
        # A three-term sum already exceeds INT32_MAX. The odd width tests the tail.
        model = nn.Linear(513, 3, bias=False)
        model.weight[0].fill_(1.0)
        model.weight[1].fill_(-1.0)
        model.weight[2].zero_()
        x = torch.ones(1, 513)
        session = self.capture(model, x)
        manifest = convert_checkpoint(self.file, self.package, precision="int16",
                                      input_scale=0.125, input_zero_point=128)
        self.assertEqual(manifest["weight_quantization"]["range"], [-32767, 32767])
        self.assertEqual(manifest["parameter_bytes"], 2 * 513 * 3 + 4 * 3)
        self.assertEqual(manifest["quantized_projection"]["accumulator_bits"], 64)
        self.assertEqual(manifest["workspace_members"][-1]["type"], "int16_t")
        lib = self.native(self.package, session, "int16")
        for code in (0, 127, 128, 136, 255):
            values = np.full(513, code, dtype=np.uint8)
            decoded = (values.astype("float32") - 128) * 0.125
            result = lib.run(values)
            np.testing.assert_array_equal(result, lib.run(decoded, "run"))
            np.testing.assert_array_equal(result, lib.run(decoded, "run_quantized"))
            np.testing.assert_allclose(result, decoded @ model.weight.numpy().T, rtol=2e-7)
        for bad in (np.nan, np.inf, -np.inf):
            decoded[-1] = bad
            with self.assertRaisesRegex(AssertionError, "status 3"):
                lib.run(decoded, "run")

    @torch.no_grad()
    def test_int16_row_storage_keeps_one_tensor_scale(self):
        model = nn.Linear(65, 65, bias=False)
        model.weight.copy_(torch.eye(65))
        x = torch.ones(1, 8, 65)
        session = self.capture(model, x)
        np.save(self.data, x.numpy())
        for index, (scale, zero, static) in enumerate((
            (1 / 255, 0, False), (1.1, 0, False), (0.9, 0, False),
            (0.125, 128, False), (1e-16, 0, False), (1 / 255, 0, True),
        )):
            package = self.root / f"rows{index}"
            options = dict(precision="int16", activation_policy="static" if static else "dynamic")
            forecast = analyze_session(session, **options)["summary"]
            info = convert_checkpoint(
                self.file, package, input_scale=scale, input_zero_point=zero,
                calibration_data=self.data if static else None, **options,
            )
            rows = info["graph_optimizations"]["dense_row_buffers"]
            self.assertEqual(list(rows.values()), [{"rows": 8, "row_bytes": 130}])
            self.assertEqual(info["workspace_members"][-1]["elements"], 65)
            self.assertEqual(info["workspace_bytes_lower_bound"], forecast["workspace_bytes_lower_bound"])
            binary = self.native(package, session, "int16")
            for peak in (255, 254, 128, 0):
                data = (np.arange(x.numel()) % (peak + 1)).astype(np.uint8)
                decoded = (data.astype("f4") - zero) * np.float32(scale)
                real = binary.run(decoded, "run")
                np.testing.assert_array_equal(binary.run(data).view("u4"), real.view("u4"))
                step = np.float32(max((1 if static else abs(decoded).max()) / 32767, 1e-12))
                codes = np.rint(decoded / step).clip(-32767, 32767)
                np.testing.assert_allclose(real, codes * step, rtol=2e-7)
            decoded[-1] = np.nan
            with self.assertRaisesRegex(AssertionError, "status 3"):
                binary.run(decoded, "run")

    @torch.no_grad()
    def test_int16_shared_rows_and_private_projection(self):
        class Branches(nn.Module):
            def __init__(self):
                super().__init__()
                self.left = nn.Linear(65, 17)
                self.right = nn.Linear(65, 17)
                self.head = nn.Linear(17, 5)

            def forward(self, x):
                return self.head(self.left(x) + self.right(x))

        model = Branches()
        x = torch.randn(1, 8, 65)
        session = self.capture(model, x)
        info = convert_checkpoint(self.file, self.package, precision="int16")
        plan = info["graph_optimizations"]
        self.assertEqual(len(plan["shared_input_codes"]), 1)
        self.assertEqual(list(plan["dense_row_buffers"].values()), [{"rows": 8, "row_bytes": 34}])
        self.assertEqual(info["workspace_members"][-1]["elements"], x.numel())
        lib = self.native(self.package, session, "int16")
        np.testing.assert_allclose(lib.run(x.numpy(), "run"), model(x).numpy().ravel(), atol=2e-4)

    @torch.no_grad()
    def test_int16_static_half_steps_clipping_and_admission(self):
        model = nn.Linear(7, 7, bias=False)
        model.weight.copy_(torch.eye(7))
        session = self.capture(model, torch.zeros(1, 7))
        np.save(self.data, np.full((1, 7), 32767.0, np.float32))
        opts = dict(precision="int16", activation_policy="static")
        forecast = analyze_session(session, **opts)["summary"]
        info = convert_checkpoint(self.file, self.package, calibration_data=self.data, **opts)
        self.assertEqual(info["parameter_bytes"], forecast["deployed_parameter_bytes"])
        self.assertEqual(info["workspace_bytes_lower_bound"], forecast["workspace_bytes_lower_bound"])
        self.assertEqual(list(info["activation_calibration"]["input_scales"].values()), [[1.]])
        lib = self.native(self.package, session, "int16")
        vector = np.array([-1e25, -2.5, -1.5, 0.5, 1.5, 2.5, 1e25], np.float32)
        expected = np.array([-32767, -2, -2, 0, 2, 2, 32767])
        np.testing.assert_allclose(lib.run(vector, "run"), expected, rtol=1e-7)
        for extra in ({"q28": True}, {"activation_policy": "static"}, {"ram_budget_bytes": 1}):
            dest = self.root / "invalid"
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, dest, precision="int16", **extra)
            self.assertFalse(dest.exists())

    @torch.no_grad()
    def test_int16_depthwise_and_float_activations(self):
        model = nn.Sequential(nn.Conv1d(2, 4, 3, groups=2), nn.SiLU(), nn.Conv1d(4, 3, 1),
                              nn.Tanh(), nn.Flatten(), nn.Linear(15, 2)).eval()
        x = torch.randn(1, 2, 7)
        session = self.capture(model, x)
        np.save(self.data, x.numpy())
        for index, options in enumerate((dict(depthwise_per_channel=True),
                                         dict(fp32_depthwise=True))):
            dest = self.root / str(index)
            opts = dict(precision="int16", activation_policy="static", weight_scaling="mse", **options)
            forecast = analyze_session(session, **opts)["summary"]
            info = convert_checkpoint(self.file, dest, calibration_data=self.data, **opts)
            self.assertEqual(info["parameter_bytes"], forecast["deployed_parameter_bytes"])
            self.assertNotIn("silu_table", str(info["workspace_members"]))
            lib = self.native(dest, session, "int16", "-Os" if index else "-O3")
            np.testing.assert_allclose(lib.run(x.numpy(), "run"), model(x).numpy()[0], atol=1e-4)

    @torch.no_grad()
    def test_int16_recurrent_two_layers_and_both_directions(self):
        class Classifier(nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer(3, 5, batch_first=True, bidirectional=True, num_layers=2)
                self.head = nn.Linear(10, 3)

            def forward(self, x):
                sequence, _ = self.layer(x)
                return self.head(sequence[:, -1, :])

        for kind in (nn.RNN, nn.LSTM):
            model = Classifier(kind).eval()
            x = torch.randn(1, 6, 3)
            session = self.capture(model, x)
            dest = self.root / kind.__name__
            opts = dict(precision="int16")
            manifest = convert_checkpoint(self.file, dest, **opts)
            fields = {m["name"]: m for m in manifest["workspace_members"]}
            self.assertEqual(fields["codes"]["elements"], 15)
            lib = self.native(dest, session, "int16")
            expected = lib.run(x.numpy(), "run")
            np.testing.assert_allclose(expected, model(x).numpy()[0], atol=1e-4)
            lib.run(-x.numpy(), "run")
            np.testing.assert_array_equal(expected, lib.run(x.numpy(), "run"))
            with self.assertRaisesRegex(ConversionError, "dynamic"):
                analyze_session(session, activation_policy="static", **opts)

    @torch.no_grad()
    def test_reused_storage_is_bit_exact_at_two_optimization_levels(self):
        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.wide = nn.Conv2d(1, 16, 3, padding=1)
                self.pool = nn.MaxPool2d(2)
                self.a = nn.Conv2d(16, 4, 1)
                self.b = nn.Conv2d(16, 4, 1)
                self.gate = nn.SiLU()

            def forward(self, x):
                z = self.pool(self.wide(x).relu())
                y = self.a(z)
                return self.gate(y) + self.b(z)

        x = torch.randn(1, 1, 12, 12)
        session = self.capture(Branch(), x)
        base = self.root / "base"
        with patch("model_converter.graph_resources.place_scratch",
                   side_effect=lambda members, *args, writes=None, keep_packed=False: (members, {})):
            old = convert_checkpoint(self.file, base, precision="both", optimize="manual")
        new = convert_checkpoint(self.file, self.package, precision="both", optimize="manual")
        self.assertTrue(new["graph_optimizations"]["shared_input_codes"])
        self.assertGreater(new["scratch_reuse_bytes"], 0)
        self.assertEqual(new["scratch_reuse_bytes"], old["workspace_bytes_lower_bound"]
                         - new["workspace_bytes_lower_bound"])
        reference = self.native(base, session, "both")
        for opt in ("-O0", "-O3"):
            other = self.root / opt
            convert_checkpoint(self.file, other, precision="both")
            candidate = self.native(other, session, "both", opt)
            for v in (x, -x, x * 0, x / 4096, x):
                for entry in ("run_quantized", "run_fp32"):
                    self.assertEqual(reference.run(v.numpy(), entry).tobytes(),
                                     candidate.run(v.numpy(), entry).tobytes())

    @torch.no_grad()
    def test_fixed_steps_saturate_and_match_independent_dot(self):
        linear = nn.Linear(4, 2)
        linear.weight.copy_(torch.tensor([[1., 0., 0., 0.], [0., -1., 1., 0.]]))
        linear.bias.zero_()
        session = self.capture(linear, torch.ones(1, 4))
        np.save(self.data, np.array([[127, 2, 3, 0], [255, 0, 0, 0]], np.uint8))
        opts = dict(precision="both", activation_policy="static", input_scale=1.,
                    calibration_data=self.data, calibration_samples=1)
        result = export_session(session, self.package, **opts)
        manifest = result["manifest"]
        self.assertEqual(manifest["activation_calibration"]["samples"], 1)
        self.assertEqual(manifest["parameter_bytes"],
                         result["analysis"]["summary"]["deployed_parameter_bytes"])
        c = self.native(self.package, session, "both")
        v = np.array([280., 2.5, 3.5, -1.], np.float32)
        np.testing.assert_allclose(c.run(v, "run_quantized"), [127, 2], atol=1e-5)
        np.testing.assert_allclose(c.run(v, "run_fp32"), [280, 1])
        np.testing.assert_allclose(c.run(np.array([255, 2, 4, 1], np.uint8)), [127, 2], atol=1e-5)
        for bad in (np.nan, np.inf, -np.inf):
            output = np.full(2, -100., np.float32)
            v[-1] = bad
            status = c.library.ai_model_run_quantized(v.ctypes.data, 4, output.ctypes.data,
                                                       2, ct.byref(c.workspace))
            self.assertNotEqual(status, 0)
            np.testing.assert_equal(output, -100.)
        v[-1] = 0.
        np.testing.assert_allclose(c.run(v, "run_quantized"), [127, 2], atol=1e-5)

    @torch.no_grad()
    def test_depthwise_per_channel_and_graph_operators(self):
        model = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1, groups=3),
                              nn.BatchNorm2d(6), nn.Hardswish(), nn.AvgPool2d(2),
                              nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                              nn.Linear(6, 2)).eval()
        x = torch.randn(1, 3, 8, 8)
        x[:, 0] *= 20
        x[:, 1] *= 0.001
        x[:, 2] = 0
        session = self.capture(model, x)
        data = self.root / "training.npz"
        np.savez(data, inputs=x.numpy())
        for name, opts in (("plane", {"depthwise_per_channel": True}),
                           ("mixed", {"fp32_depthwise": True})):
            folder = self.root / name
            manifest = convert_checkpoint(self.file, folder, activation_policy="static",
                                          calibration_data=data, **opts)
            report = analyze_session(session, activation_policy="static", **opts)
            self.assertEqual(manifest["parameter_bytes"], report["summary"]["deployed_parameter_bytes"])
            self.assertEqual(manifest["workspace_members"], report["deployment"]["workspace_members"])
            if name == "plane":
                steps = manifest["activation_calibration"]["input_scales"]
                observed = steps[manifest["depthwise_per_channel_nodes"][0]]
                expected = (x.abs().amax((0, 2, 3)) / 127).clamp_min(1e-12)
                np.testing.assert_array_equal(observed, expected.numpy())
            actual = self.native(folder, session).run(x.numpy(), "run_quantized")
            np.testing.assert_allclose(actual, model(x).numpy()[0], atol=0.08)

    def test_invalid_calibration_is_transactional(self):
        self.capture(nn.Conv1d(1, 2, 3), torch.ones(1, 1, 6))
        for data in (np.zeros((1, 1, 6)), np.empty((0, 1, 6)), np.ones((1, 2, 3)),
                     np.ones((1, 1, 6), np.int64), np.full((1, 1, 6), np.nan),
                     np.array([object()], dtype=object)):
            np.save(self.data, data)
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, activation_policy="static",
                                   calibration_data=self.data)
            self.assertFalse(self.package.exists())
        np.save(self.data, np.ones((1, 1, 6)))
        for bad in ({"calibration_samples": False}, {"precision": "fp32"},
                    {"calibration_method": "balanced"}):
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, activation_policy="static",
                                   calibration_data=self.data, **bad)
        self.assertFalse(self.package.exists())

    @torch.no_grad()
    def test_fixed_point_pooling_and_negative_batchnorm(self):
        """Negative BN reverses extrema. Verify both layouts and calibration policies."""
        for dim, conv, norm, pool, shape in (
                (1, nn.Conv1d, nn.BatchNorm1d, nn.MaxPool1d, (1, 2, 18)),
                (2, nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, (1, 2, 6, 10))):
            bn = norm(4)
            bn.weight.copy_(torch.tensor([-2., 0., .75, 1.5]))
            bn.bias.copy_(torch.tensor([.1, .2, -.3, 0.]))
            model = nn.Sequential(conv(2, 4, 3, padding=1, groups=2), bn, nn.ReLU(),
                                  pool(2), conv(4, 3, 1), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(27 if dim == 1 else 45, 5)).eval()
            x = torch.randn(shape)
            session = self.capture(model, x)
            np.save(self.data, x.numpy())
            for policy in ("dynamic", "static"):
                options = {"activation_policy": policy}
                if policy == "static":
                    options["calibration_data"] = self.data
                base = self.root / f"ref{dim}{policy}"
                ref = convert_checkpoint(self.file, base, optimize="manual", **options)
                expected = self.native(base, session)
                for precision in ("int8", "both"):
                    path = self.root / f"q{dim}{policy}{precision}"
                    result = export_session(session, path, precision=precision, q28=True, **options)
                    manifest = result["manifest"]
                    self.assertEqual(len(manifest["q28"]["paths"]), 2)
                    self.assertEqual(result["analysis"]["summary"]["deployed_parameter_bytes"],
                                     manifest["parameter_bytes"])
                    self.assertEqual(result["analysis"]["deployment"]["workspace_members"],
                                     manifest["workspace_members"])
                    if precision == "int8":
                        self.assertLess(manifest["workspace_bytes_lower_bound"],
                                        ref["workspace_bytes_lower_bound"])
                    actual = self.native(path, session, precision)
                    for v in (x.numpy(), -x.numpy(), x.numpy() * 0):
                        a = actual.run(v, "run_quantized")
                        b = expected.run(v, "run_quantized")
                        np.testing.assert_allclose(a, b, atol=.02, rtol=.01)
                        if precision == "both":
                            np.testing.assert_allclose(actual.run(v, "run_fp32"),
                                                       model(torch.from_numpy(v)).numpy()[0], atol=2e-6)

    @torch.no_grad()
    def test_integer_branch_gate_pool_and_projection(self):
        class ResidualGate(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.SiLU())
                self.project = nn.Sequential(nn.Conv2d(4, 4, 1), nn.BatchNorm2d(4))
                self.pool = nn.AvgPool2d((2, 3))
                self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(4, 4, 1),
                                          nn.Hardsigmoid())
                self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * 2 * 2, 3))

            def forward(self, x):
                y = self.first(x)
                z = self.pool(torch.relu(y + self.project(y)))
                return self.head(self.gate(z) * z)

        x = torch.randn(1, 2, 5, 7)
        net = ResidualGate().eval()
        session = self.capture(net, x)
        np.save(self.data, torch.cat([x, -x]).numpy())
        for precision in ("int8", "both"):
            path = self.root / precision
            bundle = export_session(session, path, precision=precision, q28=True,
                                    activation_policy="static", calibration_data=self.data)
            m = bundle["manifest"]
            self.assertEqual(len(m["q28"]["fused_residuals"]), 1)
            self.assertNotIn("arm_channel_gates", m)  # A 2×2 plane has no full vector.
            self.assertEqual(list(m["q28"]["lookup_entries"].values()), [1023])
            self.assertEqual(len(m["q28"]["integer_operators"]), len(m["nodes"]) - 1)
            self.assertEqual(bundle["analysis"]["summary"]["deployed_parameter_bytes"],
                             m["parameter_bytes"])
            c = self.native(path, session, precision)
            for data in (x, -x, x * 0):
                target = net(data).numpy().ravel()
                np.testing.assert_allclose(c.run(data.numpy(), "run_quantized"),
                                           target, atol=.025, rtol=.02)
                if precision == "both":
                    np.testing.assert_allclose(c.run(data.numpy(), "run_fp32"),
                                               target, atol=2e-6)

    @torch.no_grad()
    def test_q28_activations_and_signed_byte_input(self):
        class Absolute(nn.Module):
            def forward(self, x):
                return x.abs()

        # Identity projections make the expected output directly observable.
        x = torch.arange(-128, 128).reshape(1, 1, -1).float() / 16
        raw = np.arange(256, dtype=np.uint8)
        np.save(self.data, x.numpy())
        activations = (nn.ReLU6(), nn.Hardsigmoid(), nn.Hardswish(), nn.SiLU(),
                       nn.GELU(), nn.GELU(approximate="tanh"), nn.Softplus(beta=2.),
                       nn.LeakyReLU(.15), nn.Sigmoid(), nn.Tanh(), Absolute())
        for i, activation in enumerate(activations):
            model = nn.Sequential(nn.Conv1d(1, 1, 1, bias=False), activation,
                                  nn.Conv1d(1, 1, 1, bias=False)).eval()
            model[0].weight.fill_(1.0)
            model[2].weight.fill_(1.0)
            session = self.capture(model, x)
            path = self.root / str(i)
            manifest = convert_checkpoint(self.file, path, q28=True, activation_policy="static",
                                          calibration_data=self.data, input_scale=1 / 16,
                                          input_zero_point=128)
            self.assertEqual(len(manifest["q28"]["lookup_entries"]), int(i >= 2))
            if i >= 2:
                size = 512 if isinstance(activation, (Absolute, nn.Tanh)) else 1023
                self.assertEqual(list(manifest["q28"]["lookup_storage_bytes"].values()), [size])
            c = self.native(path, session, opt="-Os" if i % 2 else "-O3")
            y = c.run(x.numpy(), "run_quantized")
            np.testing.assert_array_equal(c.run(raw, "run_int8"), y)
            np.testing.assert_allclose(y, model(x).numpy().ravel(), atol=.102)
            self.assertTrue(np.isfinite(c.run(x.numpy() * 100, "run_quantized")).all())

    @torch.no_grad()
    def test_mixed_lookup_grid_and_rounding_endpoints(self):
        class Absolute(nn.Module):
            def forward(self, x):
                return x.abs()

        model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 6),
                              Absolute(), nn.Linear(6, 5), nn.SiLU(), nn.Linear(5, 3))
        x = torch.randn(1, 4)
        session = self.capture(model, x)
        np.save(self.data, torch.cat((x, -x, 3 * x)).numpy())
        m = convert_checkpoint(self.file, self.package, q28=True,
                               activation_policy="static", calibration_data=self.data)
        q = m["q28"]
        self.assertEqual(list(q["lookup_storage_bytes"].values()), [512, 512, 1023])
        self.assertEqual(list(q["lookup_entries"].values()), [1023] * 3)
        with (self.package / "model.c").open("a", encoding="utf-8") as source:
            source.write("""
int32_t read_table(int32_t layer, int64_t accumulator)
{
    static const graph_q28_filter_t filters[] = {
        {.lookup = q28_lut_0, .lookup_parity = -1},
        {.lookup = q28_lut_2, .lookup_parity = 1},
        {.lookup = q28_lut_4, .lookup_parity = 0}
    };

    return graph_q28_store(&filters[layer], accumulator);
}
""")
        c = self.native(self.package, session)
        read = c.library.read_table
        read.argtypes = (ct.c_int32, ct.c_int64)
        read.restype = ct.c_int32
        cal = m["activation_calibration"]
        unit = 1 << cal["affine_fraction_bits"]
        probes = [i * (unit // 2) for i in range(-1024, 1025)] + [-2**63, 2**63 - 1]
        indices = [min(511, max(-511, round(Fraction(v, unit)))) for v in probes]
        for index, step in enumerate(cal["lookup_steps"].values()):
            values = torch.tensor(indices, dtype=torch.float64) * step["input"]
            expected = model[2 * index + 1](values) / step["output"]
            np.testing.assert_array_equal([read(index, v) for v in probes],
                                          expected.round().clamp(-127, 127).numpy())
        np.testing.assert_allclose(c.run(x.numpy(), "run_quantized"),
                                   model(x).flatten().numpy(), atol=.04, rtol=.03)

    @torch.no_grad()
    def test_q28_depthwise_multiplier_and_channel_scale(self):
        model = nn.Sequential(nn.Conv1d(2, 3, 1), nn.ReLU(), nn.Conv1d(3, 6, 3, groups=3),
                              nn.Hardswish(), nn.AvgPool1d(2), nn.Conv1d(6, 2, 1)).eval()
        x = torch.randn(1, 2, 17)
        session = self.capture(model, x)
        np.save(self.data, torch.cat([x, -x]).numpy())
        m = convert_checkpoint(self.file, self.package, activation_policy="static",
                               depthwise_per_channel=True, q28=True, calibration_data=self.data)
        self.assertEqual(len(m["q28"]["integer_operators"]), 5)
        c = self.native(self.package, session)
        for v in (x, -x):
            np.testing.assert_allclose(c.run(v.numpy(), "run_quantized"),
                                       model(v).numpy().ravel(), atol=.025, rtol=.02)

    @torch.no_grad()
    def test_static_q28_fused_max_matches_materialized_codes(self):
        """Compare the unchanged calibration and exact codes on both sides of a pool."""
        cases = (
            (nn.Conv1d, nn.BatchNorm1d, nn.MaxPool1d, (1, 2, 17), 1, 1, nn.Identity()),
            (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, (1, 2, 7, 9), 1, 1, nn.ReLU6()),
            (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, (1, 2, 5, 6), 2, 1, nn.Hardsigmoid()),
            (nn.Conv1d, nn.BatchNorm1d, nn.MaxPool1d, (1, 2, 15), 1, 2, nn.ReLU()),
        )
        for i, (conv, norm, pool, shape, dilation, stride, gate) in enumerate(cases):
            bn = norm(4)
            bn.weight.copy_(torch.tensor([-2., 0., 1., -.5]))
            bn.bias.copy_(torch.tensor([.1, .2, -.3, 0.]))
            model = nn.Sequential(
                conv(2, 4, 3, stride=stride, padding=dilation, dilation=dilation, groups=2),
                bn, gate, pool(2), conv(4, 5, 1), pool(2), nn.Flatten())
            x = torch.randn(shape)
            # A final projection keeps both maxima on integer edges.
            model.append(nn.Linear(model.eval()(x).numel(), 3))
            session = self.capture(model, x)
            np.save(self.data, torch.cat([x, -x]).numpy())
            args = dict(activation_policy="static", q28=True, calibration_data=self.data)
            base = self.root / f"unfused{i}"
            with patch("model_converter.graph_q28._static_pool", return_value=None):
                ref = convert_checkpoint(self.file, base, **args)
            expected = self.native(base, session, opt="-Os")
            for precision in ("int8", "both"):
                dest = self.root / f"pool{i}{precision}"
                result = export_session(session, dest, precision=precision,
                                        runtime_target="portable", **args)
                info = result["manifest"]
                self.assertEqual(len(info["q28"]["fused_max_pools"]), 2)
                self.assertEqual(info["activation_calibration"]["input_scales"],
                                 ref["activation_calibration"]["input_scales"])
                self.assertEqual(result["analysis"]["deployment"]["q28"], info["q28"])
                native = self.native(dest, session, precision)
                for frame in (x, -x, x * 0, x * 1e3, torch.randn_like(x)):
                    v = frame.numpy()
                    self.assertEqual(native.run(v, "run_quantized").tobytes(),
                                     expected.run(v, "run_quantized").tobytes())
                    if precision == "both":
                        np.testing.assert_allclose(native.run(v, "run_fp32"),
                                                   model(frame).numpy().ravel(),
                                                   rtol=2e-5, atol=2e-5)
                raw = np.random.default_rng(i).integers(256, size=shape, dtype=np.uint8)
                self.assertEqual(native.run(raw).tobytes(), expected.run(raw).tobytes())

    @torch.no_grad()
    def test_static_q28_fusion_requires_private_monotone_projection(self):
        class Fork(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Conv2d(1, 3, 3, padding=1)
                self.maximum = nn.MaxPool2d(2)
                self.mean = nn.AvgPool2d(2)
                self.head = nn.Conv2d(3, 2, 1)

            def forward(self, x):
                y = self.proj(x)
                return self.head(self.maximum(y) + self.mean(y))

        models = (Fork(), nn.Sequential(nn.Conv2d(1, 3, 3, padding=1), nn.SiLU(),
                                        nn.MaxPool2d(2), nn.Conv2d(3, 2, 1)))
        x = torch.randn(1, 1, 9, 11)
        np.save(self.data, torch.cat([x, -x]).numpy())
        for i, model in enumerate(models):
            session = self.capture(model, x)
            dest = self.root / f"separate{i}"
            info = convert_checkpoint(self.file, dest, q28=True,
                                      activation_policy="static", calibration_data=self.data)
            self.assertFalse(info["q28"]["fused_max_pools"])
            self.assertGreater(len(info["q28"]["integer_operators"]), 1)
            native = self.native(dest, session)
            np.testing.assert_allclose(native.run(x.numpy(), "run_quantized"),
                                       model(x).numpy().ravel(), rtol=.02, atol=.04)

    def test_pooled_sum_width_uses_the_final_encoder(self):
        """A 320-term bound needs the actual coefficients to fit a 24-bit slot."""
        from model_converter import graph_q28, quantization

        torch.manual_seed(43062)
        net = nn.Sequential(
            nn.Conv1d(64, 24, 5, bias=False), nn.BatchNorm1d(24), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(24, 32, 5, bias=False), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 48, 5, bias=False), nn.BatchNorm1d(48), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Linear(192, 48), nn.Linear(48, 4),
        )
        sample = self.capture(net, torch.zeros(1, 64, 64))
        self.assertGreaterEqual(320 * 255 * 128, 1 << 23)
        for method in ("mse", "refine"):
            with self.subTest(method=method):
                info = convert_checkpoint(self.file, self.root / method, precision="int8", q28=True,
                                          weight_scaling=method, mse_steps=21, mse_min_ratio=0.75,
                                          optimize="speed", ram_budget_bytes=6260)
                q = info["q28"]
                first = next(iter(q["dynamic_buffers"].values()))
                weight = sample.spec.arrays[sample.spec.metadata["nodes"][0]["params"]["weight"]]
                codes = quantization.quantize_rows(weight, method, 0.75, 21)[0]
                self.assertEqual(first["sum_magnitude_bound"], graph_q28.retained_bound(codes))
                self.assertEqual(first["sum_storage_bits"], 24)
                self.assertEqual(q["planning"]["extra_macs"], 0)

    @torch.no_grad()
    def test_pooled_tiles_match_generic_scan_with_negative_bn(self):
        """The offset-binary prefix and adaptive plane must preserve every output bit."""
        net = nn.Sequential(
            nn.Conv2d(16, 32, 3, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 12 * 12, 4),
        )
        net[1].weight[::3].neg_()
        net[0].weight[0].zero_()
        net[0].weight[1].fill_(-0.03125)
        session = self.capture(net, torch.zeros(1, 16, 26, 26))
        source = np.random.default_rng(7519).integers(256, size=(8, 16 * 26 * 26), dtype=np.uint8)
        for row, value in zip(source, (0, 128, 255)):
            row.fill(value)

        expected = None
        for budget in (24827, 21508):
            with self.subTest(budget=budget):
                folder = self.root / str(budget)
                info = convert_checkpoint(
                    self.file, folder, precision="int8", q28=True, optimize="manual",
                    input_scale=1 / 255, input_zero_point=0, ram_budget_bytes=budget,
                )
                first = next(iter(info["q28"]["dynamic_buffers"].values()))
                self.assertEqual(first["sum_storage_bits"], 24)
                self.assertEqual("adaptive_rows" in first, budget == 21508)
                code = (folder / "model.c").read_text(encoding="utf-8")
                self.assertIn("#define GRAPH_POOL_PH 2", code)
                for enabled in (0, 1):
                    flags = (f"-DNN_GRAPH_POOL_TILES={enabled}",)
                    native = ExportedModel(folder, session.spec, "int8", flags)
                    try:
                        actual = np.stack([native.run(row) for row in source]).tobytes()
                        if expected is None:
                            expected = actual
                        self.assertEqual(actual, expected)
                        self.assertLessEqual(native.library.ai_model_workspace_size(), budget)
                    finally:
                        native.close()

    @torch.no_grad()
    def test_pooled_sum_width_preserves_logits_and_limits(self):
        """The temporary width changes retention, never the arithmetic or public ABI."""
        from model_converter import graph_q28, graph_resources

        model = nn.Sequential(
            nn.Conv1d(32, 24, 5, bias=False), nn.BatchNorm1d(24), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(24, 32, 5, bias=False), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 48, 5, bias=False), nn.BatchNorm1d(48), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Linear(192, 48), nn.Linear(48, 4),
        )
        model[1].weight[::2] = -1.0
        session = self.capture(model, torch.randn(1, 32, 64))
        source = np.random.default_rng(53).integers(256, size=(9, 2048), dtype=np.uint8)
        for row, value in zip(source, (0, 128, 255)):
            row.fill(value)

        expected = None
        for limit, tail in ((None, 0), (3852, 4), (4332, 0), (3584, 12)):
            folder = self.root / str(limit)
            opts = dict(precision="int8", q28=True, optimize="manual", input_zero_point=128,
                        input_scale=1 / 128, ram_budget_bytes=limit)
            result = export_session(session, folder, **opts)
            q = result["manifest"]["q28"]
            self.assertEqual(q, result["analysis"]["deployment"]["q28"])
            layer = next(iter(q["dynamic_buffers"].values()))
            self.assertEqual(layer["recomputed_channels"], tail)
            code = (folder / "model.c").read_text(encoding="utf-8")
            self.assertEqual("#define GRAPH_POOL_PH 1" in code, limit in (3852, 4332))
            native = self.native(folder, session)
            actual = np.stack([native.run(row) for row in source]).tobytes()
            if limit is None:
                expected = actual
                self.assertNotIn("sum_storage_bits", layer)
                continue
            self.assertEqual(actual, expected)
            self.assertLessEqual(native.library.ai_model_workspace_size(), limit)
            if limit == 3584:
                policy = layer["adaptive_rows"]
                self.assertEqual(policy["band_bytes"], 24)
                self.assertEqual(policy["narrow_bytes"], 60)
                self.assertEqual(policy["exact_base_bytes"], 64)
                self.assertEqual(layer["admission"]["min_replay"], 0)
                self.assertEqual(layer["accumulator_bytes"], 1440)
                continue
            self.assertEqual(layer["sum_storage_bits"], 24)
            self.assertLessEqual(layer["sum_magnitude_bound"], 160 * 255 * 128)
            self.assertGreater(layer["sum_magnitude_bound"], 32767)
            self.assertEqual(layer["accumulator_bytes"], 3 * 30 * (24 - tail))
            if tail:
                self.assertEqual(layer["adaptive_rows"], {
                    "narrow_bytes": 64, "wide_bytes": 90, "max_retained": 24, "max_replay": 4,
                })
            else:
                self.assertNotIn("adaptive_rows", layer)
            stats = q["planning"]
            self.assertLess(stats["extra_macs"], stats["int32_extra_macs"])
            charge = 32 if tail else 12
            self.assertEqual(stats["codec_mac_equivalent"], charge * 30 * (24 - tail))
            self.assertGreater(stats["estimated_net_saved_macs"], 0)
            self.assertLessEqual(stats["retained_sum_io_bytes"], stats["int32_sum_io_bytes"])

        # One more term would exceed the signed 24-bit proof. Exercise the
        # boundary independently of the speed heuristic or the RAM ceiling.
        for terms in (257, 258):
            network = nn.Sequential(nn.Conv1d(terms, 8, 1), nn.ReLU(), nn.MaxPool1d(2),
                                    nn.Flatten(), nn.Linear(128, 2))
            graph = self.capture(network, torch.randn(1, terms, 32)).spec
            layout = graph_resources.plan_layout(graph, "int8", q28=True)
            bound = graph_q28.compact_sum_bound(graph, layout.plan, 0)
            self.assertEqual(bound, terms * 255 * 128 if terms == 257 else None)

    @torch.no_grad()
    def test_adaptive_rows_match_fixed_rows_on_signed_odd_windows(self):
        """Change row widths between calls, including negative BN and discarded tails."""
        from model_converter import graph_q28

        net = nn.Sequential(
            nn.Conv1d(24, 28, 7), nn.BatchNorm1d(28), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(28, 10, 3), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten(), nn.Linear(140, 5),
        )
        net[1].weight[::2] = -1
        session = self.capture(net, torch.randn(1, 24, 69))
        options = dict(precision="int8", q28=True, optimize="manual", ram_budget_bytes=3768)
        fixed = self.root / "fixed"
        with patch.object(graph_q28, "adaptive_rows", return_value={}):
            baseline = export_session(session, fixed, **options)["manifest"]
        candidate = export_session(session, self.package, **options)["manifest"]
        self.assertEqual(baseline["workspace_members"], candidate["workspace_members"])
        head = next(iter(candidate["q28"]["dynamic_buffers"].values()))
        self.assertEqual(head["adaptive_rows"], {
            "narrow_bytes": 66, "wide_bytes": 93, "max_retained": 28, "max_replay": 6,
        })

        reference = self.native(fixed, session)
        trial = self.native(self.package, session)
        values = np.random.default_rng(561).normal(size=(24, 24 * 69)).astype(np.float32)
        values[::4, 0] = 128
        values[1::6] = 0
        for sample in values:
            expected = reference.run(sample, "run_quantized")
            actual = trial.run(sample, "run_quantized")
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def _check_adaptive_projection(self, model, shape, budget, index, key):
        """Compile the old and adaptive paths with identical weights and allocation."""
        from model_converter import graph_q28

        session = self.capture(model, torch.randn(*shape))
        options = dict(precision="int8", q28=True, optimize="manual", ram_budget_bytes=budget)
        fixed = self.root / "reference"
        with patch.object(graph_q28, "adaptive_rows", return_value={}), \
                patch.object(graph_q28, "adaptive_matrix", return_value={}):
            baseline = export_session(session, fixed, **options)["manifest"]
        trial = export_session(session, self.package, **options)["manifest"]
        for field in ("workspace_members", "parameter_bytes", "weight_quantization"):
            self.assertEqual(trial[field], baseline[field])
        name = session.spec.metadata["nodes"][index]["name"]
        record = trial["q28"]["dynamic_buffers"][name]
        self.assertIn(key, record)
        self.assertEqual(record["peak_write_bytes"],
                         baseline["q28"]["dynamic_buffers"][name]["peak_write_bytes"])

        old = self.native(fixed, session)
        new = self.native(self.package, session)
        count = int(np.prod(shape))
        values = np.random.default_rng(981).normal(size=(16, count)).astype(np.float32)
        values[0] = 0
        values[1] = 1
        values[2] = -1
        values[3, ::2] = 127
        values[3, 1::2] = -128
        values[4:8] *= 1e-5
        for sample in values:
            expected = old.run(sample, "run_quantized")
            actual = new.run(sample, "run_quantized")
            self.assertEqual(actual.tobytes(), expected.tobytes())
        return record[key]

    @torch.no_grad()
    def test_retained_conv2d_odd_pool_and_negative_batchnorm(self):
        """Pool both axes, discard odd tails and reverse comparisons for negative gain."""
        model = nn.Sequential(
            nn.Conv2d(2, 17, 3, padding=1), nn.BatchNorm2d(17), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(17 * 7 * 6, 4),
        )
        model[1].weight[::2] = -1
        policy = self._check_adaptive_projection(model, (1, 2, 15, 13), 1600, 0, "adaptive_rows")
        self.assertEqual((policy["narrow_bytes"], policy["wide_bytes"]), (88, 126))

    @torch.no_grad()
    def test_neon_input_requires_large_dynamic_graph(self) -> None:
        """Keep small inputs, size-first exports and portable builds on the scalar path."""
        for label, count, target, goal, vector in (
            ("large", 257, "auto", "manual", True),
            ("edge", 256, "auto", "manual", True),
            ("small", 255, "auto", "manual", False),
            ("portable", 256, "portable", "manual", False),
            ("size", 256, "auto", "flash", False),
        ):
            with self.subTest(case=label):
                net = nn.Sequential(
                    nn.Conv1d(8, 8, 3), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(), nn.Linear(8, 4),
                )
                self.capture(net, torch.randn(1, 8, count))
                folder = self.root / label
                convert_checkpoint(self.file, folder, precision="int8", q28=True,
                                   optimize=goal, runtime_target=target)
                code = (folder / "model.c").read_text(encoding="utf-8")
                self.assertEqual("#define GRAPH_NEON_INPUT 1" in code, vector)

    @torch.no_grad()
    def test_fused_conv1d_uses_an_existing_word_reservation(self) -> None:
        """A narrow row need not require the planner to select a 24-bit layout."""
        model = nn.Sequential(
            nn.Conv1d(8, 24, 5), nn.BatchNorm1d(24), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Linear(24 * 30, 4),
        )
        model[1].weight[::2] = -1
        policy = self._check_adaptive_projection(
            model, (1, 8, 65), 1244, 0, "adaptive_rows",
        )
        self.assertEqual(policy["narrow_bytes"], 64)
        self.assertEqual(policy["wide_bytes"], 90)
        self.assertEqual(policy["max_replay"], 18)

    @torch.no_grad()
    def test_depthwise_output_only_tail(self) -> None:
        """Last three channels have room for codes, not for another INT32 plane."""
        model = nn.Sequential(
            nn.Conv2d(1, 36, 1), nn.ReLU(),
            nn.Conv2d(36, 36, 3, padding=1, groups=36), nn.BatchNorm2d(36), nn.ReLU(),
            nn.Conv2d(36, 4, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        model[3].weight[::2] = -1
        policy = self._check_adaptive_projection(
            model, (1, 1, 9, 9), 5984, 2, "adaptive_rows",
        )
        self.assertTrue(policy["direct_tail"])
        self.assertEqual(policy["max_replay"], 27)

    @torch.no_grad()
    def test_retained_depthwise_odd_plane_and_step_selection(self):
        """Exercise multiple mask words, per-input scales and the odd scalar tail."""
        model = nn.Sequential(
            nn.Conv2d(1, 35, 1), nn.ReLU(),
            nn.Conv2d(35, 35, 3, padding=1, groups=35), nn.BatchNorm2d(35), nn.ReLU(),
            nn.Conv2d(35, 5, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        model[3].weight[::2] = -1
        policy = self._check_adaptive_projection(model, (1, 1, 9, 7), 7200, 2, "adaptive_rows")
        self.assertTrue(policy["plane_scan"])
        self.assertEqual(policy["max_retained"], 34)

    @torch.no_grad()
    def test_retained_matrix_odd_bytes_and_partial_row(self):
        """A three-row projection can end its retained prefix inside a row."""
        model = nn.Sequential(nn.Linear(73, 65), nn.ReLU(), nn.Flatten(), nn.Linear(195, 5))
        policy = self._check_adaptive_projection(model, (1, 3, 73), 620, 0, "adaptive_matrix")
        self.assertEqual(policy, {"capacity_bytes": 195, "min_retained": 48,
                                  "max_retained": 97, "terms": 73})

    @torch.no_grad()
    def test_costed_prefix_keeps_logits_and_verifies_the_larger_write(self):
        """Every trial stays inside its arena, including partial records at odd row ends."""
        from model_converter import graph_resources
        from model_converter.graph_retention import matrix_costs

        # Two signed -128 operands yield +16384. Exactly 512 products do not fit.
        for terms in (511, 512):
            for target in ("m7", "a35", "portable"):
                _, report = matrix_costs(target, 195, terms, 348)
                self.assertEqual("s24" in report["cycle_range"], terms == 511)

        model = nn.Sequential(nn.Linear(196, 63), nn.ReLU(), nn.Flatten(), nn.Linear(252, 10))
        session = self.capture(model, torch.randn(1, 4, 196))
        reference = self.root / "original"
        opts = dict(precision="int8", q28=True, optimize="manual", ram_budget_bytes=1321)
        with patch.object(graph_resources, "_fit_prefixes", side_effect=lambda s, a, *args: a):
            export_session(session, reference, **opts)
        old = self.native(reference, session)
        samples = np.random.default_rng(439).normal(size=(10, 784)).astype("f")
        samples[0] = 0
        samples[1] = np.tile([-128, 127], 392)
        samples[2:5] *= 1e-7

        for target in ("auto", "cortex-a35", "cortex-m7", "portable"):
            package = self.root / target
            exported = export_session(session, package, runtime_target=target, **opts)
            manifest = exported["manifest"]
            self.assertEqual(exported["analysis"]["deployment"]["q28"], manifest["q28"])
            self.assertLessEqual(aligned_workspace(manifest["workspace_members"]), 1321)
            layer = next(iter(manifest["q28"]["dynamic_buffers"].values()))
            prefix = layer["adaptive_matrix"]
            if target == "portable":
                self.assertNotIn("prediction", prefix)
            else:
                self.assertEqual(prefix["codec"], "s24")
                self.assertGreater(prefix["capacity_bytes"], layer["output_bytes"])
                self.assertGreaterEqual(layer["peak_write_bytes"], prefix["capacity_bytes"])
                self.assertEqual(prefix["max_retained"], prefix["capacity_bytes"] // 3)
            new = self.native(package, session)
            for sample in samples:
                before = old.run(sample, "run_quantized")
                after = new.run(sample, "run_quantized")
                self.assertEqual(before.tobytes(), after.tobytes())

    @torch.no_grad()
    def test_optional_silu_table_has_a_separate_error_contract(self):
        """Compile the emitted C99 opt-in and compare every signed code at each step."""
        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU(),
                              nn.Conv2d(8, 8, 1), nn.BatchNorm2d(8), nn.Hardswish(),
                              nn.Flatten(), nn.Linear(512, 10))
        session = self.capture(model, torch.randn(1, 1, 8, 8))
        export_session(session, self.package, precision="int8", q28=True,
                       optimize="manual", ram_budget_bytes=1028)
        with (self.package / "model.c").open("a", encoding="utf-8") as c:
            c.write("""
int32_t compare_silu(float step)
{
    int8_t exact[256];
    int8_t lut[258] = {0};
    int8_t codes[256];

    for (int32_t i = 0; i < 256; i++) {
        codes[i] = (int8_t)(i - 128);
    }

    nn_build_silu_s8_table(nn_silu_scale_q48(step), exact);
    graph_post_silu(codes, 256, step, lut + 1);
    for (int32_t i = 0; i < 256; i++) {
        const int32_t error = (int32_t)codes[i] - exact[i];

        if (error < -1 || error > 1 || (step > 8.0f && error != 0)) {
            return i + 1;
        }
    }

    return lut[0] || lut[257];
}
""")
        native = ExportedModel(self.package, session.spec, "int8", ("-O3", "-DAI4C_APPROX_SILU=1"))
        self.addCleanup(native.close)
        compare = native.library.compare_silu
        compare.argtypes = [ct.c_float]
        compare.restype = ct.c_int32
        for step in [2**-14, 2**-13, 0.125, 8.0, 16.0, *np.geomspace(2**-13, 8, 128)]:
            self.assertEqual(compare(float(step)), 0, step)


    def test_retention_rejects_an_insufficient_decode_gap(self):
        """A replayed output must have room for an entire last raw scan."""
        from model_converter import graph_q28, graph_resources

        model = nn.Sequential(
            nn.Conv2d(1, 19, 3, padding=1), nn.ReLU(), nn.Conv2d(19, 5, 1),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        spec = self.capture(model, torch.randn(1, 1, 9, 11)).spec
        plan = graph_resources.plan_layout(spec, "int8", q28=True).plan
        plan.recompute[0] = 14
        self.assertFalse(graph_q28.adaptive_rows(spec, plan, 0))
        plan.recompute[0] = 13
        self.assertTrue(graph_q28.adaptive_rows(spec, plan, 0)["plane_scan"])


    def test_lossless_width_and_final_code_guard(self) -> None:
        """Check signed endpoints, odd planes, zero peaks and a changed encoder."""
        from model_converter import graph_q28, graph_replay

        widths = ((0, 2), (32767, 2), (32768, 3), (8388607, 3))
        for bound, width in widths:
            self.assertEqual(graph_q28.sum_width(bound), width)
        for bad in (-1, 8388608):
            with self.assertRaises(ConversionError):
                graph_q28.sum_width(bad)
        extreme = np.array([[[-128, 127]], [[-2, 1]]], dtype=np.int8)
        self.assertEqual(graph_q28.retained_bound(extreme), 255 * 255)
        with self.assertRaises(ConversionError):
            graph_q28.retained_bound(extreme.astype(np.uint8))
        layer = graph_replay.Projection(8, 31, 4096, False, True, 2)
        self.assertEqual(layer.write_words(1), 109)
        self.assertEqual(graph_replay.codec_cost(layer, 1), 7 * 31 * 16)

        conv = nn.Conv1d(32, 24, 5, bias=False)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, 0, 0] = 1
        model = nn.Sequential(conv, nn.ReLU(), nn.MaxPool1d(2), nn.Flatten(), nn.Linear(24 * 31, 3))
        session = self.capture(model, torch.rand(1, 32, 66))
        source = np.random.default_rng(15).integers(256, size=(7, 32 * 66), dtype=np.uint8)
        source[0].fill(0)
        source[1].fill(255)
        for limit in (None, 3652):
            folder = self.root / str(limit)
            opts = dict(precision="int8", q28=True, optimize="manual", ram_budget_bytes=limit,
                        input_scale=1 / 255)
            report = export_session(session, folder, **opts)["manifest"]["q28"]
            native = self.native(folder, session)
            actual = np.stack([native.run(row) for row in source]).tobytes()
            if limit is None:
                expected = actual
                continue
            self.assertEqual(expected, actual)
            buf = next(iter(report["dynamic_buffers"].values()))
            self.assertEqual(buf["sum_storage_bits"], 16)
            self.assertEqual(buf["sum_magnitude_bound"], 255 * 127)
            self.assertLessEqual(native.library.ai_model_workspace_size(), limit)

        with patch.object(graph_q28, "quantize_rows", return_value=(np.zeros((24, 32, 5), np.int8),)):
            with self.assertRaisesRegex(ConversionError, "exceed retained sum proof"):
                export_session(session, self.package, **opts)

    def test_mixed_widths_and_budgeted_core_selection(self) -> None:
        """Exercise both compact readers together, then isolate the last replay."""
        conv = nn.Conv1d(32, 32, 5, bias=False)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, 1, 0] = -1
        model = nn.Sequential(conv, nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32, 96, 5),
                              nn.ReLU(), nn.MaxPool1d(2), nn.Flatten(), nn.Linear(96 * 13, 5))
        session = self.capture(model, torch.randn(1, 32, 64))
        source = np.random.default_rng(31).integers(256, size=(8, 2048), dtype=np.uint8)
        opts = dict(precision="int8", optimize="manual", q28=True, input_zero_point=128,
                    input_scale=1 / 128)
        for limit in (None, 3308):
            folder = self.root / str(limit)
            report = export_session(session, folder, ram_budget_bytes=limit, **opts)["manifest"]["q28"]
            native = self.native(folder, session)
            actual = np.stack([native.run(row) for row in source]).tobytes()
            if limit is None:
                expected = actual
                continue
            self.assertEqual(expected, actual)
            widths = [b["sum_storage_bits"] for b in report["dynamic_buffers"].values()
                      if "sum_storage_bits" in b]
            self.assertEqual(widths, [16, 24])

        model = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Conv2d(32, 112, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Flatten(), nn.Linear(1792, 10))
        session = self.capture(model, torch.rand(1, 1, 16, 16))
        for target, tail in (("cortex-a35", 1), ("cortex-m7", 0), ("cortex-m7-no-dsp", 1)):
            report = export_session(session, self.root / target, ram_budget_bytes=9156,
                                    runtime_target=target, **opts)["manifest"]["q28"]
            self.assertEqual(report["planning"]["extra_macs"], tail * 18432)
            self.assertEqual(report["planning"]["rejected_on_codec_cost"], tail)

    def test_signed_gate_index_ties_and_signed_extremes(self):
        """Check the emitted fast path against integer division including INT64_MIN."""
        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU(),
                              nn.Conv2d(8, 8, 1), nn.BatchNorm2d(8), nn.Hardswish(),
                              nn.Flatten(), nn.Linear(512, 10))
        session = self.capture(model, torch.randn(1, 1, 8, 8))
        result = export_session(session, self.package, precision="int8", q28=True,
                                optimize="manual", ram_budget_bytes=1028)
        plan = result["manifest"]["q28"]["signed_gate_index"]
        self.assertEqual(plan["compile_switch"], "AI4C_GATE_INDEX")
        with (self.package / "model.c").open("a", encoding="utf-8") as source:
            source.write("""
int32_t check_index(int64_t x)
{
    return graph_signed_gate_code(x);
}
""")
        native = ExportedModel(self.package, session.spec, "int8", ("-DAI4C_GATE_INDEX=1",))
        self.addCleanup(native.close)
        index = native.library.check_index
        index.argtypes = (ct.c_int64,)
        index.restype = ct.c_int32
        scale = 1 << 28
        values = [-(1 << 63), (1 << 63) - 1, -1, 0, 1]
        for k in range(-260, 261):
            values.extend(k * scale + scale // 2 + i for i in (-1, 0, 1))
        for value in values:
            expected = max(-127, min(127, round(Fraction(value, scale))))
            self.assertEqual(index(value), expected, value)

    def test_bitmap_linear_exact_bytes_and_studio_budget(self):
        """One compressed projector and one ordinary classifier share a graph."""
        dense = nn.Linear(64, 512)
        with torch.no_grad():
            dense.weight[::2].zero_()
            dense.weight[1::2, 1::2] = 0
        model = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
                              nn.Conv2d(32, 64, 3, padding=1), nn.AdaptiveAvgPool2d(1),
                              nn.Flatten(), dense, nn.Hardswish(), nn.Linear(512, 10))
        session = self.capture(model, torch.randn(1, 3, 16, 16))
        common = dict(precision="int8", q28=True)
        original = self.root / "dense"
        baseline = export_session(session, original, optimize="manual", **common)["manifest"]
        self.assertNotIn("sparse_linear", baseline)
        result = export_session(session, self.package, optimize="flash", **common)
        info = result["manifest"]
        summary = info["sparse_linear"]
        self.assertEqual(summary["format"], "block_bitmap_s8_v2")
        self.assertEqual(len(summary["layers"]), 1)
        layer = next(iter(summary["layers"].values()))
        self.assertEqual(layer["block_columns"], 32)
        self.assertEqual(layer["stored_bytes"], 64 * 512 // 8 + layer["nonzeros"])
        self.assertEqual(summary, result["analysis"]["deployment"]["sparse_linear"])
        self.assertEqual(info["parameter_bytes"], baseline["parameter_bytes"] - summary["saved_bytes"])
        self.assertEqual(info["workspace_members"], baseline["workspace_members"])
        control, actual = self.native(original, session), self.native(self.package, session)
        rng = np.random.default_rng(123)
        for sample in (np.zeros(768), np.ones(768), rng.normal(size=768), rng.normal(size=768) * 1e-6):
            vector = sample.astype(np.float32)
            self.assertEqual(actual.run(vector, "run_quantized").tobytes(),
                             control.run(vector, "run_quantized").tobytes())

    def test_bitmap_guard_and_bit_order(self):
        """Codes in ragged rows or MAC-heavy graphs must not trigger bitmap decoding."""
        from model_converter.graph_sparse import encode

        row = np.array([[127, 0, -1] + [0] * 12 + [-127]], dtype=np.int8)
        self.assertEqual(encode(row).tobytes(), bytes([5, 128, 127, 255, 129]))
        with self.assertRaises(ConversionError):
            encode(row[:, :-1])
        with self.assertRaises(ConversionError):
            encode(row.astype(np.int16))
        with self.assertRaises(ConversionError):
            encode(row[:, :0])
        model = nn.Sequential(nn.Linear(128, 512))
        with torch.no_grad():
            model[0].weight[:, ::2] = 0
        session = self.capture(model, torch.randn(1, 128))
        result = export_session(session, self.package, precision="int8", optimize="flash")
        self.assertNotIn("sparse_linear", result["manifest"])

    def test_bitmap_blocks_do_not_cross_rows_or_chunks(self) -> None:
        """Decode independently, including empty blocks, unaligned starts and chunk boundaries."""
        from model_converter.graph_sparse import encode

        rng = np.random.default_rng(48)
        for width, block in ((16, 16), (48, 16), (64, 32), (96, 32)):
            codes = rng.integers(-127, 128, (4101, width), dtype=np.int8)
            codes[rng.random(codes.shape) < 0.5] = 0
            codes[::17] = 0
            codes[-1] = 0
            codes[-1, -1] = -127
            packed = encode(codes)
            rebuilt = np.zeros_like(codes)
            pos = 0
            for target in rebuilt.reshape(-1, block):
                mask = int.from_bytes(packed[pos:pos + block // 8].tobytes(), "little")
                pos += block // 8
                while mask:
                    column = (mask & -mask).bit_length() - 1
                    target[column] = packed[pos]
                    pos += 1
                    mask &= mask - 1
            self.assertEqual(pos, codes.size // 8 + np.count_nonzero(codes))
            self.assertEqual(pos, packed.size)
            np.testing.assert_array_equal(rebuilt, codes)


    def test_post_replay_gate_lifetimes_and_exact_codes(self):
        """One table uses the written tail, the other must wait for the last input read."""
        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU(),
                              nn.Conv2d(8, 8, 1), nn.BatchNorm2d(8), nn.Hardswish(),
                              nn.Flatten(), nn.Linear(512, 10))
        session = self.capture(model, torch.randn(1, 1, 8, 8))
        options = dict(precision="int8", q28=True, optimize="manual", ram_budget_bytes=1028)
        reference = self.root / "reference"
        export_session(session, reference, runtime_target="portable", **options)
        control = self.native(reference, session)
        result = export_session(session, self.package, **options)
        info = result["manifest"]["q28"]
        self.assertEqual(result["analysis"]["deployment"]["q28"], info)
        tables = [v["post_gate_table"] for v in info["dynamic_buffers"].values()]
        self.assertEqual(tables, [
            {"offset_bytes": 512, "size_bytes": 256, "source": "released_sums"},
            {"offset_bytes": 0, "size_bytes": 256, "source": "last_input"},
        ])
        # Test the actual emitted routines with odd, unaligned buffers and both sentinels.
        with (self.package / "model.c").open("a", encoding="utf-8") as source:
            source.write("""
int32_t check_post_gate(float step, int32_t silu)
{
    const float bounded = step < 3.0f ? step : 3.0f;
    const int64_t slope = graph_q28_round(bounded * (268435456.0f / 6.0f));
    int8_t block[518] = {0};
    int8_t *codes = block + 1;

    for (int i = 0; i < 259; ++i) {
        codes[i] = (int8_t)((i % 256) - 128);
    }

    if (silu) {
        graph_post_silu(codes, 259, step, block + 261);
    } else {
        graph_post_hardswish(codes, 259, step, block + 261);
    }

    for (int i = 0; i < 259; ++i) {
        const int8_t q = (int8_t)((i % 256) - 128);
        const int64_t gate = (INT64_C(1) << 27) + q * slope;
        int8_t expected = q;

        if (silu) {
            expected = nn_silu_s8_code(q, nn_silu_scale_q48(step));
        } else if (gate < (INT64_C(1) << 28)) {
            expected = gate <= 0 ? 0 : graph_q28_code(q * gate, 0);
        }

        if (codes[i] != expected) {
            return i + 1;
        }
    }

    return block[0] || block[260] || block[517];
}
""")
        # Exercise the same gate with the compact path forced on a portable host.
        compact = ExportedModel(self.package, session.spec, "int8", ("-DAI4C_COMPACT_SILU=1",))
        try:
            evaluate = compact.library.check_post_gate
            evaluate.argtypes = (ct.c_float, ct.c_int32)
            evaluate.restype = ct.c_int32
            for n in range(1, 129):
                # Include the change of direction of the tail recurrence as well
                # as the actual rounding boundaries, on both sides of each key.
                boundaries = [1309 / (1024 * (n - 0.5))]
                for k in range(n // 2):
                    boundaries.append(np.log((2 * n - 2 * k - 1) / (2 * k + 1)) / n)
                for step in map(np.float32, boundaries):
                    for scale in (np.nextafter(step, np.float32(0)), step,
                                  np.nextafter(step, np.float32(np.inf))):
                        self.assertEqual(evaluate(scale, 1), 0, (n, scale))
        finally:
            compact.close()
        native = self.native(self.package, session)
        self.assertEqual(native.library.ai_model_workspace_size(), 1028)
        check = native.library.check_post_gate
        check.argtypes = (ct.c_float, ct.c_int32)
        check.restype = ct.c_int32
        steps = [0, 1e-12, 2 ** -13, 3, 10, 2 ** 15]
        steps.extend(k * 6 / 2 ** 28 for k in (1, 8191, 8192, 8193))
        for step in steps:
            for scale in (np.float32(step), np.nextafter(np.float32(step), np.float32(np.inf))):
                for mode in (0, 1):
                    self.assertEqual(check(scale, mode), 0, (scale, mode))
        for row in (np.zeros(64), np.full(64, 255), np.arange(64) * 4):
            x = row.astype(np.uint8)
            self.assertEqual(control.run(x).tobytes(), native.run(x).tobytes())

    def test_post_replay_rejects_a_live_view_or_short_allocation(self):
        from types import SimpleNamespace

        from model_converter.graph_memory import ArenaTrace
        from model_converter.graph_q28 import post_gate_tables

        spec = SimpleNamespace(metadata={"nodes": [
            {}, {}, {"op": "conv1d", "inputs": [1], "shape": [1, 8, 64]},
        ]})
        plan = SimpleNamespace(
            allow_post_gates=True, recompute={2: 6}, scales={}, direct_pool=None,
            unsigned_head=None, channel_readers={}, channel_tiles={}, per_channel={},
            packed={}, channel_links={}, resize_convs={},
            q28={0: SimpleNamespace(activation="identity"),
                 2: SimpleNamespace(activation="silu", pool=None, relu=False)},
            dynamic_units={0: SimpleNamespace(end=1, readers=(2,)), 2: SimpleNamespace(end=2)},
        )
        offsets = {0: 0, 1: 0, 2: 64}
        for end, words, expected in ((2, 64, {2: (0, "last_input")}), (3, 64, {}), (2, 63, {})):
            trace = ArenaTrace({0: 0, 1: 0, 2: 2}, {0: 2, 1: end, 2: 3},
                               {0: words, 1: words, 2: 128}, {2: 128}, [], {})
            trace.verify(offsets, 192)
            self.assertEqual(post_gate_tables(spec, plan, offsets, trace), expected)

    def test_post_replay_dispatch_requires_a_qualified_target_and_replay(self):
        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.SiLU(),
                              nn.Conv2d(8, 8, 1), nn.SiLU(), nn.Flatten(), nn.Linear(512, 10))
        session = self.capture(model, torch.randn(1, 1, 8, 8))
        for target, budget, enabled in (("cortex-m7", 1028, True), ("cortex-a35", 1028, True),
                                        ("portable", 1028, False), ("auto", 2564, False),
                                        ("cortex-m7-no-dsp", 1028, False)):
            result = export_session(session, self.root / target, precision="int8", q28=True,
                                    runtime_target=target, optimize="manual", ram_budget_bytes=budget)
            buffers = result["manifest"]["q28"]["dynamic_buffers"]
            self.assertEqual(["post_gate_table" in unit for unit in buffers.values()],
                             [enabled, enabled], target)

    def test_replay_gate_dispatch_checks_tail_and_available_space(self):
        """A saved prefix must hold all final codes and a disjoint temporary table."""
        from types import SimpleNamespace

        from model_converter import graph_kernels, graph_q28

        def flags_for(activation, saved, independent=False, plane=64):
            nodes = [{"op": "conv1d", "shape": [1, 8, plane]}]
            edge = graph_q28.Edge(1, None, False, None, activation)
            plan = SimpleNamespace(direct_pool=None, q28={0: edge}, recompute={0: 8 - saved},
                                   channel_links={0: 1} if independent else {})
            flags = {}
            graph_kernels._schedule_gate_tables(flags, plan, nodes)
            return flags

        self.assertNotIn("REPLAY_TABLE", flags_for("silu", 2))
        self.assertIn("M7_REPLAY_TABLE", flags_for("silu", 3))
        self.assertIn("M7_REPLAY_TABLE", flags_for("silu", 6))
        self.assertNotIn("M7_REPLAY_TABLE", flags_for("silu", 7))
        self.assertNotIn("M7_REPLAY_TABLE", flags_for("hardswish", 4))
        self.assertIn("REPLAY_TABLE", flags_for("hardswish", 4))
        self.assertNotIn("PLANE_TABLE", flags_for("silu", 4, True, 255))
        self.assertIn("PLANE_TABLE", flags_for("silu", 4, True, 256))

    @torch.no_grad()
    def test_dynamic_q28_budget_preserves_every_score(self):
        """The first layer has the largest buffer, the second has the most MACs."""
        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Conv2d(8, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Flatten(), nn.Linear(48, 10)).eval()
        x = torch.randn(1, 1, 8, 8)
        session = self.capture(model, x)
        source = np.random.default_rng(25).integers(256, size=(16, 64), dtype=np.uint8)
        source[0].fill(0)
        source[1].fill(255)
        baseline = None
        for size, tails in ((580, [0, 0]), (324, [4, 0]), (196, [6, 8])):
            directory = self.root / str(size)
            opts = {"precision": "int8", "q28": True, "ram_budget_bytes": size}
            report = export_session(session, directory, **opts)
            manifest = report["manifest"]
            self.assertEqual(report["analysis"]["deployment"]["q28"], manifest["q28"])
            self.assertEqual(manifest["deployment_budget"]["workspace_bytes_aligned"], size)
            buffers = list(manifest["q28"]["dynamic_buffers"].values())
            windows = manifest["q28"]["kernel_candidates"]["layer_windows"]
            self.assertEqual([r["index"] for r in windows if r["pool3"]],
                             [0] if tails[0] == 0 else [])
            self.assertEqual([entry["dot_passes"] for entry in buffers],
                             [1 + int(t > 0) for t in tails])
            self.assertEqual([entry["recomputed_channels"] for entry in buffers], tails)
            self.assertEqual([entry["output_bytes"] for entry in buffers], [128, 48])
            self.assertEqual([entry["extra_macs"] for entry in buffers],
                             [tails[0] * 576, tails[1] * 1152])
            self.assertEqual(manifest["q28"]["planning"]["extra_macs"],
                             sum(item["extra_macs"] for item in buffers))
            native = self.native(directory, session)
            self.assertEqual(native.library.ai_model_workspace_size(), size)
            scores = np.stack([native.run(row) for row in source])
            floating = native.run(x.numpy(), "run_quantized")
            if baseline is None:
                baseline = scores, floating
            self.assertEqual(scores.tobytes(), baseline[0].tobytes())
            self.assertEqual(floating.tobytes(), baseline[1].tobytes())
            np.testing.assert_allclose(floating, model(x).numpy()[0], atol=.025, rtol=.02)

            # The loop-shape switch cannot disable a required partial replay.
            native.close()
            alternate = ExportedModel(directory, session.spec, "int8", (
                "-DNN_GRAPH_KEEP_REPLAY=1", "-DNN_GRAPH_USE_WINDOW=0",
                "-DNN_GRAPH_PACKED_REFERENCE=1", "-DNN_GRAPH_POOL3_LAYER=-1",
            ))
            try:
                other = np.stack([alternate.run(row) for row in source])
                self.assertEqual(other.tobytes(), scores.tobytes())
                self.assertEqual(alternate.library.ai_model_workspace_size(), size)
            finally:
                alternate.close()

        with self.assertRaisesRegex(ConversionError, "196 B"):
            convert_checkpoint(self.file, self.package, q28=True, ram_budget_bytes=195)
        self.assertFalse(self.package.exists())

    @torch.no_grad()
    def test_dynamic_q28_relocates_live_bytes_before_replaying_channels(self):
        """Recover a contiguous INT32 span without sacrificing packed kernels."""
        layers = []
        for cin, cout in ((1, 4), (4, 8), (8, 16)):
            layers.extend([nn.Conv1d(cin, cout, 5), nn.BatchNorm1d(cout), nn.ReLU(),
                           nn.MaxPool1d(2)])
        model = nn.Sequential(*layers, nn.Flatten(), nn.Linear(4032, 32),
                              nn.ReLU(), nn.Linear(32, 4))
        session = self.capture(model, torch.randn(1, 1, 2048))
        source = np.random.default_rng(77).integers(256, size=(12, 2048), dtype=np.uint8)
        source[0].fill(0)
        source[1].fill(255)
        baseline = None
        for limit in (24292, 21676, 21675):
            out = self.root / str(limit)
            result = export_session(session, out, precision="int8", q28=True,
                                    ram_budget_bytes=limit)
            q28 = result["manifest"]["q28"]
            self.assertEqual(q28, result["analysis"]["deployment"]["q28"])
            stats = q28["planning"]
            self.assertLessEqual(stats["workspace_bytes"], limit)
            if limit == 21676:
                move = stats["pool_relocation"]
                self.assertEqual(move["bytes"], 4072)
                self.assertEqual(move["strategy"], "direct")
                self.assertEqual(move["copy_bytes"], 0)
                self.assertGreaterEqual(abs(move["to_offset_bytes"] - move["from_offset_bytes"]),
                                        move["bytes"])
            else:
                self.assertNotIn("pool_relocation", stats)
            if limit >= 21676:
                self.assertEqual(stats["extra_macs"], 0)
                self.assertEqual(sum("packed_offset_bytes" in b
                                     for b in q28["dynamic_buffers"].values()), 2)
            else:
                self.assertGreater(stats["extra_macs"], 0)
            for flag in ("-DNN_FORCE_PORTABLE=1", "-DNN_GRAPH_PACKED_REFERENCE=1"):
                native = ExportedModel(out, session.spec, "int8", ("-O3", flag))
                try:
                    size = native.library.ai_model_workspace_size()
                    self.assertEqual(size, stats["workspace_bytes"])
                    scores = np.stack([native.run(row) for row in source]).tobytes()
                finally:
                    native.close()
                if baseline is None:
                    baseline = scores
                self.assertEqual(scores, baseline)

    @torch.no_grad()
    def test_dynamic_q28_bounds_copy_cost_on_fragmented_images(self):
        """Write 10,368 codes directly to the released prefix instead of replay or copy."""
        layers = []
        for cin, cout in ((1, 8), (8, 32), (32, 128)):
            layers.extend([nn.Conv2d(cin, cout, 3), nn.BatchNorm2d(cout), nn.ReLU(),
                           nn.MaxPool2d(2)])
        model = nn.Sequential(*layers, nn.Conv2d(128, 4, 1), nn.AdaptiveAvgPool2d(1),
                              nn.Flatten(), nn.Linear(4, 3))
        session = self.capture(model, torch.randn(1, 1, 80, 80))
        opts = dict(precision="int8", q28=True, ram_budget_bytes=55307)
        analysis = analyze_session(session, **opts)
        stats = analysis["deployment"]["q28"]["planning"]
        self.assertEqual(stats["pool_relocation"]["bytes"], 10368)
        self.assertEqual(stats["pool_relocation"]["copy_bytes"], 0)
        self.assertEqual(stats["extra_macs"], 0)
        self.assertEqual(stats["workspace_bytes"], 55076)
        meta = convert_checkpoint(self.file, self.package, **opts)
        self.assertEqual(meta["q28"]["planning"], stats)
        original = self.root / "original"
        convert_checkpoint(self.file, original, precision="int8", q28=True)
        normal = self.native(original, session)
        frames = np.random.default_rng(733).integers(256, size=(4, 6400), dtype=np.uint8)
        frames[0].fill(0)
        frames[1].fill(255)
        reference = [normal.run(x).tobytes() for x in frames]
        for flags in (("-DNN_FORCE_PORTABLE=1",), ("-DNN_GRAPH_PACKED_REFERENCE=1",
                                                    "-DNN_GRAPH_POOL3_LAYER=-1")):
            test = ExportedModel(self.package, session.spec, "int8", ("-O3", *flags))
            try:
                self.assertEqual([test.run(x).tobytes() for x in frames], reference)
            finally:
                test.close()

    @torch.no_grad()
    def test_dynamic_q28_pool_ignores_odd_tail(self):
        """After a negative BN the retained signed magnitude must come from a winning cell."""
        bn = nn.BatchNorm1d(1)
        bn.weight.fill_(-1.)
        model = nn.Sequential(nn.Conv1d(1, 1, 1, bias=False), bn, nn.MaxPool1d(2),
                              nn.Conv1d(1, 1, 1, bias=False))
        model[0].weight.fill_(1.)
        model[3].weight.fill_(1.)
        x = torch.tensor([[[1., 127., -2., 126., 3., 4., -127.]]])
        session = self.capture(model, x)
        for mode in ("int8", "both"):
            path = self.root / mode
            convert_checkpoint(self.file, path, q28=True, precision=mode)
            c = self.native(path, session, mode, "-Os")
            np.testing.assert_allclose(c.run(x.numpy(), "run_quantized"),
                                       model(x).numpy().ravel(), atol=.011)

    @torch.no_grad()
    def test_layer_schedule_grouped_pool_signed_bn_and_odd_tails(self):
        """Every selection must preserve the full output, including negative BN and padding."""
        x = torch.randn(1, 4, 15, 27)
        bn = nn.BatchNorm2d(8)
        bn.weight[::2].fill_(-1.25)
        bn.weight[1] = 0.
        model = nn.Sequential(nn.Conv2d(4, 8, 3, groups=2, padding=1), bn, nn.ReLU6(),
                              nn.MaxPool2d(2), nn.Conv2d(8, 6, 3), nn.MaxPool2d(2),
                              nn.Conv2d(6, 3, 1))
        session = self.capture(model, x)
        meta = convert_checkpoint(self.file, self.package, precision="int8", q28=True)
        rows = meta["q28"]["kernel_candidates"]["layer_windows"]
        self.assertEqual([r["index"] for r in rows if r["pool3"]], [0, 4])
        frames = np.random.default_rng(772).integers(256, size=(8, x.numel()), dtype=np.uint8)
        frames[0].fill(0)
        frames[1].fill(255)
        frames[2] = np.arange(x.numel()) % 256
        expected = None
        for index in (None, 0, 4, -1):
            flags = ["-O3", "-Wundef"]
            if index is not None:
                flags += ["-DNN_GRAPH_PACKED_REFERENCE=1", f"-DNN_GRAPH_POOL3_LAYER={index}"]
            native = ExportedModel(self.package, session.spec, "int8", tuple(flags))
            try:
                result = [native.run(frame).tobytes() for frame in frames]
                result.extend(native.run(t.numpy(), "run_quantized").tobytes() for t in (x, -x))
                result.append(native.library.ai_model_workspace_size())
                if expected is None:
                    expected = result
                self.assertEqual(result, expected)
            finally:
                native.close()

    @torch.no_grad()
    def test_dynamic_q28_odd_grouped_pool_with_live_skip(self):
        """A float skip remains live across compacted sums and a fused signed pool."""
        class Skip(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(nn.Conv2d(2, 6, 3, padding=2, dilation=2, groups=2),
                                          nn.BatchNorm2d(6), nn.MaxPool2d(2),
                                          nn.Conv2d(6, 2, 1))
                self.body[1].weight[::2].fill_(-1.25)
                self.skip = nn.AvgPool2d(2)

            def forward(self, x):
                return self.skip(x) + self.body(x)

        model = Skip().eval()
        x = torch.randn(1, 2, 7, 11)
        session = self.capture(model, x)
        ref = analyze_session(session, precision="int8", q28=True, ram_budget_bytes=0)
        cap = aligned_workspace(ref["deployment"]["workspace_members"])
        exported = convert_checkpoint(self.file, self.package, q28=True)
        self.assertFalse(any(row["pool3"] for row in
                             exported["q28"]["kernel_candidates"]["layer_windows"]))
        low = self.root / "low"
        m = convert_checkpoint(self.file, low, q28=True, ram_budget_bytes=cap,
                               runtime_target="portable")
        buffers = m["q28"]["dynamic_buffers"]
        self.assertEqual(next(iter(buffers.values()))["output_bytes"], 90)
        a, b = self.native(self.package, session), self.native(low, session, opt="-Os")
        for frame in (x, -x, x * 0, torch.randn_like(x)):
            expected = model(frame).numpy().ravel()
            result = a.run(frame.numpy(), "run_quantized")
            np.testing.assert_allclose(result, expected, atol=.04, rtol=.02)
            self.assertEqual(result.tobytes(), b.run(frame.numpy(), "run_quantized").tobytes())

    @torch.no_grad()
    def test_dynamic_q28_gates_and_dense_replay(self):
        """Large signed hidden layers force a second multirow projection in a small arena."""
        class Absolute(nn.Module):
            def forward(self, x):
                return x.abs()

        x = torch.randn(1, 3, 7)
        gates = (nn.Hardswish(), nn.SiLU(), nn.ReLU6(), nn.Hardsigmoid(),
                 nn.Sigmoid(), nn.Tanh(), Absolute())
        for i, act in enumerate(gates):
            model = nn.Sequential(nn.Linear(7, 64), act, nn.Linear(64, 4))
            session = self.capture(model, x)
            baseline = self.root / f"retained{i}"
            replay = self.root / f"replayed{i}"
            convert_checkpoint(self.file, baseline, q28=True)
            budget = analyze_session(session, precision="int8", q28=True, ram_budget_bytes=0)
            limit = aligned_workspace(budget["deployment"]["workspace_members"])
            m = convert_checkpoint(self.file, replay, q28=True, ram_budget_bytes=limit)
            first = next(iter(m["q28"]["dynamic_buffers"].values()))
            self.assertEqual(first["dot_passes"], 2)
            a, b = self.native(baseline, session), self.native(replay, session)
            for sample in (x, -x, x * 0, x * 10):
                out = a.run(sample.numpy(), "run_quantized")
                self.assertEqual(out.tobytes(), b.run(sample.numpy(), "run_quantized").tobytes())
                np.testing.assert_allclose(out, model(sample).numpy().ravel(),
                                           atol=.025 * max(1, sample.abs().max().item()), rtol=.02)

    @torch.no_grad()
    def test_q28_dynamic_multirow_projection_and_static_branch_barrier(self):
        x = torch.randn(1, 3, 7)
        model = nn.Sequential(nn.Linear(7, 9), nn.ReLU(), nn.Linear(9, 4))
        session = self.capture(model, x)
        convert_checkpoint(self.file, self.package, q28=True)
        c = self.native(self.package, session)
        np.testing.assert_allclose(c.run(x.numpy(), "run_quantized"),
                                   model(x).numpy().ravel(), atol=.02, rtol=.02)

        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.left = nn.Linear(7, 7)
                self.right = nn.Linear(7, 7)
                self.head = nn.Linear(7, 2)

            def forward(self, v):
                a = self.left(v)
                return self.head(self.right(a) + a * .125)

        # The scalar multiply reads a floating value, so the fork must stay
        # floating. It would be unsafe to mix a byte tensor with that reader.
        self.capture(Branch(), x)
        np.save(self.data, x.numpy())
        with self.assertRaisesRegex(ConversionError, "整数重定标"):
            convert_checkpoint(self.file, self.root / "bad", q28=True,
                               activation_policy="static", calibration_data=self.data)

    def test_q28_dynamic_coefficients_round_across_word_boundaries(self):
        model = nn.Sequential(nn.Conv1d(1, 1, 1), nn.Conv1d(1, 1, 1))
        session = self.capture(model, torch.ones(1, 1, 3))
        convert_checkpoint(self.file, self.package, q28=True)
        # Expose the private helper only in this test's translation unit.
        with (self.package / "model.c").open("a", encoding="utf-8") as source:
            source.write("\nint64_t test_coefficient(float x) { return graph_q28_round(x); }\n")
        coefficient = self.native(self.package, session).library.test_coefficient
        coefficient.argtypes = [ct.c_float]
        coefficient.restype = ct.c_int64
        for magnitude in (0., .5, 1.5, 2.5, 2**23, 2**31, 2**32, 3 * 2**32, 2**55, 7.99e18):
            x = np.float32(magnitude)
            for v in (np.nextafter(x, np.float32(0)), x, np.nextafter(x, np.float32(np.inf))):
                for sign in (-1, 1):
                    value = sign * float(v)
                    self.assertEqual(coefficient(value), round(value), value)

    @torch.no_grad()
    def test_q28_signed_rounding_and_saturation(self):
        # Each row has unit maximum. Calibration peaks of 127 on both sides
        # make the input and hidden scales one. The middle rows exercise ties.
        a, b = nn.Linear(3, 5), nn.Linear(5, 5, bias=False)
        a.weight.copy_(torch.eye(3)[[0, 1, 1, 2, 2]])
        a.bias.copy_(torch.tensor([0., 2.5, 3.5, -2.5, -3.5]))
        b.weight.copy_(torch.eye(5))
        model = nn.Sequential(a, b).eval()
        np.save(self.data, np.array([[1., 0., 0.], [-127., 0., 0.]], np.float32))
        session = self.capture(model, torch.zeros(1, 3))
        convert_checkpoint(self.file, self.package, activation_policy="static",
                           calibration_data=self.data, q28=True)
        c = self.native(self.package, session)
        for v, target in (([0, 0, 0], [0, 2, 4, -2, -4]),
                          ([999, 127, -127], [127, 127, 127, -127, -127])):
            np.testing.assert_allclose(c.run(np.array(v, np.float32), "run_quantized"),
                                       target, atol=1e-5)

    @torch.no_grad()
    def test_q28_rejects_unsafe_or_unsupported_paths(self):
        class FanOut(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Conv1d(1, 2, 1)
                self.head = nn.Conv1d(2, 2, 1)

            def forward(self, x):
                y = self.proj(x)
                return self.head(y) + y

        x = torch.ones(1, 1, 7)
        for model in (FanOut(), nn.Sequential(nn.Conv1d(1, 2, 1), nn.ReLU(),
                                              nn.MaxPool1d(2, stride=1), nn.Conv1d(2, 1, 1))):
            self.capture(model, x)
            with self.assertRaisesRegex(ConversionError, "整数重定标"):
                convert_checkpoint(self.file, self.package, q28=True)
            self.assertFalse(self.package.exists())
        model = nn.Sequential(nn.Conv1d(1, 2, 1), nn.ReLU(), nn.Conv1d(2, 1, 1))
        model[0].weight.fill_(-1.)
        model[0].bias.fill_(-1.)
        session = self.capture(model, x)
        np.save(self.data, x.numpy())
        fixed = self.root / "silent"
        report = convert_checkpoint(self.file, fixed, q28=True, activation_policy="static",
                                    calibration_data=self.data)
        limits = report["activation_calibration"]["q28_step_adjustments"]
        step = next(iter(limits.values()))
        self.assertGreater(step["deployed"], step["observed"])
        static = self.native(fixed, session)
        np.testing.assert_allclose(static.run(x.numpy(), "run_quantized"),
                                   model(x).numpy().ravel(), atol=1e-6)
        # A dynamic all-negative channel has a tiny output scale. Its guarded
        # fallback must produce finite zeros before applying the last bias.
        convert_checkpoint(self.file, self.package, q28=True)
        c = self.native(self.package, session)
        np.testing.assert_allclose(c.run(x.numpy(), "run_quantized"),
                                   model(x).numpy().ravel(), atol=1e-6)

        # A finite calibration example cannot make an unsafe FP32 envelope valid.
        huge = nn.Sequential(nn.Linear(2, 1, bias=False), nn.Linear(1, 1))
        huge[0].weight.copy_(torch.tensor([[2e38, -2e38]]))
        self.capture(huge, torch.ones(1, 2))
        np.save(self.data, np.ones((1, 2), np.float32))
        with self.assertRaisesRegex(ConversionError, "overflow"):
            convert_checkpoint(self.file, self.root / "unsafe", q28=True,
                               activation_policy="static", calibration_data=self.data)
        self.assertFalse((self.root / "unsafe").exists())

    def test_affine_bound_proofs_and_nearest_even_ties(self):
        from model_converter.graph_integer import _record_bounds

        report = {}
        _record_bounds(report, np.array([[2**31 - 1, 0]], np.int64), 1, 0, 28)
        bounds = report["affine_bounds"]
        self.assertTrue(bounds["gain_int32"] and bounds["rounded_int32"])
        _record_bounds(report, np.array([[-2**31, 0]], np.int64), 1, 0, 28)
        self.assertFalse(bounds["gain_int32"])
        self.assertTrue(bounds["rounded_int32"])
        # The bias alone fits. A negative residual can push it outside the proof.
        edge = (1 << 59) - (1 << 27) - 1
        _record_bounds(report, np.array([[0, -edge]], np.int64), 1, -1, 28)
        self.assertFalse(bounds["rounded_int32"])
        self.assertFalse(bounds["gain_int32"])

        session = self.capture(nn.Sequential(nn.Linear(3, 5), nn.Linear(5, 3)), torch.randn(1, 3))
        np.save(self.data, np.ones((3, 3), np.float32))
        for adaptive in (False, True):
            folder = self.root / str(adaptive)
            manifest = convert_checkpoint(self.file, folder, precision="int8", activation_policy="static",
                                          calibration_data=self.data, q28=True, adaptive_q28=adaptive)
            bounds = manifest["activation_calibration"]["affine_bounds"]
            self.assertTrue(bounds["rounded_int32"])
            bits = bounds["fraction_bits"]
            self.assertEqual(bits > 28, adaptive)
            with (folder / "model.c").open("a", encoding="utf8") as source:
                source.write("\nint check_round(int64_t x, int relu)\n{\n"
                             "    return graph_affine_code(x, relu);\n}\n")
            check = self.native(folder, session).library.check_round
            check.argtypes = (ct.c_int64, ct.c_int)
            unit = 1 << bits
            for q in range(-130, 131):
                for offset in (-1, 0, 1):
                    numerator = q * unit + unit // 2 + offset
                    expected = q + int(offset > 0 or (offset == 0 and q % 2))
                    for relu in (0, 1):
                        self.assertEqual(check(numerator, relu), min(127, max(0 if relu else -127, expected)))

    def test_reconstruction_samples_padded_dilated_convolution(self):
        from model_converter.graph_reconstruction import _patches

        x = torch.arange(2 * 4 * 7 * 9, dtype=torch.float32).view(2, 4, 7, 9)
        attrs = dict(dilation=(2, 1), stride=(1, 2), padding=(2, 1))
        expected = nn.functional.unfold(x, (3, 3), **attrs).transpose(1, 2).reshape(-1, 36)
        node = dict(op="conv2d", shape=(2, 6, 7, 5), attrs={**attrs, "groups": 2})
        positions = np.arange(len(expected))[::-1]
        patches = _patches(node, x.numpy(), (3, 3), positions)
        np.testing.assert_array_equal(patches, expected.numpy()[positions])

    def test_reconstruction_keeps_workspace_and_fp32_and_repeats(self):
        model = nn.Sequential(nn.Conv1d(4, 8, 3, padding=1, groups=4), nn.ReLU(),
                              nn.Conv1d(8, 6, 3, groups=2), nn.Flatten(), nn.Linear(42, 3))
        session = self.capture(model, torch.rand(1, 4, 9))
        x = np.random.default_rng(39).normal(size=(32, 4, 9)).astype(np.float32)
        np.save(self.data, x)
        args = dict(calibration_data=self.data, activation_policy="static",
                    q28=True, precision="both", depthwise_per_channel=True)
        base = self.root / "base"
        first = convert_checkpoint(self.file, base, **args)
        args["calibration_method"] = "reconstruct"
        result = convert_checkpoint(self.file, self.package, **args)
        other = self.root / "repeat"
        convert_checkpoint(self.file, other, **args)
        for key in ("workspace_members", "parameter_bytes"):
            self.assertEqual(first[key], result[key])
        self.assertEqual((self.package / "model.c").read_bytes(), (other / "model.c").read_bytes())
        stats = result["activation_calibration"]["reconstruction"]
        self.assertEqual(len(stats), 3)
        self.assertGreater(sum(row["changed_codes"] for row in stats.values()), 0)
        for row in stats.values():
            self.assertLessEqual(row["check_mse_after"], row["check_mse_before"])
            self.assertEqual((row["fit_frames"], row["check_frames"]), (24, 8))
        original = self.native(base, session, "both")
        current = self.native(self.package, session, "both")
        for frame in x[:5]:
            self.assertEqual(original.run(frame, "run_fp32").tobytes(), current.run(frame, "run_fp32").tobytes())
            self.assertTrue(np.isfinite(current.run(frame, "run_quantized")).all())

    def test_reconstruction_rejects_unsupported_modes_and_short_data(self):
        self.capture(nn.Sequential(nn.Linear(3, 2)), torch.ones(1, 3))
        np.save(self.data, np.ones((15, 3), np.float32))
        args = dict(precision="int8", calibration_method="reconstruct", activation_policy="static",
                    calibration_data=self.data)
        for options in (dict(precision="fp32"), dict(precision="int16"),
                        dict(activation_policy="dynamic", calibration_data=None), {}, dict(calibration_data=None)):
            with self.subTest(options=options), self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, **{**args, **options})
            self.assertFalse((self.package / "model.c").exists())

    def test_cli_and_studio_share_a_budget_check(self):
        session = self.capture(nn.Linear(5, 3), torch.ones(1, 5))
        report = analyze_session(session)
        ram = aligned_workspace(report["deployment"]["workspace_members"])
        flash = report["summary"]["deployed_parameter_bytes"]
        for invalid in ({"ram_budget_bytes": ram-1}, {"flash_budget_bytes": flash-1},
                        {"ram_budget_bytes": -1}, {"flash_budget_bytes": True}):
            with self.assertRaises(ConversionError):
                export_session(session, self.package, **invalid)
            with self.assertRaises(ConversionError):
                convert_checkpoint(self.file, self.package, **invalid)
            self.assertFalse(self.package.exists())
        result = convert_checkpoint(self.file, self.package, ram_budget_bytes=ram,
                                    flash_budget_bytes=flash)
        self.assertEqual(result["deployment_budget"]["workspace_bytes_aligned"], ram)
        self.assertEqual(json.loads((self.package / "manifest.json").read_text(encoding="utf-8")),
                         result)
        self.assertEqual(self.native(self.package, session).library.ai_model_workspace_size(), ram)
