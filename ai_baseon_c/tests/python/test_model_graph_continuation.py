"""Numerical and storage regressions for dynamic DAGs and recurrent streams."""

import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from test_model_converter import ExportedModel, TEST_BUILD_DIR
from model_converter import (ConversionError, DeploymentOptions, convert_checkpoint,
                             plan_checkpoint, save_graph_checkpoint)
from model_converter.graph_replay import Projection, choose_channels, choose_replay
from model_studio.analysis import load_session


class _Fork(nn.Module):
    """The gate reads a second scale while a third branch still needs x."""

    def __init__(self):
        super().__init__()
        self.start = nn.Conv2d(3, 5, 1)
        self.conv = nn.Conv2d(5, 5, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(nn.Conv2d(5, 5, 1), nn.Hardsigmoid())
        self.last = nn.Conv2d(5, 4, 1)

    def forward(self, sample):
        x = self.start(sample)
        y = self.conv(x)
        gate = self.gate(self.pool(y))
        return self.last(torch.relu(gate * y + x))


class _Sequence(nn.Module):
    def __init__(self, cell, *, batch=True, reverse=False, head="last"):
        super().__init__()
        self.rnn = cell(5, 7, 2, batch_first=batch, bidirectional=reverse)
        self.out = nn.Linear(14 if reverse else 7, 4)
        self.batch = batch
        self.head = head

    def forward(self, sample):
        y, state = self.rnn(sample)
        if self.head == "hidden":
            return self.out(state[0][-1])
        if self.head == "all":
            return self.out(y)
        return self.out(y[:, -1] if self.batch else y[-1])


class ReplayTests(unittest.TestCase):
    def test_channel_write_bound_and_alignment(self):
        """Check byte packing independently of the arena's alignment and layer order."""
        for n in range(1, 36):
            for p in (1, 5, 16, 31):
                for independent in (True, False):
                    item = Projection(n, p, 3 * p, independent, True)
                    tail = item.minimum_replay
                    self.assertEqual(item.write_words(tail), (n * p + 3) // 4)
                    for saved in range(n + 1):
                        end = max([n * p] + [((j + 4) if independent else 4 * (j + 1)) * p
                                             for j in range(saved)])
                        self.assertEqual(item.write_words(n - saved), (end + 3) // 4)

    def test_replay_spends_only_measured_slack(self):
        item = Projection(13, 7, 35, False, True)

        def layout(replay):
            return item.write_words(replay.get(0, 0)) * 4

        for cap in (92, 139, 140, 279, 280, 363, 364):
            replay, result = choose_channels({0: item}, cap, layout)
            self.assertLessEqual(layout(replay), cap)
            self.assertEqual(result.workspace_bytes, layout(replay))
            self.assertEqual(result.extra_macs, (13 - cap // 28) * 35)

    def test_exact_non_additive_cost(self):
        # Retaining the biggest projection alone is worse than keeping two.
        costs = {0: 9, 1: 6, 2: 5}
        sizes = [32, 19, 25, 14, 24, 12, 15, 10]

        def measure(replay):
            return sizes[sum(1 << i for i in replay)]

        for limit in range(34):
            result = choose_replay(costs, limit, measure)
            self.assertTrue(result.optimal)
            best = min(
                (max(0, size - limit),
                 sum(c for i, c in costs.items() if mask & (1 << i)), size)
                for mask, size in enumerate(sizes)
            )
            self.assertEqual((max(0, result.workspace_bytes - limit),
                              result.extra_macs, result.workspace_bytes), best)
        self.assertEqual(choose_replay(costs, 19, measure).replay, {0})

    def test_blocked_prefix_and_bounded_work(self):
        for n in (31, 32, 33, 36, 256, 4096):
            costs = {i: n - i for i in range(n)}
            result = choose_replay(
                costs, 16, lambda replay: 12 if 0 in replay else 20,
            )
            self.assertEqual(result.replay, {0})
            self.assertLessEqual(result.layouts, 160)


class GraphContinuationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1214)
        directory = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.index = 0

    def export(self, model, sample, precision, *, flags=(), **options):
        self.index += 1
        file = self.root / f"{self.index}.pth"
        folder = self.root / f"case{self.index}"
        save_graph_checkpoint(model.eval(), sample, file)
        info = convert_checkpoint(file, folder, precision=precision, **options)
        native = ExportedModel(folder, load_session(file).spec, precision,
                               ("-fno-fast-math", *flags))
        self.addCleanup(native.close)
        return native, info

    @torch.no_grad()
    def test_private_input_views_and_shared_reader(self):
        """Static tables and dynamic byte codes must address the true consumer."""
        sample = torch.randn(1, 2, 3, 5)
        data = self.root / "calibration.npy"
        np.save(data, sample.numpy())
        model = nn.Sequential(nn.Flatten(), nn.Linear(30, 9), nn.ReLU(), nn.Linear(9, 3))
        values = np.arange(30, dtype=np.uint8) * 8
        decoded = (values.astype(np.float32) - 123) * np.float32(0.0037)
        for opts in ({}, dict(activation_policy="static", calibration_data=data)):
            binary, report = self.export(
                model, sample, "both", input_scale=0.0037,
                input_zero_point=123, q28=True, **opts,
            )
            plan = report["graph_optimizations"]
            self.assertEqual(plan["input_consumer"], report["nodes"][1]["name"])
            self.assertTrue(plan["direct_input"])
            np.testing.assert_array_equal(
                binary.run(values), binary.run(decoded, "run_quantized")
            )
            np.testing.assert_allclose(
                binary.run(sample.numpy(), "run_fp32"),
                model(sample).numpy().ravel(), atol=2e-6,
            )

        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.left = nn.Linear(30, 4)
                self.right = nn.Linear(30, 4)

            def forward(self, x):
                feature = x.flatten(1)
                return self.left(feature) + self.right(feature)

        branch = Branch().eval()
        binary, report = self.export(branch, sample, "both")
        self.assertFalse(report["graph_optimizations"]["direct_input"])
        np.testing.assert_allclose(
            binary.run(sample.numpy(), "run_fp32"), branch(sample).numpy().ravel(),
            atol=2e-6,
        )

    @torch.no_grad()
    def test_borrowed_sequence_preserves_each_step_and_bounds_ram(self):
        """A long sequence must not require a second FP32 copy of the input."""
        rng = np.random.default_rng(246)
        frame = rng.integers(0, 256, (1, 53, 91), dtype=np.uint8)
        frame[:, 1] = 127
        frame[:, 2] = 126
        decoded = (frame.astype(np.float32) - 127) * np.float32(0.0037)
        for cell in (nn.RNN, nn.GRU, nn.LSTM):
            model = _Sequence(cell)
            model.rnn = cell(91, 7, 2, batch_first=True)
            binary, report = self.export(
                model, torch.from_numpy(decoded), "both",
                input_scale=0.0037, input_zero_point=127,
            )
            self.assertTrue(report["graph_optimizations"]["sequence_input"])
            self.assertLess(report["workspace_bytes_lower_bound"], decoded.nbytes)
            np.testing.assert_array_equal(
                binary.run(frame).view(np.uint32),
                binary.run(decoded, "run_quantized").view(np.uint32),
            )

    @torch.no_grad()
    def test_channel_scales_preserve_weak_planes(self):
        """Inverse filters restore identical signals despite a 16384:1 range."""
        model = nn.Sequential(
            nn.Conv1d(1, 3, 1, bias=False),
            nn.Conv1d(3, 6, 1, groups=3, bias=False),
            nn.Conv1d(6, 6, 1, bias=False),
        ).eval()
        gains = torch.tensor([1 / 128, 1, 128])
        model[0].weight.copy_(gains[:, None, None])
        inverse = gains.reciprocal().repeat_interleave(2)
        inverse[1::2].neg_()
        model[1].weight.copy_(inverse[:, None, None])
        model[2].weight.copy_(torch.eye(6)[:, :, None])
        x = torch.tensor([[[-127., -64., -2., 0., 1., 3., 53., 91., 127.]]])
        expected = model(x).numpy().ravel()
        for precision in ("int8", "both"):
            c, info = self.export(model, x, precision, q28=True)
            fixed = info["q28"]
            self.assertEqual(len(fixed["channel_links"]), 1)
            self.assertEqual(len(info["depthwise_per_channel_nodes"]), 1)
            first = next(iter(fixed["dynamic_buffers"].values()))
            self.assertEqual(first["accumulator_bytes"], 4 * x.numel())
            self.assertEqual(first["output_bytes"], 3 * x.numel())
            for frame in (x, x * 0, -x, x):
                result = c.run(frame.numpy(), "run_quantized")
                np.testing.assert_allclose(result, model(frame).numpy().ravel(),
                                           rtol=2e-6, atol=2e-6)
            if precision == "both":
                np.testing.assert_array_equal(c.run(x.numpy(), "run_fp32"), expected)

        shared, info = self.export(model, x, "int8", q28=True,
                                   depthwise_per_channel=False)
        self.assertNotIn("channel_links", info["q28"])
        # The small plane is below half a shared step and cannot be recovered.
        actual = shared.run(x.numpy(), "run_quantized")
        self.assertTrue(np.all(actual[:x.numel()] == 0))
        self.assertGreater(abs(float(expected[0])), 100)

    @torch.no_grad()
    def test_channel_replay_negative_bn_and_unaligned_tail(self):
        """Wide writes stay in a single odd-sized plane even under replay."""
        from model_converter.budget import aligned_workspace
        from model_studio.analysis import analyze_session

        for kernel in (1, 3):
            bn = nn.BatchNorm2d(5)
            bn.weight.copy_(torch.tensor([-2., 0., 0.1, 1., 3.]))
            model = nn.Sequential(
                nn.Conv2d(2, 5, kernel, padding=kernel // 2), bn,
                nn.Hardswish(), nn.Conv2d(5, 10, 3, stride=4, groups=5),
                nn.Conv2d(10, 3, 1),
            ).eval()
            x = torch.randn(1, 2, 13, 17)
            c, normal = self.export(model, x, "int8", q28=True)
            saved = self.root / f"{self.index}.pth"
            report = analyze_session(load_session(saved), q28=True, ram_budget_bytes=0)
            limit = aligned_workspace(report["deployment"]["workspace_members"])
            low, info = self.export(model, x, "int8", q28=True,
                                    runtime_target="portable", ram_budget_bytes=limit,
                                    flags=("-Os",))
            self.assertLess(limit, normal["workspace_bytes_lower_bound"])
            first = next(iter(info["q28"]["dynamic_buffers"].values()))
            self.assertEqual(first["dot_passes"], 2)
            self.assertEqual(first["mode"], "partial")
            self.assertEqual(first["retained_channels"], 2)
            self.assertEqual(first["recomputed_channels"], 3)
            self.assertEqual(first["accumulator_bytes"], 4 * 13 * 17)
            self.assertEqual(first["peak_write_bytes"], 1108)
            for frame in (x, x * 0, -x, torch.randn_like(x)):
                coded = c.run(frame.numpy(), "run_quantized")
                np.testing.assert_allclose(coded, model(frame).numpy().ravel(),
                                           atol=.04, rtol=.02)
                np.testing.assert_array_equal(low.run(frame.numpy(), "run_quantized"), coded)
            u8 = np.arange(x.numel()).astype(np.uint8)
            np.testing.assert_array_equal(low.run(u8, "run_int8"), c.run(u8, "run_int8"))

    @torch.no_grad()
    def test_depthwise_chain_keeps_read_and_write_steps_disjoint(self):
        """Three readers reuse two ends of one scale vector, including during replay."""
        from model_converter.budget import aligned_workspace
        from model_studio.analysis import analyze_session

        bn = nn.BatchNorm1d(10)
        bn.weight[::2].fill_(-1.5)
        net = nn.Sequential(
            nn.Conv1d(5, 10, 3, groups=5, padding=1), bn, nn.Hardswish(),
            nn.Conv1d(10, 10, 5, groups=10, padding=2), nn.ReLU6(),
            nn.Conv1d(10, 20, 3, groups=10, padding=1, stride=2),
            nn.Conv1d(20, 3, 1),
        ).eval()
        x = torch.randn(1, 5, 43)
        ref, info = self.export(net, x, "int8", q28=True,
                                flags=("-DNN_GRAPH_USE_Q28_TILES=0",))
        layout = info["q28"]
        self.assertEqual(len(layout["channel_links"]), 2)
        self.assertEqual(layout["channel_step_bytes"], 80)
        self.assertEqual(list(layout["channel_step_offsets_bytes"].values()), [0, 40, 0])
        self.assertEqual(len(layout["depthwise_tile_candidates"]), 3)
        session = load_session(self.root / "1.pth")
        report = analyze_session(session, q28=True, ram_budget_bytes=0)
        cap = aligned_workspace(report["deployment"]["workspace_members"])
        small, limited = self.export(net, x, "int8", q28=True, ram_budget_bytes=cap)
        self.assertTrue(any(b["mode"] == "partial"
                            for b in limited["q28"]["dynamic_buffers"].values()))
        for frame in (x, torch.zeros_like(x), -x, torch.randn_like(x)):
            expected = ref.run(frame.numpy(), "run_quantized")
            np.testing.assert_allclose(expected, net(frame).numpy().ravel(), atol=.025, rtol=.02)
            self.assertEqual(small.run(frame.numpy(), "run_quantized").tobytes(),
                             expected.tobytes())

        for data in (np.arange(x.numel()).astype(np.uint8), np.full(x.numel(), 255, np.uint8)):
            self.assertEqual(small.run(data).tobytes(), ref.run(data).tobytes())

    @torch.no_grad()
    def test_downsample_taps_and_pool_edges(self):
        """Exercise complete tiles, last legal loads, odd tails and dilation fallbacks."""
        for width, kernel, step, dilation, groups, candidate in (
            (9, 3, 2, 1, 3, True), (19, 5, 2, 1, 3, True),
            (17, 5, 1, 1, 3, True), (8, 3, 2, 1, 3, False),
            (33, 3, 2, 2, 3, False), (23, 5, 2, 1, 1, True),
        ):
            with self.subTest(width=width, kernel=kernel, stride=step, dilation=dilation):
                x = torch.randn(1, 3, 9, width)
                net = nn.Sequential(
                    nn.Conv2d(3, 6, (3, kernel), groups=groups, dilation=(2, dilation),
                              stride=(1, step), padding=(2, 0)),
                    nn.BatchNorm2d(6), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(6, 4, 1),
                ).eval()
                net[1].weight[::2].fill_(-2)
                ref, _ = self.export(net, x, "int8", q28=True,
                                     flags=("-DNN_GRAPH_USE_Q28_TILES=0",))
                fast, manifest = self.export(net, x, "int8", q28=True)
                key = "stride2_tile_candidates" if groups == 1 else "depthwise_tile_candidates"
                self.assertEqual(bool(manifest["q28"][key]), candidate)
                for frame in (x, x * 0, -x):
                    code = fast.run(frame.numpy(), "run_quantized")
                    self.assertEqual(code.tobytes(), ref.run(frame.numpy(), "run_quantized").tobytes())
                    np.testing.assert_allclose(code, net(frame).numpy().ravel(), atol=.05, rtol=.02)

    @torch.no_grad()
    def test_shared_branch_keeps_distinct_encodings(self):
        """A depthwise reader and an ordinary reader cannot share the vector."""
        class Mixed(nn.Module):
            def __init__(self):
                super().__init__()
                self.start = nn.Conv1d(3, 5, 1)
                self.dw = nn.Conv1d(5, 5, 3, padding=1, groups=5)
                self.mid = nn.Conv1d(5, 5, 1)
                self.end = nn.Conv1d(5, 2, 1)

            def forward(self, frame):
                values = self.start(frame)
                return self.end(self.dw(values) + self.mid(values))

        model = Mixed().eval()
        x = torch.randn(1, 3, 19)
        native, info = self.export(model, x, "int8", q28=True)
        self.assertNotIn("channel_links", info["q28"])
        self.assertIn("depthwise_per_channel_nodes", info)
        for frame in (x, x * 0, -x):
            np.testing.assert_allclose(native.run(frame.numpy(), "run_quantized"),
                                       model(frame).numpy().ravel(), atol=.04, rtol=.03)

    @torch.no_grad()
    def test_fork_join_scale_lifetime_and_broadcast(self):
        model = _Fork().eval()
        sample = torch.randn(1, 3, 7, 9)
        reference = None
        for precision in ("int8", "both"):
            native, info = self.export(model, sample, precision, q28=True)
            nodes = info["nodes"]
            integer = info["q28"]["integer_operators"]
            self.assertCountEqual(integer, [n["name"] for n in nodes[:-1]])
            slots = next(m for m in info["workspace_members"]
                         if m["name"] == "q28_step")
            self.assertGreaterEqual(slots["elements"], 3)
            if precision == "both":
                np.testing.assert_allclose(
                    native.run(sample.numpy(), "run_fp32"),
                    model(sample).numpy().ravel(), atol=2e-6,
                )
            result = native.run(sample.numpy(), "run_quantized")
            np.testing.assert_allclose(result, model(sample).numpy().ravel(),
                                       atol=.035, rtol=.02)
            if reference is not None:
                np.testing.assert_array_equal(reference, result)
            reference = result

    @torch.no_grad()
    def test_mean_odd_tail_zero_and_signed(self):
        for pool in (nn.AvgPool1d(3), nn.AdaptiveAvgPool1d(1)):
            model = nn.Sequential(nn.Conv1d(1, 3, 3, padding=1, bias=False),
                                  pool, nn.Conv1d(3, 2, 1, bias=False))
            x = torch.randn(1, 1, 17)
            native, info = self.export(model, x, "int8", q28=True)
            self.assertEqual(len(info["q28"]["integer_operators"]), 2)
            for frame in (x, -x, x * 0):
                scores = native.run(frame.numpy(), "run_quantized")
                np.testing.assert_allclose(scores, model(frame).numpy().ravel(),
                                           atol=.012, rtol=.01)

    @torch.no_grad()
    def test_grouped_pointwise_tail_and_replay(self):
        for width in (1, 3, 15, 16, 17, 35):
            x = torch.randn(1, 6, width)
            model = nn.Sequential(nn.Conv1d(6, 24, 1, groups=3),
                                  nn.ReLU(), nn.Conv1d(24, 2, 1))
            fast, info = self.export(model, x, "int8", q28=True)
            ref, _ = self.export(model, x, "int8", q28=True,
                                 flags=("-DNN_GRAPH_USE_POINTWISE=0",))
            np.testing.assert_array_equal(
                fast.run(x.numpy(), "run_quantized"),
                ref.run(x.numpy(), "run_quantized"),
            )
            if width == 35:
                small, limited = self.export(
                    model, x, "int8", q28=True,
                    ram_budget_bytes=info["workspace_bytes_lower_bound"] - 8,
                )
                self.assertGreater(limited["q28"]["planning"]["extra_macs"], 0)
                np.testing.assert_array_equal(
                    fast.run(x.numpy(), "run_quantized"),
                    small.run(x.numpy(), "run_quantized"),
                )

    def test_mixed_fanout_keeps_incompatible_reader_in_float(self):
        class Mixed(nn.Module):
            def __init__(self):
                super().__init__()
                self.left = nn.Linear(4, 4)
                self.right = nn.Linear(4, 4)

            def forward(self, x):
                v = self.left(x)
                return self.right(v) + torch.sigmoid(v)

        with self.assertRaisesRegex(ConversionError, "整数重定标"):
            self.export(Mixed(), torch.randn(1, 4), "int8", q28=True)

    @torch.no_grad()
    def test_short_stacked_cells_match_one_direction_at_a_time(self):
        """Fixed gates must reuse identical input and feedback rounding."""
        class Stack(nn.Module):
            def __init__(self, kind, width):
                super().__init__()
                self.cell = kind(8, width, num_layers=2, batch_first=True)
                self.head = nn.Linear(width, 5)

            def forward(self, sample):
                seq, _ = self.cell(sample)
                return self.head(seq[:, -1, :])

        sample = torch.randn(1, 7, 8)
        frames = (sample, torch.zeros_like(sample), -sample * 5)
        # Enable the M-core schedule and binary32 finite checks on a host
        # without granting the compiler instructions from another ISA.
        mirror = ("-DNN_GRAPH_M_CORE=4", "-D__ARM_ARCH_7M__=1",
                  "-D__ARM_FP=4", "-DNN_GRAPH_PACKED_REFERENCE=1")
        for kind, width in ((nn.RNN, 8), (nn.GRU, 12), (nn.LSTM, 16)):
            with self.subTest(cell=kind):
                model = Stack(kind, width)
                slow, _ = self.export(
                    model, sample, "int8", fixed_gates=True, recurrent_block=1,
                    flags=("-DNN_FORCE_PORTABLE=1", "-DNN_GRAPH_FAST_DYNAMIC=0"),
                )
                fast, info = self.export(
                    model, sample, "int8", fixed_gates=True, recurrent_block=1,
                    flags=mirror,
                )
                self.assertTrue(info["recurrent"]["compact_directions"])
                for frame in frames:
                    left = slow.run(frame.numpy(), "run_quantized")
                    right = fast.run(frame.numpy(), "run_quantized")
                    np.testing.assert_array_equal(left.view("u4"), right.view("u4"))

        _, odd = self.export(Stack(nn.LSTM, 9), sample, "int8")
        self.assertNotIn("compact_directions", odd["recurrent"])
        _, paired = self.export(
            Stack(nn.LSTM, 16), sample, "int8", recurrent_block=2,
        )
        self.assertTrue(paired["recurrent"]["compact_directions"])
        self.export(
            Stack(nn.GRU, 12), sample, "int8", optimize="flash",
            fixed_gates=True,
        )
        source = self.root / f"case{self.index}" / "model.c"
        self.assertNotIn("#define GRAPH_COMPACT_DIRECTIONS 1",
                         source.read_text(encoding="utf-8"))

    @torch.no_grad()
    def test_projection_block_matches_single_step_on_odd_reverse_layers(self):
        for cell in (nn.RNN, nn.GRU, nn.LSTM):
            model = _Sequence(cell, reverse=True, head="all")
            x = torch.randn(1, 7, 5)
            x[:, 1::2] *= 0.0001
            x[:, 4] = 0
            u8 = np.arange(35, dtype=np.uint8) * 7
            one, _ = self.export(model, x, "both", recurrent_block=1, input_zero_point=129,
                                 flags=("-DNN_FORCE_PORTABLE=1", "-Wundef"))
            two, info = self.export(model, x, "both", recurrent_block=2, input_zero_point=129,
                                    flags=("-DNN_GRAPH_PACKED_REFERENCE=1",))
            self.assertEqual(info["recurrent"]["input_projection_groups"], 16)
            self.assertEqual(info["recurrent"]["uniform_cell"],
                             {"hidden": 7, "gates": {nn.RNN: 1, nn.GRU: 3, nn.LSTM: 4}[cell], "relu": False})
            np.testing.assert_allclose(one.run(x.numpy(), "run_fp32"), model(x).numpy().ravel(), atol=2e-6)
            for entry, frame in (("run_fp32", x.numpy()), ("run_quantized", x.numpy()),
                                 ("run_int8", u8), ("run_int8", np.full_like(u8, 129))):
                with self.subTest(cell=cell, entry=entry):
                    np.testing.assert_array_equal(one.run(frame, entry), two.run(frame, entry))

    @torch.no_grad()
    def test_gru_reset_includes_feedback_bias_and_handles_no_bias(self):
        class Sequence(nn.Module):
            def __init__(self, bias):
                super().__init__()
                self.layer = nn.GRU(1, 1, bias=bias, batch_first=True)

            def forward(self, x):
                return self.layer(x)[0]

        x = torch.ones(1, 3, 1)
        for bias in (True, False):
            model = Sequence(bias).eval()
            if bias:
                model.layer.weight_ih_l0.zero_()
                model.layer.weight_hh_l0.zero_()
                model.layer.bias_ih_l0.copy_(torch.tensor([-2., 0., 0.]))
                model.layer.bias_hh_l0.copy_(torch.tensor([0., 0., 2.]))
            expected = model(x).numpy().ravel()
            if bias:
                self.assertAlmostEqual(expected[0], 0.5 * np.tanh(2 / (1 + np.exp(2))), places=6)
            for precision, entry in (("fp32", "run"), ("int8", "run_quantized"), ("int16", "run_quantized")):
                binary, _ = self.export(model, x, precision, flags=("-Wundef",))
                np.testing.assert_allclose(binary.run(x.numpy(), entry), expected, atol=2e-6)

    def test_mixed_convolution_rnn_lstm_shares_arena_without_assuming_one_shape(self):
        class Mixed(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Sequential(nn.Conv1d(4, 24, 3, padding=1), nn.ReLU())
                self.first = nn.RNN(24, 19, batch_first=True)
                self.second = nn.LSTM(19, 9, batch_first=True)
                self.head = nn.Linear(9, 5)

            def forward(self, x):
                y, _ = self.first(self.stem(x).transpose(1, 2))
                z, _ = self.second(y)
                return self.head(z[:, -1])

        model = Mixed().eval()
        x = torch.randn(1, 4, 9)
        baseline, _ = self.export(model, x, "both", recurrent_block=1)
        planned, info = self.export(model, x, "both")
        self.assertNotIn("uniform_cell", info["recurrent"])
        self.assertTrue(info["recurrent"]["two_distinct_cells"])
        self.assertEqual(info["recurrent"]["block"], 2)
        self.assertIn("arena", info)
        np.testing.assert_allclose(planned.run(x.numpy(), "run_fp32"),
                                   model(x).detach().numpy().ravel(), atol=2e-6)
        frame = np.arange(36, dtype=np.uint8) * 7
        for entry, sample in (("run_int8", frame), ("run_quantized", x.numpy())):
            np.testing.assert_array_equal(planned.run(sample, entry), baseline.run(sample, entry))

    def test_pair_workspace_reserves_live_codes_only(self):
        from model_converter.recurrent_graph_c import recurrent_scratch

        node = {"op": "lstm", "attrs": {"hidden_size": 19, "bidirectional": False,
                                        "num_layers": 1, "steps": 7},
                "params": {"weight_ih_l0": "x", "weight_hh_l0": "h"}}
        for inputs in (3, 11, 32):
            for keys in ((), ("h",), ("x",), ("x", "h")):
                x = inputs * (2 if "x" in keys else 1)
                h = 19 * (2 if "h" in keys else 1)
                for block, codes in ((1, x + h), (2, x + max(x, h))):
                    size = recurrent_scratch(node, (1, 7, inputs), block=block, promoted=keys)
                    self.assertEqual(size, 4 * 19 * block + (codes + 3) // 4)

    def test_recurrent_planner_accounts_for_weight_reuse_and_scratch(self):
        model = _Sequence(nn.LSTM)
        model.rnn = nn.LSTM(32, 7, 2, batch_first=True, bias=False)
        x = torch.randn(1, 7, 32)
        native, info = self.export(model, x, "int8")
        schedule = info["recurrent"]
        self.assertEqual(schedule["block"], 2)
        self.assertEqual(schedule["weight_reads_saved_bytes"], 3 * 28 * (32 + 7))
        self.assertEqual(schedule["projection_io_bytes"], 3 * 2 * 28 * 16)
        self.assertTrue(np.isfinite(native.run(x.numpy(), "run_quantized")).all())
        limit = min(row["ram_required_bytes"] for row in info["optimization"]["candidates"])
        path = self.root / "1.pth"
        plan = plan_checkpoint(path, options=DeploymentOptions(ram_budget_bytes=limit))
        self.assertTrue(plan["fits_budget"])
        self.assertEqual(plan["memory"]["recurrent"]["block"], 1)
        small = DeploymentOptions(ram_budget_bytes=limit - 1)
        self.assertFalse(plan_checkpoint(path, options=small)["fits_budget"])
        _, narrow = self.export(_Sequence(nn.RNN), torch.ones(1, 7, 5), "int8")
        self.assertEqual(narrow["recurrent"]["block"], 1)

    @torch.no_grad()
    def test_mixed_feedback_preserves_small_hidden_values_and_odd_tails(self):
        """A 0.002 state rounds to zero next to 1.0 in symmetric INT8."""
        class Feedback(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.RNN(1, 2, nonlinearity="relu", batch_first=True)
                self.rnn.weight_ih_l0.copy_(torch.tensor([[1.0], [0.0]]))
                self.rnn.weight_hh_l0.copy_(torch.tensor([[0.0, 100.0], [0.0, 0.0]]))
                self.rnn.bias_ih_l0.copy_(torch.tensor([0.0, 0.002]))
                self.rnn.bias_hh_l0.zero_()

            def forward(self, x):
                return self.rnn(x)[0][:, -1]

        model = Feedback()
        x = torch.tensor([[[1.0], [0.0]]])
        baseline, base = self.export(model, x, "int8", recurrent_block=1)
        self.assertEqual(baseline.run(x.numpy(), "run_quantized")[0], 0.0)
        native, doc = self.export(model, x, "int8", recurrent_policy="mixed", recurrent_block=1)
        result = native.run(x.numpy(), "run_quantized")
        self.assertAlmostEqual(result[0], 100 * round(0.002 * 32767) / 32767, places=5)
        self.assertEqual(doc["parameter_bytes"], base["parameter_bytes"])
        self.assertEqual(doc["workspace_bytes_lower_bound"], base["workspace_bytes_lower_bound"] + 4)

        for cell in (nn.RNN, nn.GRU, nn.LSTM):
            model = _Sequence(cell, reverse=True, head="all").eval()
            x = torch.randn(1, 5, 5)
            opts = dict(recurrent_policy="mixed", input_zero_point=128)
            a, doc = self.export(model, x, "both", recurrent_block=1, **opts,
                                 flags=("-DNN_FORCE_PORTABLE=1", "-Wundef"))
            b, _ = self.export(model, x, "both", recurrent_block=2, **opts)
            self.assertEqual(len(doc["recurrent"]["int16_activations"]), 4)
            np.testing.assert_allclose(a.run(x.numpy(), "run_fp32"), model(x).numpy().ravel(), atol=2e-6)
            for name, frame in (("run_int8", np.arange(25, dtype=np.uint8)),
                                ("run_quantized", x.numpy())):
                np.testing.assert_array_equal(a.run(frame, name), b.run(frame, name))

    @torch.no_grad()
    def test_default_merge_invariant_to_inverse_scaling(self):
        """Preserve tiny projection gains when rescaling large dot products."""
        class TinyRow(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.RNN(512, 1, batch_first=True, bias=False)
                self.rnn.weight_hh_l0.fill_(0.125)

            def forward(self, x):
                return self.rnn(x)[0][:, -1]

        model = TinyRow()
        for exponent in (-16, 16):
            x = torch.full((1, 1, 512), 2.0 ** -exponent)
            model.rnn.weight_ih_l0.fill_(127 ** 2 * 1.5 * 2.0 ** (exponent - 28))
            native, doc = self.export(model, x, "int8", fixed_gates=True)
            self.assertEqual(doc["recurrent"]["merge"], "fp32")
            self.assertAlmostEqual(native.run(x.numpy(), "run_quantized")[0],
                                   model(x).item(), places=5)

    def test_mixed_width_and_policy_validation(self):
        model = _Sequence(nn.RNN)
        model.rnn = nn.RNN(5, 513, batch_first=True)
        model.out = nn.Linear(513, 4)
        x = torch.ones(1, 2, 5)
        with self.assertRaisesRegex(ConversionError, "512"):
            self.export(model, x, "int8", recurrent_policy="mixed")
        with self.assertRaisesRegex(ConversionError, "Sensitivity"):
            self.export(model, x, "int8", recurrent_policy="mixed", calibration_method="sensitivity")

    def test_feedback_rejects_incompatible_modes_and_preserves_dynamic_range(self):
        x = torch.randn(1, 7, 5)
        model = _Sequence(nn.RNN)
        for precision, options in (("int16", {"recurrent_block": 2}),
                                   ("fp32", {"recurrent_policy": "bounded"}),
                                   ("int8", {"recurrent_policy": "unknown"})):
            with self.assertRaises(ConversionError):
                self.export(model, x, precision, **options)
        with self.assertRaisesRegex(ConversionError, "two input steps"):
            self.export(model, x[:, :1], "int8", recurrent_block=2)
        model.rnn = nn.RNN(5, 7, nonlinearity="relu", batch_first=True)
        with self.assertRaisesRegex(ConversionError, "ReLU"):
            self.export(model, x, "int8", recurrent_policy="bounded")
        for policy in ("bounded_q28", "q28", "adaptive", "mixed_adaptive"):
            with self.subTest(policy=policy), self.assertRaisesRegex(ConversionError, "recurrent_policy"):
                self.export(model, x, "int8", recurrent_policy=policy)
        with torch.no_grad():
            model.rnn.bias_ih_l0.fill_(12)
            model.rnn.bias_hh_l0.zero_()
        regular, _ = self.export(model, x, "int8", recurrent_block=1)
        merged, info = self.export(model, x, "int8", recurrent_block=2)
        self.assertFalse(info["recurrent"]["experimental"])
        for frame in (x.numpy(), np.zeros_like(x.numpy())):
            np.testing.assert_array_equal(regular.run(frame, "run_quantized"),
                                          merged.run(frame, "run_quantized"))

    @torch.no_grad()
    def test_stream_chunks_reset_overlap_and_independent_contexts(self):
        for cell, batch, head, precision in (
            (nn.RNN, True, "last", "both"),
            (nn.GRU, False, "last", "both"),
            (nn.GRU, True, "last", "int8"),
            (nn.LSTM, False, "last", "int16"),
            (nn.LSTM, True, "hidden", "both"),
            (nn.LSTM, True, "last", "int8"),
            (nn.RNN, False, "last", "fp32"),
        ):
            model = _Sequence(cell, batch=batch, head=head)
            x = torch.randn((1, 6, 5) if batch else (6, 1, 5))
            options = ({"recurrent_block": 2, "recurrent_policy": "bounded"}
                       if precision == "int8" else {})
            native, info = self.export(model, x, precision, flags=("-Wundef",), **options)
            self.assertEqual(info["streaming"]["min_steps"], 1)
            api = native.library
            api.ai_model_stream_size.restype = ct.c_size_t
            size = api.ai_model_stream_size()
            self.assertEqual(size, ct.sizeof(native.workspace)
                             + info["streaming"]["additional_bytes"])
            self.assertEqual(size, info["streaming"]["total_bytes"])
            reset = api.ai_model_stream_reset
            reset.argtypes = [ct.c_void_p, ct.c_size_t]
            states = [ct.create_string_buffer(size) for _ in range(2)]
            self.assertNotEqual(reset(states[0], size - 1), 0)
            self.assertNotEqual(reset(None, size), 0)
            scores = np.zeros(4, np.float32)
            ptr = scores.ctypes.data
            for mode in ("run_fp32", "run_quantized", "run_int8"):
                fn = getattr(api, "ai_model_stream_" + mode, None)
                if fn is None:
                    continue
                fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p,
                               ct.c_size_t, ct.c_void_p]
                inputs = [x.numpy().ravel(), -x.numpy().ravel()]
                if mode == "run_int8":
                    inputs = [np.arange(30, dtype=np.uint8), np.full(30, 255, np.uint8)]
                for state, frame in zip(states, inputs):
                    self.assertEqual(reset(state, size), 0)
                    self.assertEqual(fn(frame.ctypes.data, 5, None, 0, state), 0)
                    if precision == "both" and mode == "run_quantized":
                        other = api.ai_model_stream_run_fp32
                        other.argtypes = fn.argtypes
                        self.assertNotEqual(other(frame.ctypes.data, 5, ptr, 4, state), 0)
                    self.assertNotEqual(fn(frame.ctypes.data, 6, ptr, 4, state), 0)
                    self.assertNotEqual(fn(frame.ctypes.data, 5, ptr, 3, state), 0)
                    self.assertNotEqual(fn(state, 5, ptr, 4, state), 0)
                    self.assertNotEqual(fn(frame.ctypes.data, 5, state, 4, state), 0)
                    if mode != "run_int8":
                        bad = np.full(5, np.nan, np.float32)
                        self.assertNotEqual(fn(bad.ctypes.data, 5, ptr, 4, state), 0)
                    self.assertEqual(fn(frame[5:].ctypes.data, 10, ptr, 4, state), 0)
                for state, frame in zip(states, inputs):
                    self.assertEqual(fn(frame[15:].ctypes.data, 15, ptr, 4, state), 0)
                    expected = native.run(frame, mode)
                    np.testing.assert_array_equal(scores, expected)
                    self.assertEqual(reset(state, size), 0)
                    self.assertEqual(fn(frame.ctypes.data, 30, ptr, 4, state), 0)
                    np.testing.assert_array_equal(scores, expected)

    @torch.no_grad()
    def test_deep_last_step_and_separate_state_readers(self):
        """In-place intermediate rows must not overwrite any layer's final state."""
        class ReadStates(nn.Module):
            def __init__(self, cell):
                super().__init__()
                self.layer = cell(5, 7, 5, batch_first=True)
                self.has_cell = cell is nn.LSTM

            def forward(self, x):
                y, state = self.layer(x)
                if self.has_cell:
                    return y[:, -1] + state[0][1] + state[1][-1]
                return y[:, -1] + state[1]

        frame = np.arange(45, dtype=np.uint8)
        sample = torch.tensor((frame.astype(np.float32) - 21) / 32).reshape(1, 9, 5)
        for cell in (nn.LSTM, nn.GRU, nn.RNN):
            model = ReadStates(cell).eval()
            reference_fp32 = None
            for fixed in (0, 1):
                native, report = self.export(
                    model, sample, "both", input_scale=1 / 32, input_zero_point=21,
                    fixed_gates=bool(fixed), flags=(f"-DNN_GRAPH_FIXED_GATES={fixed}",),
                )
                self.assertTrue(report["graph_optimizations"]["state_only"])
                self.assertEqual(report["streaming"]["materialized_output_steps"], 0)
                expected = model(sample).numpy().ravel()
                fp32 = native.run(sample.numpy(), "run_fp32")
                np.testing.assert_allclose(fp32, expected, atol=2e-6)
                if reference_fp32 is not None:
                    np.testing.assert_array_equal(reference_fp32, fp32)
                reference_fp32 = fp32.copy()
                once = native.run(frame)
                np.testing.assert_allclose(once, expected, atol=.03)
                np.testing.assert_array_equal(once, native.run(sample.numpy(), "run_quantized"))

                api = native.library
                size = api.ai_model_stream_size()
                state = ct.create_string_buffer(size)
                output = np.empty_like(once)
                self.assertEqual(api.ai_model_stream_reset(state, size), 0)
                run = api.ai_model_stream_run_int8
                run.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p]
                for block in np.split(frame, [5, 20, 40]):
                    self.assertEqual(run(block.ctypes.data, block.size, output.ctypes.data,
                                         output.size, state), 0)
                np.testing.assert_array_equal(output, once)

            wide, _ = self.export(
                model, sample, "int16", input_scale=1 / 32, input_zero_point=21,
                flags=("-DNN_GRAPH_FIXED_GATES=1",),
            )
            np.testing.assert_allclose(wide.run(frame), expected, atol=.001)
            np.testing.assert_array_equal(wide.run(frame), wide.run(sample.numpy(), "run_quantized"))

    def test_dynamic_encoder_extremes_and_ties(self):
        """Check unclamped encoding against the saturating oracle on finite binary32."""
        source = r"""
#include "model.c"

int main(void)
{
    float x[259] = {0};
    graph_code_t codes[259];
    uint32_t seed = 1;
    const float invalid[] = {NAN, -NAN, INFINITY, -INFINITY};

    for (size_t i = 0; i < 4u; ++i) {
        float step = -1.0f;
        float values[] = {-0.0f, 3.4e38f, -1.0f, 0.0f};

        values[i] = invalid[i];
        if (graph_check_scale(values, 4u, &step) != CNN_DATA_EXCEPTION || step != -1.0f) {
            return 3;
        }
    }

    for (unsigned pass = 0; pass < 2048; ++pass) {
        const size_t count = 1u + pass % 259u;
        float peak = 0.0f;

        for (size_t i = 0; i < count; ++i) {
            seed = seed * 1664525u + 1013904223u;
            if (pass < 256) {
                x[i] = pass == 0 ? -0.0f : (float)((int)i - 128) + 0.5f;
                x[0] = pass == 0 ? 0.0f : GRAPH_CODE_LIMIT;
            } else {
                uint32_t bits = seed & UINT32_C(0xff7fffff);

                memcpy(x + i, &bits, sizeof(bits));
            }

            peak = fmaxf(peak, fabsf(x[i]));
        }

        const float scale = graph_quantize(x, count, codes);
        const float expected = fmaxf(peak / GRAPH_CODE_LIMIT, 1e-12f);

        float checked = -1.0f;

        if (scale != expected || graph_check_scale(x, count, &checked) != CNN_NORMAL
            || checked != expected) {
            return 1;
        }

        for (size_t i = 0; i < count; ++i) {
            if (codes[i] != graph_symmetric_code(x[i], expected)) {
                return 2;
            }
        }
    }

    return 0;
}
"""
        for precision in ("int8", "int16"):
            self.export(_Sequence(nn.GRU), torch.randn(1, 3, 5), precision)
            path = self.root / f"case{self.index}"
            probe = path / "probe.exe"
            subprocess.run(["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
                            "-DNN_GRAPH_FAST_DYNAMIC=1", "-I", str(path), "-x", "c", "-",
                            "-lm", "-o", str(probe)], input=source, text=True, check=True)
            subprocess.run([str(probe)], check=True)

    def test_matching_checks_compiled_output_and_falls_back_on_ties(self):
        model = nn.Sequential(nn.Linear(7, 4, bias=False)).eval()
        model[0].weight.data.zero_()
        x = torch.randn(1, 7)
        data = self.root / "train.npy"
        np.save(data, np.arange(16 * 7, dtype=np.uint8).reshape(16, 7))
        _, info = self.export(model, x, "both", calibration_method="match",
                              calibration_data=data, input_zero_point=121)
        report = info["weight_matching"]
        plan = plan_checkpoint(self.root / "1.pth", options=DeploymentOptions(
            precision="both", calibration_method="match", input_zero_point=121,
        ))
        self.assertTrue(plan["calibration_required"])
        self.assertEqual(report["holdout_samples"], 4)
        self.assertEqual(report["selected"], 0)
        self.assertEqual(report["entry"], "run_int8")
        self.assertEqual(report["trials"][0]["holdout_rmse"], 0)
        digest = hashlib.sha256((self.root / "case1/model.c").read_bytes()).hexdigest()
        self.assertEqual(digest, report["trials"][0]["model_c_sha256"])
        for opts in ({"calibration_samples": 15}, {"activation_policy": "static"},
                     {"usage": "stream"}, {"verify_data": data}):
            with self.assertRaises(ConversionError):
                self.export(model, x, "int8", calibration_data=data, calibration_method="match", **opts)
            self.assertFalse((self.root / f"case{self.index}").exists())

    @torch.no_grad()
    def test_fixed_gate_export_budget_and_host_precision(self):
        model = _Sequence(nn.GRU)
        x = torch.randn(1, 7, 5)
        plain, before = self.export(model, x, "both", fixed_gates=False)
        compiled, info = self.export(model, x, "both", fixed_gates=True)
        macros, _ = self.export(model, x, "both", fixed_gates=False, flags=("-DNN_GRAPH_FIXED_GATES=1",))
        self.assertEqual(info["parameter_bytes"], before["parameter_bytes"] + 516)
        self.assertEqual(info["workspace_bytes_lower_bound"], before["workspace_bytes_lower_bound"])
        self.assertEqual(info["fixed_gates"]["table_bytes"], 516)
        self.assertEqual(info["fixed_gates"]["method"], "quadratic_q20_v1")
        self.assertEqual(info["fixed_gates"]["intervals"], 128)
        np.testing.assert_array_equal(plain.run(x.numpy(), "run_fp32"), compiled.run(x.numpy(), "run_fp32"))
        np.testing.assert_array_equal(macros.run(x.numpy(), "run_quantized"),
                                      compiled.run(x.numpy(), "run_quantized"))
        source = self.root / "1.pth"
        for short in (0, 1):
            plan = plan_checkpoint(source, options=DeploymentOptions(
                precision="both", fixed_gates=True, flash_budget_bytes=info["parameter_bytes"] - short,
            ))
            self.assertEqual(plan["fits_budget"], not short)
            self.assertEqual(plan["memory"]["fixed_gates"], info["fixed_gates"])
        wide, wide_info = self.export(model, x, "int16", fixed_gates=True)
        np.testing.assert_allclose(wide.run(x.numpy(), "run"), model(x).numpy().ravel(), atol=0.001)
        self.assertEqual(wide_info["fixed_gates"]["fraction_bits"], 20)
        for opts in ({"precision": "fp32", "fixed_gates": True}, {"fixed_gates": 1}):
            with self.assertRaises(ConversionError):
                plan_checkpoint(source, options=DeploymentOptions(**opts))
        model.rnn = nn.RNN(5, 7, batch_first=True, nonlinearity="relu")
        with self.assertRaisesRegex(ConversionError, "tanh"):
            self.export(model, x, "int8", fixed_gates=True)

    def test_automatic_gates_obey_flash_limit_and_manual_override(self):
        model = _Sequence(nn.GRU)
        x = torch.randn(1, 7, 5)
        _, default = self.export(model, x, "int8")
        cost = default["parameter_bytes"]
        self.assertEqual(default["fixed_gates"]["table_bytes"], 516)
        self.assertEqual(default["optimization"]["gates"]["requested"], "auto")
        self.assertIn("shared integer lookup", default["activation_quantization"])
        for settings, enabled in (
            (dict(flash_budget_bytes=cost), True),
            (dict(flash_budget_bytes=cost - 1), False),
            (dict(optimize="flash"), False),
            (dict(optimize="manual"), False),
            (dict(fixed_gates=False), False),
            (dict(optimize="flash", fixed_gates=True), True),
        ):
            with self.subTest(settings=settings):
                plan = plan_checkpoint(self.root / "1.pth", options=DeploymentOptions(**settings))
                self.assertTrue(plan["fits_budget"])
                self.assertEqual(plan["options"]["fixed_gates"], enabled)
                self.assertEqual("fixed_gates" in plan["memory"], enabled)
                self.assertEqual(plan["budget"]["parameter_bytes"], cost if enabled else cost - 516)
        _, small = self.export(model, x, "int8", flash_budget_bytes=cost - 1)
        self.assertTrue(small["optimization"]["gates"]["flash_fallback"])
        self.assertNotIn("fixed_gates", small)
        self.assertNotIn("shared integer lookup", small["activation_quantization"])

    def test_fixed_gate_full_grid(self):
        """Compile the exported table, including both changes of interpolation spacing."""
        self.export(_Sequence(nn.LSTM), torch.randn(1, 3, 5), "int8")
        probe = self.root / "gate.exe"
        source = r"""
#include "model.c"
#include <stdio.h>

int main(void)
{
    float previous = 0.0f;
    double max_error = 0.0;

    /* 遍历内核实际使用的全部输入坐标，并检查对称性和 Sigmoid 恒等式。 */
    for (uint32_t i = 0; i <= (8u << 21); ++i) {
        const float x = (float)i * (1.0f / 2097152.0f);
        const float y = graph_gate_tanh(x);
        const double error = fabs((double)y - tanh((double)x));

        if (!(y >= previous && y <= 1.0f) || graph_gate_tanh(-x) != -y
            || graph_gate_sigmoid(2.0f * x) != (1.0f + y) * 0.5f
            || graph_gate_sigmoid(-2.0f * x) != (1.0f - y) * 0.5f) {
            return 1;
        }

        previous = y;
        max_error = error > max_error ? error : max_error;
    }

    printf("%.12g\n", max_error);

    return max_error > 0.0000016 || graph_gate_tanh(FLT_MAX) != 1.0f
           || graph_gate_sigmoid(-FLT_MAX) != 0.0f;
}
"""
        subprocess.run([
            "gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DNN_GRAPH_FIXED_GATES=1", "-I", str(self.root / "case1"),
            "-x", "c", "-", "-lm", "-o", str(probe),
        ], input=source, text=True, check=True)
        subprocess.run([str(probe)], capture_output=True, check=True)

    @torch.no_grad()
    def test_full_output_requires_blocks_and_reverse_is_not_streamed(self):
        x = torch.randn(1, 6, 5)
        net = _Sequence(nn.RNN, head="all")
        native, info = self.export(net, x, "fp32")
        self.assertEqual(info["streaming"]["min_steps"], 6)
        api = native.library
        size = api.ai_model_stream_size()
        ctx = ct.create_string_buffer(size)
        self.assertEqual(api.ai_model_stream_reset(ctx, size), 0)
        run = api.ai_model_stream_run_fp32
        run.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p]
        result = np.empty(24, np.float32)
        self.assertNotEqual(run(x.data_ptr(), 5, result.ctypes.data, 24, ctx), 0)
        self.assertEqual(run(x.data_ptr(), 30, None, 0, ctx), 0)
        self.assertEqual(run(x.data_ptr(), 30, result.ctypes.data, 24, ctx), 0)
        expected = net(torch.cat((x, x), dim=1))[:, 6:]
        np.testing.assert_allclose(result, expected.numpy().ravel(), atol=1e-6)
        _, info = self.export(_Sequence(nn.LSTM, reverse=True), x, "both")
        self.assertNotIn("streaming", info)
