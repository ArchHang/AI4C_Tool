"""Regression checks for model identity, conditions and paired board samples."""

import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "validation"))
import benchmark_protocol as protocol


def _pair() -> dict:
    digest = "a" * 64
    conditions = {
        "model": dict(checkpoint_sha256=digest, graph_sha256=digest, weights_sha256=digest,
                      input_shape=[1, 3, 9, 7], output_shape=[1, 4], parameters=532),
        "corpus": dict(samples=[1, 8], input_sha256=digest, validation_sha256=digest,
                       preprocessing="unit interval"),
        "export": dict(precision="int8", activation="dynamic", target="auto", goal="manual",
                       calibration="none", budget=2048, numeric_sha256=digest,
                       schedule_sha256=digest),
        "platform": dict(board="example", cpu="M4", clock_hz=1000000, cores=[0],
                         cache="off", placements="SRAM", compiler="gcc 12.3.1", flags=["-O3"],
                         linker_sha256=digest, driver_sha256=digest),
        "timing": dict(counter="DWT", entry="ai_model_run", warmups=1, repeats=3,
                       reduction="mean_of_frame_medians", trace=False),
    }
    base = dict(conditions=conditions, firmware_sha256=digest, scores_sha256=digest,
                capture_sha256=digest, resources=dict(workspace=1680, stack=240,
                                                     linked=8214, parameter_bytes=736),
                loads=[{"0": [[10, 20, 100000], [10, 10, 20]]},
                       {"0": [[20, 30, 100000], [10, 20, 30]]}])
    candidate = copy.deepcopy(base)
    candidate["capture_sha256"] = "b" * 64
    candidate["resources"]["stack"] += 16
    return dict(order=["A", "B", "B", "A"], baseline=base, candidate=candidate)


class BenchmarkProtocolTests(unittest.TestCase):
    """Only allow performance comparisons for a controlled, complete pair."""

    def test_pair_uses_frame_medians(self) -> None:
        left, right = protocol.compare_pair(_pair())
        self.assertEqual(left.calls, 12)
        self.assertAlmostEqual(left.mean_ms, 0.020)
        self.assertEqual(left, right)

    def test_same_display_name_does_not_make_models_interchangeable(self) -> None:
        for section, key, value in (
            ("model", "weights_sha256", "b" * 64), ("model", "graph_sha256", "b" * 64),
            ("model", "input_shape", [1, 3, 7, 9]), ("corpus", "samples", [8, 1]),
            ("export", "activation", "static"), ("export", "budget", 3072),
            ("platform", "cache", "on"), ("platform", "compiler", "gcc 14"),
            ("timing", "warmups", 2), ("timing", "trace", True),
        ):
            with self.subTest(field=key):
                pair = _pair()
                pair["candidate"]["conditions"][section][key] = value
                with self.assertRaises(ValueError):
                    protocol.compare_pair(pair)

    def test_timer_frequency_is_distinct_from_the_cpu_clock(self) -> None:
        pair = _pair()
        for version in ("baseline", "candidate"):
            settings = pair[version]["conditions"]
            settings["platform"]["clock_hz"] = 480_000_000
            settings["timing"].update(counter="TIM2", counter_hz=1_000_000)
        first, _ = protocol.compare_pair(pair)
        self.assertEqual(first.mean_ms, 0.02)
        for hz in (0, True, -1, 1.5, "1000000", 2_000_000):
            with self.subTest(counter_hz=hz), self.assertRaises(ValueError):
                pair["candidate"]["conditions"]["timing"]["counter_hz"] = hz
                protocol.compare_pair(pair)

    def test_static_requires_matching_calibration_inputs(self) -> None:
        pair = _pair()
        for version in ("baseline", "candidate"):
            settings = pair[version]["conditions"]["export"]
            settings.update(activation="static", calibration={
                "method": "lp3", "samples": 20, "input_sha256": "e" * 64})
        protocol.compare_pair(pair)
        calibration = pair["candidate"]["conditions"]["export"]["calibration"]
        calibration["input_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Incomparable"):
            protocol.compare_pair(pair)
        calibration["samples"] = 0
        with self.assertRaisesRegex(ValueError, "sample count"):
            protocol.compare_pair(pair)

    def test_reject_bad_samples_reused_evidence_and_wrong_output(self) -> None:
        for key, value in (("loads", []), ("loads", [{"0": [[0, 1, 2]]}] * 2),
                           ("capture_sha256", "a" * 64), ("scores_sha256", "c" * 64)):
            with self.subTest(field=key):
                pair = _pair()
                pair["candidate"][key] = value
                with self.assertRaises(ValueError):
                    protocol.compare_pair(pair)

        pair = _pair()
        pair["candidate"]["resources"]["workspace"] = 2049
        with self.assertRaisesRegex(ValueError, "ceiling"):
            protocol.compare_pair(pair)
