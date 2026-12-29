"""Tests for paired, exact-object Arm kernel selection."""

import hashlib
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_converter import ConversionError, compiler_schedule, kernel_reloads


def _digest(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


class KernelReloadTests(unittest.TestCase):
    """Exercise the measurement gate without an Arm compiler or target."""

    def setUp(self) -> None:
        candidates = [
            {"id": key, "object_sha256": _digest(key)}
            for key in ("default", "scalar", "portable")
        ]
        self.study = {
            "candidates": candidates, "flags": ["-O3"], "study_sha256": _digest("study"),
            "compiler": "GCC", "policy": "dynamic", "precision": "int8",
            "checkpoint_sha256": _digest("weights"), "model_c_sha256": _digest("C"),
            "workspace_bytes": 400, "parameter_bytes": 100, "comparison": "whole_graph_v1",
        }
        self.data = kernel_reloads.template(self.study, None)
        self.data.update(
            clock_hz=1000000, device="fixture", cores=2, memory="test",
            weights_memory="test", input_sha256=_digest("in"), host_sha256=_digest("out"),
            timing_protocol="warm1_x3",
        )
        for item, speed in zip(self.data["runs"], (100, 91, 96)):
            key = item["id"]
            item.update(
                elf_sha256=_digest("elf" + key), board_sha256=_digest("out"),
                guards_verified=True, repeat_verified=True, image_bytes=speed * 10,
            )
            for repeat in range(2):
                block = []
                for core in range(2):
                    block.append({
                        "sha256": _digest(f"{key}_{repeat}_{core}"), "stack_bytes": 201 - speed,
                        "cycles": [[1, speed, speed + 1] for _ in range(4)],
                    })
                item["loads"].append(block)

    def _decision(self) -> str:
        result = kernel_reloads.select(self.study, self.data, self.study["candidates"])
        return result["selected"]

    def test_stack_and_image_caps(self) -> None:
        """Charge stack once and distinguish linked size from object size."""
        original = deepcopy(self.data)
        self.assertEqual(self._decision(), "scalar")
        self.assertEqual(self.data, original)
        self.data["limits"]["stack_bytes"] = 105
        self.assertEqual(self._decision(), "portable")
        self.data["limits"]["workspace_plus_stack_bytes"] = 504
        self.assertEqual(self._decision(), "default")
        self.data["limits"]["image_bytes"] = 999
        with self.assertRaises(ConversionError):
            self._decision()

    def test_disjoint_reloads_and_noise(self) -> None:
        """The best aggregate median can mask one slow core."""
        record = self.data["runs"][1]
        record["loads"][1][0]["cycles"] = [[100] * 3] * 4
        self.assertEqual(self._decision(), "portable")
        self.data["runs"][2]["loads"][1][0]["cycles"] = [[110] * 3] * 4
        self.assertEqual(self._decision(), "default")

    def test_disclose_why_a_faster_mean_is_not_enough(self) -> None:
        """A small repeatable lead can still miss the independent median gate."""
        for step, item in zip((1000, 989, 900), self.data["runs"]):
            for group in item["loads"]:
                for sample in group:
                    sample["cycles"] = [[step] * 3 for _ in range(4)]
        self.data["runs"][2]["image_bytes"] = 1001
        self.data["limits"]["image_bytes"] = 1000
        report = kernel_reloads.select(self.study, self.data, self.study["candidates"])
        self.assertEqual(report["selected"], "default")
        misses = {row["id"]: row["rejected_by"] for row in report["candidates"]}
        self.assertEqual(misses["default"], [])
        self.assertEqual(misses["scalar"], ["median"])
        self.assertEqual(misses[self.data["runs"][2]["id"]], ["image_bytes"])

    def test_timer_frequency_is_separate_from_cpu_clock(self) -> None:
        """The ranking uses raw ticks. Only presentation changes with frequency."""
        self.data.update(clock_hz=480000000, counter_hz=1000000)
        report = kernel_reloads.select(self.study, self.data, self.study["candidates"])
        best = next(row for row in report["candidates"] if row["id"] == report["selected"])
        self.assertEqual(best["mean_ms"], 0.091)
        for value in (0, True, -1, 1.25):
            self.data["counter_hz"] = value
            with self.subTest(value=value), self.assertRaises(ConversionError):
                self._decision()

    def test_panel_controls_do_not_require_a_pipeline(self) -> None:
        """Offer the opposite layout only for a proven input panel."""
        meta = {"q28": {"mode": "dynamic"}}
        for marker, name, enabled in (("REUSE", "planar", 0), ("REUSE_TRIAL", "panel", 1)):
            source = f"#define GRAPH_INPUT_{marker} 1\n".encode()
            for core in ("a35", "a53"):
                trials = compiler_schedule._kernel_trials(meta, source, core)
                self.assertEqual(trials[name]["switches"], [f"-DNN_GRAPH_USE_INPUT_PANEL={enabled}"])
                self.assertNotIn("separate", trials)
            for core in ("m7", "m4", "a9"):
                self.assertNotIn(name, compiler_schedule._kernel_trials(meta, source, core))

    def test_no_malformed_or_stale_evidence(self) -> None:
        """Reject mixing clock, model, workload or status evidence."""
        first = self.data["runs"][0]["loads"][0][0]
        for key, value in (
            ("cycles", [[0, 1, 2]] * 4), ("cycles", [[True, 1, 2]] * 4),
            ("cycles", [[1, 1, 1]] * 2), ("cycles", [[2, 1]] * 4),
            ("stack_bytes", -2), ("sha256", _digest("scalar_1_0")),
        ):
            with self.subTest(key=key), self.assertRaises(ConversionError):
                saved, first[key] = first[key], value
                try:
                    self._decision()
                finally:
                    first[key] = saved

        for row, key, value in (
            (self.data, "cores", 1), (self.data, "clock_hz", 0),
            (self.data, "study_sha256", _digest("different study")),
            (self.data["runs"][1], "object_sha256", _digest("different code")),
            (self.data["runs"][1], "board_sha256", _digest("different scores")),
            (self.data["runs"][1], "guards_verified", False),
        ):
            saved, row[key] = row[key], value
            with self.subTest(key=key), self.assertRaises(ConversionError):
                self._decision()
            row[key] = saved

    def test_isa_and_abi(self) -> None:
        """Strict scalar must keep the hardware FPU and avoid two CPU flags."""
        meta = {"q28": {"mode": "dynamic"}}
        for core in ("m4", "m7", "a35", "a53"):
            trials = compiler_schedule._kernel_trials(meta, b"", core)
            common = [f"-mcpu=cortex-{core}", "-O3", "-ffp-contract=off"]
            if core.startswith("m"):
                common += ["-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"]
            chosen = compiler_schedule._build_flags(common, trials["scalar"])
            self.assertIn("-DNN_FORCE_SCALAR=1", chosen)
            if core.startswith("m"):
                self.assertIn("-mfloat-abi=hard", chosen)
                self.assertIn("-march=armv7-m", chosen)
            else:
                self.assertIn(f"-mcpu=cortex-{core}+nosimd", chosen)
            self.assertNotIn(common[0], chosen)
            self.assertEqual(compiler_schedule._build_flags(common, trials["default"]), common)
        with self.assertRaises(ConversionError):
            compiler_schedule._kernel_trials({"q28": {"mode": "static"}}, b"", "m7")
