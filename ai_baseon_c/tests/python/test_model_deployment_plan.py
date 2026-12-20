"""Check the same deployment decisions at the Python, CLI, Studio and C boundaries."""

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

from generate_example_models import generate_examples
from library_sources import (
    ARM_TARGETS, RISCV_TARGETS, export_runtime, matches_runtime_sources,
)
from model_converter import ConversionError, DeploymentOptions, convert_checkpoint, plan_checkpoint
from model_converter.cli import main
from model_converter import graph_resources
from model_studio.analysis import analyze_session, load_session
from model_studio.services import export_session


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.models = cls.root / "models"
        generate_examples(cls.models, image_graph=True)

    def _inspect(self, *args):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            result = main([str(self.models / "image.pth"), "--plan", *args])
        report = json.loads(buffer.getvalue())
        self.assertEqual(report["format"], "ai4c_plan_v1")
        return result, report

    def test_c99_compiler_enforces_target_workspace_budget(self):
        """An unexpected ABI size increase must fail even after host planning."""
        for kind in ("cnn", "image"):
            with self.subTest(kind=kind):
                directory = self.root / ("abi_" + kind)
                convert_checkpoint(
                    self.models / (kind + ".pth"), directory,
                    precision="both", bundle_runtime=True, ram_budget_bytes=65536,
                )
                command = [
                    "gcc", "-std=c99", "-pedantic-errors", "-fsyntax-only",
                    "-Iruntime", "model.c",
                ]
                subprocess.run(command, cwd=directory, check=True, capture_output=True)
                header = directory / "model.h"
                text = header.read_text(encoding="utf-8")
                # Simulate additional target padding without editing the guard.
                marker = "} ai_model_workspace_t;"
                self.assertEqual(text.count(marker), 1)
                header.write_text(
                    text.replace(marker, "    char padding[65536];\n" + marker),
                    encoding="utf-8",
                )
                rejected = subprocess.run(command, cwd=directory, capture_output=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(b"model_workspace_exceeds_ram_budget_t", rejected.stderr)

    def test_plan_and_studio_match_export(self):
        cases = (("cnn", dict(cache_policy="copy")), ("rnn", dict(recurrent_block=2)),
                 ("lstm", dict(recurrent_block=2)), ("image", dict(q28=True)),
                 ("image", dict(precision="int16")), ("image", dict(precision="fp32")),
                 ("image", dict(runtime_target="cortex-m4-no-dsp-softfp")),
                 ("lstm", dict(runtime_target="cortex-m7-sp")))
        for idx, (kind, settings) in enumerate(cases):
            with self.subTest(kind=kind, settings=settings):
                source = self.models / (kind + ".pth")
                options = DeploymentOptions(bundle_runtime=True, ram_budget_bytes=65536, **settings)
                plan = plan_checkpoint(source, options=options)
                json.dumps(plan, allow_nan=False)
                preview = analyze_session(load_session(source), ram_budget_bytes=65536, **settings)
                directory = self.root / f"package{idx}"
                manifest = convert_checkpoint(source, directory, **asdict(options))
                self.assertTrue(plan["fits_budget"])
                self.assertEqual(plan["checkpoint_sha256"], manifest["checkpoint_sha256"])
                self.assertEqual(plan["runtime_sources"], manifest["bundled_runtime"]["sources"])
                self.assertEqual(preview["deployment"]["runtime_target"], options.runtime_target)
                if options.runtime_target in ARM_TARGETS:
                    for key in ARM_TARGETS[options.runtime_target].metadata():
                        self.assertEqual(plan[key], preview["deployment"][key])
                        self.assertEqual(manifest["bundled_runtime"][key], plan[key])
                self.assertEqual(plan["memory"]["workspace_members"], manifest["workspace_members"])
                self.assertEqual(plan["budget"]["parameter_bytes"], manifest["parameter_bytes"])
                self.assertEqual(plan["array_payload_bytes"],
                                 preview["deployment"]["array_payload_by_parameter"])
                self.assertEqual(plan["budget"]["workspace_bytes_aligned"],
                                 manifest["deployment_budget"]["workspace_bytes_aligned"])
                if kind == "image":
                    self.assertEqual(plan["nodes"], manifest["nodes"])
                    self.assertEqual(plan["graph_optimizations"], manifest["graph_optimizations"])
                    self.assertEqual(plan["memory"].get("q28"), manifest.get("q28"))
                if kind in ("rnn", "lstm"):
                    self.assertEqual(plan["runtime_sources"], [kind + ".c", "platform.c"])
                    self.assertFalse((directory / "runtime/cnn.h").exists())
                    self.assertFalse((directory / "runtime/cnn.c").exists())
                    subprocess.run(["gcc", "-std=c99", "-pedantic-errors", "-O2", "-Wall", "-Wextra", "-Werror",
                                    "model.c", "example.c", *["runtime/" + name for name in
                                    plan["runtime_sources"]], "-lm", "-o", "example.exe"],
                                   cwd=directory, check=True, capture_output=True)
                    subprocess.run([str(directory / "example.exe")], check=True, capture_output=True)

    def test_riscv_profile_is_shared_by_planner_studio_and_build_notes(self):
        for target, profile in RISCV_TARGETS.items():
            with self.subTest(target=target):
                status, plan = self._inspect("--runtime-target", target, "--optimize", "balanced")
                self.assertEqual(status, 0)
                self.assertEqual(plan["riscv_gcc_target_flags"], profile.flags)
                self.assertEqual(plan["riscv_backend"], profile.backend)
                for name in ("image", "lstm"):
                    directory = self.root / f"{target}-{name}"
                    session = load_session(self.models / (name + ".pth"))
                    exported = export_session(session, directory, runtime_target=target,
                                              optimize="balanced")
                    runtime = exported["manifest"]["bundled_runtime"]
                    self.assertEqual(runtime["riscv_gcc_target_flags"], profile.flags)
                    self.assertEqual(runtime["riscv_backend"], profile.backend)
                    notes = (directory / "README.txt").read_text(encoding="utf-8")
                    self.assertIn(" ".join(profile.flags), notes)
                    self.assertIn("riscv64-unknown-elf-gcc", notes)
                    if name == "lstm":
                        self.assertTrue((directory / "runtime/nn_riscv_caps.h").is_file())
                        self.assertTrue((directory / "runtime/kernels/backends/riscv.h").is_file())

    def test_arm_preset_matches_graph_and_bundled_runtime(self):
        for name, profile in ARM_TARGETS.items():
            with self.subTest(target=name):
                code, plan = self._inspect("--runtime-target", name)
                self.assertEqual(code, 0)
                self.assertEqual(plan["arm_backend"], profile.backend)
                self.assertEqual(plan["arm_gcc_target_flags"], list(profile.flags))
                for model in ("image", "lstm"):
                    directory = self.root / f"{name}-{model}"
                    doc = convert_checkpoint(
                        self.models / f"{model}.pth", directory, runtime_target=name,
                    )
                    runtime = doc["bundled_runtime"]
                    self.assertEqual(runtime["arm_backend"], profile.backend)
                    for key, value in profile.metadata().items():
                        self.assertEqual(runtime[key], value)
                        self.assertEqual(plan[key], value)
                    notes = (directory / "README.txt").read_text(encoding="utf-8")
                    self.assertIn(" ".join(profile.flags), notes)
                    self.assertIn(" ".join(profile.link_flags), notes)
                    self.assertIn(profile.compiler, notes)
                    file = "model.c" if model == "image" else "runtime/nn_platform.h"
                    code = (directory / file).read_text(encoding="utf-8")
                    self.assertIn(profile.architecture, code)
                    if model == "image":
                        allow = int(profile.backend != "portable")
                        self.assertIn(f"#define GRAPH_ALLOW_SIMD {allow}", code)
                        if profile.schedule:
                            self.assertIn(f"#define NN_GRAPH_M_CORE {profile.schedule}", code)

    def test_arm_cpu_fpu_and_abi_are_independent(self):
        base = ("--runtime-target", "cortex-m4")
        for backend, abi, expected in (
                ("scalar", "hard", "cortex-m4-no-dsp"),
                ("scalar", "softfp", "cortex-m4-no-dsp-softfp"),
                ("scalar", "soft", "cortex-m4-no-dsp-soft"),
                ("dsp", "soft", "cortex-m4-soft")):
            with self.subTest(backend=backend, abi=abi):
                code, plan = self._inspect(*base, "--arm-backend", backend,
                                           "--arm-float-abi", abi)
                self.assertEqual(code, 0)
                self.assertEqual(plan["options"]["runtime_target"], expected)
                self.assertEqual(plan["arm_float_abi"], abi)
                self.assertEqual(plan["arm_fpu"], "none" if abi == "soft" else "fpv4-sp-d16")
                if backend == "scalar" and abi != "soft":
                    self.assertIn("-march=armv7-m", plan["arm_gcc_target_flags"])
                    self.assertIn("-mcpu=cortex-m4", plan["arm_gcc_link_flags"])
                    self.assertNotIn("-march=armv7-m", plan["arm_gcc_link_flags"])
        for args in (("--arm-fpu", "double"), (*base, "--arm-fpu", "double"),
                     (*base, "--arm-fpu", "none", "--arm-float-abi", "hard"),
                     (*base, "--arm-fpu", "single", "--arm-float-abi", "soft"),
                     ("--runtime-target", "cortex-a9", "--arm-backend", "neon", "--arm-fpu", "none"),
                     ("--runtime-target", "cortex-m3", "--arm-backend", "dsp"),
                     ("--runtime-target", "rv64gcv", "--arm-fpu", "none")):
            with self.subTest(options=args):
                code, plan = self._inspect(*args)
                self.assertEqual(code, 2)
                self.assertFalse(plan["ok"])

    def test_arm_scalar_guards_reject_dsp_and_wrong_pcs(self):
        from arm_profiles import arm_preamble

        for name, profile in ARM_TARGETS.items():
            if not profile.scalar_v7:
                continue
            with self.subTest(name=name):
                cmd = ["gcc", "-std=c99", "-E", "-P", "-x", "c", "-", "-D__arm__=1",
                       "-D__ARM_ARCH_7M__=1"]
                if profile.abi != "soft":
                    cmd.append("-D__ARM_FP=" + ("14" if profile.precision == "double" else "6"))
                if profile.abi == "hard":
                    cmd.append("-D__ARM_PCS_VFP=1")
                source = arm_preamble(name, graph=True).encode()
                subprocess.run(cmd, input=source, capture_output=True, check=True)
                wrong = "-U__ARM_PCS_VFP" if profile.abi == "hard" else "-D__ARM_PCS_VFP=1"
                banned = ["-D__ARM_FEATURE_DSP=1", "-D__ARM_FEATURE_SIMD32=1"]
                if profile.abi == "project":
                    self.assertFalse(any(s.startswith(("-mfpu", "-mfloat-abi")) for s in profile.flags))
                    for flag in (wrong, "-U__ARM_FP"):
                        subprocess.run([*cmd, flag], input=source, capture_output=True, check=True)
                else:
                    banned.append(wrong)
                for flag in banned:
                    error = subprocess.run([*cmd, flag], input=source, capture_output=True)
                    self.assertNotEqual(error.returncode, 0)
                    self.assertIn(b"target mismatch", error.stderr)

    def test_arm_rejects_mismatched_architecture_and_core(self):
        directory = self.root / "m7-wrong-flags"
        convert_checkpoint(self.models / "image.pth", directory, runtime_target="cortex-m7")
        command = ["gcc", "-E", "model.c"]
        for flags in (["-D__arm__=1", "-D__ARM_ARCH_7M__=1"],
                      ["-D__arm__=1", "-D__ARM_ARCH_7EM__=1"],
                      ["-D__arm__=1", "-D__ARM_ARCH_7EM__=1",
                       "-D__CORTEX_M=4", "-D__ARM_FEATURE_DSP=1", "-D__ARM_FEATURE_SIMD32=1"]):
            result = subprocess.run(command + flags, cwd=directory, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"target mismatch", result.stderr)

    def test_riscv_target_rejects_incompatible_architecture(self):
        directory = self.root / "bad_isa"
        convert_checkpoint(self.models / "image.pth", directory, runtime_target="rv64gcv")
        command = ["gcc", "-std=c99", "-fsyntax-only", "model.c"]
        subprocess.run(command, cwd=directory, check=True, capture_output=True)
        mismatch = subprocess.run([*command, "-D__riscv=1", "-D__riscv_xlen=32"],
                                  cwd=directory, capture_output=True)
        self.assertNotEqual(mismatch.returncode, 0)
        self.assertIn(b"RISC-V target mismatch", mismatch.stderr)
        with self.assertRaises(ConversionError):
            plan_checkpoint(self.models / "cnn.pth", options=DeploymentOptions(
                runtime_target="rv32imac-xxldsp", cache_policy="packed"))

    def test_studio_plans_once_and_uses_that_layout(self):
        source = self.models / "image.pth"
        session = load_session(source)
        estimate = plan_checkpoint(source, options=DeploymentOptions(q28=True))
        exact = estimate["budget"]["workspace_bytes_aligned"]
        with patch.object(graph_resources, "plan_layout", wraps=graph_resources.plan_layout) as search:
            export = export_session(session, self.root / "studio", q28=True, ram_budget_bytes=exact)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(export["analysis"]["deployment"]["q28"], export["manifest"]["q28"])

    def test_no_calibration_or_staging_when_inspecting(self):
        before = set(self.root.rglob("*"))
        with patch("model_converter.graph_calibration.calibrate_graph", side_effect=AssertionError), \
                patch("model_converter.publication.staged_export", side_effect=AssertionError):
            code, plan = self._inspect("--activation-policy", "static", "--q28")
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["calibration_required"])
        self.assertEqual(code, 0)
        self.assertEqual(before, set(self.root.rglob("*")))

    def test_planning_does_not_load_renderers_or_gui(self):
        script = """
import sys
from model_converter import plan_checkpoint
plan_checkpoint(sys.argv[1])
for name in ('tkinter', 'model_studio', 'model_converter.c_graph', 'model_converter.graph_emit',
             'model_converter.emitter', 'model_converter.publication'):
    if name in sys.modules:
        raise RuntimeError(name)
"""
        subprocess.run([sys.executable, "-B", "-c", script, str(self.models / "image.pth")],
                       cwd=TOOLS, capture_output=True, check=True, timeout=90)

    def test_deficits_and_rejection_are_distinct(self):
        code, plan = self._inspect("--flash-budget-bytes", "11", "--ram-budget-bytes", "1")
        self.assertEqual(code, 3)
        self.assertTrue(plan["ok"])
        self.assertFalse(plan["fits_budget"])
        cost = plan["budget"]
        self.assertEqual(cost["flash_shortfall_bytes"], cost["parameter_bytes"] - 11)
        self.assertEqual(cost["ram_shortfall_bytes"], cost["workspace_bytes_aligned"] - 1)
        output = self.root / "invalid"
        with patch("model_converter.graph_emit.quantize_rows", side_effect=AssertionError):
            with self.assertRaisesRegex(ConversionError, "RAM"):
                convert_checkpoint(self.models / "image.pth", output, ram_budget_bytes=1)
        for args in (("--precision", "bogus"), ("--precision", "fp32", "--q28"),
                     ("--ram-budget-bytes", "-1"), ("--output-dir", str(output)),
                     ("--input-scale", "nan"), ("--calibration-data", "unread.npy")):
            with self.subTest(args=args):
                code, result = self._inspect(*args)
                self.assertEqual(code, 2)
                self.assertFalse(result["ok"])
                self.assertTrue(result["error"])
        self.assertFalse(output.exists())

    def test_compatibility_and_include_boundaries(self):
        self.assertTrue(matches_runtime_sources("rnn", ["cnn.c", "rnn.c", "platform.c"]))
        self.assertFalse(matches_runtime_sources("rnn", ["other.c", "rnn.c", "platform.c"]))
        self.assertFalse(matches_runtime_sources("lstm", ["lstm.c", "lstm.c", "platform.c"]))
        root = self.root / "isolated"
        (root / "src").mkdir(parents=True)
        (root / "src/platform.c").write_text("", encoding="utf-8")
        (root / "src/rnn.c").write_text('#include "../other.h"\n', encoding="utf-8")
        (root / "other.h").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "outside runtime"):
            export_runtime(root / "output", ("rnn",), library=root)
        self.assertFalse((root / "output/other.h").exists())
