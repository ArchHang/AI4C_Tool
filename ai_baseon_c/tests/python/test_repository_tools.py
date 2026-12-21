"""Portable release-check and untrained-example contracts; no corpus or hardware."""

import ast
import contextlib
import hashlib
import io
import json
import operator
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import ai4c_version
from check_repository import CORE_TEST_MODULES, EXTERNAL_TESTS, REQUIRED_FIXTURES, core_suite, _flatten
from check_repository import _parallel_suite, _print_failed_process, _python_tests
import configure_make
from generate_example_models import generate_examples
from verification_output import fresh_run_directory


class LayeringTests(unittest.TestCase):
    def test_source_selection_neither_imports_nor_guesses_the_factory(self):
        from model_studio.factories import inspect_source

        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "training"
            package.mkdir()
            (package / "__init__.py").write_text("raise RuntimeError", encoding="utf-8")
            file = package / "models.py"
            file.write_text(
                "raise RuntimeError('never import')\n"
                "class Model(nn.Module):\n    def forward(self,x):\n"
                "        if x.dim() == 3: return x\n"
                "class Required(nn.Module):\n    def __init__(self, width): pass\n"
                "def build(*, width=2): pass\n"
                "def required(*, width): pass\n"
                "def positional(x, /): pass\n", encoding="utf-8")
            info = inspect_source(file)
            self.assertEqual(info.project, Path(folder).resolve())
            self.assertEqual(info.candidates, ("training.models:Model", "training.models:build"))
            self.assertIn("第 4 行", info.hints[0])
            file.write_text("def (", encoding="utf-8")
            with self.assertRaises(ValueError):
                inspect_source(file)
            file.write_bytes(b" " * (2 * 1024 * 1024 + 1))
            with self.assertRaisesRegex(ValueError, "2 MiB"):
                inspect_source(file)

    def test_new_model_test_modules_are_classified(self):
        """Portable modules must be run, hardware-specific suites opted out explicitly."""
        external = {"test_model_studio_board_matrix", "test_model_studio_windows_cpu_kernel"}
        optional = {"test_model_studio_gui"}
        modules = {p.stem for p in (TOOLS.parent / "tests/python").glob("test_model_*.py")}
        self.assertFalse(modules - set(CORE_TEST_MODULES) - external - optional)

    def test_converter_and_studio_import_direction(self):
        """Include lazy imports in cycle checks without loading Torch or Tk."""
        from graphlib import TopologicalSorter

        dependencies = TopologicalSorter()
        for package in ("model_converter", "model_studio"):
            for path in (TOOLS / package).glob("*.py"):
                name = package + "." + path.stem
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                modules = set()
                for entry in ast.walk(tree):
                    if isinstance(entry, ast.Import):
                        modules.update(item.name for item in entry.names)
                    elif isinstance(entry, ast.ImportFrom):
                        prefix = package + "." if entry.level else ""
                        if entry.module:
                            modules.add(prefix + entry.module)
                        else:
                            modules.update(prefix + item.name for item in entry.names)
                if package == "model_converter":
                    for module in modules:
                        self.assertNotIn(module.split(".")[0], ("model_studio", "tkinter"), name)
                dependencies.add(name, *modules)
        dependencies.prepare()


class DocumentationTests(unittest.TestCase):
    """Check navigation and operator names against this checkout."""

    def test_product_notices_match_the_exporter(self) -> None:
        """Keep project notices consistent without rewriting vendor notices."""
        root = TOOLS.parents[1]
        copyright_line = ai4c_version.COPYRIGHT
        display = copyright_line.replace("Copyright (c)", "AI4C Tool ©")
        for name in (
            "README.md",
            "ai_baseon_c/README.md",
            "ai_baseon_c/packaging/start.html",
        ):
            with self.subTest(page=name):
                self.assertIn(display, (root / name).read_text(encoding="utf-8"))

        notice = (root / "NOTICE.md").read_text(encoding="utf-8")
        self.assertIn(copyright_line, notice)
        documented = set(re.findall(r"`(\w+\.[ch])`", notice))
        self.assertTrue(documented)
        covered = set()
        for folder in ("src", "include"):
            for path in (TOOLS.parent / folder).rglob("*.[ch]"):
                header = path.read_text(encoding="utf-8").partition("*/")[0]
                if "SPDX-License-Identifier: BSD-3-Clause" not in header:
                    continue
                covered.add(path.name)
                with self.subTest(file=path.relative_to(root)):
                    names = re.findall(r"Copyright [^\n]+", header)
                    self.assertIn(copyright_line, names)
        self.assertSetEqual(covered, documented)

    def test_local_document_links(self) -> None:
        root = TOOLS.parents[1]
        pages = [
            root / "README.md",
            root / "CHANGELOG.md",
            root / "CONTRIBUTING.md",
            root / "NOTICE.md",
            root / ".agents/skills/ai4c-deploy/SKILL.md",
            root / "results/README.md",
            TOOLS.parent / "README.md",
            *sorted((root / "docs").glob("*.md")),
        ]
        for page in pages:
            content = page.read_text(encoding="utf-8")
            with self.subTest(page=page.relative_to(root)):
                anchors = re.findall(r'<a id="([^"]+)"></a>', content)
                self.assertEqual(len(anchors), len(set(anchors)), "Duplicate link target")
                self.assertEqual(content.count("<details>"), content.count("</details>"))
                self.assertEqual(len(re.findall(r"^```", content, re.MULTILINE)) % 2, 0)
            for link in re.findall(r"\]\(([^)]+)\)", content):
                if link.startswith(("https://", "http://", "mailto:")):
                    continue
                with self.subTest(page=page.name, link=link):
                    name, _, anchor = link.partition("#")
                    target = page.parent / name if name else page
                    self.assertTrue(target.exists(), target)
                    if anchor:
                        text = target.read_text(encoding="utf-8")
                        self.assertEqual(text.count(f'id="{anchor}"'), 1)

    def test_operator_reference_covers_dispatch_tables(self) -> None:
        import torch
        from model_converter import graph_ir_capture as capture
        from model_converter import schema

        page = TOOLS.parents[1] / "docs/operators.md"
        supported, marker, _ = page.read_text(encoding="utf-8").partition(
            '<a id="unsupported"></a>'
        )
        self.assertTrue(marker)
        # Compare objects so aliases shared by torch and functional work too.
        namespaces = {
            "F": torch.nn.functional,
            "nn": torch.nn,
            "operator": operator,
            "torch": torch,
        }
        documented = set()
        symbol = r"`(nn|F|torch|operator)\.(\w+)`"
        for prefix, name in re.findall(symbol, supported):
            documented.add(getattr(namespaces[prefix], name))
        if "`abs(x)`" in supported:
            documented.add(abs)
        for table in (
            capture._POOL_TYPES, capture._POOL_FUNCTIONS, capture._INDEXED_POOLS,
            capture._INDEXED_REDUCTIONS,
            capture._UNARY_TYPES, capture._UNARY_FUNCTIONS, capture._PADDING_TYPES,
            capture._PROBABILITY_CALLS, capture._REDUCTION_CALLS,
        ):
            functions = {key for key in table if not isinstance(key, str)}
            self.assertFalse(functions - documented)
            for method in table:
                if isinstance(method, str):
                    self.assertIn(f"`x.{method}(", supported)

        # Only rows explicitly marked INT8 should advertise integer kernels.
        quantized = set()
        for row in supported.splitlines():
            if row.startswith("|") and "**INT8**" in row:
                if "`torch.abs`" in row:
                    quantized.add("abs")
                else:
                    name = re.search(r"`nn\.(\w+)`", row)
                    self.assertIsNotNone(name, row)
                    quantized.add(name.group(1).lower())
        self.assertEqual(quantized, schema.GRAPH_QUANTIZABLE_OPS)


class RepositoryToolsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".repository-tools-test-", dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def test_make_clean_only_removes_products_inside_the_selected_build_directory(self):
        build = self.directory / "build" / "portable"
        build.mkdir(parents=True)
        reference = build / "reference.json"
        reference.write_bytes(b"experiment result")
        for name in ("cnn.o", "test_folded_pool.exe", "test_recurrent_compact.d"):
            (build / name).touch()
        for name in ("test_folded_pool.exe", "test_recurrent_compact.exe"):
            (self.directory / name).touch()
        with patch.object(configure_make, "LIBRARY", self.directory):
            configure_make.clean_build(configure_make.validated_directory(build))
            self.assertEqual(list(build.iterdir()), [reference])
            self.assertEqual(reference.read_bytes(), b"experiment result")
            self.assertTrue((self.directory / "test_folded_pool.exe").is_file())
            self.assertTrue((self.directory / "test_recurrent_compact.exe").is_file())
            reference.unlink()
            configure_make.clean_build(configure_make.validated_directory(build))
            self.assertFalse(build.exists())

    def test_generated_cpu_checkpoints_are_all_supported_untrained_schemas(self):
        import torch
        from model_studio.analysis import load_session
        report = generate_examples(self.directory / "examples")
        self.assertFalse(report["trained"])
        self.assertFalse(report["contains_voice_data"])
        self.assertEqual(report["device"], "cpu")
        self.assertEqual([item["architecture"] for item in report["models"]], ["cnn", "rnn", "lstm"])
        for item in report["models"]:
            path = self.directory / "examples" / item["checkpoint"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item["sha256"])
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(state["metadata"]["training_status"], "untrained_synthetic")
            self.assertTrue(state["metadata"]["example_only"])
            self.assertTrue(all(value.device.type == "cpu" for value in state["state_dict"].values()))
            session = load_session(path, allow_inventory=False)
            self.assertEqual(session.spec.architecture, item["architecture"])
            self.assertEqual(session.spec.dimensions, item["dimensions"])

    def test_matrix_runs_preserve_earlier_results(self):
        parent = self.directory / "build/platform-matrix"
        with fresh_run_directory(None, parent) as first, fresh_run_directory(None, parent) as second:
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, parent)
        empty = self.directory / "manual"
        empty.mkdir()
        evidence = empty / "report.json"
        with fresh_run_directory(empty, parent) as owned:
            self.assertEqual(owned, empty)
            with self.assertRaisesRegex(ValueError, "in use"), fresh_run_directory(empty, parent):
                self.fail("concurrent writers must not share a directory")
            evidence.write_bytes(b"previous result")
        with self.assertRaisesRegex(ValueError, "not empty"), fresh_run_directory(empty, parent):
            self.fail("an occupied directory must not be reused")
        self.assertEqual(evidence.read_bytes(), b"previous result")
        self.assertEqual(list(empty.iterdir()), [evidence])

    def test_equal_seed_preserves_tensor_values_and_existing_output(self):
        import torch
        first, second = self.directory / "a", self.directory / "b"
        generate_examples(first, seed=71);generate_examples(second, seed=71)
        for kind in ("cnn", "rnn", "lstm"):
            left = torch.load(first / (kind + ".pth"), weights_only=True)["state_dict"]
            right = torch.load(second / (kind + ".pth"), weights_only=True)["state_dict"]
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assertTrue(torch.equal(left[key], right[key]))
        before = (first / "examples.json").read_bytes()
        with self.assertRaises(FileExistsError):
            generate_examples(first)
        self.assertEqual((first / "examples.json").read_bytes(), before)
        for seed in (-1, 2 ** 63, True):
            with self.assertRaises(ValueError):
                generate_examples(self.directory / "invalid", seed=seed)
        self.assertFalse((self.directory / "invalid").exists())

    def test_rgb_example_adds_an_operator_graph_without_changing_cpu_rng(self):
        import torch
        before = torch.get_rng_state()
        report = generate_examples(self.directory / "rgb", seed=127, image_graph=True)
        image = next(model for model in report["models"] if model["checkpoint"] == "image.pth")
        self.assertEqual(image["architecture"], "graph")
        self.assertEqual(image["dimensions"]["input_shape"], [1, 3, 16, 24])
        self.assertEqual(image["dimensions"]["output_shape"], [1, 4])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_core_suite_has_no_private_experiment_or_missing_data_skip(self):
        root = TOOLS.parents[1]
        selected = list(_flatten(core_suite(root)))
        identities = {test.id() for test in selected}
        self.assertGreater(len(identities), 100)
        self.assertFalse(identities & EXTERNAL_TESTS)
        self.assertFalse(any("speaker_" in name or "f446_" in name or "board_matrix" in name for name in identities))
        self.assertIn("test_model_studio_system", CORE_TEST_MODULES)
        self.assertNotIn("test_model_studio_gui", CORE_TEST_MODULES)
        self.assertEqual(set(REQUIRED_FIXTURES), {
            "tests/fixtures/recurrent/rnn_model.h",
            "tests/fixtures/recurrent/lstm_model.h",
            "tests/fixtures/recurrent/rnn_params.npz",
            "tests/fixtures/recurrent/lstm_params.npz",
            "tests/fixtures/benchmark-summary.json",
        })

    def test_windows_launcher_has_no_personal_environment_default(self):
        text = (TOOLS.parent / "start_model_studio.cmd").read_text(encoding="utf-8")
        # Only the user's override, the repository venv and PATH can supply Python.
        choices = re.findall(r'(?i)\bset\s+"STUDIO_PYTHON=([^"]+)"', text)
        self.assertEqual(choices, [
            "%MODEL_STUDIO_PYTHON%",
            r"%~dp0..\.venv\Scripts\pythonw.exe",
            r"%~dp0..\.venv\Scripts\python.exe",
            "python",
        ])
        self.assertNotRegex(text, r"(?i)[a-z]:[\\/]")

    def test_environment_chooser_forwards_arguments_to_checked_interpreter(self):
        from model_studio_gui import main
        with patch("tkinter.Tk") as root, patch("tkinter.filedialog.askopenfilename", return_value=sys.executable), \
             patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as check, \
             patch("subprocess.Popen") as launch:
            self.assertEqual(main(["--choose-python", "a model.pth", "--seq-length", "7"]), 0)
            self.assertEqual(check.call_args.args[0][-1], "--check-environment")
            command = launch.call_args.args[0]
            self.assertEqual(command[0], sys.executable)
            self.assertEqual(command[-3:], ["a model.pth", "--seq-length", "7"])
            root.return_value.destroy.assert_called_once()
        with patch("tkinter.Tk"), patch("tkinter.filedialog.askopenfilename", return_value="bad python"), \
             patch("subprocess.run", return_value=subprocess.CompletedProcess([], 2, "", "missing PyTorch")), \
             patch("tkinter.messagebox.showerror") as error, patch("subprocess.Popen") as launch:
            self.assertEqual(main(["--choose-python"]), 2)
            launch.assert_not_called()
            self.assertIn("missing PyTorch", error.call_args.args[1])

    def test_frozen_environment_chooser_keeps_external_source_tree_alive(self):
        from model_studio_gui import main
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "_MEIPASS", str(self.directory), create=True), \
             patch("model_studio_gui.external_environment", return_value=contextlib.nullcontext({})), \
             patch("tkinter.Tk"), patch("tkinter.filedialog.askopenfilename", return_value=sys.executable), \
             patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)), patch("subprocess.Popen") as launch:
            launch.return_value.wait.return_value = 0
            self.assertEqual(main(["--choose-python", "example.pth"]), 0)
            script = self.directory / "source/ai_baseon_c/tools/model_studio_gui.py"
            self.assertIn(str(script), launch.call_args.args[0])
            launch.return_value.wait.assert_called_once_with()

    def test_frozen_factory_errors_are_reported_and_staged_files_are_cleaned(self):
        from model_converter.schema import ConversionError
        from model_studio.preparation import Preparation, prepared_checkpoint
        target = self.directory / "result.pth"
        request = Preparation(self.directory / "weights.pth", "model:build", target, shape=(1, 4))

        def worker(args, *, env, **kwargs):
            self.assertEqual(args[:2], [sys.executable, "--prepare-graph"])
            Path(env["_AI4C_FACTORY_LOG"]).write_text("训练输入形状错误", encoding="utf-8")
            return subprocess.CompletedProcess(args, 2)

        with patch.object(sys, "frozen", True, create=True), patch("subprocess.run", side_effect=worker):
            with self.assertRaisesRegex(ConversionError, "训练输入形状错误"), prepared_checkpoint(request):
                self.fail("A failed worker must not publish a checkpoint")
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_failed_child_stdout_and_stderr_are_visible_without_json(self):
        failure = subprocess.CompletedProcess(["synthetic-fixture"], 1,
            stdout="Traceback: synthetic child failure\n", stderr="AssertionError: preserved diagnostic\n")
        visible = io.StringIO()
        with contextlib.redirect_stderr(visible):
            _print_failed_process(failure, "fixture_phase")
        self.assertIn(failure.stdout, visible.getvalue())
        self.assertIn(failure.stderr, visible.getvalue())
        self.assertIn("fixture_phase", visible.getvalue())
        visible = io.StringIO()
        with contextlib.redirect_stderr(visible):
            _print_failed_process(subprocess.CompletedProcess([], 0, "quiet success", ""), "success")
        self.assertEqual(visible.getvalue(), "")

    def test_skipped_child_suite_still_fails_the_strict_gate(self):
        import torch
        previous_threads = torch.get_num_threads()
        def deliberate_fixture_skip():
            raise unittest.SkipTest("synthetic skip must remain a failed verification")
        suite = unittest.TestSuite([unittest.FunctionTestCase(deliberate_fixture_skip)])
        output = self.directory / "strict_skip_fixture.json"
        try:
            with patch("check_repository.core_suite", return_value=suite), contextlib.redirect_stdout(io.StringIO()):
                status = _python_tests(TOOLS.parents[1], output, False)
        finally:
            torch.set_num_threads(previous_threads)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(status, 1)
        self.assertFalse(report["passed"])
        self.assertEqual(report["tests"], 1)
        self.assertEqual(len(report["skipped"]), 1)

    def test_parallel_results_reject_skips_and_missing_tests(self):
        suite = unittest.TestSuite([self])
        success = dict(passed=True, tests=1, failures=0, errors=0, skipped=[], log="ok")
        with patch("check_repository.ProcessPoolExecutor") as pool:
            dispatch = pool.return_value.__enter__.return_value.map
            dispatch.return_value = [success]
            self.assertTrue(_parallel_suite(suite, 2)["passed"])
            self.assertEqual(list(dispatch.call_args.args[1]), [[self.id()]])

            dispatch.return_value = []
            self.assertFalse(_parallel_suite(suite, 2)["passed"])
            skipped = [(self.id(), "skipped fixture")]
            dispatch.return_value = [dict(success, passed=False, skipped=skipped)]
            report = _parallel_suite(suite, 2)
            self.assertFalse(report["passed"])
            self.assertEqual(report["skipped"], skipped)


if __name__ == "__main__":
    unittest.main()
