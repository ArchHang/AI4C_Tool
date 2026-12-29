"""Tk controller tests for model inspection, conversion, and deployment feedback."""

import ast
from collections import Counter, deque
from copy import deepcopy
import gc
import json
from pathlib import Path
import re
from string import Formatter
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from _tkinter import DONT_WAIT

import torch

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
from model_converter.schema import ConversionError
from model_studio.gui import ModelStudio, main
from model_studio.presentation import HELP, deployment_budget, reduction, validation_view


def session_fixture():
    return SimpleNamespace(source=Path("fixture.pth"), state={"weight": torch.tensor([[1.0, -2.0]])},
                           changes=[], warnings=[], spec=SimpleNamespace(architecture="cnn"))


def report_fixture(session=None, **options):
    factor = 4 if options.get("precision") == "fp32" else 1
    return {"schema": "fixture", "supported": True, "deployment": {"precision": options.get("precision", "int8")},
            "summary": {"total_parameters": 2, "macs": 2, "deployed_parameter_bytes": 2 * factor,
                        "workspace_bytes_lower_bound": 4 * factor}, "warnings": ["fixture only"],
            "layers": [{"name": "layer", "op": "Linear", "input_shape": [1, 2], "output_shape": [1, 1],
                        "parameters": 2, "macs": 2, "weight_bytes": 2 * factor, "activation_bytes": 4}],
            "tensors": [{"name": "weight", "shape": [1, 2], "dtype": "float32", "elements": 2,
                         "bytes": 8, "zero_fraction": 0, "min": -2.0, "max": 1.0}]}


class LocalizationTests(unittest.TestCase):
    def test_catalog_covers_ui_and_preserves_format_fields(self):
        from model_studio.english import MESSAGES

        def fields(template):
            return Counter((name, fmt, conversion)
                           for _, name, fmt, conversion in Formatter().parse(template)
                           if name is not None)

        chinese = re.compile(r"[\u3400-\u9fff]")
        sources = set()
        for path in [TOOLS / "model_studio_gui.py", *(TOOLS / "model_studio").glob("*.py")]:
            if path.name == "english.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            sources.update(node.value for node in ast.walk(tree)
                           if isinstance(node, ast.Constant) and isinstance(node.value, str)
                           and chinese.search(node.value))
        # The language selector always shows each language in its native script.
        self.assertEqual(sources - {"中文"}, set(MESSAGES))
        for source, translated in MESSAGES.items():
            with self.subTest(source=source):
                self.assertTrue(translated.strip())
                self.assertNotRegex(translated, chinese)
                self.assertEqual(fields(source), fields(translated))

    def test_translated_budget_and_opaque_backend_messages(self):
        from model_studio import i18n
        from model_converter.budget import require_budget

        self.addCleanup(i18n.set_language, "zh")
        i18n.set_language("en")
        with self.assertRaises(ConversionError) as caught:
            require_budget(dict(flash_budget_bytes=6, ram_budget_bytes=7, parameter_bytes=8,
                                ram_required_bytes=10, flash_shortfall_bytes=2, ram_shortfall_bytes=3,
                                ram_regions=[7], context_bytes=10, context_limit_bytes=7))
        text = i18n.diagnostic(caught.exception)
        self.assertIn("Flash requires 8 B", text)
        self.assertIn("7 contiguous bytes", text)
        for text in ("模型.pth: 缺少输入", "部署预算超限。来自外部模块", "模型参数"):
            self.assertEqual(i18n.diagnostic(ValueError(text)), text)


class GuiControllerTests(unittest.TestCase):
    def test_empty_window_runs_without_scientific_packages_or_worker_polling(self):
        script = """
import gc
import sys
import tkinter as tk
import weakref
sys.path.insert(0, sys.argv[1])
from model_studio.gui import ModelStudio
root = tk.Tk()
root.withdraw()
app = ModelStudio(root)
root.update()
assert app.poll_id is None
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
app.change_language("en")
root.update()
controller = weakref.ref(app)
tracked = weakref.ref(app.model_path)
app.close()
app.close()
del app, root
gc.collect()
assert controller() is None and tracked() is None
"""
        run = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script, str(TOOLS)],
                             capture_output=True, text=True, timeout=25)
        self.assertEqual(run.returncode, 0, run.stderr)

    def setUp(self):
        # Some dialogs and their mocks keep callbacks in cycles until the next
        # GC. Finish the previous test's cleanup before starting a new worker.
        gc.collect()
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.root.withdraw()
        # A mock retaining the TestCase also retains its Tk interpreter. Capture
        # only the messages so the next worker cannot finalize a prior window.
        errors = self.errors = []
        self.error_patch = patch("model_studio.gui.messagebox.showerror",
                                 side_effect=lambda *a, **k: errors.append(a))
        self.error_patch.start()
        self.app = ModelStudio(self.root)
        recent_sizes = self.recent_sizes = deque(maxlen=5)
        self.root.bind("<Configure>", lambda e: recent_sizes.append(
            (str(e.widget), e.width, e.height)), add="+")

    def tearDown(self):
        if hasattr(self, "app"):
            self.wait_idle()
            self.app.close()
        if hasattr(self, "error_patch"):
            self.error_patch.stop()

    def wait_idle(self, timeout=10):
        # update() can keep draining geometry events indefinitely. Check the
        # deadline between events and require both the worker and Tk to go idle.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.root.tk.dooneevent(DONT_WAIT):
                continue
            if not self.app.busy:
                return
            time.sleep(0.01)
        self.fail(f"Worker busy={self.app.busy}, recent widget sizes={list(self.recent_sizes)}")

    def test_hidden_scroll_frame_width_is_independent_of_wrapped_text(self):
        canvas = tk.Canvas(self.root, width=360, highlightthickness=0)
        body = tk.Frame(canvas)
        self.app._mount_scroll_frame(canvas, body)
        window, = canvas.find_all()
        width = int(canvas.itemcget(window, "width"))
        self.assertEqual(width, canvas.winfo_reqwidth())
        label = tk.Label(body, text="short")
        label.pack(fill="x")
        body.bind("<Configure>", lambda e: label.configure(wraplength=max(80, e.width - 4)), add="+")
        for text in ("model.c " * 100, "ok", "长文本 " * 200):
            label.configure(text=text)
            self.wait_idle()
            self.assertEqual(int(canvas.itemcget(window, "width")), width)

    def load_fixture(self):
        self.app.model_path.set("fixture.pth")
        with patch("model_studio.analysis.load_session", return_value=session_fixture()), \
             patch("model_studio.analysis.analyze_session", side_effect=report_fixture):
            self.app.import_model()
            self.wait_idle()

    def test_dynamic_range_and_row_scale_survive_project_roundtrip(self):
        from model_converter import save_graph_checkpoint
        from model_studio import workflow

        app = self.app
        nn = torch.nn
        graph = nn.Sequential(nn.Conv2d(3, 16, 1), nn.ReLU(),
                              nn.Conv2d(16, 32, 1), nn.ReLU(), nn.Conv2d(32, 4, 1)).eval()
        with tempfile.TemporaryDirectory() as folder, \
             patch("model_studio.gui.messagebox.showinfo"), \
             patch("model_studio.gui.filedialog.askdirectory", return_value=folder):
            source = Path(folder) / "projection.pth"
            save_graph_checkpoint(graph, torch.ones(1, 3, 16, 16), source)
            app.model_path.set(str(source))
            app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.assertEqual(app.peak_policy.get(), "full")
            self.assertTrue(app.peak_fields.winfo_manager())
            app.peak_policy.set("predict")
            app.scaling.set("dc")
            workflow.save_project(app)
            self.wait_idle()
            self.assertFalse(self.errors)
            saved, = Path(folder).glob("ai4c_project_*/project.ai4c")
            app.peak_policy.set("full")
            app.scaling.set("maxabs")
            with patch("model_studio.gui.filedialog.askopenfilename", return_value=str(saved)):
                workflow.open_project(app)
                self.wait_idle()
            self.assertFalse(self.errors)
            self.assertEqual(app.peak_policy.get(), "predict")
            self.assertEqual(app.scaling.get(), "dc")
            app.precision.set("fp32")
            self.assertEqual(app.peak_policy.get(), "full")

    def test_project_roundtrip_and_report_windows(self):
        from model_studio import review, workflow

        app = self.app
        with tempfile.TemporaryDirectory() as folder, \
             patch("model_studio.gui.messagebox.askokcancel", return_value=True), \
             patch("model_studio.gui.messagebox.askyesno", return_value=True), \
             patch("model_studio.gui.messagebox.showinfo"), \
             patch("model_studio.gui.filedialog.askdirectory", return_value=folder):
            review.demo(app, "image")
            self.wait_idle(60)
            self.assertFalse(self.errors)
            app.prefix.set("test_model")
            app.runtime_target.set("portable")
            self.assertEqual(app.peak_policy.get(), "full")
            self.assertFalse(app.peak_fields.winfo_manager())
            app.verify_c.set(True)
            app.export_limits = {"flash_budget_bytes": 8192, "ram_budget_bytes": 16384}
            workflow.save_project(app)
            self.wait_idle(60)
            self.assertFalse(self.errors)
            saved, = Path(folder).glob("ai4c_project_*/project.ai4c")
            app.prefix.set("discard")
            app.runtime_target.set("auto")
            with patch("model_studio.gui.filedialog.askopenfilename", return_value=str(saved)):
                workflow.open_project(app)
                self.wait_idle(60)
            self.assertFalse(self.errors)
            self.assertEqual(app.prefix.get(), "test_model")
            self.assertEqual(app.runtime_target.get(), "portable")
            self.assertEqual(tuple(map(float, app.budget_values)), (8.0, 16.0, 0.0, 0.0))
            self.assertEqual(app.io_contract["layout"], "NCHW")
            self.assertEqual(float(app.verify_min_accuracy.get()), 1.0)
            self.assertIsNone(app._last_manifest)
            self.assertTrue(app.verify_c.get())
            app.verify_c.set(False)
            with patch("model_studio.gui.messagebox.askyesnocancel", return_value=False):
                workflow.run(app, "--compare")
                self.wait_idle(60)
            self.assertFalse(self.errors)
            workflow.show(app, dict(samples=1, layers=[], output_error={"max_abs": 0.0},
                                    latency={"median_us": 2.0}, scope="output_only"))
            self.wait_idle()
            self.assertGreaterEqual(sum(isinstance(w, tk.Toplevel)
                                        for w in self.root.winfo_children()), 2)

    def test_offline_demo_import_budget_and_verification(self):
        from model_studio import review

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        app = self.app
        with patch("model_studio.review.messagebox.askokcancel", return_value=True), \
             patch("model_studio.review.messagebox.askyesno", return_value=True), \
             patch("model_studio.review.filedialog.askdirectory", return_value=folder.name):
            review.demo(app, "sensor")
            self.wait_idle(60)
            self.assertFalse(self.errors)
            self.assertEqual(app.io_contract["layout"], "NCT")
            self.assertEqual(app.verify_min_accuracy.get(), "1")
            app.budget_values = ("32", "16", "1", "1")
            dialog = app._open_budget()

            def invoke(title):
                for frame in dialog.winfo_children():
                    for widget in frame.winfo_children():
                        if "text" in widget.keys() and widget.cget("text") == title:
                            widget.invoke()
                            return
                self.fail(title)

            invoke("从设备总量估算")
            invoke("检查预算")
            text = next(w for w in dialog.winfo_children() if isinstance(w, tk.Text))
            self.assertIn("整机尚未链接", text.get("1.0", "end"))
            invoke("应用到导出")
            self.wait_idle()
            self.assertFalse(app._estimate_changed())
            app.verify_c.set(True)
            app.export_c()
            self.wait_idle(60)
            self.assertFalse(self.errors)
            self.assertEqual(app._last_manifest["resources"]["device_ram_bytes"], 16384)
            self.assertEqual(app._last_manifest["acceptance"]["task"]["status"], "passed")

    def test_joint_dialog_uses_current_weights_and_two_capacities(self):
        from model_converter import save_graph_checkpoint

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        source = Path(folder.name) / "joint.pth"
        graph = torch.nn.Sequential(torch.nn.Conv1d(1, 4, 3), torch.nn.ReLU(),
                                    torch.nn.Flatten(), torch.nn.Linear(24, 2))
        save_graph_checkpoint(graph.eval(), torch.ones(1, 1, 8), source)
        self.app.model_path.set(str(source))
        self.app.import_model()
        self.wait_idle()
        self.assertFalse(self.errors)
        self.app.current.changes.append("edited")
        dialog = self.app._open_joint()
        original = dialog.compiler.get()
        dialog.core.set("A35")
        self.assertEqual(dialog.compiler.get(), "aarch64-none-elf-gcc")
        dialog.core.set("A7")
        self.assertEqual(dialog.compiler.get(), original)
        dialog.core.set("M4")
        dialog.ram.set("24")
        dialog.flash.set("144")
        dialog.stack.set("-2")
        dialog.submit()
        self.assertTrue(self.errors)
        self.errors.clear()
        dialog.stack.set("")
        fake = dict(
            selected="m0_default", eligible_count=1, layouts={"m0": dict(extra_macs=0)},
            candidates=[dict(id="m0_default", layout="m0", ram_bytes=4096,
                             model_stack_bytes=128, workspace_bytes=2048,
                             flash_bytes=5000)])
        with tempfile.TemporaryDirectory() as tmp:
            dialog.destination.set(str(Path(tmp) / "output"))
            with patch.object(self.root, "report_callback_exception") as callback, \
                    patch("model_converter.joint_schedule.schedule", return_value=fake) as schedule, \
                    patch("model_studio.gui.messagebox.showinfo") as info:
                dialog.submit()
                self.wait_idle()
                callback.assert_not_called()
                self.assertFalse(self.errors)
                schedule.assert_called_once()
                args, kwargs = schedule.call_args
                self.assertIs(args[0], self.app.current.spec)
                self.assertEqual(len(kwargs["checkpoint_sha256"]), 64)
                self.assertTrue(kwargs["emit_trials"])
                self.assertEqual(kwargs["limits"].ram_bytes, 24576)
                self.assertEqual(kwargs["limits"].flash_bytes, 147456)
                self.assertIsNone(kwargs["limits"].stack_bytes)
                self.assertIn("暂用", info.call_args.args[1])

    def test_schedule_dialog_handles_an_existing_export_without_an_open_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            (package / "manifest.json").write_text("{}", encoding="utf-8")
            self.app.export_location.set(tmp)
            dialog = self.app._open_schedule()
            self.assertEqual(dialog.package.get(), tmp)
            self.assertFalse(dialog.mix_layers.get())
            self.assertEqual(dialog.goal.get(), "自动推荐并生成测速文件")
            self.assertIn("已校准", dialog.hint.get())
            dialog.mix_layers.set(True)
            self.assertTrue(dialog.evidence[0].instate(["disabled"]))
            dialog.destination.set(tmp)
            dialog.submit()
            self.assertEqual(len(self.errors), 1)
            self.assertFalse(self.app.busy)
            dialog.destination.set(str(package / "dest"))
            dialog.goal.set("按设备实测周期选择")
            dialog.submit()
            self.assertEqual(len(self.errors), 2)
            self.assertFalse(dialog.evidence[0].instate(["disabled"]))
            timing = package / "timings.json"
            timing.write_bytes(b"{}")
            dialog.timings.set(str(timing))
            dialog.core.set("A53")
            self.assertEqual(dialog.compiler.get(), "aarch64-none-elf-gcc")
            dialog.compiler.set("custom-toolchain")
            dialog.core.set("M7")
            self.assertEqual(dialog.compiler.get(), "custom-toolchain")
            dialog.compiler.set("arm-none-eabi-gcc")
            for text in ("0", "-1", "3.5", "１２", "4294967296", "1"*4096):
                dialog.frame_limit.set(text)
                dialog.submit()
                self.assertFalse(self.app.busy)
            self.assertEqual(len(self.errors), 8)
            dialog.frame_limit.set(" 256 ")
            dialog.load_limit.set("16384")
            fake = dict(selected="default", compiler="GCC", core="m7", goal="measured",
                        candidates=[dict(id="default", load_bytes=64, max_frame_bytes=16)],
                        measurement=dict(samples=5, candidates=[dict(id="default", median_cycles=100)]))
            with patch("model_converter.compiler_schedule.schedule", return_value=fake) as schedule, \
                    patch("model_studio.gui.messagebox.showinfo") as info:
                dialog.submit()
                self.wait_idle()
                schedule.assert_called_once_with(package, package / "dest", core="m7",
                                                 compiler="arm-none-eabi-gcc", goal="measured",
                                                 timings=timing, emit_trials=False, mix_layers=True,
                                                 max_load_bytes=16384, max_frame_bytes=256)
                self.assertIn("100 周期", info.call_args.args[1])
                self.assertEqual(self.app.export_location.get(), tmp)

    def test_measured_backend_requires_a_core_and_verified_reload_mode(self):
        """A trial build is never presented as a measured winner."""
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            (package / "manifest.json").write_text("{}", encoding="utf-8")
            self.app.export_location.set(tmp)
            for step, goal in enumerate(("default", "measured")):
                dialog = self.app._open_schedule(measured=True)
                self.assertEqual(dialog.core.get(), "")
                dialog.submit()
                self.assertFalse(self.app.busy)
                dialog.core.set("A35")
                self.assertEqual(dialog.compiler.get(), "aarch64-none-elf-gcc")
                dialog.goal.set(tuple(dialog.goals)[step])
                dialog.destination.set(str(package / goal))
                if step:
                    timing = package / "report.json"
                    timing.write_text("{}", encoding="utf8")
                    dialog.timings.set(str(timing))
                fake = dict(selected="default", compiler="GCC", core="a35", goal=goal,
                            comparison="whole_graph_v1",
                            candidates=[dict(id="default", load_bytes=64, max_frame_bytes=16)])
                if step:
                    fake["measurement"] = dict(samples=6, reference="default", candidates=[
                        dict(id="default", mean_ms=1.5, stack_bytes=88)])
                with patch("model_converter.compiler_schedule.schedule", return_value=fake) as run, \
                        patch("model_studio.gui.messagebox.showinfo") as info:
                    dialog.submit()
                    self.wait_idle()
                    self.assertTrue(run.call_args.kwargs["compare_kernels"])
                    self.assertTrue(run.call_args.kwargs["mix_layers"])
                    self.assertEqual(run.call_args.kwargs["goal"], goal)
                    self.assertEqual(run.call_args.kwargs["emit_trials"], not step)
                    self.assertIn("1.5000 ms" if step else "尚未", info.call_args.args[1])
            self.assertEqual(len(self.errors), 2)
            self.errors.clear()

    def test_measured_receipt_distinguishes_budget_from_speed(self):
        from model_studio.scheduling import _receipt

        metrics = [dict(id="default", mean_ms=2, stack_bytes=128),
                   dict(id="planar", mean_ms=1.9, stack_bytes=64)]
        timing = dict(reference="default", samples=6, candidates=metrics)
        report = dict(selected="planar", compiler="GCC", core="a35", measurement=timing,
                      candidates=[dict(id="planar", load_bytes=64, max_frame_bytes=16)])
        self.assertIn("5.00%", _receipt(report, Path("chosen")))
        timing["reference"] = "planar"
        metrics[1]["mean_ms"] = 3
        result = _receipt(report, Path("chosen"))
        self.assertIn("不满足预算", result)
        self.assertNotIn("平均耗时减少", result)

    def test_budget_detects_overflow_exact_fit_and_invalid_limits(self):
        report = report_fixture()
        report["deployment"].update(
            array_payload_by_parameter={"largest": 2},
            workspace_members=[{"name": "codes", "type": "int8_t", "elements": 4}],
            workspace_peak_node="conv_first", quant_scratch_node="conv_second")
        text, exceeded = deployment_budget(report, "1", "1", "1", "0.99609375")
        self.assertTrue(exceeded)
        for part in ("至少超出 2 B", "最多余下 0 B", "conv_first", "conv_second", "largest", "codes"):
            self.assertIn(part, text)
        self.assertFalse(deployment_budget(report, "0.5", "1", "0", "0")[1])
        for bad in ("", "-1", "0", "NaN", "1e3", "0.1", "9" * 100):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                deployment_budget(report, bad, "2", "0", "0")
        with self.assertRaises(ValueError):
            deployment_budget(report, "1", "2", "0", "3")

    def test_budget_dialog_does_not_accept_stale_estimates(self):
        self.load_fixture()
        self.app.precision.set("fp32")
        with self.assertRaisesRegex(ValueError, "更新资源估算"):
            self.app._open_budget()
        self.app.precision.set("int8")
        self.app.budget_values = ("512", "128", "100", "16")
        dialog = self.app._open_budget()
        try:
            body = next(w for w in dialog.winfo_children() if isinstance(w, tk.Text))
            self.assertIn("421,888 B", body.get("1.0", "end"))
            field = next(w for group in dialog.winfo_children() for w in group.winfo_children()
                         if w.winfo_class() == "TEntry")
            field.insert("end", "0")
            self.assertEqual(body.get("1.0", "end").strip(), "")
        finally:
            dialog.destroy()

    def test_async_load_renders_layers_and_tensor_selection(self):
        self.load_fixture()
        self.assertEqual(len(self.app.layers.get_children()), 1)
        self.assertEqual(len(self.app.tensors.get_children()), 1)
        self.assertEqual(self.app.card_values["macs"].get(), "2")
        self.app.tensors.selection_set("0")
        self.app.select_tensor()
        self.assertIn("-2.0", self.app.tensor_details.get("1.0", "end"))
        self.app.show_layer(0)
        self.assertIn("Linear", self.app.layer_details.get("1.0", "end"))

    def test_large_tables_pause_resume_and_discard_stale_rows(self):
        self.load_fixture()
        app = self.app
        batch = app.report_tables.BATCH_SIZE
        for key in ("layers", "tensors"):
            row = app.analysis[key][0]
            app.analysis[key] = [dict(row, name=f"{key}-{i}") for i in range(3 * batch + 1)]
        app._render()
        self.assertFalse(app.layers.get_children())
        self.assertFalse(app.tensors.get_children())
        _, layers, tensors = app.step_tabs["import"]
        app.tabs.select(layers)
        app.report_tables._resume()
        self.assertEqual(len(app.layers.get_children()), batch)
        app.tabs.select(tensors)
        app.report_tables._resume()
        self.assertEqual(len(app.tensors.get_children()), batch)
        app.tabs.select(layers)
        deadline = time.monotonic() + 3
        while len(app.layers.get_children()) <= 3 * batch and time.monotonic() < deadline:
            self.root.update()
            time.sleep(.002)
        self.assertEqual(len(app.layers.get_children()), 3 * batch + 1)
        self.assertEqual(app.layers.item(str(3 * batch), "values")[0], f"layers-{3 * batch}")
        self.assertEqual(len(app.tensors.get_children()), batch)
        app.tabs.select(tensors)
        app.report_tables._resume()
        self.assertIsNotNone(app.report_tables.job)
        self.load_fixture()
        self.assertIsNone(app.report_tables.job)
        self.assertEqual(app.tensors.get_children(), ("0",))
        self.assertEqual(app.tensors.item("0", "values")[0], "weight")

    def test_navigation_reuses_callbacks_and_hides_stale_metrics(self):
        self.load_fixture()
        app = self.app
        buttons = (app.side_primary, app.side_secondary)
        commands = [str(b.cget("command")) for b in buttons]
        for _ in range(5):
            app._select_step("import")
            app.side_primary.invoke()
            self.assertEqual(app.current_step, "export")
        self.assertEqual([str(b.cget("command")) for b in buttons], commands)
        toggle, panel = app.advanced_sections["quantization"]
        self.assertFalse(panel.winfo_manager())
        toggle.invoke()
        app.scaling.set("mse")
        toggle.invoke()
        self.assertIn("MSE", app.deploy_values["precision"].get())
        app.precision.set("fp32")
        self.assertFalse(app.quantization_host.winfo_manager())
        self.assertEqual(app.card_values["workspace_bytes_lower_bound"].get(), "待更新")
        app.precision.set("int8")
        app.scaling.set("maxabs")
        self.assertEqual(app.card_values["workspace_bytes_lower_bound"].get(), "4 B")

    def test_export_page_exposes_optional_c_check_and_requires_input(self):
        self.load_fixture()
        app = self.app
        app._select_step("export")
        app.advanced_sections["verification"][0].invoke()
        self.assertFalse(app.verification_fields.winfo_manager())
        app.verify_check.invoke()
        self.assertTrue(app.verification_fields.winfo_manager())
        self.assertIn("缺少验证数据", app.preview_status.cget("text"))
        with patch("model_studio.gui.filedialog.askdirectory", return_value="") as choose:
            app.export_c()
        choose.assert_not_called()
        self.assertIn("独立验证文件", self.errors[-1][1])
        with patch("model_studio.gui.filedialog.askdirectory", return_value="") as choose:
            app.activation_policy.set("static")
            app.ptq_data.set("training.npz")
            app.dataset.set("training.npz")
            app.export_c()
        choose.assert_not_called()
        self.assertIn("两份独立数据", self.errors[-1][1])
        app.dataset.set("samples.npz")
        self.assertIn("samples.npz", app.deploy_values["check"].get())
        app.verify_check.invoke()
        self.assertEqual(app.deploy_values["check"].get(), "未开启")

    def test_budget_applies_only_when_requested(self):
        self.load_fixture()
        initial = ("512", "128", "100", "16")
        self.app.budget_values = initial

        def press(dialog, label):
            next(w for group in dialog.winfo_children() for w in group.winfo_children()
                 if w.winfo_class() == "TButton" and w.cget("text") == label).invoke()

        dialog = self.app._open_budget()
        self.assertFalse(self.app.export_limits)
        press(dialog, "应用到导出")
        limits = {"flash_budget_bytes": 412 * 1024, "ram_budget_bytes": 112 * 1024}
        self.assertEqual(self.app.export_limits, limits)
        dialog = self.app._open_budget()
        field = next(w for group in dialog.winfo_children() for w in group.winfo_children()
                     if w.winfo_class() == "TEntry")
        field.insert("end", "0")
        press(dialog, "检查预算")
        self.assertEqual(self.app.budget_values, initial)
        self.assertEqual(self.app.export_limits, limits)
        press(dialog, "解除限制")
        self.assertFalse(self.app.export_limits)

    def test_silu_precision_preview_matches_export(self):
        import torch
        from model_converter import save_graph_checkpoint

        nn = torch.nn
        layer = nn.Conv2d(4, 4, 3, padding=1, groups=4)
        layer.weight.detach().fill_(0.25)
        graph = nn.Sequential(nn.Conv2d(2, 4, 1), nn.SiLU(), layer).eval()
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "network.pth"
            save_graph_checkpoint(graph, torch.zeros(1, 2, 7, 9), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.assertTrue(self.app.silu_panel.winfo_manager())
            self.app.mixed_activations.set(True)
            self.app.reanalyze()
            self.wait_idle()
            plan = self.app.analysis["deployment"]
            self.assertEqual(plan["int16_activation_count"], 1)
            self.assertFalse(self.app._estimate_changed())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            path = Path(self.app.export_location.get()) / "manifest.json"
            graph_info = json.loads(path.read_bytes())["graph_optimizations"]
            self.assertEqual(len(graph_info["int16_activation_nodes"]), 1)
            self.assertEqual(len(graph_info.get("silu_plane_readers", {})), plan["silu_plane_count"])
            self.app.projection_fusion.set(True)
            self.assertNotIn("mixed_activations", self.app._report_options())

    def test_dynamic_q28_budget_preview_matches_export(self):
        """Checking the budget is reversible and does not alter the selected graph."""
        from model_converter import save_graph_checkpoint
        nn = torch.nn
        graph = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 2)).eval()

        def press(dialog, label):
            next(w for group in dialog.winfo_children() for w in group.winfo_children()
                 if w.winfo_class() == "TButton" and w.cget("text") == label).invoke()
            self.wait_idle()

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "dense.pth"
            save_graph_checkpoint(graph, torch.ones(1, 8), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.assertEqual(self.app.deployment_goal.get(), "balanced")
            self.app.reanalyze()
            self.wait_idle()
            self.app.budget_values = ("32", "0.125", "0", "0")
            dialog = self.app._open_budget()
            body = next(w for w in dialog.winfo_children() if isinstance(w, tk.Text))
            self.assertIn("重算点积 1 层", body.get("1.0", "end"))
            self.assertNotIn("ram_budget_bytes", self.app._report_options())
            press(dialog, "应用到导出")
            self.assertFalse(self.app._estimate_changed())
            self.assertEqual(self.app._report_options()["ram_budget_bytes"], 128)
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            path = Path(self.app.export_location.get()) / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(self.app.analysis["deployment"]["q28"], manifest["q28"])
            self.assertIn("重算点积", self.app.export_summary.get())
            press(self.app._open_budget(), "解除限制")
            self.assertNotIn("ram_budget_bytes", self.app._report_options())
            buffers = self.app.analysis["deployment"]["q28"]["dynamic_buffers"]
            self.assertEqual(next(iter(buffers.values()))["dot_passes"], 1)

    def test_resize_budget_preview_and_export(self):
        """The FP32 preview must reconsider a compact window under an SRAM cap."""
        from model_converter import save_graph_checkpoint

        nn = torch.nn
        model = nn.Sequential(nn.Conv2d(3, 24, 1), nn.Upsample(scale_factor=2),
                              nn.Conv2d(24, 8, 3, padding=1), nn.Conv2d(8, 4, 1)).eval()
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "resize.pth"
            save_graph_checkpoint(model, torch.zeros(1, 3, 12, 16), file)
            self.app.model_path.set(str(file))
            self.app.import_model()
            self.wait_idle()
            self.app.precision.set("fp32")
            self.app.reanalyze()
            self.wait_idle()

            def strategy():
                result = self.app.analysis["deployment"]["resize"]
                return next(iter(result.values()))["strategy"]

            self.assertEqual(strategy(), "materialize")
            self.app.export_limits = {"ram_budget_bytes": 48 * 1024}
            self.app.reanalyze()
            self.wait_idle()
            self.assertEqual(strategy(), "fused_window")
            self.assertFalse(self.app._estimate_changed())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            path = Path(self.app.export_location.get()) / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(self.app.analysis["deployment"]["resize"], manifest["resize"])
            self.assertIn("直接读取原图", self.app.export_summary.get())

    def test_arm_presets_include_backend_and_compiler_guidance(self):
        from arm_profiles import ARM_CPUS, ARM_TARGETS
        from library_sources import RISCV_TARGETS
        from model_studio.gui import TARGETS

        self.assertEqual(set(TARGETS.values()), {"auto", "portable", *ARM_CPUS, *RISCV_TARGETS})
        self.load_fixture()
        self.app._select_step("export")
        for name, profile in ARM_TARGETS.items():
            with self.subTest(name=name):
                self.app.runtime_target.set(name)
                self.assertIn(profile.label, self.app.deploy_values["target"].get())
                self.assertIn(" ".join(profile.flags), self.app.deploy_guidance.get())
                self.assertIn({"project": "沿用工程", "aapcs64": "AArch64"}.get(profile.abi, profile.abi),
                              self.app.deploy_values["target"].get())

    def test_integer_and_float_selections_reach_the_export(self):
        from model_studio.gui import TARGETS

        self.load_fixture()
        self.app._select_step("export")

        def choose(box, text):
            value, = [s for s in box.cget("values") if text in s]
            box.set(value)
            box.event_generate("<<ComboboxSelected>>")

        app = self.app
        self.assertFalse(any(part in name for name in TARGETS for part in ("F407", "F446", "H743")))
        choose(app.cpu_box, "Cortex-M4")
        self.assertTrue(app.arm_options.winfo_manager())
        self.assertEqual(app.runtime_target.get(), "cortex-m4-project")
        self.assertNotIn("-mfpu", app.deploy_guidance.get())
        choose(app.arm_float, "单精度 FPU · hard")
        self.assertEqual(app.runtime_target.get(), "cortex-m4")
        choose(app.arm_integer, "禁用 DSP")
        self.assertEqual(app.runtime_target.get(), "cortex-m4-no-dsp")
        self.assertIn("单精度", app.arm_float.get())
        self.assertIn("链接", app.deploy_guidance.get())
        choose(app.arm_float, "softfp")
        self.assertEqual(app._report_options()["runtime_target"], "cortex-m4-no-dsp-softfp")
        choose(app.arm_integer, "DSP 加速")
        self.assertEqual(app.runtime_target.get(), "cortex-m4-softfp")
        choose(app.cpu_box, "Cortex-M7")
        self.assertEqual(app.runtime_target.get(), "cortex-m7-project")
        choose(app.arm_integer, "禁用 DSP")
        self.assertEqual(app.runtime_target.get(), "cortex-m7-no-dsp-project")
        choose(app.arm_integer, "DSP 加速")
        choose(app.arm_float, "单精度 FPU · hard")
        self.assertEqual(app.runtime_target.get(), "cortex-m7-sp")
        choose(app.cpu_box, "M33")
        choose(app.arm_integer, "禁用 DSP")
        choose(app.arm_float, "单精度 FPU · hard")
        self.assertEqual(app.runtime_target.get(), "cortex-m33-no-dsp-sp")
        choose(app.cpu_box, "Cortex-A9")
        self.assertNotIn("软浮点", str(app.arm_float.cget("values")))
        choose(app.arm_integer, "禁用 NEON")
        choose(app.arm_float, "软浮点")
        self.assertEqual(app.runtime_target.get(), "cortex-a9-soft")
        choose(app.cpu_box, "自动选择")
        self.assertFalse(app.arm_options.winfo_manager())
        self.assertEqual(app.runtime_target.get(), "auto")
        self.assertEqual(TARGETS[app.cpu_box.get()], "auto")

    def test_riscv_target_displays_isa_and_abi(self):
        from library_sources import RISCV_TARGETS
        from model_studio.gui import TARGETS

        self.load_fixture()
        self.app._select_step("export")
        for name, profile in RISCV_TARGETS.items():
            self.assertIn(name, TARGETS.values())
            self.app.runtime_target.set(name)
            self.assertIn(" ".join(profile.flags), self.app.deploy_guidance.get())
        self.app.runtime_target.set("auto")
        self.assertNotIn("-mabi=", self.app.deploy_guidance.get())

    def test_automatic_plan_and_static_precision_follow_settings(self):
        from model_converter import save_graph_checkpoint

        nn = torch.nn
        model = nn.Sequential(nn.Linear(8, 5), nn.ReLU(), nn.Linear(5, 2)).eval()
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "classifier.pth"
            save_graph_checkpoint(model, torch.ones(1, 8), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.app._select_step("export")
            self.app.deployment_goal.set("ram")
            self.app.scaling.set("refine")
            self.app.reanalyze()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.assertFalse(self.app._estimate_changed())
            search = self.app.analysis["deployment"]["optimization"]
            self.assertIn("工作区", self.app.deploy_guidance.get())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            package = Path(self.app.export_location.get())
            manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(search, manifest["optimization"])
            self.app.activation_policy.set("static")
            self.assertTrue(self.app.coefficient_fields.winfo_manager())
            self.app.affine_bits.set("adaptive")
            self.app.reanalyze()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.assertFalse(self.app._estimate_changed())
            self.app.activation_policy.set("dynamic")
            self.assertTrue(self.app.coefficient_fields.winfo_manager())
            self.assertTrue(self.app._report_options()["adaptive_q28"])
            self.app.affine_bits.set("standard")
            self.assertEqual(self.app.deployment_goal.get(), "ram")
            self.app.match_check.invoke()
            self.assertEqual(self.app._report_options()["calibration_method"], "dynamic_fit")
            self.assertEqual(self.app.static_candidate.winfo_manager(), "pack")
            self.app.static_candidate.invoke()
            self.assertEqual(self.app._report_options()["calibration_method"], "joint")
            self.app.match_check.invoke()
            self.assertFalse(self.app.allow_static.get())
            self.assertFalse(self.app.static_candidate.winfo_manager())

    def test_sequence_controls_apply_to_captured_graph_and_clear_on_fp32(self):
        from model_converter import save_graph_checkpoint

        class Sequence(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.LSTM(5, 7, batch_first=True)
                self.head = torch.nn.Linear(7, 2)

            def forward(self, x):
                y, _ = self.layer(x)
                return self.head(y[:, -1])

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "sequence.pth"
            save_graph_checkpoint(Sequence().eval(), torch.ones(1, 5, 5), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.app._select_step("export")
            self.assertEqual(self.app.recurrent_block.get(), "auto")
            self.assertEqual(self.app.feedback_fields.winfo_manager(), "pack")
            self.app.recurrent_block.set("2")
            self.app.recurrent_policy.set("bounded")
            self.assertTrue(self.app._estimate_changed())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            package = Path(self.app.export_location.get())
            saved = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["recurrent"]["block"], 2)
            self.assertEqual(saved["recurrent"]["policy"], "bounded")
            self.app.precision.set("fp32")
            self.assertFalse(self.app.feedback_fields.winfo_manager())
            self.assertEqual(self.app.recurrent_policy.get(), "dynamic")
            self.app.precision.set("int8")
            self.assertEqual(self.app.recurrent_block.get(), "auto")

    def test_gru_matching_uses_training_data_and_clears_on_precision_change(self):
        import numpy as np
        from model_converter import save_graph_checkpoint

        class Sequence(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cell = torch.nn.GRU(5, 7, batch_first=True)

            def forward(self, x):
                return self.cell(x)[0][:, -1]

        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "train.npy"
            sample = torch.randn(16, 3, 5)
            np.save(data, sample.numpy())
            source = Path(temp) / "gru.pth"
            save_graph_checkpoint(Sequence().eval(), sample[:1], source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.app._select_step("export")
            self.assertEqual(self.app.analysis["summary"]["macs"], 3 * 3 * 7 * (5 + 7))
            self.assertEqual(self.app.match_check.winfo_manager(), "pack")
            self.assertEqual(self.app.gate_fields.winfo_manager(), "pack")
            self.assertEqual(self.app.gate_mode.get(), "auto")
            self.assertEqual(self.app.analysis["deployment"]["fixed_gates"]["table_bytes"], 516)
            self.app.gate_mode.set("float")
            self.assertFalse(self.app._report_options()["fixed_gates"])
            self.assertTrue(self.app._estimate_changed())
            self.app.gate_mode.set("q20")
            self.app.match_check.invoke()
            self.assertTrue(self.app.joint_search.get())
            self.assertEqual(self.app._report_options()["calibration_method"], "dynamic_fit")
            self.assertFalse(self.app.static_candidate.winfo_manager())
            self.assertTrue(self.app.profile_panel.winfo_manager())
            self.assertFalse(self.app.sensitivity_check.winfo_manager())
            self.app.joint_check.invoke()
            self.app.sensitivity.set(True)
            self.assertEqual(self.app.sensitivity_check.winfo_manager(), "pack")
            self.assertTrue(self.app.sensitivity.get())
            self.assertEqual(self.app._report_options()["calibration_method"], "sensitivity")
            self.assertTrue(self.app.profile_panel.winfo_manager())
            self.app.sensitivity.set(False)
            self.assertFalse(self.app.profile_panel.winfo_manager())
            self.app._sync_ptq_options()
            self.assertEqual(self.app._report_options()["calibration_method"], "match")
            self.app.sensitivity.set(True)
            self.app.recurrent_policy.set("mixed")
            self.assertFalse(self.app.sensitivity.get())
            self.assertFalse(self.app.sensitivity_check.winfo_manager())
            self.app.recurrent_policy.set("dynamic")
            self.app.sensitivity.set(True)
            self.app.profile_candidates.set(True)
            self.app.ptq_data.set(str(data))
            self.assertTrue(self.app._estimate_changed())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle(timeout=60)
            self.assertFalse(self.errors)
            path = Path(self.app.export_location.get()) / "manifest.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["weight_matching"]["samples"], 16)
            self.assertTrue((path.parent / "benchmark.zip").is_file())
            self.assertIn("benchmark.zip", self.app.export_summary.get())
            sites = saved["weight_matching"]["sensitivity"]
            self.assertEqual(len(sites["matrices"]), 2)
            self.assertEqual(saved["workspace_bytes_lower_bound"], sites["selected_workspace_bytes"])
            self.assertEqual(saved["studio_analysis"]["workspace_bytes_lower_bound"],
                             sites["selected_workspace_bytes"])
            self.assertIn("实际工作区", self.app.export_summary.get())
            self.assertEqual(saved["fixed_gates"]["table_bytes"], 516)
            self.assertEqual(saved["parameter_bytes"], self.app.analysis["summary"]["deployed_parameter_bytes"])
            self.assertIn("复核集 RMSE", self.app.export_summary.get())
            self.assertFalse(self.app._estimate_changed())
            self.app.precision.set("int16")
            self.assertFalse(self.app.match_weights.get())
            self.assertFalse(self.app.match_fields.winfo_manager())
            self.assertNotIn("calibration_method", self.app._report_options())
            self.assertEqual(self.app.gate_mode.get(), "q20")
            self.app.precision.set("fp32")
            self.assertEqual(self.app.gate_mode.get(), "auto")
            self.assertFalse(self.app.gate_fields.winfo_manager())

    def test_projection_fusion_requires_no_samples_and_resets(self) -> None:
        from model_converter import save_graph_checkpoint

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "projection.pth"
            net = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Linear(16, 4))
            save_graph_checkpoint(net.eval(), torch.ones(1, 4), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.app._select_step("export")
            self.assertTrue(self.app.projection_panel.winfo_manager())
            self.assertFalse(self.app.projection_fusion.get())
            self.app.projection_fusion.set(True)
            self.assertTrue(self.app._report_options()["projection_fusion"])
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            package = Path(self.app.export_location.get())
            manifest = json.loads((package / "manifest.json").read_text(encoding="utf8"))
            self.assertEqual(manifest["projection_fusion"]["evidence"], "structure_only")
            self.assertEqual(len(manifest["nodes"]), 1)
            self.assertEqual(len(self.app.current.spec.metadata["nodes"]), 2)
            self.app.match_check.invoke()
            self.assertFalse(self.app.projection_fusion.get())
            self.assertFalse(self.app.projection_panel.winfo_manager())


    def test_algebra_export_updates_the_deployed_graph_only(self) -> None:
        import numpy as np
        from model_converter import save_graph_checkpoint

        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "train.npy"
            np.save(data, np.eye(4, dtype=np.float32).repeat(5, 0))
            source = Path(temp) / "maps.pth"
            net = torch.nn.Sequential(torch.nn.Linear(4, 16, bias=False),
                                      torch.nn.Linear(16, 4, bias=False))
            with torch.no_grad():
                net[0].weight.copy_(torch.eye(4).repeat(4, 1))
                net[1].weight.copy_(torch.eye(4).repeat(1, 4) / 4)
            save_graph_checkpoint(net.eval(), torch.ones(1, 4), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.app._select_step("export")
            self.app.match_check.invoke()
            self.assertTrue(self.app.algebra_panel.winfo_manager())
            self.app.algebra.set(True)
            self.assertFalse(self.app.joint_search.get())
            self.assertTrue(self.app.profile_panel.winfo_manager())
            self.assertEqual(self.app._report_options()["calibration_method"], "algebra")
            self.app.ptq_data.set(str(data))
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            package = Path(self.app.export_location.get())
            info = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(info["graph_algebra"]["selected"], 1)
            self.assertEqual(len(self.app.current.spec.metadata["nodes"]), 2)
            self.assertEqual(len(info["nodes"]), 1)
            self.app.joint_check.invoke()
            self.assertFalse(self.app.algebra.get())
            self.app.algebra.set(True)
            self.app.precision.set("both")
            self.assertFalse(self.app.algebra.get())
            self.assertFalse(self.app.algebra_panel.winfo_manager())

    def test_q28_controls_follow_real_graph_and_export(self):
        from model_converter import save_graph_checkpoint
        nn = torch.nn
        model = nn.Sequential(nn.Conv2d(1, 3, 3), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Flatten(), nn.Linear(27, 4)).eval()
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "classifier.pth"
            save_graph_checkpoint(model, torch.ones(1, 1, 8, 8), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.app._select_step("export")
            self.assertEqual(self.app.goal_host.winfo_manager(), "pack")
            self.assertEqual(len(self.app.goal_box.cget("values")), 4)
            self.assertNotIn("Q28", str(self.app.goal_box.cget("values")))
            self.assertFalse(self.app._estimate_changed())
            self.app.deployment_goal.set("speed")
            self.assertTrue(self.app._estimate_changed())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            package = Path(self.app.export_location.get())
            manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["q28"]["mode"], "dynamic")
            self.assertEqual(len(manifest["q28"]["paths"]), 1)
            self.assertIn("整数重定标", self.app.export_summary.get())
            self.app.precision.set("int16")
            self.assertEqual(self.app.deployment_goal.get(), "balanced")
            self.assertFalse(self.app.goal_host.winfo_manager())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            wide = Path(self.app.export_location.get()) / "manifest.json"
            record = json.loads(wide.read_text(encoding="utf-8"))
            self.assertEqual(record["precision"], "int16")
            self.assertEqual(record["quantized_projection"]["accumulator_bits"], 64)
            self.assertNotIn("q28", record)
            self.app.precision.set("fp32")
            self.assertEqual(self.app.deployment_goal.get(), "balanced")
            self.assertFalse(self.app.goal_host.winfo_manager())

    def test_language_menu_and_preference(self):
        from model_studio import i18n

        app = self.app
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefs" / "language"
            app._preferences = path
            self.assertEqual(i18n.read_language(path), "zh")
            self.assertEqual(app.language.get(), "zh")
            self.assertEqual(app.language_menu.entrycget(1, "label"), "English")
            app.language_menu.invoke(1)
            self.wait_idle()
            self.assertEqual(i18n.read_language(path), "en")
            self.assertIn("Model analysis", self.root.title())
            self.assertIn("Open model", app.welcome_open.cget("text"))
            self.assertIn("Fractional bits", HELP["adaptive"])
            app.busy = True
            try:
                app.change_language("zh")
                self.assertEqual(app.language.get(), "en")
            finally:
                app.busy = False
            app.language_menu.invoke(0)
            self.wait_idle()
            self.assertEqual(i18n.read_language(path), "zh")
            self.assertIn("选择模型", app.welcome_open.cget("text"))
            path.write_bytes(b"\xff\x00")
            self.assertEqual(i18n.read_language(path), "zh")
            with self.assertRaises(ValueError):
                app.change_language("xx")

    def test_language_switch_preserves_weight_names_and_wizard(self):
        app = self.app
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "模型参数.pth"
            torch.save({"文件.weight": torch.ones(2, 2), "模型参数": torch.zeros(2)}, path)
            app.model_path.set(str(path))
            app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            title = app.check_view.report["title"]
            app.tensor_query.set("文件")
            app.change_language("en")
            self.wait_idle()
            self.assertEqual(app.workspace_heading.get(), path.name)
            self.assertEqual([row["name"] for row in app.tensor_rows], ["文件.weight"])
            self.assertNotEqual(app.check_view.report["title"], title)
            self.assertNotRegex(app.check_view.report["title"], r"[一-龥]")
            dialog = app.open_preparation()
            self.assertNotRegex(dialog.window.title(), r"[一-龥]")
            self.assertEqual(Path(dialog.source.get()), path)
            dialog.window.destroy()
            app.change_language("zh")
            self.wait_idle()
            self.assertEqual(app.check_view.report["title"], title)

    def test_language_switch_preserves_graph_and_c_export(self):
        from model_converter import save_graph_checkpoint

        app = self.app
        nn = torch.nn
        net = nn.Sequential(nn.Conv2d(1, 3, 3), nn.ReLU(), nn.Flatten(),
                            nn.Linear(27, 2)).eval()
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "模型分析.pth"
            save_graph_checkpoint(net, torch.zeros(1, 1, 5, 5), source)
            app.model_path.set(str(source))
            app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            app._select_step("export")
            app.affine_bits.set("manual")
            app.manual_bits.set("23")
            app.scaling.set("mse")
            app.layer_query.set("conv")
            app.runtime_target.set("cortex-m4-project")
            app.advanced_sections["kernels"][0].invoke()
            previous = app._report_options()
            original = app.current
            counts = [len(v.trace_info()) for v in (app.scaling, app.layer_query, app.runtime_target)]
            results = []
            for lang in ("zh", "en"):
                app.change_language(lang)
                self.wait_idle()
                self.assertIs(original, app.current)
                self.assertEqual(previous, app._report_options())
                self.assertEqual(app.workspace_heading.get(), source.name)
                self.assertEqual(app.current_step, "export")
                self.assertEqual(app.manual_bits.get(), "23")
                self.assertEqual(app.layer_query.get(), "conv")
                if lang == "en":
                    self.assertIn("Manual", app.fraction_policy.get())
                    self.assertIn("Export", app.side_primary.cget("text"))
                    self.assertIn("fractional bits", app.export_summary.get())
                    self.assertIn("Graph", app.check_view.report["title"])
                dest = base / lang
                dest.mkdir()
                with patch("model_studio.gui.filedialog.askdirectory", return_value=str(dest)):
                    app.export_c()
                    self.wait_idle(timeout=30)
                self.assertFalse(self.errors)
                output = Path(app.export_location.get())
                results.append([(output / f).read_bytes() for f in ("model.c", "model.h")])
            self.assertEqual(results[0], results[1])
            for lang in ("zh", "en", "zh"):
                app.change_language(lang)
                self.wait_idle()
                self.assertEqual(previous, app._report_options())
                self.assertEqual(counts, [len(v.trace_info()) for v in
                                         (app.scaling, app.layer_query, app.runtime_target)])
            self.assertIn("小数位数", app.export_summary.get())
            self.assertIn("手动", app.fraction_policy.get())

    def test_real_image_graph_import_options_and_export(self):
        from model_converter import save_graph_checkpoint
        nn = torch.nn
        model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                              nn.Flatten(), nn.Linear(4, 2)).eval()
        self.assertEqual(self.app.welcome.winfo_manager(), "pack")
        self.assertFalse(self.app.workspace.winfo_manager())
        with patch("model_studio.gui.filedialog.askdirectory") as destination:
            self.app._export_shortcut()
            destination.assert_not_called()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            source = Path(temp) / "image.pth"
            sample = torch.zeros(1, 3, 5, 7)
            save_graph_checkpoint(model, sample, source)
            self.app.model_path.set(str(source))
            self.app.input_length.set("64")
            self.app.activation_policy.set("static")
            self.app.recurrent_block.set("2")
            with patch("model_studio.gui.filedialog.askopenfilename", return_value=str(source)) as picker:
                self.app.welcome_open.invoke()
                self.wait_idle()
                picker.assert_called_once()
            self.assertFalse(self.errors)
            self.assertFalse(self.app.welcome.winfo_manager())
            self.assertEqual(self.app.workspace.winfo_manager(), "pack")
            tabs = self.app.tabs
            def visible_tabs():
                return [tabs.tab(tab, "text") for tab in tabs.tabs() if tabs.tab(tab, "state") == "normal"]
            self.assertEqual(visible_tabs(), ["模型结构", "逐层分析", "张量参数", "兼容性报告"])
            self.assertFalse(self.app.import_dimensions.winfo_manager())
            self.assertEqual(self.app.analysis["dimensions"]["input_shape"], list(sample.shape))
            self.assertEqual(self.app.analysis["summary"]["macs"], 4 * 3 * 5 * 27 + 8)
            self.assertEqual(self.app.activation_policy.get(), "dynamic")
            self.assertEqual(self.app.recurrent_block.get(), "1")
            self.app._select_step("optimize")
            self.assertEqual(visible_tabs(), ["优化对比", "验证结果"])
            self.assertTrue(self.app.side_primary.instate(["disabled"]))
            self.assertTrue(self.app.evaluate_button.instate(["disabled"]))
            self.app._select_step("export")
            self.assertEqual(visible_tabs(), ["部署预览"])
            self.assertEqual(self.app.cnn_options.winfo_manager(), "pack")
            self.assertEqual(self.app.kernel_options_host.winfo_manager(), "pack")
            self.assertEqual(self.app.coefficient_fields.winfo_manager(), "pack")
            self.assertNotIn("adaptive_q28", self.app._report_options())
            self.app.affine_bits.set("manual")
            self.assertEqual(self.app.fraction_field.winfo_manager(), "pack")
            self.app.manual_bits.set("23")
            self.assertEqual(self.app._report_options()["fraction_bits"], 23)
            self.app.affine_bits.set("adaptive")
            self.assertFalse(self.app.fraction_field.winfo_manager())
            self.assertNotIn("fraction_bits", self.app._report_options())
            self.assertTrue(self.app._report_options()["adaptive_q28"])
            self.assertFalse(self.app.depthwise_host.winfo_manager())
            self.assertTrue(self.app.side_primary.instate(["!disabled"]))
            self.assertTrue(self.app.side_secondary.instate(["disabled"]))
            self.assertTrue(self.app.ptq_anchor.instate(["!disabled"]))
            self.assertEqual(tuple(self.app.method_box.cget("values")),
                             ("最小值与最大值 · MinMax", "输出重建 · 无需标签", "L3 误差最小化"))
            self.app.method_box.current(1)
            self.app.method_box.event_generate("<<ComboboxSelected>>")
            self.assertEqual(self.app.calibration_method.get(), "reconstruct")
            self.app.method_box.current(2)
            self.app.method_box.event_generate("<<ComboboxSelected>>")
            self.assertEqual(self.app.calibration_method.get(), "lp3")
            self.app.precision.set("int16")
            self.assertFalse(self.app.kernel_options_host.winfo_manager())
            self.assertEqual(self.app.affine_bits.get(), "standard")
            self.assertNotIn("adaptive_q28", self.app._report_options())
            self.assertEqual(self.app.calibration_method.get(), "minmax")
            self.assertEqual(tuple(self.app.method_box.cget("values")), ("最小值与最大值 · MinMax",))
            self.app.precision.set("int8")
            # Global average pooling can now join the dynamic integer path.
            self.assertEqual(self.app.goal_host.winfo_manager(), "pack")
            import numpy as np
            data = Path(temp) / "train.npy"
            np.save(data, np.ones((2, 3, 5, 7), dtype=np.float32))
            self.app.activation_policy.set("static")
            self.app.ptq_data.set(str(data))
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp), \
                 patch("model_studio.gui.messagebox.showinfo") as popup:
                self.app._export_shortcut()
                self.wait_idle()
                popup.assert_not_called()
            self.assertFalse(self.errors)
            package = Path(self.app.export_location.get())
            self.assertEqual(self.app.export_receipt.winfo_manager(), "pack")
            self.assertIn("model.h", self.app.export_summary.get())
            manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["dimensions"]["output_shape"], [1, 2])
            self.assertEqual(manifest["activation_calibration"]["samples"], 2)
            self.assertEqual(manifest["studio_analysis"]["macs"], self.app.analysis["summary"]["macs"])
            self.assertTrue((package / "model.c").is_file())
            with patch.object(self.root, "clipboard_clear") as clear, patch.object(self.root, "clipboard_append") as copy:
                self.app._copy_export_path()
                clear.assert_called_once_with()
                copy.assert_called_once_with(str(package))
            if sys.platform == "win32":
                with patch("model_studio.gui.os.startfile") as launch:
                    self.app._open_export_folder()
                    launch.assert_called_once_with(str(package.resolve()))
            else:
                with patch("subprocess.Popen") as launch:
                    self.app._open_export_folder()
                    launch.assert_called_once_with(["open" if sys.platform == "darwin" else "xdg-open", str(package.resolve())])
            self.app._select_step("import")
            self.app.side_primary.invoke()
            self.assertEqual(tabs.select(), str(self.app.deploy_tab))
            self.assertEqual(self.app.export_location.get(), str(package))
        self.app._open_export_folder()
        self.assertIn("找不到导出目录", str(self.errors[-1]))
        self.errors.clear()
        self.load_fixture()
        self.assertEqual(self.app.export_location.get(), "")
        self.assertFalse(self.app.export_receipt.winfo_manager())

    def test_depthwise_modes_track_estimate_export_and_new_import(self):
        from model_converter import save_graph_checkpoint
        nn = torch.nn
        model = nn.Sequential(nn.Conv2d(4, 4, 3, groups=4), nn.Conv2d(4, 3, 1)).eval()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            source = Path(temp) / "depthwise.pth"
            save_graph_checkpoint(model, torch.rand(1, 4, 6, 6), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.app._select_step("export")
            self.assertTrue(self.app.depthwise_host.winfo_manager())
            self.assertEqual(self.app.depthwise_mode.get(), "channel")
            choices = self.app.depthwise_box
            self.assertEqual(len(choices.cget("values")), 3)
            self.assertIn("逐通道", choices.get())
            self.assertTrue(self.app.analysis["deployment"]["depthwise_per_channel"])
            choices.current(0)
            choices.event_generate("<<ComboboxSelected>>")
            self.assertFalse(self.app._report_options()["depthwise_per_channel"])
            self.assertIn("需验证精度", self.app.deploy_values["kernel"].get())
            default_bytes = self.app.analysis["summary"]["deployed_parameter_bytes"]
            for index, option, hint in ((2, "fp32_depthwise", "FP32"),
                                        (1, "depthwise_per_channel", "逐通道")):
                with self.subTest(option=option):
                    choices.current(index)
                    choices.event_generate("<<ComboboxSelected>>")
                    self.assertIn("请更新估算", self.app.subtitle.cget("text"))
                    self.assertIn(hint, self.app.deploy_values["kernel"].get())
                    if option == "depthwise_per_channel":
                        self.app.runtime_target.set("stm32f407-no-dsp")
                        self.assertIn("标量", self.app.deploy_values["kernel"].get())
                        self.assertEqual(self.app.depthwise_mode.get(), "channel")
                    self.app.estimate_button.invoke()
                    self.wait_idle()
                    self.assertFalse(self.errors)
                    self.assertNotIn("请更新估算", self.app.subtitle.cget("text"))
                    estimate = self.app.analysis
                    other = "depthwise_per_channel" if option == "fp32_depthwise" else "fp32_depthwise"
                    self.assertTrue(estimate["deployment"][option])
                    self.assertFalse(estimate["deployment"][other])
                    self.assertNotIn(other, self.app._report_options())
                    payload = estimate["summary"]["deployed_parameter_bytes"]
                    if option == "fp32_depthwise":
                        self.assertGreater(payload, default_bytes)
                    else:
                        self.assertEqual(payload, default_bytes)
                    with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                        self.app.export_c()
                        self.wait_idle()
                    self.assertFalse(self.errors)
                    self.assertIn(hint, self.app.export_summary.get())
                    package = Path(self.app.export_location.get())
                    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
                    key = option + "_nodes"
                    self.assertEqual(manifest[key], estimate["deployment"][key])
                    self.assertNotIn(other + "_nodes", manifest)
                    self.assertEqual(manifest["parameter_bytes"], payload)
                    self.assertEqual(manifest["workspace_bytes_lower_bound"],
                                     estimate["summary"]["workspace_bytes_lower_bound"])
            self.app.precision.set("fp32")
            self.assertFalse(self.app.depthwise_host.winfo_manager())
            self.assertEqual(self.app.depthwise_mode.get(), "tensor")
            self.assertNotIn("depthwise_per_channel", self.app._report_options())
            self.app.precision.set("both")
            self.assertTrue(self.app.depthwise_host.winfo_manager())
            choices.current(2)
            choices.event_generate("<<ComboboxSelected>>")
            self.app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.assertEqual(self.app.depthwise_mode.get(), "channel")
            self.assertFalse(self.app.analysis["deployment"]["fp32_depthwise"])
            self.assertTrue(self.app.analysis["deployment"]["depthwise_per_channel"])

    def test_depthwise_only_graph_offers_quantization_without_invalid_float_override(self):
        from model_converter import save_graph_checkpoint
        nn = torch.nn
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            source = Path(temp) / "depthwise.pth"
            model = nn.Sequential(nn.Conv1d(2, 4, 3, groups=2), nn.ReLU()).eval()
            save_graph_checkpoint(model, torch.zeros(1, 2, 7), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.app._select_step("export")
            self.assertTrue(self.app.depthwise_host.winfo_manager())
            values = self.app.depthwise_box.cget("values")
            self.assertEqual(len(values), 2)
            self.assertEqual(tuple(values), ("逐张量量化", "逐通道量化"))
            self.app.depthwise_mode.set("channel")
            self.assertTrue(self.app._report_options()["depthwise_per_channel"])
            self.app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.assertEqual(self.app.depthwise_mode.get(), "channel")

    def test_parameter_free_graph_import_selects_fp32(self):
        from model_converter import save_graph_checkpoint
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            source = Path(temp) / "relu.pth"
            save_graph_checkpoint(torch.nn.Sequential(torch.nn.ReLU()).eval(), torch.zeros(1, 3), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.assertEqual(self.app.precision.get(), "fp32")
            self.assertEqual(len(self.app.precision_box.cget("values")), 1)
            self.assertEqual(self.app.analysis["summary"]["total_parameters"], 0)

    def test_weightless_silu_supports_int8_but_has_no_weight_scale_or_pruning(self):
        from model_converter import save_graph_checkpoint
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            source = Path(temp) / "silu.pth"
            save_graph_checkpoint(torch.nn.SiLU().eval(), torch.randn(1, 65), source)
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.assertFalse(self.errors)
            self.assertEqual(self.app.precision.get(), "int8")
            self.assertEqual(len(self.app.precision_box.cget("values")), 3)
            self.assertFalse(self.app.step_buttons["optimize"].winfo_manager())
            self.app._select_step("export")
            self.assertFalse(self.app.scaling_host.winfo_manager())
            self.app.prefix.set("demo")
            self.app.zero_point.set("128")
            self.assertIn("demo_run_int8", self.app.deploy_values["input"].get())
            self.assertIn("128", self.app.deploy_values["input"].get())
            self.app.precision.set("fp32")
            self.assertEqual(self.app.deploy_values["input"].get(), "FP32")
            self.app.runtime_target.set("stm32f407-no-dsp")
            self.assertIn("软浮点", self.app.deploy_guidance.get())

    def test_search_keeps_source_indices_and_bounds_graph_items_for_deep_models(self):
        self.load_fixture()
        rows = self.app.analysis["layers"]
        rows.extend(dict(rows[0], name=f"encoder.{index}") for index in range(1, 501))
        self.app.analysis["summary"]["macs"] = 100000
        self.app._render()
        self.wait_idle()
        self.assertLess(len(self.app.graph.find_all()), 150)
        self.assertIn("<0.1%", self.app.details.get("1.0", "end"))
        self.app.layer_query.set("ENCODER.49")
        self.app._move_graph_selection(1)
        self.assertEqual(self.app.selected_layer, 49)
        self.app._move_graph_selection(1)
        self.assertEqual(self.app.selected_layer, 490)
        self.assertIn("encoder.490", self.app.details.get("1.0", "end"))
        self.app.precision.set("fp32")
        self.assertEqual(self.app.selected_layer, 490)
        self.app.layer_query.set("missing")
        self.assertIsNone(self.app.selected_layer)
        self.assertEqual(self.app.search_count.get(), "0 / 501")
        self.app.layer_query.set("Linear")
        self.assertEqual(len(self.app.visible_layers), 501)
        self.app._move_graph_selection(-1)
        self.assertEqual(self.app.selected_layer, 500)
        self.app._show_overview()
        self.assertIsNone(self.app.selected_layer)

    def test_inventory_drill_down_and_report_save_preserve_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path, target = Path(folder) / "groups.pth", Path(folder) / "checks.json"
            torch.save({"some.head.b": torch.zeros(1), "head.w": torch.ones(8),
                        "head.bias": torch.ones(2), "count": torch.tensor(0)}, path)
            self.app.model_path.set(str(path))
            self.app.import_model()
            self.wait_idle()
            app = self.app
            app.groups.selection_set("0")
            app._open_group()
            self.assertEqual([row["name"] for row in app.tensor_rows], ["head.w", "head.bias"])
            app.tensor_query.set("BIAS")
            app.tensors.selection_set("0")
            app.select_tensor()
            self.assertIn("head.bias", app.tensor_details.get("1.0", "end"))
            app.tensor_query.set("")
            self.assertEqual(len(app.tensors.get_children()), 4)
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(target)):
                app.check_view.save()
                original = target.read_bytes()
                app.check_view.save()
                self.assertTrue(self.errors)
                self.errors.clear()
                self.assertEqual(target.read_bytes(), original)
            self.assertIn(path.name, target.read_text(encoding="utf-8"))
            dialog = app.open_preparation()
            for variable in (dialog.source, dialog.output):
                entry = dialog.paths[str(variable)]
                self.assertEqual(entry.index("insert"), entry.index("end"))
            code = Path(folder) / "untrusted.py"
            code.write_text("raise RuntimeError('do not import')\n"
                            "def first(): pass\ndef second(): pass\n", encoding="utf-8")
            dialog.select_source(code)
            self.assertEqual(dialog.factory.get(), "")
            view = dialog._show_hints()
            self.assertEqual(view.report["checks"][-1]["status"], "not_run")
            self.assertIn("untrusted:second", view.body.get("1.0", "end"))
            view.winfo_toplevel().destroy()
            dialog.source.set(str(path.with_name("other.pth")))
            self.assertEqual(Path(dialog.output.get()).name, "other_graph.pth")
            dialog.source.set(str(path))
            dialog.output.set(str(path))
            with self.assertRaisesRegex(ValueError, "新图文件名"):
                dialog.request()
            dialog.window.destroy()

    def test_prepare_inventory_with_explicit_factory_in_child_process(self):
        import numpy as np
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            project = Path(temporary).absolute()
            source, target = project / "weights.pth", project / "deployment.pth"
            factory = project / "studio_fixture_model.py"
            factory.write_text(
                "from torch import nn\n"
                "class _Head(nn.Linear):\n"
                "    def forward(self, x):\n"
                "        if x.dim() == 2:\n"
                "            return super().forward(x)\n"
                "        return x.max(dim=-1).indices\n"
                "def build(): return _Head(3, 4)\n", encoding="utf-8")
            torch.save(torch.nn.Linear(3, 4).state_dict(), source)
            example = project / "sample.npy"
            np.save(example, np.asarray([[.3, -.2, 1.1]], dtype=np.float32))
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.assertEqual(self.app.prepare_button.winfo_manager(), "pack")
            self.assertEqual(self.app.tabs.select(), str(self.app.inventory_tab))
            self.assertEqual(self.app.card_values["total_parameters"].get(), "2")
            self.assertEqual(self.app.card_values["macs"].get(), "16")
            self.assertEqual(len(self.app.groups.get_children()), 1)
            self.assertEqual(self.app.check_view.report["checks"][1]["status"], "needs_input")
            inventory, identity = self.app.current, self.app.import_identity
            for name in ("missing", "build"):
                dialog = self.app.open_preparation()
                self.assertEqual(dialog.source.get(), str(source))
                if name == "build":
                    self.assertEqual(dialog.factory.get(), "studio_fixture_model:missing")
                    self.assertEqual(dialog.project.get(), str(project))
                dialog.select_source(factory)
                self.assertEqual(dialog.factory.get(), "studio_fixture_model:build")
                self.assertEqual(dialog.project.get(), str(project))
                dialog.shape.set("2, 3")
                with self.assertRaisesRegex(ValueError, "一个样本"):
                    dialog.request()
                dialog.factory.set("studio_fixture_model:" + name)
                dialog.project.set(str(project))
                dialog.output.set(str(target))
                dialog.shape.set("1, 3")
                self.assertEqual(dialog.request().shape, (1, 3))
                if name == "build":
                    dialog.mode.set("example")
                    dialog.example.set(str(example))
                dialog.start_button.invoke()
                self.wait_idle(timeout=45)
                if name == "missing":
                    self.assertTrue(self.errors)
                    self.assertIn("missing", str(self.errors[-1]))
                    self.assertIs(self.app.current, inventory)
                    self.assertEqual(self.app.import_identity, identity)
                    self.assertEqual(self.app.tabs.select(), str(self.app.check_view))
                    self.assertEqual(self.app.check_view.report["checks"][2]["status"], "failed")
                    self.assertIn("missing", self.app.check_view.body.get("1.0", "end"))
                    self.assertFalse(target.exists())
                    self.errors.clear()
            self.assertFalse(self.errors)
            self.assertTrue(target.is_file())
            self.assertEqual(self.app.current.spec.architecture, "graph")
            self.assertEqual(self.app.current.source, target)
            self.assertEqual(self.app.analysis["source"]["path"], str(target))
            report = self.app.check_view.report
            self.assertEqual(report["file"], target.name)
            self.assertEqual(report["factory"], "studio_fixture_model:build")
            self.assertEqual([row["status"] for row in report["path_checks"]],
                             ["info", "inactive"])
            self.assertIn("本次前向未执行", self.app.check_view.body.get("1.0", "end"))
            self.assertEqual(report["checks"][-1]["status"], "not_run")
            self.assertTrue(all(row["status"] == "passed" for row in report["checks"][:-1]))
            self.assertFalse(self.app.groups.get_children())
            self.assertEqual(self.app.card_titles["macs"][0].get(), "乘加运算量 (MAC)")
            self.assertEqual(self.app.analysis["dimensions"]["output_shape"], [1, 4])
            self.assertEqual(self.app.import_identity, self.app._identity())
            self.assertFalse(self.app.prepare_button.winfo_manager())
            self.assertFalse(list(project.glob(".studio-graph-*")))
            self.assertNotIn("studio_fixture_model", sys.modules)

    def test_failed_import_clears_stale_graph_and_recovers(self):
        self.load_fixture()
        self.app.model_path.set("bad.pth")
        with patch("model_studio.analysis.load_session", side_effect=ConversionError("bad checkpoint")):
            self.app.import_model()
            self.wait_idle()
        self.assertIsNone(self.app.current)
        self.assertFalse(self.app.layers.get_children())
        self.assertTrue(self.errors)
        self.assertEqual(self.app.card_values["macs"].get(), "—")
        self.assertEqual(self.app.check_view.report["checks"][0]["status"], "failed")
        self.load_fixture()
        self.assertIsNone(self.app.check_view.report)
        self.assertIsNotNone(self.app.current)

    def test_import_configuration_changes_require_reload(self):
        self.load_fixture()
        self.assertEqual(self.app.side_primary.cget("text"), "量化与导出 →")
        self.app.input_length.set("64")
        self.assertEqual(self.app.side_primary.cget("text"), "重新分析当前文件")
        with self.assertRaises(ValueError):
            self.app._require_model()
        self.app.prune()
        self.assertFalse(self.app.busy)
        self.assertTrue(self.errors)

    def test_input_dimensions_belong_to_the_selected_checkpoint(self):
        state = torch.nn.ModuleDict({"rnn": torch.nn.LSTM(3, 2), "head": torch.nn.Linear(2, 3)}).state_dict()
        with tempfile.TemporaryDirectory() as temporary:
            bare, declared = Path(temporary) / "a.pth", Path(temporary) / "b.pth"
            torch.save(state, bare)
            torch.save({"state_dict": state, "metadata": {"schema": "lstm_ifgo_v1", "seq_length": 32}}, declared)

            with patch("model_studio.gui.tk.Tk", return_value=self.root), \
                 patch("model_studio.gui.ModelStudio", return_value=self.app), \
                 patch.object(self.root, "mainloop"), patch.object(self.root, "after") as schedule:
                self.assertEqual(main([str(bare), "--seq-length", "7"]), 0)
            schedule.assert_called_once_with(100, self.app.import_model)
            self.app.import_model()
            self.wait_idle()
            self.assertEqual(self.app.current.spec.dimensions["seq_length"], 7)

            # Selecting the same file again retains the only available sequence length.
            with patch("model_studio.gui.filedialog.askopenfilename", return_value=bare.as_posix()):
                self.app._open_checkpoint()
            self.wait_idle()
            self.assertEqual(self.app.current.spec.dimensions["seq_length"], 7)

            self.app.input_length.set("64")
            with patch("model_studio.gui.filedialog.askopenfilename", return_value=str(declared)):
                self.app._open_checkpoint()
            self.wait_idle()
            self.assertEqual(self.app.current.spec.dimensions["seq_length"], 32)
            self.assertEqual((self.app.input_length.get(), self.app.seq_length.get()), ("", ""))

            self.app.seq_length.set("15")
            for text in ("", str(bare)[:-2], str(bare)):
                self.app.model_path.set(text)
            self.app.import_model()
            self.wait_idle()
            self.assertIsNone(self.app.current.spec)
            self.assertEqual(self.app.seq_length.get(), "")
            self.assertFalse(self.errors)

    def test_invalid_import_dimensions_clear_model_before_validation(self):
        self.load_fixture()
        self.app.validation = {"samples": 2}
        self.app.input_length.set("bad")
        self.app.import_model()
        self.assertIsNone(self.app.current)
        self.assertIsNone(self.app.analysis)
        self.assertIsNone(self.app.validation)
        self.assertFalse(self.app.layers.get_children())

    def test_render_labels_actual_report_precision_and_clears_details(self):
        self.load_fixture()
        self.app.precision.set("fp32")
        self.app.show_layer(0)
        self.app._render()
        self.assertIn("INT8 资源估算", self.app.subtitle.cget("text"))
        self.assertIn("请更新估算", self.app.subtitle.cget("text"))
        self.assertEqual(self.app.layer_details.get("1.0", "end").strip(), "")

    def test_reanalysis_recomputes_baseline_with_selected_precision(self):
        self.load_fixture()
        self.app.precision.set("fp32")
        with patch("model_studio.analysis.analyze_session", side_effect=report_fixture):
            self.app.reanalyze()
            self.wait_idle()
        self.assertEqual(self.app.analysis["summary"]["deployed_parameter_bytes"], 8)
        self.assertEqual(self.app.baseline["summary"]["deployed_parameter_bytes"], 8)

    def test_static_balanced_selection_invalidates_dual_precision_resource_estimate(self):
        self.load_fixture()
        self.app.precision.set("both")
        self.app.activation_policy.set("static")

        def report(session, **options):
            result = report_fixture(session, **options)
            result["deployment"].update(options)
            return result

        with patch("model_studio.analysis.analyze_session", side_effect=report):
            self.app.reanalyze()
            self.wait_idle()
            self.assertNotIn("请更新估算", self.app.subtitle.cget("text"))
            self.app.calibration_method.set("balanced")
            self.assertIn("请更新估算", self.app.subtitle.cget("text"))
            self.app.reanalyze()
            self.wait_idle()
            self.assertEqual(self.app.analysis["deployment"]["calibration_method"], "balanced")
            self.assertNotIn("请更新估算", self.app.subtitle.cget("text"))

    def test_repeated_imports_do_not_accumulate_stale_rows_or_graph_items(self):
        self.load_fixture()
        graph_items = len(self.app.graph.find_all())
        for _ in range(8):
            self.load_fixture()
            self.assertEqual(len(self.app.layers.get_children()), 1)
            self.assertEqual(len(self.app.tensors.get_children()), 1)
            self.assertEqual(len(self.app.graph.find_all()), graph_items)
            self.assertTrue(self.app.events.empty())

    def test_pruning_keeps_original_and_invalidates_previous_validation(self):
        self.load_fixture()
        original = self.app.original
        candidate = deepcopy(original)
        candidate.changes = [{"method": "structured"}]
        self.app.validation = {"samples": 1}
        with patch("model_studio.compression.prune_session", return_value=(candidate, {"method": "structured"})), \
             patch("model_studio.analysis.analyze_session", side_effect=report_fixture):
            self.app.prune()
            self.wait_idle()
        self.assertIs(self.app.original, original)
        self.assertIs(self.app.current, candidate)
        self.assertIsNone(self.app.validation)
        self.app.validation = {"samples": 1}
        self.app.scale.set("0.1")
        self.assertIsNone(self.app.validation)

    def test_compare_shows_table_and_no_raw_json(self):
        self.load_fixture()
        self.assertEqual(len(self.app.compare_table.get_children()), 4)
        values = self.app.compare_table.item("total_parameters", "values")
        self.assertEqual(values, ("可训练参数", "2", "2", "减少 0.00%"))
        self.assertNotIn("{", self.app.compare.get("1.0", "end"))
        self.assertFalse(self.app.diagnostics.winfo_manager())
        self.assertIn("尚未验证", self.app.verdict.get())

    def test_validation_summary_labels_loss_and_no_labels(self):
        result = {"samples": 10, "reference_accuracy": .9, "candidate_accuracy": .7,
                  "prediction_agreement": .8, "rmse": .001, "max_abs_error": .02, "elapsed_seconds": 1.2}
        self.app.validation = result
        self.app._render_validation()
        self.assertEqual(self.app.validation_values["candidate"].get(), "70.00%")
        self.assertEqual(self.app.validation_values["delta"].get(), "-20.00 个百分点")
        self.assertIn("下降", self.app.verdict.get())
        self.app.change_language("en")
        self.assertIs(self.app.validation, result)
        self.assertEqual(self.app.validation_values["delta"].get(), "-20.00 pp")
        self.assertIn("Accuracy fell", self.app.verdict.get())
        self.app.change_language("zh")
        result["reference_accuracy"] = result["candidate_accuracy"] = None
        self.app._render_validation()
        self.assertEqual(self.app.validation_values["candidate"].get(), "未提供标签")
        self.assertIn("未知", self.app.verdict.get())

    def test_diagnostics_are_separate_and_history_bounded(self):
        for index in range(25):
            self.app.append_log(f"操作 {index}", detail={"raw_detail": index})
        self.assertEqual(len(self.app.log_events), 8)
        self.assertEqual(len(self.app.diagnostic_events), 20)
        self.assertNotIn("raw_detail", self.app.log.get("1.0", "end"))
        self.assertIn("raw_detail", self.app.diagnostics.get("1.0", "end"))
        self.app.show_diagnostics.set(True)
        self.app._toggle_diagnostics()
        self.assertEqual(self.app.diagnostics.winfo_manager(), "pack")
        self.app.change_language("en")
        self.assertEqual(self.app.activity_panel.winfo_manager(), "pack")
        self.assertEqual(self.app.diagnostics.winfo_manager(), "pack")
        self.assertIn("操作 24", self.app.log.get("1.0", "end"))
        self.assertIn("raw_detail", self.app.diagnostics.get("1.0", "end"))
        self.app.change_language("zh")

    def test_hover_and_keyboard_help_uses_current_quantization(self):
        tip = self.app.scaling_box.help_tip
        tip.show()
        self.assertIsNotNone(tip.window)
        previous = tip.window
        tip.show()
        self.assertIs(tip.window, previous)
        self.assertIn("MaxAbs", tip.window.winfo_children()[0].cget("text"))
        self.app.scaling.set("mse")
        tip.show()
        self.assertIn("不保证分类准确率", tip.window.winfo_children()[0].cget("text"))
        tip.schedule()
        tip.hide()
        self.assertIsNone(tip.timer)
        self.assertIsNone(tip.window)

    def test_option_help_tracks_choices_and_language_without_stale_popups(self):
        self.load_fixture()
        app = self.app
        app.precision.set("both")
        self.assertIn("两套参数", app.precision_box.help_tip.text())
        app.cache_policy.set("copy")
        self.assertIn("初始化", app.cache_box.help_tip.text())
        tip = app.cache_box.help_tip
        tip.schedule()
        first = tip.timer
        tip.schedule()
        self.assertEqual(tip.timer, first)
        app.change_language("en")
        self.assertIsNone(tip.timer)
        self.assertIn("initialization", app.cache_box.help_tip.text())
        self.assertIn("both parameter sets", app.precision_box.help_tip.text())
        app.change_language("zh")

    def test_paint_reuses_visible_items_and_invalidates_changed_labels(self):
        self.load_fixture()
        app = self.app
        app.analysis["layers"] *= 100
        app._filter_layers()
        first = app._row_items[0]
        retained = app._row_items[1]
        app.show_layer(1)
        self.assertIs(app._row_items[1], retained)
        self.assertEqual(app.graph.itemcget(retained[0], "fill"), "#eaf2ff")
        # Move past the first boundary even when Tk snaps to 24-pixel increments.
        app.graph.yview_moveto(0.015)
        app._paint_rows()
        self.assertFalse(set(first).intersection(app.graph.find_all()))
        self.assertIs(app._row_items[1], retained)
        app.analysis["layers"][0] = dict(app.analysis["layers"][0], name="changed")
        app._filter_layers()
        self.assertNotEqual(app._row_items[1], retained)
        app.layer_query.set("no results")
        self.assertFalse(app._row_items)

    def test_worker_submission_failure_restores_ui_and_allows_retry(self):
        with patch.object(self.app.executor, "submit", side_effect=RuntimeError("pool closed")):
            self.app._start("test", lambda: 1, self.fail)
        self.assertFalse(self.app.busy)
        self.assertIsNone(self.app.poll_id)
        self.assertIn("pool closed", self.errors[-1][-1])
        results = []
        self.app._start("retry", lambda: 42, results.append)
        self.wait_idle()
        self.assertEqual(results, [42])

    def test_dialog_traces_end_with_their_owner_only(self):
        from model_studio.bindings import WriteTraces

        window = tk.Toplevel(self.root)
        child = tk.Frame(window)
        variable = tk.StringVar(window)
        changes = []
        WriteTraces(window).add(variable, lambda *_: changes.append(variable.get()))
        child.destroy()
        variable.set("active")
        window.destroy()
        self.assertFalse(variable.trace_info())
        variable.set("closed")
        self.assertEqual(changes, ["active"])

    def test_large_layer_report_yields_and_cancels_on_close(self):
        from tkinter import ttk
        from model_studio import workflow
        from model_studio.tables import ReportTables

        rows = [dict(index=i, end=i, name="conv", op="Conv", median_us=2)
                for i in range(ReportTables.BATCH_SIZE + 1)]
        for close_early in (True, False):
            tree = ttk.Treeview(self.root)
            workflow._show_layers(tree, rows)
            self.assertEqual(len(tree.get_children()), ReportTables.BATCH_SIZE)
            if close_early:
                tree.destroy()
                continue
            self.root.after(5)
            self.wait_idle()
            self.assertEqual(len(tree.get_children()), len(rows))
            tree.destroy()

    def test_dataset_edit_invalidates_old_quality(self):
        self.load_fixture()
        self.app.validation = {"samples": 10}
        self.app.dataset.set("other.npz")
        self.assertIsNone(self.app.validation)
        self.assertIn("尚未验证", self.app.verdict.get())

    def test_taylor_requires_separate_calibration_before_worker(self):
        self.load_fixture()
        self.app.pruning.set("Taylor 剪枝与重建")
        self.app.prune()
        self.assertFalse(self.app.busy)
        self.assertIn("校准", str(self.errors[-1]))
        self.app.calibration.set("same.npz")
        self.app.dataset.set("same.npz")
        self.app.prune()
        self.assertFalse(self.app.busy)
        self.assertIn("同一文件", str(self.errors[-1]))

    def test_metric_changes_handle_increases_and_zero(self):
        self.assertEqual(reduction(10, 12), "增加 20.00%")
        self.assertEqual(reduction(0, 0), "无变化")
        self.assertEqual(reduction(None, 1), "未知")
        self.assertEqual(validation_view({"samples": 1})["tone"], "pending")

    def test_imported_history_keeps_baseline_and_bad_paths_do_not_crash(self):
        self.load_fixture()
        self.app.current.metadata = {"studio_history": [{"method": "taylor", "calibration": {"path": 123}}]}
        self.app._render()
        self.assertIn("另含 1 条历史", self.app.compare.get("1.0", "end"))
        self.assertEqual(self.app.current.changes, [])
        self.assertFalse(self.app._same_dataset("test.npz", 123))
        self.assertTrue(self.app._same_dataset("test.npz", "test.npz"))

    def test_sidebar_children_share_wheel_binding(self):
        entry = next(widget for widget, state in self.app.controls
                     if widget.winfo_class() == "TEntry")
        self.assertIn("StudioSidebarWheel", entry.bindtags())
        with patch.object(self.app.side_canvas, "yview_scroll") as scroll:
            self.assertEqual(self.app._scroll_sidebar(SimpleNamespace(delta=-120)), "break")
            scroll.assert_called_once_with(1, "units")

    def test_sidebar_has_one_step_and_fixed_actions(self):
        self.assertEqual(self.app.current_step, "import")
        self.assertEqual([key for key, frame in self.app.side_pages.items() if frame.winfo_manager()], ["import"])
        action_parent = self.app.side_primary.master
        self.assertIs(action_parent.master, self.app.side_host)
        self.app._select_step("optimize")
        self.assertEqual([key for key, frame in self.app.side_pages.items() if frame.winfo_manager()], ["optimize"])
        self.assertEqual(self.app.side_primary.cget("text"), "生成优化候选")
        self.assertIs(self.app.side_primary.master, action_parent)
        self.app._select_step("export")
        self.assertIn("导出 C", self.app.side_primary.cget("text"))
        self.assertIn(".pth", self.app.side_secondary.cget("text"))

    def test_advanced_sections_collapse_and_preserve_values(self):
        toggle, content = self.app.advanced_sections["import"]
        self.assertFalse(content.winfo_manager())
        toggle.invoke()
        self.assertEqual(content.winfo_manager(), "pack")
        self.assertFalse(any(widget.winfo_class() == "TCombobox" for widget in content.winfo_children()))
        self.assertEqual(set(self.app._import_options()), {"input_length", "seq_length"})
        self.app.input_length.set("256")
        toggle.invoke()
        self.assertFalse(content.winfo_manager())
        self.app._select_step("export")
        self.app._select_step("import")
        self.assertEqual(self.app.input_length.get(), "256")

    def test_translated_choices_keep_backend_values_in_sync(self):
        self.app._select_step("export")
        scaling = next(widget for widget, state in self.app.controls
                       if hasattr(widget, "display_variable") and "最大绝对值" in widget.get())
        self.app.scaling.set("mse")
        self.assertIn("最小均方误差", scaling.get())
        scaling.display_variable.set("最大绝对值 · MaxAbs")
        scaling.event_generate("<<ComboboxSelected>>")
        self.wait_idle()
        self.assertEqual(self.app.scaling.get(), "maxabs")

    def test_data_driven_methods_reveal_calibration_only_when_needed(self):
        self.assertFalse(self.app.calibration_panel.winfo_manager())
        self.app.pruning.set("基于重建的通道剪枝")
        self.assertEqual(self.app.calibration_panel.winfo_manager(), "pack")
        self.assertIn("仅支持", self.app.method_hint.get())
        self.app.pruning.set("几何中位数剪枝 · FPGM")
        self.assertFalse(self.app.calibration_panel.winfo_manager())

    def test_classifier_projection_distinguishes_merge_and_group_pruning(self):
        self.app.pruning.set("合并分类头 · 可选分组剪枝")
        self.app.amount.set("0")
        self.assertFalse(self.app.calibration_panel.winfo_manager())
        self.assertIn("只合并", self.app.method_hint.get())
        self.app.amount.set("12.5")
        self.assertEqual(self.app.calibration_panel.winfo_manager(), "pack")
        self.assertIn("独立数据", self.app.method_hint.get())

    def test_zero_percent_data_driven_methods_skip_calibration(self):
        self.load_fixture()
        self.app.amount.set("0.0")
        self.app.calibration_samples.set("unused")
        for method in ("taylor", "reconstruction", "distillation"):
            with self.subTest(method=method):
                self.app.pruning.set(method)
                self.assertFalse(self.app.calibration_panel.winfo_manager())
                session = self.app.current
                with patch("model_studio.compression.prune_session", return_value=(session, {"method": method})) as prune, \
                        patch("model_studio.analysis.analyze_session", side_effect=report_fixture):
                    self.app.prune()
                    self.wait_idle()
                prune.assert_called_once_with(session, 0, method)
                self.assertFalse(self.errors)

    def test_recurrent_import_replaces_cnn_only_pruning_choices(self):
        self.load_fixture()
        for architecture in ("rnn", "lstm"):
            for method in ("svd", "reconstruction", "head8"):
                with self.subTest(architecture=architecture, method=method):
                    self.app.pruning.set(method)
                    self.app.model_path.set(architecture + ".pth")
                    recurrent = session_fixture()
                    recurrent.spec.architecture = architecture
                    with patch("model_studio.analysis.load_session", return_value=recurrent), \
                            patch("model_studio.analysis.analyze_session", side_effect=report_fixture):
                        self.app.import_model()
                        self.wait_idle()
                    self.assertEqual(self.app.pruning.get(), "几何中位数剪枝 · FPGM")
                    self.assertFalse(self.app.calibration_panel.winfo_manager())
                    self.assertFalse(self.errors)

    def test_reconstruction_rejects_wrong_graph_and_calibration_limits(self):
        self.load_fixture()
        self.app.pruning.set("基于重建的通道剪枝")
        self.app.current.spec.architecture = "lstm"
        self.app.prune()
        self.assertFalse(self.app.busy)
        self.assertIn("仅支持", str(self.errors[-1]))
        self.app.current.spec.architecture = "cnn"
        self.app.calibration.set("calibration.npz")
        self.app.calibration_samples.set("129")
        self.app.prune()
        self.assertFalse(self.app.busy)
        self.assertIn("1～128", str(self.errors[-1]))

    def test_cache_selection_marks_resources_pending_and_recomputes_both(self):
        self.load_fixture()
        self.app.cache_policy.set("packed")
        self.assertIn("请更新估算", self.app.subtitle.cget("text"))
        def packed_report(session, **options):
            report = report_fixture(session, **options)
            report["deployment"].update(cache_policy=options["cache_policy"],
                                        weight_cache={"bytes": 512, "layers": []})
            report["summary"]["workspace_bytes_lower_bound"] += 512
            return report
        with patch("model_studio.analysis.analyze_session", side_effect=packed_report) as analyze:
            self.app.reanalyze()
            self.wait_idle()
        analyze.assert_called_once()
        self.assertEqual(analyze.call_args.kwargs["cache_policy"], "packed")
        self.assertIs(self.app.analysis, self.app.baseline)
        self.assertNotIn("请更新估算", self.app.subtitle.cget("text"))
        self.assertIn("512 B 已含在工作区", self.app.deployment_note.get())
        self.assertEqual(self.app.compare_table.item("workspace_bytes_lower_bound", "values")[1:3], ("516 B", "516 B"))

    def test_export_uses_current_candidate_and_cache_policy(self):
        self.load_fixture()
        candidate = deepcopy(self.app.current)
        candidate.changes = [{"method": "structured"}]
        self.app.current = candidate
        self.app.cache_policy.set("packed")
        result = {"directory": "export-fixture", "analysis": report_fixture(),
                  "manifest": {"quality_status": "FP32 only"}}
        with patch("model_studio.gui.filedialog.askdirectory", return_value="export-fixture"), \
             patch("model_studio.services.export_session", return_value=result) as export, \
             patch("model_studio.analysis.analyze_session", side_effect=report_fixture), \
             patch("model_studio.gui.messagebox.showinfo"):
            self.app.export_c()
            self.wait_idle()
        self.assertIs(export.call_args.args[0], candidate)
        self.assertEqual(export.call_args.kwargs["cache_policy"], "packed")

    def test_logs_start_collapsed_and_diagnostics_open_explicitly(self):
        self.assertFalse(self.app.activity_panel.winfo_manager())
        self.app.append_log("导入成功", detail={"source": "fixture.pth"})
        self.assertFalse(self.app.activity_panel.winfo_manager())
        self.assertIn("1 条", self.app.activity_title.get())
        self.app.show_diagnostics.set(True)
        self.app._toggle_diagnostics()
        self.assertEqual(self.app.activity_panel.winfo_manager(), "pack")
        self.assertTrue(self.app.show_activity.get())
        self.app.show_activity.set(False)
        self.app._toggle_activity()
        self.assertFalse(self.app.activity_panel.winfo_manager())
        self.assertFalse(self.app.show_diagnostics.get())

    def test_static_export_requires_data_and_forwards_explicit_options(self):
        self.load_fixture()
        self.app.activation_policy.set("static")
        self.assertEqual(self.app.ptq_panel.winfo_manager(), "pack")
        self.app.export_c()
        self.assertFalse(self.app.busy)
        self.assertIn("校准数据", str(self.errors[-1]))
        self.app.ptq_data.set("training-subset.npz")
        self.app.ptq_samples.set("12")
        self.app.calibration_method.set("balanced")
        self.app.protected_classes.set("2，3")
        self.app.runtime_target.set("stm32f407-no-dsp")
        self.app.cache_policy.set("copy")
        self.app.cache_budget.set("256")
        result = {"directory": "fixture", "analysis": report_fixture(), "manifest": {"quality_status": "pending"}}
        with patch("model_studio.gui.filedialog.askdirectory", return_value="fixture"), \
             patch("model_studio.services.export_session", return_value=result) as export, \
             patch("model_studio.analysis.analyze_session", side_effect=report_fixture), \
             patch("model_studio.gui.messagebox.showinfo"):
            self.app.export_c()
            self.wait_idle()
        for key, value in {"calibration_data": "training-subset.npz", "calibration_samples": 12,
                           "runtime_target": "stm32f407-no-dsp", "calibration_method": "balanced",
                           "calibration_protected_classes": (2, 3),
                           "activation_policy": "static", "cache_policy": "copy", "cache_budget_bytes": 256}.items():
            self.assertEqual(export.call_args.kwargs[key], value)
        self.app.activation_policy.set("dynamic")
        self.assertFalse(self.app.ptq_panel.winfo_manager())

    def test_static_head_profile_forwarded_only_for_balanced_static_export(self):
        self.load_fixture()
        self.app.ptq_data.set("training-subset.npz")
        with patch("model_studio.gui.filedialog.askopenfilename", return_value="head.json"):
            self.app.choose_static_head_profile()
        self.assertEqual(self.app.static_head_profile.get(), "head.json")
        result = {"directory": "fixture", "analysis": report_fixture(), "manifest": {"quality_status": "pending"}}
        for policy, method, expected in (("static", "balanced", True), ("static", "minmax", False),
                                         ("dynamic", "balanced", False)):
            self.app.activation_policy.set(policy)
            self.app.calibration_method.set(method)
            with self.subTest(policy=policy, method=method), \
                 patch("model_studio.gui.filedialog.askdirectory", return_value="fixture"), \
                 patch("model_studio.services.export_session", return_value=result) as export, \
                 patch("model_studio.analysis.analyze_session", side_effect=report_fixture), \
                 patch("model_studio.gui.messagebox.showinfo"):
                self.app.export_c()
                self.wait_idle()
                self.assertEqual(export.call_args.kwargs.get("static_head_profile"), "head.json" if expected else None)

    def test_overview_is_brief_and_does_not_show_raw_warnings(self):
        self.load_fixture()
        self.app.current.warnings = ["raw-private-warning"]
        self.app._render()
        overview = self.app.details.get("1.0", "end")
        self.assertIn("理论计算量最大的层", overview)
        self.assertLess(len(overview), 350)
        self.assertNotIn("raw-private-warning", overview)
        self.assertEqual(self.app.benefit_values["macs"].get(), "减少 0.00%")


if __name__ == "__main__":
    unittest.main()
