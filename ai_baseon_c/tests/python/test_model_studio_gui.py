"""Tk controller tests for model inspection, conversion, and deployment feedback."""

from collections import deque
from copy import deepcopy
import json
from pathlib import Path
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


class GuiControllerTests(unittest.TestCase):
    def test_empty_window_runs_without_scientific_packages_or_worker_polling(self):
        script = """
import sys
import tkinter as tk
sys.path.insert(0, sys.argv[1])
from model_studio.gui import ModelStudio
root = tk.Tk()
root.withdraw()
app = ModelStudio(root)
root.update()
assert app.poll_id is None
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
app.close()
"""
        run = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script, str(TOOLS)],
                             capture_output=True, text=True, timeout=25)
        self.assertEqual(run.returncode, 0, run.stderr)

    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.root.withdraw()
        self.errors = []
        self.error_patch = patch("model_studio.gui.messagebox.showerror", side_effect=lambda *a, **k: self.errors.append(a))
        self.error_patch.start()
        self.app = ModelStudio(self.root)
        self.recent_sizes = deque(maxlen=5)
        self.root.bind("<Configure>", lambda e: self.recent_sizes.append(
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
            dialog.core.set("M7")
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
            self.assertEqual(self.app.affine_bits.get(), "standard")
            self.assertEqual(self.app.deployment_goal.get(), "ram")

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
            self.app.recurrent_policy.set("bounded_q28")
            self.assertTrue(self.app._estimate_changed())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle()
            self.assertFalse(self.errors)
            package = Path(self.app.export_location.get())
            saved = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["recurrent"]["block"], 2)
            self.assertEqual(saved["recurrent"]["policy"], "bounded_q28")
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
            self.assertEqual(self.app.gate_check.winfo_manager(), "pack")
            self.app.fixed_gates.set(True)
            self.app.match_weights.set(True)
            self.app.ptq_data.set(str(data))
            self.assertTrue(self.app._estimate_changed())
            with patch("model_studio.gui.filedialog.askdirectory", return_value=temp):
                self.app._export_shortcut()
                self.wait_idle(timeout=60)
            self.assertFalse(self.errors)
            path = Path(self.app.export_location.get()) / "manifest.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["weight_matching"]["samples"], 16)
            self.assertEqual(saved["fixed_gates"]["table_bytes"], 1028)
            self.assertEqual(saved["parameter_bytes"], self.app.analysis["summary"]["deployed_parameter_bytes"])
            self.assertIn("复核集 RMSE", self.app.export_summary.get())
            self.assertFalse(self.app._estimate_changed())
            self.app.precision.set("int16")
            self.assertFalse(self.app.match_weights.get())
            self.assertFalse(self.app.match_fields.winfo_manager())
            self.assertNotIn("calibration_method", self.app._report_options())
            self.assertTrue(self.app.fixed_gates.get())
            self.app.precision.set("fp32")
            self.assertFalse(self.app.fixed_gates.get())
            self.assertFalse(self.app.gate_check.winfo_manager())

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
            self.assertIn("Q28", self.app.export_summary.get())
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
            self.assertEqual(visible_tabs(), ["模型结构", "逐层分析", "张量参数"])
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
            self.assertFalse(self.app.kernel_options_host.winfo_manager())
            self.assertFalse(self.app.depthwise_host.winfo_manager())
            self.assertTrue(self.app.side_primary.instate(["!disabled"]))
            self.assertTrue(self.app.side_secondary.instate(["disabled"]))
            self.assertTrue(self.app.ptq_anchor.instate(["!disabled"]))
            self.assertEqual(tuple(self.app.method_box.cget("values")),
                             ("范围定标 · MinMax", "输出重建 · 免标签", "范围搜索 · LP3"))
            self.app.method_box.current(1)
            self.app.method_box.event_generate("<<ComboboxSelected>>")
            self.assertEqual(self.app.calibration_method.get(), "reconstruct")
            self.app.method_box.current(2)
            self.app.method_box.event_generate("<<ComboboxSelected>>")
            self.assertEqual(self.app.calibration_method.get(), "lp3")
            self.app.precision.set("int16")
            self.assertEqual(self.app.calibration_method.get(), "minmax")
            self.assertEqual(tuple(self.app.method_box.cget("values")), ("范围定标 · MinMax",))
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
            self.assertEqual(tuple(values), ("整张量定标", "逐通道定标"))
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

    def test_prepare_inventory_with_explicit_factory_in_child_process(self):
        import numpy as np
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            project = Path(temporary).absolute()
            source, target = project / "weights.pth", project / "deployment.pth"
            factory = project / "studio_fixture_model.py"
            factory.write_text("from torch import nn\ndef build():\n    return nn.Linear(3, 4)\n", encoding="utf-8")
            torch.save(torch.nn.Linear(3, 4).state_dict(), source)
            example = project / "sample.npy"
            np.save(example, np.asarray([[.3, -.2, 1.1]], dtype=np.float32))
            self.app.model_path.set(str(source))
            self.app.import_model()
            self.wait_idle()
            self.assertEqual(self.app.prepare_button.winfo_manager(), "pack")
            inventory, identity = self.app.current, self.app.import_identity
            for name in ("missing", "build"):
                dialog = self.app.open_preparation()
                self.assertEqual(dialog.source.get(), str(source))
                if name == "build":
                    self.assertEqual(dialog.factory.get(), "studio_fixture_model:missing")
                    self.assertEqual(dialog.project.get(), str(project))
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
                    self.assertFalse(target.exists())
                    self.errors.clear()
            self.assertFalse(self.errors)
            self.assertTrue(target.is_file())
            self.assertEqual(self.app.current.spec.architecture, "graph")
            self.assertEqual(self.app.current.source, target)
            self.assertEqual(self.app.analysis["source"]["path"], str(target))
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
        self.load_fixture()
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
        self.assertIn("报告 int8", self.app.subtitle.cget("text"))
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

    def test_hover_and_keyboard_help_uses_current_quantization(self):
        tip = next(item for item in self.app.help_tips if callable(item.text))
        tip.show()
        self.assertIsNotNone(tip.window)
        self.assertIn("maxabs", tip.window.winfo_children()[0].cget("text"))
        self.app.scaling.set("mse")
        tip.show()
        self.assertIn("不保证分类准确率", tip.window.winfo_children()[0].cget("text"))
        tip.schedule()
        tip.hide()
        self.assertIsNone(tip.timer)
        self.assertIsNone(tip.window)

    def test_dataset_edit_invalidates_old_quality(self):
        self.load_fixture()
        self.app.validation = {"samples": 10}
        self.app.dataset.set("other.npz")
        self.assertIsNone(self.app.validation)
        self.assertIn("尚未验证", self.app.verdict.get())

    def test_taylor_requires_separate_calibration_before_worker(self):
        self.load_fixture()
        self.app.pruning.set("Taylor + 重建（需校准）")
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
        self.assertIn("最小重建误差", scaling.get())
        scaling.display_variable.set("最大绝对值 · MaxAbs")
        scaling.event_generate("<<ComboboxSelected>>")
        self.wait_idle()
        self.assertEqual(self.app.scaling.get(), "maxabs")

    def test_data_driven_methods_reveal_calibration_only_when_needed(self):
        self.assertFalse(self.app.calibration_panel.winfo_manager())
        self.app.pruning.set("重建引导通道剪枝（CNN，需校准）")
        self.assertEqual(self.app.calibration_panel.winfo_manager(), "pack")
        self.assertIn("仅支持", self.app.method_hint.get())
        self.app.pruning.set("FPGM 冗余通道")
        self.assertFalse(self.app.calibration_panel.winfo_manager())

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
            for method in ("svd", "reconstruction"):
                with self.subTest(architecture=architecture, method=method):
                    self.app.pruning.set(method)
                    self.app.model_path.set(architecture + ".pth")
                    recurrent = session_fixture()
                    recurrent.spec.architecture = architecture
                    with patch("model_studio.analysis.load_session", return_value=recurrent), \
                            patch("model_studio.analysis.analyze_session", side_effect=report_fixture):
                        self.app.import_model()
                        self.wait_idle()
                    self.assertEqual(self.app.pruning.get(), "FPGM 冗余通道")
                    self.assertFalse(self.app.calibration_panel.winfo_manager())
                    self.assertFalse(self.errors)

    def test_reconstruction_rejects_wrong_graph_and_calibration_limits(self):
        self.load_fixture()
        self.app.pruning.set("重建引导通道剪枝（CNN，需校准）")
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
