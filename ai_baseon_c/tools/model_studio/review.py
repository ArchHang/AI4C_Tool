"""Present offline samples, resource assumptions and independent acceptance checks."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .i18n import tr
from .presentation import _kib_bytes


def thresholds(error: str, accuracy: str) -> dict:
    """Blank means measure only. An explicit zero is a real threshold."""
    options = {}
    for key, text in (("verify_max_abs", error), ("verify_min_accuracy", accuracy)):
        if text.strip():
            try:
                value = float(text)
            except ValueError:
                value = math.nan
            if not math.isfinite(value) or value < 0 or (key == "verify_min_accuracy" and value > 1):
                raise ValueError(tr("误差需为非负数，准确率填 0 到 1 的小数。留空只测量。"))
            options[key] = value
    return options


def device_limits(fields: tuple, stack: str, reuse_input: bool, reuse_output: bool) -> dict:
    """Read total capacity and application-owned allocations in KiB."""
    from model_converter.device import DeviceBudget

    flash, ram, reserved_flash, reserved_ram = fields
    if not flash.strip() and not ram.strip():
        raise ValueError(tr("至少填写一项设备容量。"))
    return {"device": DeviceBudget(
        device_flash_bytes=_kib_bytes(flash, "Flash") if flash.strip() else None,
        device_ram_bytes=_kib_bytes(ram, "RAM") if ram.strip() else None,
        reserved_flash_bytes=_kib_bytes(reserved_flash or "0", "Flash"),
        reserved_ram_bytes=_kib_bytes(reserved_ram or "0", "RAM"),
        stack_bytes=_kib_bytes(stack, "Stack") if stack.strip() else None,
        reuse_input=reuse_input, reuse_output=reuse_output,
    )}


def resource_text(sizes: dict) -> str:
    """Show what counts once, what is shared and what remains unmeasured."""
    stack = sizes["stack_bytes"]
    lines = [
        tr("{0} 个实例合计，单位 B", sizes["instances"]),
        tr("工作区 {0:,}  ·  流状态 {1:,}  ·  输入 {2:,}  ·  输出 {3:,}",
           sizes["workspace_bytes"], sizes["stream_state_bytes"], sizes["input_bytes"], sizes["output_bytes"]),
        tr("应用预留 {0:,}，其中已含 I/O {1:,}  ·  栈预留 {2}",
           sizes["reserved_ram_bytes"], sizes["reused_bytes"], stack if stack is not None else tr("未指定")),
        tr("共享参数 {0:,}  ·  Flash 预留 {1:,}",
           sizes["parameter_bytes"], sizes["reserved_flash_bytes"]),
    ]
    for key in ("ram", "flash"):
        name = key.upper()
        capacity = sizes["device_" + key + "_bytes"]
        known = sizes["known_" + key + "_bytes"]
        if capacity is None:
            lines.append(tr("{0} 已知用量 {1:,}，未设上限", name, known))
        else:
            lines.append(tr("{0} 已知用量 {1:,} / {2:,}，缺口 {3:,}",
                            name, known, capacity, sizes[key + "_shortfall_bytes"]))
    lines.append(tr("整机尚未链接，栈峰值未测。请核对链接映射和栈水位。"))
    return "\n".join(lines)


def summary(result: dict) -> str:
    """Report only the checks that ran, with their individual verdicts."""
    states = {"not_run": tr("未测"), "passed": tr("达标"),
              "failed": tr("未达标"), "missing": tr("缺少依据"),
              "measured": tr("仅测量")}
    numeric, task = result["numerical"], result["task"]
    line = tr("数值误差 · {0}", states[numeric["status"]])
    if numeric["reference"]:
        ref = "FP32 C" if numeric["reference"] == "fp32_c" else tr("独立参考")
        line += tr("  对照 {0}，最大绝对差 {1:.5g}", ref, numeric["max_abs"])
    accuracy = tr("任务表现 · {0}", states[task["status"]])
    if numeric["limit"] is not None:
        line += tr("，上限 {0:.5g}", numeric["limit"])
    if task["accuracy"] is not None:
        accuracy += f"  {task['correct']} / {result['samples']}  ({task['accuracy']:.2%})"
    elif task["rmse"] is not None:
        accuracy += f"  RMSE {task['rmse']:.5g}"
    if task["min_accuracy"] is not None:
        accuracy += tr("，下限 {0:.2%}", task["min_accuracy"])
    return line + "\n" + accuracy


def details(parent: tk.Misc, result: dict, sizes: dict | None = None) -> None:
    """Allow copying zero-based sample indices without serializing any raw inputs."""
    lines = [summary(result)]
    failed = result["task"]["wrong_samples"]
    if failed:
        lines.append(tr("错例（最多 20 条）    编号从 0 开始    真值 → 预测"))
        lines.extend(f"#{x['index']}     {x['label']} → {x['predicted']}" for x in failed)
    if sizes:
        lines.extend(["", resource_text(sizes)])
    window = tk.Toplevel(parent)
    window.title(tr("验收详情与错例"))
    text = tk.Text(window, width=76, height=24, padx=16, pady=14, wrap="word")
    bar = ttk.Scrollbar(window, command=text.yview)
    bar.pack(side="right", fill="y")
    text.configure(yscrollcommand=bar.set)
    text.insert("1.0", "\n".join(lines))
    text.configure(state="disabled")
    text.pack(fill="both", expand=True)


def edit_contract(app) -> None:
    """Preview the inferred shapes and validate optional declarations before export."""
    from model_converter.acceptance import contract

    app._require_model()
    usage = app.export_limits.get("usage", "once")
    spec = app.current.spec
    info = contract(spec, usage)
    win = tk.Toplevel(app.root, padx=18, pady=14)
    win.title(tr("输入输出约定"))
    win.transient(app.root)
    ttk.Label(win, text=f"float32  {info['input_shape']} → {info['output_shape']}   ·   {info['state_reset']}").pack(anchor="w")
    help_text = tr("填写 JSON 或打开 io.json。仅记录调用方约定，不会转换输入。留空项请删除。")
    ttk.Label(win, text=help_text, wraplength=500).pack(anchor="w", pady=8)
    ttk.Label(win, text='{"layout":"NCHW", "channels":["gray"], "mean":[0], "std":[255]}').pack(anchor="w")
    editor = tk.Text(win, width=64, height=12, wrap="word", undo=True)
    editor.insert("1.0", json.dumps(app.io_contract or {}, ensure_ascii=False, indent=2))
    editor.pack(fill="both", expand=True, pady=8)

    def load() -> None:
        path = filedialog.askopenfilename(parent=win, filetypes=[("JSON", "*.json")])
        if path:
            data = contract(spec, usage, path)
            editor.delete("1.0", "end")
            editor.insert("1.0", json.dumps({k: data[k] for k in data["user_fields"]}, ensure_ascii=False, indent=2))

    def apply() -> None:
        try:
            raw = json.loads(editor.get("1.0", "end"))
        except RecursionError as exc:
            raise ValueError(tr("请输入 JSON 对象。")) from exc
        if not isinstance(raw, dict):
            raise ValueError(tr("请输入 JSON 对象。"))
        contract(spec, usage, raw)
        app.io_contract = raw
        app.status.set(tr("已记录调用约定，导出时将再次检查。"))
        win.destroy()

    ttk.Button(win, text=tr("打开 JSON…"), command=lambda: app._guard(load)).pack(side="left")
    ttk.Button(win, text=tr("应用约定"), command=lambda: app._guard(apply)).pack(side="right")
    win.grab_set()


def demo(app, name: str) -> None:
    """Show the answer before starting an optional background C export."""
    if name == "image":
        preview = tr("4×4 灰度图，像素除以 255。第二行全亮，其余为零。横条得分 1，竖条 0.25。交换高宽会把横条变成竖条。")
    else:
        preview = tr("8 次采样，前四次 0%，后四次 100%，输入除以 100。上升得分 1，下降 0。反转时间顺序会颠倒结果。")
    gcc = shutil.which("gcc")
    mode = (tr("检测到 GCC。将用 4 条样本分别运行 FP32 和 INT8，最大绝对误差限值 0.01，要求全部分类正确。")
            if gcc else tr("未检测到 GCC。仅导出并预览预期结果。将本机 GCC 的 bin 目录加入 PATH，重启后再验证。"))
    title = tr("离线示例")
    if not messagebox.askokcancel(title, preview + "\n\n" + mode + "\n\n" +
                                  tr("继续选择保存位置。"), parent=app.root):
        return
    folder = filedialog.askdirectory(parent=app.root, title=title)
    if not folder:
        return
    root = Path(folder) / f"ai4c_{name}_{datetime.now():%Y%m%d_%H%M%S_%f}"

    def work() -> dict:
        from model_converter.demos import build

        return build(name, root)

    def done(report: dict) -> None:
        result = (tr("FP32 和 INT8 均已在本机验证。") if report["status"] == "host_verified"
                  else tr("仅预览预期结果。本机尚未执行 C。"))
        app.status.set(result)
        app.append_log(result + " " + str(root))
        if messagebox.askyesno(title, result + "\n" + summary(report["acceptance"]) + "\n\n" +
                               str(root) + "\n\n" + tr("现在打开示例模型？"), parent=app.root):
            app.model_path.set(str(root / "model.pth"))
            app.import_model(demo_root=root)

    app._start(title, work, done)
