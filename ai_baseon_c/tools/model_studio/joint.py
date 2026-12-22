"""One-budget deployment search for the current Model Studio graph."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .bindings import bind_arm_compiler, WriteTraces
from .i18n import tr
from . import presentation


def _compiler() -> str:
    """Suggest a compiler visibly. Only submit runs the selected program."""
    name = "arm-none-eabi-gcc"
    preferred = os.environ.get("ARM_NONE_EABI_GCC") or shutil.which(name)
    if preferred:
        return preferred
    if os.name == "nt":
        pattern = ("STM32CubeIDE_*/STM32CubeIDE/plugins/"
                   "*gnu-tools-for-stm32.*/tools/bin/arm-none-eabi-gcc.exe")
        for anchor in dict.fromkeys((Path(sys.executable).anchor, "C:/")):
            found = sorted((Path(anchor) / "ST").glob(pattern))
            if found:
                return str(found[-1])
    return name


def _receipt(study: dict, path: Path) -> str:
    result = next(c for c in study["candidates"] if c["id"] == study["selected"])
    layout = study["layouts"][result["layout"]]
    lines = [
        tr("{0} 种布局，{1} 个合格组合", len(study['layouts']), study['eligible_count']),
        tr(
            "RAM {0:,} B，含工作区 {1:,} B 和模型栈估算 {2:,} B",
            result['ram_bytes'], result['workspace_bytes'], result['model_stack_bytes']),
        tr("Flash 估算 {0:,} B，额外乘加 {1:,} 次", result['flash_bytes'], layout['extra_macs']),
    ]
    if "measurement" in study:
        winner = next(r for r in study["measurement"]["candidates"] if r["id"] == result["id"])
        lines.append(tr("实测选中 {0}，中位数 {1:,} 周期。", result['id'], winner['median_cycles']))
    else:
        if study.get("prediction", {}).get("status") == "predicted":
            lines.append(tr("已按同类网络的历史表现推荐，实际速度请用设备验证。"))
        lines.append(tr("暂用 {0}。请按各自的布局测速，再导入计时文件。", result['id']))
    lines.extend((tr("使用根目录的 model.o 和 model.h，链接后复核容量。"), str(path)))
    return "\n".join(lines)


class JointDialog(tk.Toplevel):
    """Collect two capacity limits without asking for a target address map."""

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.title(tr("联合规划 · 动态 INT8 整数重定标"))
        self.transient(app.root)
        self.resizable(True, False)
        panel = ttk.Frame(self, padding=18)
        panel.pack(expand=True, fill="both")
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text=tr("为卷积或全连接网络选择内存布局和内核"),
                  style="Title.TLabel").grid(row=0, columnspan=3, sticky="w")
        ttk.Label(panel, text=tr("请填写模型可用容量。预先扣除系统、外部库和中断用量。")
                  ).grid(row=1, columnspan=3, sticky="w", pady=(4, 12))

        def amount(key: str) -> str:
            value = app.export_limits.get(key + "_budget_bytes")
            return "" if value is None else str(value / 1024)

        self.ram = tk.StringVar(self, amount("ram"))
        self.flash = tk.StringVar(self, amount("flash"))
        self.core = tk.StringVar(self, "M4")
        self.stack = tk.StringVar(self)
        self.compiler = tk.StringVar(self, _compiler())
        self.timings = tk.StringVar(self)
        self.slack = tk.StringVar(self, "0")
        self.destination = tk.StringVar(self)
        sizes = ttk.Frame(panel)
        sizes.grid(row=2, columnspan=3, sticky="w", pady=(0, 8))
        for label, var in (("RAM  KiB", self.ram), ("Flash  KiB", self.flash)):
            ttk.Label(sizes, text=label).pack(side="left")
            ttk.Entry(sizes, textvariable=var, width=12).pack(
                side="left", padx=(8, 18))
        cores = bind_arm_compiler(self, self.core, self.compiler)
        ttk.Combobox(sizes, textvariable=self.core, values=cores,
                     state="readonly", width=6).pack(side="left")
        ttk.Label(panel, text=tr("RAM 已包含工作区、单帧输入输出、静态数据和模型栈。")
                  ).grid(row=3, columnspan=3, sticky="w", pady=(0, 10))

        def field(index, label, variable, browse=None):
            ttk.Label(panel, text=label).grid(row=index, column=0, sticky="w")
            ttk.Entry(panel, textvariable=variable, width=48).grid(
                row=index, column=1, sticky="ew", padx=10, pady=4)
            if browse:
                ttk.Button(panel, text=tr("浏览…"), command=browse).grid(
                    row=index, column=2)

        field(4, "Arm GCC", self.compiler, lambda: self._file(self.compiler))
        field(5, tr("栈上限 B（可选）"), self.stack)
        field(6, tr("计时 JSON（可选）"), self.timings, lambda: self._file(self.timings))
        field(7, tr("新输出目录"), self.destination, self._directory)
        policy = ttk.Frame(panel)
        policy.grid(row=8, columnspan=3, sticky="w", pady=10)
        ttk.Label(policy, text=tr("允许延迟增加 (%)")).pack(side="left")
        menu = ttk.Combobox(policy, textvariable=self.slack, values=tuple(range(6)), width=3)
        menu.pack(side="left", padx=8)
        ttk.Label(policy, text=tr("导入计时后可选。0 优先速度，1–5 在限制内节省 Flash。")
                  ).pack(side="left")

        def update(*_):
            menu.configure(state="readonly" if self.timings.get().strip() else "disabled")

        WriteTraces(self).add(self.timings, update)
        update()
        actions = ttk.Frame(panel)
        actions.grid(row=9, columnspan=3, sticky="e")
        ttk.Button(actions, text=tr("取消"), command=self.destroy).pack(side="left", padx=8)
        ttk.Button(actions, text=tr("开始规划"), style="Accent.TButton",
                   command=self.submit).pack(side="left")
        self.bind("<Escape>", lambda event: self.destroy())
        self.grab_set()

    def _file(self, variable):
        path = filedialog.askopenfilename(parent=self)
        if path:
            variable.set(path)

    def _directory(self):
        path = filedialog.askdirectory(parent=self, title=tr("选择父目录"))
        if path:
            name = "selected" if self.timings.get().strip() else "trials"
            self.destination.set(str(Path(path) / ("joint-" + name)))

    def submit(self):
        """Capture all Tk values before handing off to Studio's worker."""
        if not self.app.busy:
            try:
                self._start()
            except ValueError as exc:
                messagebox.showerror(tr("检查联合规划条件"), str(exc), parent=self)

    def _start(self):
        from model_converter import joint_schedule, DeploymentOptions

        app = self.app
        budgets = presentation.export_limits(
            self.flash.get(), self.ram.get(), "0", "0")
        stack = self.stack.get().strip()
        if stack and (not stack.isascii() or not stack.isdecimal()
                      or len(stack) > 10 or not 0 < int(stack) <= 0xffffffff):
            raise ValueError(tr("栈上限应为正整数字节数或留空。"))
        limits = joint_schedule.Limits(
            budgets["ram_budget_bytes"], budgets["flash_budget_bytes"],
            int(stack) if stack else None)
        destination = Path(self.destination.get().strip())
        if not self.destination.get().strip() or destination.exists():
            raise ValueError(tr("请选择尚未创建的输出目录。"))
        evidence = self.timings.get().strip()
        if evidence and not Path(evidence).is_file():
            raise ValueError(tr("请选择已填写的计时 JSON 或留空。"))
        current = app.current
        settings = app._report_options()
        options = DeploymentOptions(
            q28=True, weight_scaling=settings["weight_scaling"],
            prefix=app.prefix.get(), input_scale=float(app.scale.get()),
            input_zero_point=int(app.zero_point.get()),
            fp32_depthwise=settings.get("fp32_depthwise", False),
            depthwise_per_channel=settings.get("depthwise_per_channel"))
        compiler = self.compiler.get().strip()
        core = self.core.get().lower()
        slack = int(self.slack.get()) if evidence else 0

        def run():
            from .services import state_digest

            digest = state_digest(current) if current.changes else current.sha256
            return joint_schedule.schedule(
                current.spec, destination, checkpoint_sha256=digest,
                options=options, limits=limits, core=core, compiler=compiler,
                timings=Path(evidence) if evidence else None,
                emit_trials=not evidence, slack_pct=slack)

        def done(report):
            app.status.set(tr("联合规划完成 · ") + report["selected"])
            summary = _receipt(report, destination)
            app.append_log(summary)
            messagebox.showinfo(tr("联合规划完成"), summary, parent=app.root)

        self.destroy()
        app._start(tr("正在搜索布局并编译合格内核"), run, done)
