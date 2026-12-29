"""Optional Arm object scheduling after exporting an INT8 graph."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .bindings import bind_arm_compiler, WriteTraces
from .i18n import labels, tr


_GOALS = labels({
    "自动推荐并生成测速文件": "auto",
    "保留默认方案，生成测速文件": "default",
    "按预算生成测速文件，保留最小装载段方案": "trials",
    "减小目标文件装载段": "size",
    "减小最大单函数栈帧": "stack",
    "按设备实测周期选择": "measured",
})

_MEASURED_STEPS = labels({
    "1 · 生成待测内核和计时模板": "trials",
    "2 · 读取实测结果并选出内核": "measured",
})


def _receipt(report, destination):
    row = next(c for c in report["candidates"] if c["id"] == report["selected"])
    summary = [
        f"{report['compiler']}   ·   Cortex-{report['core'].upper()}   ·   {row['id']}",
        tr("装载段 {0:,} B    最大单函数栈帧 {1:,} B", row['load_bytes'], row['max_frame_bytes']),
        tr("最终 Flash 和任务栈需要在链接和运行后确认。"),
    ]
    if "compiled_dispatch" in report:
        dispatch = report["compiled_dispatch"]
        backend = {"neon": "NEON", "arm_dsp": "DSP", "c": "C99"}[dispatch["backend"]]
        summary.append(tr("编译后端 {0}。各算子的可用路径见 schedule.json。", backend))
    if row.get("layer_overrides") and "measurement" in report:
        count = len({item["index"] for item in row["layer_overrides"]})
        summary.append(tr("所选方案含 {0} 个逐层调度点。可在 schedule.json 查看各层和编译开关。", count))
    if "measurement" in report:
        timing = report["measurement"]
        metric = next(m for m in timing["candidates"] if m["id"] == row["id"])
        if "mean_ms" in metric:
            summary.append(tr("两次装载，共 {0} 组帧内中位数，平均 {1:.4f} ms。实际栈水位 {2:,} B。",
                              timing["samples"], metric["mean_ms"], metric["stack_bytes"]))
            if timing["reference"] != "default":
                summary.append(tr("默认内核不满足预算，已选择符合限制的最快候选。"))
            elif timing["reference"] == row["id"]:
                summary.append(tr("没有其他合格候选能稳定胜出，保留参照方案。"))
            else:
                baseline = next(m for m in timing["candidates"] if m["id"] == "default")
                reduction = 100 * (1 - metric["mean_ms"] / baseline["mean_ms"])
                summary.append(tr("相对默认内核，平均耗时减少 {0:.2f}%。请换一批输入复核。", reduction))
        else:
            summary.append(tr("所给 {0} 组计时的中位数为 {1:,} 周期。", timing['samples'], metric['median_cycles']))
    elif report.get("prediction", {}).get("status") == "predicted":
        summary.append(tr("已按同类网络的历史表现推荐，实际速度请用设备验证。"))
    if "measurement" not in report and (destination / "trials").is_dir():
        count = len(list((destination / "trials").glob("*.o")))
        summary.append(tr("请分别测量 trials 中的 {0} 个目标文件，填写 timings.template.json。", count))
    if report.get("comparison") == "whole_graph_v1" and "measurement" not in report:
        summary.append(tr("此时尚未按速度选型。完成设备测试后，请用第二步读取计时文件。"))
    else:
        summary.append(tr("请将 model.o 和 model.h 接入工程，避免同时编译 model.c。"))
    summary.extend(("", str(destination)))
    return "\n".join(summary)


class ScheduleDialog(tk.Toplevel):
    """Collect settings in Tk, then compile on the existing Studio worker."""

    def __init__(self, app, *, measured=False):
        super().__init__(app.root)
        self.app = app
        self.compare_kernels = measured
        self.goals = _MEASURED_STEPS if measured else _GOALS
        self.title(tr("实测优化 · Arm") if measured else tr("Arm 编译与调度"))
        self.transient(app.root)
        self.resizable(True, False)
        panel = ttk.Frame(self, padding=18)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(1, weight=1)
        self.package = tk.StringVar(self, app.export_location.get())
        self.compiler = tk.StringVar(self, "arm-none-eabi-gcc")
        self.destination = tk.StringVar(self)
        self.core = tk.StringVar(self, "" if measured else "M4")
        cores = bind_arm_compiler(self, self.core, self.compiler)
        self.goal = tk.StringVar(self, next(iter(self.goals)))
        self.timings = tk.StringVar(self)
        self.mix_layers = tk.BooleanVar(self, measured)
        self.load_limit = tk.StringVar(self)
        self.frame_limit = tk.StringVar(self)
        intro = (tr("选择以自动适配导出的动态 INT8 图和目标 GCC。此处不会连接或烧录设备。")
                 if measured else tr("选择可信的 INT8 整数重定标部署包和对应的 Arm GCC。"))
        ttk.Label(panel, text=intro, wraplength=550).grid(
            row=0, columnspan=3, sticky="w", pady=(0, 10))

        def field(index, label, variable, browse):
            ttk.Label(panel, text=label).grid(row=index, column=0, sticky="w")
            entry = ttk.Entry(panel, textvariable=variable, width=54)
            entry.grid(row=index, column=1, sticky="ew", padx=10, pady=5)
            button = ttk.Button(panel, text=tr("浏览…"), command=browse)
            button.grid(row=index, column=2)
            return entry, button

        field(1, tr("部署包目录"), self.package, self._package)
        field(2, tr("编译器"), self.compiler, lambda: self._file(self.compiler))
        for i, (label, variable, values) in enumerate((
            (tr("处理器"), self.core, cores), (tr("选择目标"), self.goal, tuple(self.goals)),
        ), 3):
            ttk.Label(panel, text=label).grid(row=i, column=0, sticky="w")
            menu = ttk.Combobox(panel, textvariable=variable, values=values, state="readonly")
            menu.grid(row=i, column=1, sticky="ew", padx=10, pady=5)
        self.evidence = field(5, tr("计时 JSON"), self.timings, lambda: self._file(self.timings))
        self.hint = tk.StringVar(self)
        field(6, tr("新输出目录"), self.destination, self._directory)
        limits = ttk.Frame(panel)
        limits.grid(row=7, columnspan=3, sticky="ew", pady=5)
        ttk.Label(limits, text=tr("装载段上限 B")).pack(side="left")
        ttk.Entry(limits, textvariable=self.load_limit, width=11).pack(side="left", padx=10)
        ttk.Label(limits, text=tr("单函数栈帧上限 B")).pack(side="left")
        ttk.Entry(limits, textvariable=self.frame_limit, width=9).pack(side="left", padx=10)
        ttk.Label(limits, text=tr("留空表示不限")).pack(side="left")
        ttk.Checkbutton(panel, variable=self.mix_layers,
                        text=tr("比较逐层混合调度（会增加编译时间）")
                        ).grid(row=8, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(panel, textvariable=self.hint, wraplength=550).grid(
            row=9, columnspan=3, sticky="w", pady=8)
        actions = ttk.Frame(panel)
        actions.grid(row=10, columnspan=3, sticky="e", pady=(6, 0))
        ttk.Button(actions, text=tr("取消"), command=self.destroy).pack(side="left", padx=8)
        ttk.Button(actions, text=tr("开始编译"), style="Accent.TButton",
                   command=self.submit).pack(side="left")
        WriteTraces(self).add(self.goal, self._sync)
        self._sync()
        self.bind("<Escape>", lambda event: self.destroy())
        self.grab_set()

    def _sync(self, *_):
        mode = self.goals[self.goal.get()]
        for item in self.evidence:
            item.configure(state="normal" if mode == "measured" else "disabled")
        if self.compare_kernels:
            self.hint.set(
                tr("逐个链接 trials 中的目标文件，保持同一输入、时钟和存储位置。按正序和逆序各装载一次，每帧计时三次。")
                if mode == "trials" else
                tr("选择填好的计时 JSON。部署包、核心、编译器、预算和逐层选项须与第一步一致。另选新目录。")
            )
            return
        hints = {"auto": tr("预算内优先参考已校准的全连接网络。证据不足时沿用可用的基准方案。"),
                 "default": tr("默认方案超限时，请改选按预算生成测速文件。程序不会访问开发板。"),
                 "trials": tr("只为符合上限的候选生成测速文件。请在实测选型时沿用相同上限。"),
                 "measured": tr("使用相同编译器和部署包，按相同输入顺序测量所有符合上限的候选。")}
        self.hint.set(hints.get(mode, tr("仅比较编译结果。实际速度和任务栈仍需在设备上验证。")))

    def _file(self, variable):
        path = filedialog.askopenfilename(parent=self)
        if path:
            variable.set(path)

    def _package(self):
        path = filedialog.askdirectory(parent=self, mustexist=True)
        if path:
            self.package.set(path)

    def _directory(self):
        parent = filedialog.askdirectory(parent=self, title=tr("选择父目录，将自动填写新子目录名"))
        if parent:
            name = "arm-" + self.core.get().lower() if self.core.get() else "arm"
            if self.compare_kernels:
                name += "-selected" if self.goals[self.goal.get()] == "measured" else "-trials"
            self.destination.set(str(Path(parent) / name))

    def submit(self):
        if self.app.busy:
            return
        package = Path(self.package.get().strip())
        goal = self.goals[self.goal.get()]
        if not self.core.get():
            return messagebox.showerror(tr("检查部署包"), tr("请选择实际用于测试的处理器。"), parent=self)
        timing = Path(self.timings.get().strip()) if goal == "measured" else None
        destination = Path(self.destination.get().strip())
        if not self.package.get().strip() or not (package / "manifest.json").is_file():
            return messagebox.showerror(tr("检查部署包"), tr("请选择含 manifest.json 的部署包。"), parent=self)
        if timing is not None and not timing.is_file():
            return messagebox.showerror(tr("检查计时文件"), tr("请选择已填写的计时 JSON。"), parent=self)
        if not self.destination.get().strip() or destination.exists():
            return messagebox.showerror(tr("检查输出目录"), tr("请指定一个尚未创建的新目录。"), parent=self)
        options = dict(compiler=self.compiler.get().strip(), core=self.core.get().lower(),
                       goal="size" if goal == "trials" else goal, timings=timing,
                       emit_trials=goal in ("auto", "default", "trials"))
        if self.compare_kernels:
            options["compare_kernels"] = True
            if goal == "trials" and not (self.load_limit.get().strip() or self.frame_limit.get().strip()):
                options["goal"] = "default"
        for field, variable in (("max_load_bytes", self.load_limit),
                                ("max_frame_bytes", self.frame_limit)):
            value = variable.get().strip()
            if not value:
                continue
            if (not value.isascii() or not value.isdecimal() or len(value) > 10
                    or not 0 < int(value) <= 0xffffffff):
                return messagebox.showerror(tr("检查资源上限"), tr("请填写正整数字节数或留空。"), parent=self)
            options[field] = int(value)
        if self.mix_layers.get():
            options["mix_layers"] = True
        app = self.app

        def compile_package():
            from model_converter.compiler_schedule import schedule

            return schedule(package, destination, **options)

        def complete(report):
            app.status.set(tr("Arm 编译完成 · ") + report["selected"])
            message = _receipt(report, destination)
            app.append_log(message)
            messagebox.showinfo(tr("Arm 编译完成"), message, parent=app.root)

        self.destroy()
        app._start(tr("编译并核对 Arm 候选"), compile_package, complete)
