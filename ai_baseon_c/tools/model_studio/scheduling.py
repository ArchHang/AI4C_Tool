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


def _receipt(report, destination):
    row = next(c for c in report["candidates"] if c["id"] == report["selected"])
    summary = [
        f"{report['compiler']}   ·   Cortex-{report['core'].upper()}   ·   {row['id']}",
        tr("装载段 {0:,} B    最大单函数栈帧 {1:,} B", row['load_bytes'], row['max_frame_bytes']),
        tr("最终 Flash 和任务栈需要在链接和运行后确认。"),
    ]
    if "measurement" in report:
        timing = report["measurement"]
        metric = next(m for m in timing["candidates"] if m["id"] == row["id"])
        summary.append(tr("所给 {0} 组计时的中位数为 {1:,} 周期。", timing['samples'], metric['median_cycles']))
    elif report.get("prediction", {}).get("status") == "predicted":
        summary.append(tr("已按同类网络的历史表现推荐，实际速度请用设备验证。"))
    if "measurement" not in report and (destination / "trials").is_dir():
        count = len(list((destination / "trials").glob("*.o")))
        summary.append(tr("请分别测量 trials 中的 {0} 个目标文件，填写 timings.template.json。", count))
    summary.extend(("", tr("请将 model.o 和 model.h 接入工程，避免同时编译 model.c。"), str(destination)))
    return "\n".join(summary)


class ScheduleDialog(tk.Toplevel):
    """Collect settings in Tk, then compile on the existing Studio worker."""

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.title(tr("Arm 编译与调度"))
        self.transient(app.root)
        self.resizable(True, False)
        panel = ttk.Frame(self, padding=18)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(1, weight=1)
        self.package = tk.StringVar(self, app.export_location.get())
        self.compiler = tk.StringVar(self, "arm-none-eabi-gcc")
        self.destination = tk.StringVar(self)
        self.core = tk.StringVar(self, "M4")
        cores = bind_arm_compiler(self, self.core, self.compiler)
        self.goal = tk.StringVar(self, next(iter(_GOALS)))
        self.timings = tk.StringVar(self)
        self.mix_layers = tk.BooleanVar(self, False)
        self.load_limit = tk.StringVar(self)
        self.frame_limit = tk.StringVar(self)
        ttk.Label(panel, text=tr("选择可信的 INT8 整数重定标部署包和对应的 Arm GCC。")
                  ).grid(row=0, columnspan=3, sticky="w", pady=(0, 10))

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
            (tr("处理器"), self.core, cores), (tr("选择目标"), self.goal, tuple(_GOALS)),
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
        ttk.Label(panel, textvariable=self.hint).grid(row=9, columnspan=3, sticky="w", pady=8)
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
        mode = _GOALS[self.goal.get()]
        for item in self.evidence:
            item.configure(state="normal" if mode == "measured" else "disabled")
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
            self.destination.set(str(Path(parent) / ("arm-" + self.core.get().lower())))

    def submit(self):
        if self.app.busy:
            return
        package = Path(self.package.get().strip())
        goal = _GOALS[self.goal.get()]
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
