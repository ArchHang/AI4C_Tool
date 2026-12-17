"""Optional Arm object scheduling after exporting an INT8 graph."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


_GOALS = {
    "保留默认方案，生成测速文件": "default",
    "按预算生成测速文件，保留最小装载段方案": "trials",
    "减小目标文件装载段": "size",
    "减小最大单函数栈帧": "stack",
    "按设备实测周期选择": "measured",
}


def _receipt(report, destination):
    row = next(c for c in report["candidates"] if c["id"] == report["selected"])
    summary = [
        f"{report['compiler']}   ·   Cortex-{report['core'].upper()}   ·   {row['id']}",
        f"装载段 {row['load_bytes']:,} B    最大单函数栈帧 {row['max_frame_bytes']:,} B",
        "最终 Flash 和任务栈需要在链接和运行后确认。",
    ]
    if "measurement" in report:
        timing = report["measurement"]
        metric = next(m for m in timing["candidates"] if m["id"] == row["id"])
        summary.append(f"所给 {timing['samples']} 组计时的中位数为 {metric['median_cycles']:,} 周期。")
    elif (destination / "trials").is_dir():
        count = len(list((destination / "trials").glob("*.o")))
        summary.append(f"请分别测量 trials 中的 {count} 个目标文件，填写 timings.template.json。")
    summary.extend(("", "请将 model.o 和 model.h 接入工程，避免同时编译 model.c。", str(destination)))
    return "\n".join(summary)


class ScheduleDialog(tk.Toplevel):
    """Collect settings in Tk, then compile on the existing Studio worker."""

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.title("Arm 编译与调度")
        self.transient(app.root)
        self.resizable(True, False)
        panel = ttk.Frame(self, padding=18)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(1, weight=1)
        self.package = tk.StringVar(self, app.export_location.get())
        self.compiler = tk.StringVar(self, "arm-none-eabi-gcc")
        self.destination = tk.StringVar(self)
        self.core = tk.StringVar(self, "M4")
        self.goal = tk.StringVar(self, next(iter(_GOALS)))
        self.timings = tk.StringVar(self)
        self.mix_layers = tk.BooleanVar(self, False)
        self.load_limit = tk.StringVar(self)
        self.frame_limit = tk.StringVar(self)
        ttk.Label(panel, text="选择可信的 INT8 Q28 卷积部署包和 Arm GCC。仅适用硬浮点 ABI。"
                  ).grid(row=0, columnspan=3, sticky="w", pady=(0, 10))

        def field(index, label, variable, browse):
            ttk.Label(panel, text=label).grid(row=index, column=0, sticky="w")
            entry = ttk.Entry(panel, textvariable=variable, width=54)
            entry.grid(row=index, column=1, sticky="ew", padx=10, pady=5)
            button = ttk.Button(panel, text="浏览…", command=browse)
            button.grid(row=index, column=2)
            return entry, button

        field(1, "部署包目录", self.package, self._package)
        field(2, "编译器", self.compiler, lambda: self._file(self.compiler))
        for i, (label, variable, values) in enumerate((
            ("处理器", self.core, ("M4", "M7")), ("选择目标", self.goal, tuple(_GOALS)),
        ), 3):
            ttk.Label(panel, text=label).grid(row=i, column=0, sticky="w")
            menu = ttk.Combobox(panel, textvariable=variable, values=values, state="readonly")
            menu.grid(row=i, column=1, sticky="ew", padx=10, pady=5)
        self.evidence = field(5, "计时 JSON", self.timings, lambda: self._file(self.timings))
        self.hint = tk.StringVar(self)
        field(6, "新输出目录", self.destination, self._directory)
        limits = ttk.Frame(panel)
        limits.grid(row=7, columnspan=3, sticky="ew", pady=5)
        ttk.Label(limits, text="装载段上限 B").pack(side="left")
        ttk.Entry(limits, textvariable=self.load_limit, width=11).pack(side="left", padx=10)
        ttk.Label(limits, text="单函数栈帧上限 B").pack(side="left")
        ttk.Entry(limits, textvariable=self.frame_limit, width=9).pack(side="left", padx=10)
        ttk.Label(limits, text="留空表示不限").pack(side="left")
        ttk.Checkbutton(panel, variable=self.mix_layers,
                        text="比较逐层混合调度（最多额外编译 6 个候选）"
                        ).grid(row=8, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(panel, textvariable=self.hint).grid(row=9, columnspan=3, sticky="w", pady=8)
        actions = ttk.Frame(panel)
        actions.grid(row=10, columnspan=3, sticky="e", pady=(6, 0))
        ttk.Button(actions, text="取消", command=self.destroy).pack(side="left", padx=8)
        ttk.Button(actions, text="开始编译", style="Accent.TButton",
                   command=self.submit).pack(side="left")
        self.goal.trace_add("write", self._sync)
        self._sync()
        self.bind("<Escape>", lambda event: self.destroy())
        self.grab_set()

    def _sync(self, *_):
        mode = _GOALS[self.goal.get()]
        for item in self.evidence:
            item.configure(state="normal" if mode == "measured" else "disabled")
        hints = {"default": "默认方案超限时，请改选按预算生成测速文件。程序不会访问开发板。",
                 "trials": "只为符合上限的候选生成测速文件。请在实测选型时沿用相同上限。",
                 "measured": "使用相同编译器和部署包，按相同输入顺序测量所有符合上限的候选。"}
        self.hint.set(hints.get(mode, "仅比较编译结果。实际速度和任务栈仍需在设备上验证。"))

    def _file(self, variable):
        path = filedialog.askopenfilename(parent=self)
        if path:
            variable.set(path)

    def _package(self):
        path = filedialog.askdirectory(parent=self, mustexist=True)
        if path:
            self.package.set(path)

    def _directory(self):
        parent = filedialog.askdirectory(parent=self, title="选择父目录，将自动填写新子目录名")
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
            return messagebox.showerror("检查部署包", "请选择含 manifest.json 的部署包。", parent=self)
        if timing is not None and not timing.is_file():
            return messagebox.showerror("检查计时文件", "请选择已填写的计时 JSON。", parent=self)
        if not self.destination.get().strip() or destination.exists():
            return messagebox.showerror("检查输出目录", "请指定一个尚未创建的新目录。", parent=self)
        options = dict(compiler=self.compiler.get().strip(), core=self.core.get().lower(),
                       goal="size" if goal == "trials" else goal, timings=timing,
                       emit_trials=goal in ("default", "trials"))
        for field, variable in (("max_load_bytes", self.load_limit),
                                ("max_frame_bytes", self.frame_limit)):
            value = variable.get().strip()
            if not value:
                continue
            if (not value.isascii() or not value.isdecimal() or len(value) > 10
                    or not 0 < int(value) <= 0xffffffff):
                return messagebox.showerror("检查资源上限", "请填写正整数字节数或留空。", parent=self)
            options[field] = int(value)
        if self.mix_layers.get():
            options["mix_layers"] = True
        app = self.app

        def compile_package():
            from model_converter.compiler_schedule import schedule

            return schedule(package, destination, **options)

        def complete(report):
            app.status.set("Arm 编译完成 · " + report["selected"])
            message = _receipt(report, destination)
            app.append_log(message)
            messagebox.showinfo("Arm 编译完成", message, parent=app.root)

        self.destroy()
        app._start("编译并核对 Arm 候选", compile_package, complete)
