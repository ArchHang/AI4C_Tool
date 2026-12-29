"""Collect an explicit training factory and prepare its checkpoint outside the Tk process."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from math import prod
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .bindings import WriteTraces
from .i18n import tr
from .check_view import CheckView
from .factories import inspect_source


@dataclass(frozen=True)
class Preparation:
    source: Path
    factory: str
    output: Path
    project: Path | None = None
    shape: tuple | None = None
    example: Path | None = None
    code: Path | None = None
    hints: tuple[str, ...] = ()


@contextmanager
def prepared_checkpoint(request, *, report=None):
    """Publish a new file exclusively after the caller successfully imports the staged graph."""
    from model_converter.schema import ConversionError
    target = request.output.absolute()
    if target.exists() or target.is_symlink():
        raise ConversionError(tr("请选择新的输出文件名，目标已经存在：{0}", target))
    if not target.parent.is_dir():
        raise ConversionError(tr("输出目录不存在：{0}", target.parent))
    tool = Path(__file__).resolve().parents[1] / "prepare_graph.py"
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".studio-graph-") as directory:
        staged = Path(directory) / "graph.pth"
        frozen = getattr(sys, "frozen", False)
        command = [sys.executable, "--prepare-graph"] if frozen else [sys.executable, "-B", str(tool)]
        args = [*command, str(request.source), "--output", str(staged)]
        if request.factory == "@graph" and request.code is not None:
            args.extend(("--graph-json", str(request.code)))
        elif request.factory.startswith("@vision:"):
            args.extend(("--vision-model", request.factory.split(":", 1)[1]))
        else:
            args.extend(("--factory", request.factory))
        checks = Path(directory) / "checks.json"
        if report is not None:
            args.extend(("--compatibility-report", str(checks)))
        if request.code is not None and request.factory != "@graph":
            args.extend(("--factory-file", str(request.code)))
        if request.project is not None:
            args.extend(("--project-dir", str(request.project)))
        if request.example is not None:
            args.extend(("--example-input", str(request.example)))
        else:
            args.extend(("--input-shape", *map(str, request.shape)))
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        worker_log = Path(directory) / "worker.log"
        if frozen:
            env["_AI4C_FACTORY_LOG"] = str(worker_log)
        # Training code may print progress. Keep only the end of diagnostics in memory.
        with tempfile.TemporaryFile(dir=directory) as log:
            result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if report is not None and checks.is_file():
                report.update(json.loads(checks.read_text(encoding="utf-8")))
                if request.hints and "path_checks" not in report:
                    report["source_hints"] = list(request.hints)
            if result.returncode:
                if worker_log.exists():
                    with worker_log.open("rb") as worker:
                        worker.seek(max(0, worker_log.stat().st_size - 6000))
                        detail = worker.read()
                else:
                    log.seek(max(0, log.tell() - 6000))
                    detail = log.read()
                detail = detail.decode("utf-8", errors="replace").strip()
                if report and any(item["status"] == "failed" for item in report["checks"]):
                    failed = next(item for item in report["checks"] if item["status"] == "failed")
                    raise ConversionError(f"{report['title']}\n{report['action']}\n\n{failed['detail'][:360]}")
                raise ConversionError(tr("计算图准备失败（退出码 {0}）\n{1}", result.returncode, detail))
            if report is not None and not report.get("checks"):
                raise ConversionError(tr("训练进程未返回检查结果，请检查运行环境。"))
        yield staged
        # Both operations fail if another writer published the chosen name meanwhile.
        if os.name == "nt":
            staged.rename(target)
        else:
            os.link(staged, target)


class PreparationDialog:
    """Collect the original model entry point and one representative input."""

    def __init__(self, parent, source, submit, previous=None):
        self.window = win = tk.Toplevel(parent)
        win.title(tr("导入向导 · 用训练代码补充结构"))
        if parent.winfo_viewable():
            win.transient(parent)
        win.resizable(True, False)
        body = ttk.Frame(win, padding=(16, 12))
        body.pack(expand=True, fill="both")
        body.columnconfigure(1, weight=1)
        self.paths = {}

        self.source = tk.StringVar(win, source)
        self.project = tk.StringVar(win)
        self.factory = tk.StringVar(win)
        self.shape = tk.StringVar(win)
        self.example = tk.StringVar(win)
        self.mode = tk.StringVar(win, "shape")
        self.suggested = self._suggest_output(source)
        self.output = tk.StringVar(win, self.suggested)
        traces = WriteTraces(win)
        traces.add(self.source, self._source_changed)
        self.source_file = None
        self.source_info = None

        def heading(row, label):
            ttk.Label(body, text=label, font=("Microsoft YaHei UI", 11, "bold")).grid(
                row=row, column=0, columnspan=3, sticky="w", pady=(5, 4))

        def field(row, label, variable, pick=None):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12))
            entry = ttk.Entry(body, textvariable=variable, width=49)
            entry.grid(row=row, column=1, sticky="ew", pady=4)

            if pick is None:
                entry.grid_configure(columnspan=2)
                return
            self.paths[str(variable)] = entry

            def browse():
                choice = pick()
                if choice:
                    variable.set(choice)
                    self._show_filename(entry)

            button = ttk.Button(body, text=tr("浏览…"), command=browse, width=9)
            button.grid(row=row, column=2, padx=(8, 0))

        heading(0, tr("1   选择权重和原模型"))
        field(1, tr("模型权重"), self.source, lambda: filedialog.askopenfilename(
            parent=win, filetypes=[(tr("PyTorch 检查点"), "*.pth *.pt *.ckpt *.bin *.safetensors"), (tr("所有文件"), "*.*")]))
        choose = ttk.Frame(body)
        choose.grid(row=2, column=0, columnspan=3, sticky="ew", pady=4)
        ttk.Button(choose, text=tr("选择 .py 或 .json…"), command=self._browse_source).pack(side="left")
        self.code_label = ttk.Label(choose, text=tr("只读取源码，列出可能的无参入口。也可手动填写。"),
                                    foreground="#536782", wraplength=385)
        self.code_label.pack(side="left", padx=8)
        self.hint_button = ttk.Button(choose, command=self._show_hints)
        field(3, tr("导入根目录"), self.project, lambda: filedialog.askdirectory(parent=win))
        ttk.Label(body, text=tr("模型入口")).grid(row=4, column=0, sticky="w")
        from model_converter.graph_recipe import vision_names

        self.vision_entries = tuple("@vision:" + name for name in vision_names())
        self.factory_box = ttk.Combobox(body, textvariable=self.factory, values=self.vision_entries)
        self.factory_box.bind("<<ComboboxSelected>>", self._preset)
        self.factory_box.grid(row=4, column=1, columnspan=2, sticky="ew", pady=4)
        ttk.Label(body, text=tr("选择匹配的 @vision: 架构（输入 1 3 224 224），或填写训练入口，如 models:build_model。"),
                  foreground="#536782").grid(row=5, column=0, columnspan=3, sticky="w")
        heading(6, tr("2   提供一条与训练时格式相同的输入"))
        options = ttk.Frame(body)
        options.grid(row=7, column=0, columnspan=3, sticky="w", pady=(0, 4))
        for code, label in (("shape", tr("按形状生成全零输入")), ("example", tr("使用预处理好的 float32 样例"))):
            ttk.Radiobutton(options, text=label, value=code, variable=self.mode).pack(side="left", padx=(0, 14))
        field(8, tr("输入形状"), self.shape)
        shape_tip = ttk.Label(body, text=tr("含 batch，示例为图像 1 3 32 32，序列 1 16 8 或 16 1 8。"),
                              foreground="#536782")
        shape_tip.grid(row=9, column=0, columnspan=3, sticky="w")
        field(10, tr("输入样例"), self.example, lambda: filedialog.askopenfilename(
            parent=win, filetypes=[(tr("NumPy 张量"), "*.npy")]))
        example_tip = ttk.Label(body, text=tr("仅支持一个 .npy 张量，包含批次维度，batch 为 1。"),
                                foreground="#536782")
        example_tip.grid(row=11, column=0, columnspan=3, sticky="w")

        def mode_changed(*_):
            for row in (8, 9, 10, 11):
                for widget in self.input_rows[row]:
                    if (row < 10) == (self.mode.get() == "shape"):
                        widget.grid()
                    else:
                        widget.grid_remove()
        self.input_rows = {row: body.grid_slaves(row=row) for row in (8, 9, 10, 11)}
        traces.add(self.mode, mode_changed)
        mode_changed()

        heading(12, tr("3   检查并保存计算图"))
        field(13, tr("新图文件"), self.output, lambda: filedialog.asksaveasfilename(
            parent=win, defaultextension=".pth", filetypes=[(tr("图检查点"), "*.pth")]))
        ttk.Label(body, text=tr("仅在检查通过后创建新文件，不覆盖原权重。仅 Python 入口会运行训练代码，请确认来源可信。JSON 与内置结构只读取数据。"), wraplength=555, foreground="#945021",
                  justify="left").grid(row=14, column=0, columnspan=3, sticky="w", pady=4)
        buttons = ttk.Frame(body)
        buttons.grid(row=15, column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text=tr("取消"), command=win.destroy).pack(side="left")

        def start():
            try:
                request = self.request()
            except (OSError, ValueError) as exc:
                messagebox.showerror(tr("请检查导入设置"), str(exc), parent=win)
                return
            win.destroy()
            submit(request)

        self.start_button = ttk.Button(buttons, text=tr("信任并运行检查"), command=start, style="Accent.TButton")
        self.start_button.pack(side="left", padx=(8, 0))
        if previous is not None:
            if previous.code and previous.code.is_file():
                self.select_source(previous.code)
            self.factory.set(previous.factory)
            self.project.set(str(previous.project or ""))
            self.output.set(str(previous.output))
            if previous.example is not None:
                self.mode.set("example")
                self.example.set(str(previous.example))
            else:
                self.shape.set(" ".join(map(str, previous.shape)))
        win.bind("<Escape>", lambda event: win.destroy())
        win.update_idletasks()
        for entry in self.paths.values():
            self._show_filename(entry)
        if win.winfo_viewable():
            win.grab_set()
        self.factory_box.focus_set()

    @staticmethod
    def _show_filename(entry: ttk.Entry) -> None:
        # Tk may recompute horizontal scrolling from the cursor on first layout.
        entry.icursor("end")
        entry.xview_moveto(1)

    @staticmethod
    def _suggest_output(source: str) -> str:
        if not source or not Path(source).name:
            return ""
        initial = Path(source)
        return str(initial.with_name(initial.stem + "_graph.pth"))

    def _source_changed(self, *_):
        suggested = self._suggest_output(self.source.get().strip())
        if not self.output.get() or self.output.get() == self.suggested:
            self.output.set(suggested)
            self._show_filename(self.paths[str(self.output)])
        self.suggested = suggested

    def _preset(self, _event):
        if self.factory.get() in self.vision_entries:
            self.project.set("")
            self.shape.set("1 3 224 224")
            self.mode.set("shape")

    def _browse_source(self):
        file = filedialog.askopenfilename(parent=self.window, title=tr("选择原模型定义"),
                                          filetypes=[("Python / JSON", "*.py *.json"),
                                                     (tr("Python 源码"), "*.py"), ("JSON", "*.json")])
        if file:
            self.select_source(Path(file))

    def select_source(self, file: Path) -> None:
        """Offer candidates, requiring a choice when the file has multiple entries."""
        if file.suffix.lower() == ".json":
            from model_converter.graph_recipe import read_recipe
            from model_converter.graph_ir import _input_shape

            try:
                shape = _input_shape(read_recipe(file).get("input_shape"))
            except (OSError, ValueError, RuntimeError) as exc:
                messagebox.showerror(tr("请检查导入设置"), str(exc), parent=self.window)
                return
            self.source_file, self.source_info = file.resolve(), None
            self.project.set("")
            self.factory_box.configure(values=("@graph", *self.vision_entries))
            self.factory.set("@graph")
            self.shape.set(" ".join(map(str, shape)))
            self.mode.set("shape")
            self.hint_button.pack_forget()
            self.code_label.configure(text=file.name)
            return
        try:
            info = inspect_source(file)
        except (OSError, ValueError) as exc:
            self.source_file = self.source_info = None
            self.factory_box.configure(values=self.vision_entries)
            self.factory.set("")
            self.project.set("")
            self.hint_button.pack_forget()
            self.code_label.configure(text=tr("请重新选择源码，或手动填写模型入口。"))
            messagebox.showerror(tr("未能列出入口"), str(exc), parent=self.window)
            return
        self.source_file = file.resolve()
        self.source_info = info
        self.project.set(str(info.project))
        self._show_filename(self.paths[str(self.project)])
        self.factory_box.configure(values=info.candidates)
        count = len(info.candidates)
        self.factory.set(info.candidates[0] if count == 1 else "")
        hint = (tr("请手动填写入口") if not count else
                tr("请确认入口") if count == 1 else tr("有 {0} 个候选，请选择入口", count))
        self.code_label.configure(text=f"{file.name}  ·  {hint}")
        self.hint_button.configure(text=tr("源码检查 ({0} 条提示)", len(info.hints)) if info.hints else tr('源码检查…'))
        self.hint_button.pack(side="right")
        self.factory_box.focus_set()

    def _show_hints(self):
        window = tk.Toplevel(self.window)
        window.title(tr("源码检查 · ") + self.source_file.name)
        window.geometry("710x470")
        view = CheckView(window, None)
        view.pack(fill="both", expand=True)
        view.show(self.source_info.report(self.source_file.name))

        def close(*_):
            window.destroy()
            if self.window.winfo_viewable():
                self.window.grab_set()

        window.protocol("WM_DELETE_WINDOW", close)
        window.bind("<Escape>", close)
        if self.window.winfo_viewable():
            window.transient(self.window)
            window.grab_set()
        return view

    def request(self):
        def path(var):
            return Path(var.get().strip()).expanduser().absolute() if var.get().strip() else None
        source, target, project = path(self.source), path(self.output), path(self.project)
        if source is None or not source.is_file():
            raise ValueError(tr("请选择现有的权重文件。"))
        if target is None or not target.parent.is_dir() or target.exists() or target.is_symlink():
            raise ValueError(tr("请选择现有目录下尚未使用的新图文件名。"))
        if project is not None and not project.is_dir():
            raise ValueError(tr("请选择包含训练模块的目录，或留空使用已安装的模块。"))
        factory = self.factory.get().strip()
        module, _, attribute = factory.partition(":")
        code = None
        if factory == "@graph" and self.source_file and self.source_file.suffix.lower() == ".json":
            code = self.source_file
            project = None
        elif factory in self.vision_entries:
            project = None
        elif not attribute.isidentifier() or not all(s.isidentifier() for s in module.split(".")):
            raise ValueError(tr("请填写可导入的 模块名:无参构造函数，例如 my_training.models:build_model。"))
        elif self.source_info and module == self.source_info.module:
            code = self.source_file
        hints = self.source_info.hints if code else ()
        if self.mode.get() == "example":
            example = path(self.example)
            if example is None or not example.is_file():
                raise ValueError(tr("请选择一个预处理后的 float32 .npy 输入。"))
            return Preparation(source, factory, target, project, example=example, code=code, hints=hints)
        try:
            shape = tuple(int(s) for s in self.shape.get().replace(",", " ").replace("，", " ").split())
        except ValueError:
            shape = ()
        if not 1 <= len(shape) <= 4 or any(n < 1 for n in shape):
            raise ValueError(tr("输入形状需要 1 至 4 个正整数，用空格或逗号分隔。"))
        if shape[0] != 1 and not (len(shape) == 3 and shape[1] == 1):
            raise ValueError(tr("一次只接受一个样本。第一维应为 1，三维序列也可将第二维设为 1。"))
        if prod(shape) > (2**31 - 1) // 4:
            raise ValueError(tr("输入过大，超出 32 位浮点缓冲区的寻址范围。"))
        return Preparation(source, factory, target, project, shape=shape, code=code, hints=hints)
