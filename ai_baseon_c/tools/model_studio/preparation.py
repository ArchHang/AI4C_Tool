"""Collect an explicit training factory and prepare its checkpoint outside the Tk process."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


@dataclass(frozen=True)
class Preparation:
    source: Path
    factory: str
    output: Path
    project: Path | None = None
    shape: tuple | None = None
    example: Path | None = None


@contextmanager
def prepared_checkpoint(request):
    """Publish a new file exclusively after the caller successfully imports the staged graph."""
    from model_converter.schema import ConversionError
    target = request.output.absolute()
    if target.exists() or target.is_symlink():
        raise ConversionError(f"请选择新的输出文件名，目标已经存在：{target}")
    if not target.parent.is_dir():
        raise ConversionError(f"输出目录不存在：{target.parent}")
    tool = Path(__file__).resolve().parents[1] / "prepare_graph.py"
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".studio-graph-") as directory:
        staged = Path(directory) / "graph.pth"
        frozen = getattr(sys, "frozen", False)
        command = [sys.executable, "--prepare-graph"] if frozen else [sys.executable, "-B", str(tool)]
        args = [*command, str(request.source), "--factory", request.factory, "--output", str(staged)]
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
            if result.returncode:
                if worker_log.exists():
                    with worker_log.open("rb") as worker:
                        worker.seek(max(0, worker_log.stat().st_size - 6000))
                        detail = worker.read()
                else:
                    log.seek(max(0, log.tell() - 6000))
                    detail = log.read()
                detail = detail.decode("utf-8", errors="replace").strip()
                raise ConversionError(f"计算图准备失败（退出码 {result.returncode}）\n{detail}")
        yield staged
        # Both operations fail if another writer published the chosen name meanwhile.
        if os.name == "nt":
            staged.rename(target)
        else:
            os.link(staged, target)


class PreparationDialog:
    """Edit paths and an explicit module:factory before starting the worker."""
    def __init__(self, parent, source, submit, previous=None):
        self.window = win = tk.Toplevel(parent)
        win.title("从训练权重准备计算图")
        if parent.winfo_viewable():
            win.transient(parent)
        win.resizable(True, False)
        body = ttk.Frame(win, padding=16)
        body.pack(expand=True, fill="both")
        body.columnconfigure(1, weight=1)
        ttk.Label(body, text="在独立的 Python 进程中，运行你指定的训练模块和无参构造函数，"
                  "匹配权重并用样例检查前向输出。请选择你信任的训练代码。",
                  wraplength=545, justify="left").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.source = tk.StringVar(win, source)
        self.factory = tk.StringVar(win)
        self.project = tk.StringVar(win)
        self.shape = tk.StringVar(win)
        self.example = tk.StringVar(win)
        self.mode = tk.StringVar(win, "shape")
        initial = Path(source)
        suggested = initial.with_name(initial.stem + "_graph.pth") if source and initial.name else ""
        self.output = tk.StringVar(win, str(suggested))
        if previous is not None:
            self.factory.set(previous.factory)
            self.project.set(str(previous.project or ""))
            self.output.set(str(previous.output))
            if previous.example is not None:
                self.mode.set("example")
                self.example.set(str(previous.example))
            else:
                self.shape.set(" ".join(map(str, previous.shape)))

        def field(row, label, variable, pick=None):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=5)
            entry = ttk.Entry(body, textvariable=variable, width=42)
            entry.grid(row=row, column=1, sticky="ew")
            if pick:
                def browse():
                    selected = pick()
                    if selected:
                        variable.set(selected)
                button = ttk.Button(body, text="选择…", command=browse)
                button.grid(row=row, column=2, padx=(6, 0))
                return entry, button
            return entry, None

        field(1, "PyTorch 权重", self.source, lambda: filedialog.askopenfilename(
            parent=win, filetypes=[("PyTorch 检查点", "*.pth *.pt"), ("所有文件", "*.*")]))
        field(2, "训练工程目录（可选）", self.project, lambda: filedialog.askdirectory(parent=win))
        factory_entry, _ = field(3, "构造函数", self.factory)
        ttk.Label(body, text="例如 my_training.models:build_model", foreground="#52696b").grid(
            row=4, column=1, sticky="w")
        options = ttk.Frame(body)
        options.grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 2))
        for code, label in (("shape", "按固定形状生成全零样例"), ("example", "使用真实 float32 .npy 样例")):
            ttk.Radiobutton(options, text=label, value=code, variable=self.mode).pack(side="left")
        shape_entry, _ = field(6, "输入形状（含 batch）", self.shape)
        ttk.Label(body, text="例如 RGB 图像填 1 3 16 24", foreground="#52696b").grid(row=7, column=1, sticky="w")
        example_entry, example_button = field(8, "预处理后的样例", self.example,
            lambda: filedialog.askopenfilename(parent=win, filetypes=[("NumPy 张量", "*.npy")]))
        field(9, "保存为新图文件", self.output, lambda: filedialog.asksaveasfilename(
            parent=win, defaultextension=".pth", filetypes=[("图检查点", "*.pth")]))

        def mode_changed(*_):
            by_shape = self.mode.get() == "shape"
            shape_entry.configure(state="normal" if by_shape else "disabled")
            for widget in (example_entry, example_button):
                widget.configure(state="disabled" if by_shape else "normal")
        self.mode.trace_add("write", mode_changed)
        mode_changed()
        buttons = ttk.Frame(body)
        buttons.grid(row=10, column=0, columnspan=3, sticky="e", pady=(9, 0))
        ttk.Button(buttons, text="取消", command=win.destroy).pack(side="left")

        def start():
            try:
                request = self.request()
            except ValueError as exc:
                messagebox.showerror("请检查计算图设置", str(exc), parent=win)
                return
            win.destroy()
            submit(request)
        self.start_button = ttk.Button(buttons, text="运行构造函数并打开新图", command=start, style="Accent.TButton")
        self.start_button.pack(side="left", padx=(8, 0))
        win.bind("<Escape>", lambda event: win.destroy())
        win.update_idletasks()
        if win.winfo_viewable():
            win.grab_set()
        factory_entry.focus_set()

    def request(self):
        def path(var):
            return Path(var.get().strip()).expanduser().absolute() if var.get().strip() else None
        source, target, project = path(self.source), path(self.output), path(self.project)
        if source is None or not source.is_file():
            raise ValueError("请选择现有的权重文件。")
        if target is None or not target.parent.is_dir() or target.exists() or target.is_symlink():
            raise ValueError("请选择现有目录下尚未使用的新图文件名。")
        if project is not None and not project.is_dir():
            raise ValueError("请选择包含训练模块的目录，或留空使用已安装的模块。")
        factory = self.factory.get().strip()
        module, _, attribute = factory.partition(":")
        if not attribute.isidentifier() or not all(s.isidentifier() for s in module.split(".")):
            raise ValueError("请填写可导入的 模块名:无参构造函数，例如 my_training.models:build_model。")
        if self.mode.get() == "example":
            example = path(self.example)
            if example is None or not example.is_file():
                raise ValueError("请选择一个预处理后的 float32 .npy 输入。")
            return Preparation(source, factory, target, project, example=example)
        try:
            shape = tuple(int(s) for s in self.shape.get().replace(",", " ").replace("，", " ").split())
        except ValueError:
            shape = ()
        if not 1 <= len(shape) <= 4 or any(n < 1 for n in shape):
            raise ValueError("输入形状需要 1 至 4 个正整数，用空格或逗号分隔。")
        return Preparation(source, factory, target, project, shape=shape)
