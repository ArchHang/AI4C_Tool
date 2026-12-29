"""Tk desktop frontend. Workers never access Tk; the UI owns all session changes."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from heapq import nlargest
import json
import os
from pathlib import Path
import queue
import sys
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk
import traceback

from arm_profiles import ARM_CPUS, ARM_TARGETS, ArmTarget
from library_sources import RISCV_TARGETS, supports_arm_dsp
from . import i18n, review, workflow
from .bindings import WriteTraces
from .i18n import labels, tr
from .check_view import CheckView
from .help_ui import help_icon
from .inspection import failed_import, import_report
from .tables import ReportTables
from .preparation import PreparationDialog, prepared_checkpoint
from .presentation import (CACHE_POLICIES, DEPTHWISE_MODES, GRAPH_CANDIDATE_HINT, DEPLOYMENT_GOALS,
                           HELP, METHODS, METHOD_HINTS,
                           PRECISIONS, SCALINGS, change_description, deployment_budget, export_limits,
                           reduction, selection_summary, validation_view)


BACKGROUND = "#f2f5fa"
INK = "#16263f"
MUTED = "#536782"
ACCENT = "#225dcc"
SIDEBAR = "#172941"
DIVIDER = "#dce4ef"
TARGETS = {"自动选择后端 · 编译时适配": "auto", "通用 C · 标量内核": "portable"}
_ARM_NAMES = labels({"portable": "标量", "arm_dsp": "DSP", "neon": "NEON"})
TARGETS.update({ARM_TARGETS[cpu].label: cpu for cpu in ARM_CPUS})
TARGETS.update({f"RISC-V · {target.upper()}": target for target in RISCV_TARGETS})
TARGETS = labels(TARGETS)


def _float_label(profile: ArmTarget) -> str:
    if profile.abi == "project":
        return tr("沿用工程的 FPU 和 ABI")
    if profile.abi == "aapcs64":
        return "AArch64"
    if profile.abi == "soft":
        return tr("软浮点 · soft")
    kind = tr("单精度") if profile.precision == "single" else tr("单 / 双精度")
    return f"{kind} FPU · {profile.abi}"


def _integer_label(profile: ArmTarget) -> str:
    if profile.backend == "portable":
        unit = "DSP" if profile.cpu.startswith("cortex-m") else "NEON"
        return tr("标量 · 禁用 {0}", unit)
    return _ARM_NAMES[profile.backend] + tr(" 加速")


def number(value):
    if value is None:
        return tr("未知")
    return f"{value:,}" if isinstance(value, int) else f"{value:.4g}"


def size_text(value):
    if value is None:
        return tr("未知")
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:,.1f} {unit}" if unit != "B" else f"{value:,} B"
        value /= 1024


def shape_text(value):
    if value and isinstance(value[0], (list, tuple)):
        return " + ".join(shape_text(item) for item in value)
    return " × ".join(map(str, value)) if value else "—"


def _fp32_only_graph(spec):
    if spec is None or spec.architecture != "graph":
        return False
    from model_converter.schema import GRAPH_QUANTIZABLE_OPS
    return not any(node["op"] in GRAPH_QUANTIZABLE_OPS for node in spec.metadata["nodes"])


_RECURRENT_POLICIES = labels({
    "逐时间步动态量化": "dynamic",
    "混合精度反馈": "mixed",
    "固定量程 · 有界状态": "bounded",
})


def _sequence_nodes(spec):
    if spec is None or spec.architecture != "graph":
        return []
    from model_converter.recurrent_schedule import layers
    return layers(spec)


def _can_pair(spec):
    if spec is None:
        return False
    if spec.architecture in ("rnn", "lstm"):
        return True
    from model_converter.recurrent_schedule import can_pair
    return can_pair(spec)


def _static_graph(spec):
    """Only offer offline calibration for supported feed-forward graphs."""
    return (spec is not None and spec.architecture == "graph" and not _fp32_only_graph(spec)
            and not _sequence_nodes(spec))


def _depthwise_choices(spec, precision="int8"):
    """Only offer FP32 depthwise if the graph retains another quantized operator."""
    from model_converter.schema import can_keep_depthwise_fp32, depthwise_indices
    selected = depthwise_indices(spec)
    if not selected:
        return ()
    allow_fp32 = can_keep_depthwise_fp32(spec, selected, precision)
    return tuple(label for label, mode in DEPTHWISE_MODES.items() if mode != "fp32" or allow_fp32)


class ModelStudio:
    def __init__(self, root, *, language="zh", preferences: Path | None = None):
        i18n.set_language(language)
        self.language = tk.StringVar(root, language)
        self._locale = language
        self._preferences = preferences
        session = WriteTraces(root)
        self._wheel_bindings = []
        self._last_manifest = None
        self.root = root
        self.original = self.current = None
        self.analysis = self.baseline = None
        self.validation = None
        self.import_identity = None
        self.loaded_input_fields = None
        self.last_preparation = None
        self.busy = False
        self.closed = False
        self.events = queue.Queue()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-studio")
        self.controls = []
        self.help_tips = []
        self.log_events = []
        self.diagnostic_events = []
        self.show_diagnostics = tk.BooleanVar(root, False)
        self.show_activity = tk.BooleanVar(root, False)
        self.activity_title = tk.StringVar(root, tr("查看操作记录"))
        self.model_path = tk.StringVar(root)
        self.input_length = tk.StringVar(root)
        self.seq_length = tk.StringVar(root)
        self._dimension_path = None
        session.add(self.model_path, self._reset_dimensions_on_file_change)
        self.precision = tk.StringVar(root, "int8")
        self.depthwise_mode = tk.StringVar(root, "tensor")
        self._depthwise_active = False
        self.deployment_goal = tk.StringVar(root, "balanced")
        self.affine_bits = tk.StringVar(root, "standard")
        self.manual_bits = tk.StringVar(root, "28")
        self.scaling = tk.StringVar(root, "maxabs")
        self.cache_policy = tk.StringVar(root, "none")
        self.cache_budget = tk.StringVar(root)
        self.recurrent_block = tk.StringVar(root, "1")
        self.recurrent_policy = tk.StringVar(root, "dynamic")
        self.gate_mode = tk.StringVar(root, "auto")
        self.activation_policy = tk.StringVar(root, "dynamic")
        self.peak_policy = tk.StringVar(root, "full")
        self.runtime_target = tk.StringVar(root, "auto")
        self.calibration_method = tk.StringVar(root, "minmax")
        self.match_weights = tk.BooleanVar(root, False)
        self.projection_fusion = tk.BooleanVar(root, False)
        self.mixed_activations = tk.BooleanVar(root, False)
        self.algebra = tk.BooleanVar(root, False)
        self.joint_search = tk.BooleanVar(root, False)
        self.allow_static = tk.BooleanVar(root, False)
        self.sensitivity = tk.BooleanVar(root, False)
        self.protect_decisions = tk.BooleanVar(root, False)
        self.profile_candidates = tk.BooleanVar(root, False)
        self.device_profile = tk.StringVar(root)
        self.protected_classes = tk.StringVar(root)
        self.static_head_profile = tk.StringVar(root)
        self.export_location = tk.StringVar(root)
        self.ptq_data = tk.StringVar(root)
        self.ptq_samples = tk.StringVar(root, "256")
        self.prefix = tk.StringVar(root, "ai_model")
        self.scale = tk.StringVar(root, str(1 / 255))
        self.zero_point = tk.StringVar(root, "0")
        self.pruning = tk.StringVar(root, tr("分类头低秩分解 · SVD"))
        self.amount = tk.StringVar(root, "20")
        self.dataset = tk.StringVar(root)
        self.verify_c = tk.BooleanVar(root, value=False)
        self.verify_max_abs = tk.StringVar(root)
        self.verify_min_accuracy = tk.StringVar(root)
        self.io_contract = None
        self.loaded_project = None
        self.samples = tk.StringVar(root, "256")
        self.calibration = tk.StringVar(root)
        self.calibration_samples = tk.StringVar(root, "128")
        self.status = tk.StringVar(root, tr("就绪 · 导入模型开始分析"))
        self.quality = tk.StringVar(root, tr("质量尚未评估"))
        self.layer_query = tk.StringVar(root)
        self._painted_view = None
        self._row_items: dict[int, list[int]] = {}
        self.visible_layers = []
        self.selected_layer = None
        self.diagnostic_window = None
        self.budget_values = ("", "", "0", "0")
        self.export_limits = {}
        self._build()
        for variable in (self.model_path, self.input_length, self.seq_length):
            session.add(variable, self._sync_import_actions)
        for variable in (self.scale, self.zero_point, self.dataset, self.samples):
            session.add(variable, self._invalidate_validation)
        for variable in (self.runtime_target, self.precision, self.depthwise_mode, self.scaling,
                         self.cache_policy, self.cache_budget,
                         self.recurrent_block, self.activation_policy, self.calibration_method,
                         self.deployment_goal, self.affine_bits, self.manual_bits, self.recurrent_policy,
                         self.match_weights, self.joint_search, self.algebra, self.allow_static,
                         self.projection_fusion, self.mixed_activations, self.peak_policy,
                         self.sensitivity, self.gate_mode):
            session.add(variable, self._mark_estimate_pending)
        session.add(self.pruning, self._sync_method_options)
        session.add(self.amount, self._sync_method_options)
        session.add(self.activation_policy, self._sync_ptq_options)
        session.add(self.projection_fusion, self._sync_ptq_options)
        session.add(self.affine_bits, self._sync_fraction_field)
        session.add(self.calibration_method, self._sync_ptq_options)
        session.add(self.match_weights, self._sync_ptq_options)
        session.add(self.joint_search, self._sync_ptq_options)
        session.add(self.algebra, self._sync_ptq_options)
        session.add(self.sensitivity, self._sync_ptq_options)
        session.add(self.recurrent_policy, self._sync_ptq_options)
        for variable in (self.prefix, self.ptq_data, self.scale, self.zero_point, self.dataset):
            session.add(variable, self._refresh_deployment)
        for variable in (self.runtime_target, self.precision):
            session.add(variable, self._sync_graph_controls)
        session.add(self.depthwise_mode, self._sync_ptq_options)
        session.add(self.recurrent_block, self._sync_ptq_options)
        self.root.bind("<Control-o>", lambda event: self._open_checkpoint())
        self.root.bind("<Control-f>", self._find_layer)
        self.root.bind("<Control-e>", self._export_shortcut)
        self.root.bind("<Configure>", self._responsive_sidebar, add="+")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_id = None

    def _wheel(self, tag, callback):
        token = self.root.bind_class(tag, "<MouseWheel>", callback)
        self._wheel_bindings.append((tag, token))

    def _discard_view(self):
        """Detach callbacks belonging to widgets, keeping session variables."""
        self.report_tables.cancel()
        for tip in self.help_tips:
            tip.hide()
        self._view_traces.clear()
        for tag, token in self._wheel_bindings:
            self.root.unbind_class(tag, "<MouseWheel>")
            self.root.deletecommand(token)
        self._wheel_bindings.clear()
        self.controls.clear()
        self.help_tips.clear()
        self.root.configure(menu="")
        self.menu.destroy()
        self.outer.destroy()

    def change_language(self, value: str) -> None:
        """Change only the view. No checkpoint read, retracing or export."""
        if value not in i18n.LANGUAGES:
            raise ValueError(value)
        if value == self._locale:
            return
        if self.busy or self.closed:
            self.language.set(self._locale)
            return
        if any(isinstance(w, tk.Toplevel) and w.winfo_viewable()
               for w in self.root.winfo_children()):
            self.language.set(self._locale)
            self.status.set(tr("请先关闭子窗口，再切换语言。"))
            return

        step = self.current_step
        tab = self.tabs.index("current")
        expanded = [key for key, (_, body) in self.advanced_sections.items()
                    if body.winfo_manager()]
        method = METHODS.get(self.pruning.get(), self.pruning.get())
        query = self.tensor_query.get()
        selected = self.selected_layer
        report = self.check_view.report
        geometry = self.root.geometry()

        self._discard_view()
        i18n.set_language(value)
        self._locale = value
        self.language.set(value)
        i18n.refresh_notes(self.analysis)
        i18n.refresh_notes(report)
        self._painted_view = None
        self._build()
        self.root.geometry(geometry)
        self.pruning.set(next((k for k, v in METHODS.items() if v == method), method))
        self._sync_arm_options()
        self._sync_verification()
        self._sync_fraction_field()
        self._restore_view(report, step, tab, query, selected)
        for key in expanded:
            toggle, body = self.advanced_sections[key]
            if not body.winfo_manager():
                toggle.invoke()
        if self._preferences is not None:
            try:
                i18n.save_language(self._preferences, value)
            except OSError:
                self.status.set(tr("语言已切换，但未能保存偏好设置。"))

    def _restore_view(self, report, step, tab, query, selected):
        """Repaint cached results while leaving the deployment plan intact."""
        self.quality.set(tr("质量尚未评估"))
        if self.validation:
            self.quality.set(tr("已比较 {0} 个样本 · 仅此数据范围", self.validation["samples"]))
        elif self.current and self.current.changes:
            self.quality.set(tr("剪枝候选 · 质量待验证"))
        if self.analysis:
            self._render()
            self.tensor_query.set(query)
            if selected is not None and self.analysis["supported"]:
                self.show_layer(selected)
        elif report:
            self.workspace_heading.set(Path(self.model_path.get()).name)
            self.subtitle.configure(text=tr("请查看本次检查结果。"))
            self._show_workspace()
            self.check_view.show(report, retry=self.last_preparation is not None)
        self._select_step(step)
        if self.tabs.tab(tab, "state") == "normal":
            self.tabs.select(tab)
        if self._last_manifest is not None and self.export_location.get():
            self._show_receipt(self._last_manifest)
        if self.log_events:
            self._set_text(self.log, "\n".join(self.log_events))
            self._set_text(self.diagnostics, "\n\n".join(self.diagnostic_events)[-100000:])
            self.activity_title.set(tr("查看操作记录（最近 {0} 条）", len(self.log_events)))
        else:
            self.activity_title.set(tr("查看操作记录"))
        self._toggle_activity()
        self._toggle_diagnostics()
        self.status.set(tr("语言已切换"))

    def _build(self):
        from ai4c_version import VERSION
        self.root.title(tr("Model Studio · 模型分析与 C 部署") + "   " + VERSION)
        menu = self.menu = tk.Menu(self.root)
        files_menu = tk.Menu(menu, tearoff=False)
        files_menu.add_command(label=tr("打开模型…"), accelerator="Ctrl+O", command=self._open_checkpoint)
        files_menu.add_command(label=tr("导出 C 模型…"), accelerator="Ctrl+E", command=self._export_shortcut)
        menu.add_cascade(label=tr("文件"), menu=files_menu)
        tools_menu = tk.Menu(menu, tearoff=False)
        tools_menu.add_command(label=tr("从训练权重准备计算图…"), command=self.open_preparation)
        tools_menu.add_command(label=tr("查找算子"), accelerator="Ctrl+F", command=self._find_layer)
        tools_menu.add_command(label=tr("检查部署预算…"), command=lambda: self._guard(self._open_budget))
        tools_menu.add_command(label=tr("RAM 与 Flash 联合规划…"), command=lambda: self._guard(self._open_joint))
        tools_menu.add_command(label=tr("Arm 编译与调度…"), command=lambda: self._guard(self._open_schedule))
        tools_menu.add_command(label=tr("操作记录与诊断…"), command=self._open_diagnostics)
        workflow.attach(self, files_menu, tools_menu)
        menu.add_cascade(label=tr("工具"), menu=tools_menu)
        self.language_menu = tk.Menu(menu, tearoff=False)
        for code, name in i18n.LANGUAGES.items():
            self.language_menu.add_radiobutton(
                label=name, value=code, variable=self.language,
                command=lambda key=code: self.change_language(key))
        menu.add_cascade(label=tr("语言 / Language"), menu=self.language_menu)
        self.root.configure(menu=menu)
        width = min(1260, max(880, self.root.winfo_screenwidth() - 60))
        height = min(800, max(600, self.root.winfo_screenheight() - 95))
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(880, 600)
        self.root.configure(background=BACKGROUND)
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
            font.nametofont(name).configure(family="Microsoft YaHei UI", size=10)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=BACKGROUND)
        style.configure("TLabel", background=BACKGROUND, foreground=INK)
        style.configure("TButton", padding=(10, 6), background="white", foreground=INK,
                        bordercolor=DIVIDER, lightcolor="white", darkcolor="white", relief="flat")
        style.map("TButton", background=[("disabled", "#e6ebf1"), ("active", "#e9f1ff")],
                  foreground=[("disabled", "#75869c")], bordercolor=[("active", "#85aaff")])
        style.configure("Accent.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT,
                        lightcolor=ACCENT, darkcolor=ACCENT, font=("Microsoft YaHei UI", 10, "bold"))
        style.map("Accent.TButton", background=[("disabled", "#7085a5"), ("active", "#1648a7")],
                  foreground=[("disabled", "#e1eaf8")])
        style.configure("Side.TButton", background="#253d5e", foreground="white", bordercolor="#425878",
                        lightcolor="#253d5e", darkcolor="#253d5e")
        style.map("Side.TButton", background=[("disabled", SIDEBAR), ("active", "#314c73")])
        for kind in ("TEntry", "TCombobox"):
            style.configure(kind, padding=(7, 5), bordercolor=DIVIDER, lightcolor="white",
                            darkcolor="white", foreground=INK, fieldbackground="white")
            style.map(kind, bordercolor=[("focus", ACCENT)], fieldbackground=[("readonly", "white")])
        style.configure("Side.TCheckbutton", foreground="white", background=SIDEBAR, padding=(0, 5))
        style.map("Side.TCheckbutton", foreground=[("disabled", "#b7c9da")],
                  background=[("active", SIDEBAR), ("disabled", SIDEBAR)])
        style.configure("Treeview", rowheight=31, background="white", fieldbackground="white", foreground=INK,
                        borderwidth=0)
        style.configure("Treeview.Heading", background="#eaf0f7", foreground=INK,
                        font=("Microsoft YaHei UI", 10, "bold"), padding=7, relief="flat")
        style.map("Treeview", background=[("selected", "#dfeaff")], foreground=[("selected", INK)])
        style.configure("TNotebook", background=BACKGROUND, borderwidth=0, bordercolor=DIVIDER,
                        darkcolor=DIVIDER, lightcolor=DIVIDER)
        style.configure("Vertical.TScrollbar", arrowsize=10, background="#ccdaee", bordercolor="white",
                        lightcolor="#ccdaee", darkcolor="#ccdaee", troughcolor="#f1f5fb", arrowcolor=MUTED)
        style.map("Vertical.TScrollbar", background=[("active", "#a8bddb")])
        style.configure("TNotebook.Tab", padding=(16, 7), font=("Microsoft YaHei UI", 10, "bold"),
                        bordercolor=DIVIDER, darkcolor=DIVIDER, lightcolor=DIVIDER)
        style.map("TNotebook.Tab", padding=[("selected", (16, 7))],
                  background=[("selected", "white"), ("!selected", "#e5ebf3")],
                  foreground=[("selected", ACCENT), ("!selected", "#586b83")])
        outer = self.outer = ttk.Frame(self.root)
        self._view_traces = WriteTraces(outer)
        outer.pack(fill="both", expand=True)
        self._build_sidebar(outer)

        main = self.workspace = ttk.Frame(outer, padding=(18, 12))
        main.pack(side="left", fill="both", expand=True)
        head = ttk.Frame(main)
        head.pack(fill="x")
        self.workspace_heading = tk.StringVar(self.root, tr("模型工作台"))
        ttk.Label(head, textvariable=self.workspace_heading, font=("Microsoft YaHei UI", 16, "bold")).pack(side="left")
        self.quality_tag = ttk.Label(head, textvariable=self.quality, foreground=ACCENT,
                                     wraplength=260, justify="right")
        self.subtitle = ttk.Label(main, text=tr("导入模型，查看结构和资源，再比较优化候选。"), wraplength=950)
        self.subtitle.configure(foreground=MUTED)
        self.subtitle.pack(fill="x", pady=(3, 10))
        cards = self.metric_cards = ttk.Frame(main)
        self.card_values = {}
        self.card_titles = {}
        self.metric_font = font.Font(root=self.root, family="Segoe UI", size=16, weight="bold")
        for index, (key, title) in enumerate((
            ("total_parameters", tr("模型参数")),
            ("macs", tr("乘加运算量 (MAC)")),
            ("deployed_parameter_bytes", tr("参数存储量")),
            ("workspace_bytes_lower_bound", tr("工作区下限")),
        )):
            cards.columnconfigure(index, weight=1, uniform="metrics")
            card = tk.Frame(cards, bg="white", highlightbackground=DIVIDER, highlightcolor=DIVIDER, highlightthickness=1,
                            padx=11, pady=7)
            card.grid(row=0, column=index, sticky="nsew", padx=(0, 8 if index < 3 else 0))
            header = tk.Frame(card, bg="white")
            header.pack(fill="x")
            label = tk.StringVar(self.root, title)
            self.card_titles[key] = (label, title)
            tk.Label(header, textvariable=label, bg="white", fg=MUTED, anchor="w").pack(side="left")
            if index == 3:
                self._help(header, self._metric_help)
            value = tk.StringVar(self.root, "—")
            self.card_values[key] = value
            tk.Label(card, textvariable=value, bg="white", fg=INK, font=self.metric_font, anchor="w").pack(fill="x")
        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill="both", expand=True)
        graph_tab, layers_tab, tensors_tab, compare_tab, verify_tab, deploy_tab = [ttk.Frame(self.tabs) for _ in range(6)]
        for tab, title in zip((graph_tab, layers_tab, tensors_tab, compare_tab, verify_tab, deploy_tab),
                              (tr("模型结构"), tr("逐层分析"), tr("张量参数"), tr("优化对比"), tr("验证结果"), tr("部署预览"))):
            self.tabs.add(tab, text=title)
        self.graph_tab, self.verify_tab, self.compare_tab = graph_tab, verify_tab, compare_tab
        self.step_tabs = {"import": (graph_tab, layers_tab, tensors_tab),
                          "optimize": (compare_tab, verify_tab), "export": (deploy_tab,)}
        self._build_inventory()
        self.check_view = CheckView(self.tabs, self.open_preparation)
        self.tabs.add(self.check_view, text=tr("兼容性报告"))
        self.deploy_tab = deploy_tab
        self._build_deployment_preview(deploy_tab)
        compare_tab = self._scroll_body(compare_tab)
        verify_tab = self._scroll_body(verify_tab)
        split = ttk.Panedwindow(graph_tab, orient="horizontal")
        split.pack(fill="both", expand=True)
        flow, inspector = tk.Frame(split, bg="white"), tk.Frame(split, bg="white")
        split.add(flow, weight=3)
        split.add(inspector, weight=2)
        self._build_layer_search(flow)
        self.graph = tk.Canvas(flow, bg="white", highlightthickness=0, width=300, takefocus=True)
        self.graph_scroll = ttk.Scrollbar(flow, orient="vertical", command=self.graph.yview)
        self.graph.configure(yscrollcommand=self._scroll_graph, yscrollincrement=24)
        self.graph.pack(side="left", fill="both", expand=True)
        self.inspector_title = tk.StringVar(self.root, tr("模型概览"))
        inspector_header = tk.Frame(inspector, bg="white", padx=13, pady=8)
        inspector_header.pack(fill="x")
        self.overview_button = ttk.Button(inspector_header, text=tr("返回概览"), command=self._show_overview)
        tk.Label(inspector_header, textvariable=self.inspector_title, fg=INK, bg="white",
                 font=("Microsoft YaHei UI", 11, "bold")).pack(side="left")
        ttk.Separator(inspector).pack(fill="x")
        self.details = self._text(inspector, width=20, wrap="word" if self._locale == "en" else "char")
        details_scroll = ttk.Scrollbar(inspector, orient="vertical", command=self.details.yview)
        self.details.configure(yscrollcommand=lambda first, last:
                               self._scrollbar(self.details, details_scroll, first, last))
        self.details.pack(fill="both", expand=True)
        self.graph.bind("<Configure>", lambda _: self._draw_graph() if self.analysis else None)
        self.graph.bind("<Button-1>", self._select_graph_row)
        self.graph.bind("<Up>", lambda _: self._move_graph_selection(-1))
        self.graph.bind("<Down>", lambda _: self._move_graph_selection(1))
        self.graph.bind("<MouseWheel>", lambda event: self.graph.yview_scroll(int(-event.delta / 120), "units"))
        self._build_welcome(outer)
        self.layers = self._tree(layers_tab, (
            ("name", tr("层"), 130), ("op", tr("算子"), 150), ("input", tr("输入"), 125),
            ("output", tr("输出"), 125), ("params", tr("参数"), 90), ("macs", "MAC", 110),
            ("share", tr("MAC 占比"), 85), ("weights", tr("常量大小"), 110)))
        self.layers.bind("<<TreeviewSelect>>", self.select_layer)
        self.layer_details = self._text(layers_tab, height=5)
        self.layer_details.pack(fill="x", pady=7)
        self._build_tensor_search(tensors_tab)
        self.tensors = self._tree(tensors_tab, (
            ("name", tr("张量"), 220), ("shape", tr("维度"), 140), ("dtype", tr("类型"), 110),
            ("elements", tr("元素"), 90), ("bytes", tr("字节"), 100), ("zeros", tr("零值比例"), 85),
            ("min", tr("最小"), 100), ("max", tr("最大"), 100)))
        self.tensor_details = self._text(tensors_tab, height=6)
        self.tensor_details.pack(fill="x", pady=7)
        self.tensors.bind("<<TreeviewSelect>>", self.select_tensor)
        self.report_tables = ReportTables(
            self.tabs,
            (self.inventory_tab, self.groups, "groups", self._group_values),
            (layers_tab, self.layers, "layers", self._layer_values),
            (tensors_tab, self.tensors, "tensors", self._tensor_values),
        )
        self.compare_headline = tk.StringVar(self.root, tr("尚未生成优化候选"))
        comparison_head = ttk.Frame(compare_tab, padding=(10, 9))
        comparison_head.pack(fill="x")
        ttk.Label(comparison_head, textvariable=self.compare_headline,
                  font=("Microsoft YaHei UI", 12, "bold")).pack(side="left")
        button = ttk.Button(comparison_head, text=tr("验证当前候选 →"), command=lambda: self.tabs.select(self.verify_tab))
        button.pack(side="right")
        self.controls.append((button, "normal"))
        benefits = ttk.Frame(compare_tab, padding=(10, 0))
        benefits.pack(fill="x")
        self.benefit_values = {}
        self.benefit_labels = {}
        for index, (key, title) in enumerate((("deployed_parameter_bytes", tr("常量大小变化")),
                                             ("macs", tr("乘加运算量变化")),
                                             ("workspace_bytes_lower_bound", tr("工作区下限变化")))):
            benefits.columnconfigure(index, weight=1, uniform="benefits")
            card = tk.Frame(benefits, bg="#e8f3f3", padx=11, pady=8)
            card.grid(row=0, column=index, sticky="nsew", padx=(0, 7 if index < 2 else 0))
            tk.Label(card, text=title, bg="#e8f3f3", fg="#617c88", font=("Microsoft YaHei UI", 9)).pack(anchor="w")
            variable = tk.StringVar(self.root, "—")
            self.benefit_values[key] = variable
            label = tk.Label(card, textvariable=variable, bg="#e8f3f3", fg=ACCENT,
                             font=("Microsoft YaHei UI", 15, "bold"))
            label.pack(anchor="w", pady=(4, 0))
            self.benefit_labels[key] = label
        self.compare_quality = tk.StringVar(self.root, tr("质量尚未验证"))
        self.compare_quality_label = ttk.Label(compare_tab, textvariable=self.compare_quality,
                                               wraplength=850, padding=(12, 9))
        self.compare_quality_label.pack(fill="x")
        self.compare_table = self._tree(compare_tab, (
            ("metric", tr("资源指标"), 140), ("original", tr("导入基线"), 140),
            ("candidate", tr("当前候选"), 140), ("change", tr("变化"), 160)), height=4, expand=False)
        for column in self.compare_table["columns"]:
            self.compare_table.column(column, stretch=True)
        note = ttk.Frame(compare_tab, padding=(10, 6))
        note.pack(fill="x")
        self.deployment_note = tk.StringVar(self.root, tr("以上为资源估算。请在目标设备上核对实际耗时、Flash 和 RAM 占用。"))
        estimate = ttk.Label(note, textvariable=self.deployment_note, foreground="#65778c", wraplength=790)
        estimate.pack(side="left")
        note.bind("<Configure>", lambda event: estimate.configure(wraplength=max(220, event.width - 58)))
        self._help(note, HELP["metrics"])
        self.compare = self._text(compare_tab, height=3)
        self.compare.pack(fill="both", expand=True, padx=10, pady=(0, 9))
        ttk.Label(verify_tab, text=tr("独立数据验证"), font=("Microsoft YaHei UI", 13, "bold"),
                  padding=(10, 12)).pack(anchor="w")
        data = ttk.Frame(verify_tab, padding=10)
        data.pack(fill="x")
        ttk.Label(data, text=tr("验证数据 (.npy / .npz / manifest.csv)")).grid(
            row=0, column=0, columnspan=2, sticky="w")
        entry = ttk.Entry(data, textvariable=self.dataset)
        entry.grid(row=1, column=0, sticky="ew", padx=(0, 8))
        self.controls.append((entry, "normal"))
        data.columnconfigure(0, weight=1)
        button = ttk.Button(data, text=tr("选择…"), command=self.choose_dataset)
        button.grid(row=1, column=1)
        self.controls.append((button, "normal"))
        ttk.Label(data, text=tr("最多样本")).grid(row=0, column=2, padx=12)
        entry = ttk.Entry(data, textvariable=self.samples, width=8)
        entry.grid(row=1, column=2, padx=12)
        self.controls.append((entry, "normal"))
        button = self.evaluate_button = ttk.Button(data, text=tr("运行 FP32 对比"), command=self.evaluate, style="Accent.TButton")
        button.grid(row=1, column=3)
        self.controls.append((button, "normal"))
        check = ttk.Checkbutton(
            data, variable=self.verify_c,
            text=tr("导出前用本机 GCC 验证生成的 C，使用上方文件的全部样本（可选）"),
        )
        check.grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.controls.append((check, "normal"))
        self.verdict = tk.StringVar(self.root)
        self.verdict_label = ttk.Label(verify_tab, textvariable=self.verdict,
                                      font=("Microsoft YaHei UI", 12, "bold"), padding=10, wraplength=900)
        self.verdict_label.pack(fill="x")
        quality_cards = ttk.Frame(verify_tab, padding=(10, 0))
        quality_cards.pack(fill="x")
        self.validation_values = {}
        metrics = (("reference", tr("原始准确率")), ("candidate", tr("候选准确率")),
                   ("delta", tr("准确率变化")), ("agreement", tr("预测一致率")))
        for column, (key, title) in enumerate(metrics):
            quality_cards.columnconfigure(column, weight=1, uniform="validation")
            item = tk.Frame(quality_cards, bg="white", padx=10, pady=10)
            item.grid(row=0, column=column, sticky="nsew", padx=(0, 6))
            caption = tk.Label(item, text=title, bg="white", fg="#65778c", justify="left")
            caption.pack(anchor="w")
            variable = tk.StringVar(self.root, "—")
            self.validation_values[key] = variable
            value = tk.Label(item, textvariable=variable, bg="white", fg=INK,
                             justify="left", font=self.metric_font)
            value.pack(anchor="w", pady=(7, 0))
            for label in (caption, value):
                item.bind("<Configure>", lambda event, cell=label:
                          cell.configure(wraplength=max(76, event.width - 24)), add="+")
        self.validation_scope = tk.StringVar(self.root)
        self.validation_errors = tk.StringVar(self.root)
        scope = ttk.Label(verify_tab, textvariable=self.validation_scope, padding=(10, 8), wraplength=900)
        scope.pack(fill="x")
        errors = ttk.Label(verify_tab, textvariable=self.validation_errors, padding=(10, 0),
                           foreground="#65778c", wraplength=900)
        errors.pack(fill="x")

        def wrap_validation(event):
            for label in (self.verdict_label, scope, errors):
                label.configure(wraplength=max(220, event.width - 32))

        verify_tab.bind("<Configure>", wrap_validation)
        history_head = ttk.Frame(verify_tab, padding=(10, 3))
        history_head.pack(fill="x")
        ttk.Checkbutton(history_head, textvariable=self.activity_title, variable=self.show_activity,
                        command=self._toggle_activity).pack(side="left")
        ttk.Checkbutton(history_head, text=tr("展开技术诊断"), variable=self.show_diagnostics,
                        command=self._toggle_diagnostics).pack(side="right")
        self.activity_panel = ttk.Frame(verify_tab)
        self.log = self._text(self.activity_panel, height=4)
        self.log.pack(fill="x", padx=10, pady=(0, 5))
        self.diagnostics = self._text(self.activity_panel, height=7)
        self._render_validation()
        footer = ttk.Frame(main)
        footer.pack(side="bottom", fill="x", pady=(9, 0), before=self.tabs)
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=110)
        ttk.Label(footer, textvariable=self.status).pack(side="left")
        self._set_text(self.details, tr("导入由 save_graph_checkpoint 保存的模型，查看每个算子的输入、输出、权重和计算量。"))
        self._draw_empty(tr("导入模型开始分析"))
        # Tk does not bubble wheel events through parent frames. Give every
        # sidebar child a shared bindtag so entries/buttons also scroll it.
        wheel_tag = "StudioSidebarWheel"
        self._wheel(wheel_tag, self._scroll_sidebar)
        def tag_children(widget):
            widget.bindtags((wheel_tag,) + widget.bindtags())
            for child in widget.winfo_children():
                tag_children(child)
        tag_children(self.side_host)
        self._select_step("import")
        self._show_welcome()

    def _build_welcome(self, outer):
        self.welcome = tk.Frame(outer, bg=BACKGROUND)
        brand = tk.Frame(self.welcome, bg="white", padx=26, pady=12)
        brand.pack(fill="x")
        tk.Label(brand, text="AI4C", bg="white", fg=ACCENT,
                 font=("Segoe UI", 15, "bold")).pack(side="left")
        tk.Label(brand, text="Model Studio", bg="white", fg=INK,
                 font=("Segoe UI", 15, "bold")).pack(side="left", padx=7)
        tk.Frame(self.welcome, bg=DIVIDER, height=1).pack(fill="x")
        body = tk.Frame(self.welcome, bg=BACKGROUND)
        body.pack(fill="both", expand=True)
        form = tk.Frame(body, bg=BACKGROUND)
        form.place(relx=.5, rely=.45, anchor="center")
        tk.Label(form, text=tr("将 PyTorch 模型导出为 C"), bg=BACKGROUND, fg=INK,
                 font=("Microsoft YaHei UI", 22, "bold")).pack()
        tk.Label(form, text=tr("打开模型，查看内存用量，再导出可编译的 C 代码。"), bg=BACKGROUND,
                 fg=MUTED, font=("Microsoft YaHei UI", 11)).pack(pady=(6, 24))
        choices = tk.Frame(form, bg=BACKGROUND)
        choices.pack()
        for index, (title, detail, action, command) in enumerate((
            (tr("打开 PyTorch、ONNX 或 Safetensors"), tr("先自动识别模型结构。\n识别不了时，仍可查看权重。"), tr("选择模型文件…   Ctrl+O"),
             self._open_checkpoint),
            (tr("用训练代码补全结构"), tr("适用于只保存了权重的文件。\n需要模型构造函数和输入形状。"), tr("选择训练代码和权重…"),
             self.open_preparation),
        )):
            choices.columnconfigure(index, weight=1, uniform="choices")
            card = tk.Frame(choices, bg="white", highlightbackground=DIVIDER, highlightcolor=DIVIDER, highlightthickness=1,
                            padx=21, pady=20)
            card.grid(row=0, column=index, padx=7, sticky="nsew")
            tk.Label(card, text=title, bg="white", fg=INK,
                     font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
            tk.Label(card, text=detail, bg="white", fg=MUTED, justify="left",
                     wraplength=338, anchor="nw").pack(fill="x", pady=(7, 20))
            style = "Accent.TButton" if index == 0 else "Side.TButton"
            button = ttk.Button(card, text=action, style=style, command=command)
            button.pack(side="bottom", fill="x")
            self.controls.append((button, "normal"))
            if index == 0:
                self.welcome_open = button

        examples = tk.Frame(form, bg=BACKGROUND)
        examples.pack(pady=(18, 0))
        tk.Label(examples, text=tr("离线示例"), bg=BACKGROUND, fg=MUTED).pack(side="left", padx=8)
        for key, caption in (("image", tr("图像分类")), ("sensor", tr("传感器趋势"))):
            button = ttk.Button(examples, text=caption, command=lambda name=key: review.demo(self, name))
            button.pack(side="left", padx=4)
            self.controls.append((button, "normal"))

    def _show_welcome(self):
        self.side_host.pack_forget()
        self.workspace.pack_forget()
        self.welcome.pack(fill="both", expand=True)
        self.welcome_open.focus_set()

    def _show_workspace(self):
        if self.welcome.winfo_manager():
            self.welcome.pack_forget()
            self.side_host.pack(side="left", fill="y")
            self.workspace.pack(side="left", fill="both", expand=True)

    def _export_shortcut(self, event=None):
        if not self.busy and self.current and self.current.spec:
            self._select_step("export")
            self.export_c()
        return "break"

    def _responsive_sidebar(self, event):
        if event.widget is self.root:
            narrow = event.width < 1050
            width = 236 if narrow else 272
            if self._locale == "en":
                width += 34
            if int(self.side_host.cget("width")) != width:
                self.side_host.configure(width=width)
                self.brand_label.configure(font=("Segoe UI", 13 if narrow else 15, "bold"))
                self.metric_font.configure(size=13 if narrow else 16)
                self.workspace.configure(padding=(10, 9) if narrow else (18, 12))

    def _build_sidebar(self, outer):
        """Only the current step scrolls; its primary actions stay visible."""
        self.side_host = tk.Frame(outer, bg=SIDEBAR, width=306 if self._locale == "en" else 272)
        self.side_host.pack(side="left", fill="y")
        self.side_host.pack_propagate(False)
        brand = tk.Frame(self.side_host, bg=SIDEBAR, padx=18, pady=18)
        brand.pack(fill="x")
        self.brand_label = tk.Label(brand, text="AI4C / Model Studio", font=("Segoe UI", 16, "bold"),
                                    bg=SIDEBAR, fg="white", anchor="w")
        self.brand_label.pack(fill="x")
        navigation = tk.Frame(self.side_host, bg=SIDEBAR, padx=12)
        navigation.pack(fill="x", pady=(0, 12))
        self.step_buttons = {}
        for key, label in (("import", tr("导入与分析")), ("optimize", tr("压缩与验证")), ("export", tr("量化与导出"))):
            button = tk.Button(navigation, text=label, command=lambda step=key: self._select_step(step),
                               anchor="w", relief="flat", borderwidth=0, padx=14, pady=9,
                               bg=SIDEBAR, fg="#b7c9da", activebackground="#29435f", activeforeground="white",
                               font=("Microsoft YaHei UI", 10), cursor="hand2")
            button.pack(fill="x", pady=2)
            self.step_buttons[key] = button
            self.controls.append((button, "normal"))

        actions = tk.Frame(self.side_host, bg="#102139", padx=16, pady=12)
        actions.pack(side="bottom", fill="x")
        self.step_action_hint = tk.StringVar(self.root)
        hint = tk.Label(actions, textvariable=self.step_action_hint, bg="#102139", fg="#c2d4f6",
                        font=("Microsoft YaHei UI", 9), anchor="w", justify="left")
        hint.pack(fill="x", pady=(0, 5))
        actions.bind("<Configure>", lambda event: hint.configure(wraplength=max(100, event.width - 36)))
        # Tk registers one Tcl command per Python callback. Bind once, then switch
        # the Python targets as pages and import settings change.
        self.primary_action = self.import_model
        self.secondary_action = self.import_model
        self.side_primary = self._button(actions, tr("导入并分析"), lambda: self.primary_action(), accent=True)
        self.side_secondary = self._button(actions, tr("重新分析当前文件"), lambda: self.secondary_action())
        tk.Frame(self.side_host, bg="#304359", height=1).pack(side="bottom", fill="x")
        canvas_host = tk.Frame(self.side_host, bg=SIDEBAR)
        canvas_host.pack(fill="both", expand=True)
        self.side_canvas = tk.Canvas(canvas_host, bg=SIDEBAR, highlightthickness=0, width=285)
        side_scroll = ttk.Scrollbar(canvas_host, orient="vertical", command=self.side_canvas.yview)
        self.side_canvas.configure(yscrollcommand=lambda first, last:
                                   self._scrollbar(self.side_canvas, side_scroll, first, last))
        self.side_canvas.pack(side="left", fill="both", expand=True)
        side = tk.Frame(self.side_canvas, bg=SIDEBAR, padx=16, pady=4)
        self._mount_scroll_frame(self.side_canvas, side)
        self.side_pages = {key: tk.Frame(side, bg=SIDEBAR) for key in self.step_buttons}
        self.advanced_sections = {}
        source = self.side_pages["import"]
        self._button(source, tr("打开其他模型…"), self._open_checkpoint)
        source_path = self._foldout(source, "path", tr("模型路径"))
        path_entry = self._entry(source_path, self.model_path)
        path_entry.bind("<Return>", lambda event: self.import_model())
        import_options = self._foldout(source, "import", tr("补充权重文件的输入尺寸"))
        self.import_dimensions = import_options.master
        self._field(import_options, tr("一维 CNN 输入宽度（可选）"), self.input_length)
        self._field(import_options, tr("RNN / LSTM 序列长度（可选）"), self.seq_length)

        optimize = self.side_pages["optimize"]
        self.pruning_box = self._field(
            optimize, tr("压缩 / 剪枝方法"), self.pruning, tuple(METHODS), help_text=self._pruning_help)
        self.method_hint = tk.StringVar(self.root)
        method_label = tk.Label(optimize, textvariable=self.method_hint, bg=SIDEBAR, fg="#bacfe9", justify="left",
                                anchor="w", font=("Microsoft YaHei UI", 9))
        method_label.pack(fill="x", pady=(5, 9))
        optimize.bind("<Configure>", lambda e: method_label.configure(wraplength=max(100, e.width - 4)))
        self.calibration_anchor = self._field(optimize, tr("请求压缩比例 (%)"), self.amount, help_text=HELP["amount"])
        self.calibration_panel = tk.Frame(optimize, bg=SIDEBAR)
        self._field(self.calibration_panel, tr("独立校准输入"), self.calibration, help_text=HELP["calibration"])
        self._button(self.calibration_panel, tr("选择校准数据…"), self.choose_calibration)
        calibration_options = self._foldout(self.calibration_panel, "calibration", tr("校准与输入预处理"))
        self._field(calibration_options, tr("最多校准样本 (1～128)"), self.calibration_samples)
        self._input_fields(calibration_options)

        deploy = self.side_pages["export"]
        self._build_target_controls(deploy)
        self.precision_box = self._field(
            deploy, tr("导出精度"), self.precision, PRECISIONS,
            help_text=self._option_help("precision", self.precision))
        self.goal_host = tk.Frame(deploy, bg=SIDEBAR)
        self.goal_box = self._field(self.goal_host, tr("优化目标"), self.deployment_goal,
                                    DEPLOYMENT_GOALS, help_text=self._option_help("goal", self.deployment_goal))
        quantization = self._foldout(deploy, "quantization", tr("量化与校准"))
        self.quantization_host = quantization.master
        self.scaling_host = tk.Frame(quantization, bg=SIDEBAR)
        self.scaling_host.pack(fill="x")
        self.scaling_box = self._field(self.scaling_host, tr("权重步长估计"), self.scaling, SCALINGS,
                                      help_text=lambda: HELP[self.scaling.get()])
        self.projection_panel = tk.Frame(self.scaling_host, bg=SIDEBAR)
        self._help(self.projection_panel, tr(
            "尝试合并连续线性层、同源卷积分支，或将全局平均提前。"
            "只接受能节省计算或存储且不增加工作区的方案。INT8 预测可能改变，请用独立样本验证。"), sidebar=True)
        projection = ttk.Checkbutton(
            self.projection_panel, variable=self.projection_fusion,
            style="Side.TCheckbutton", text=tr("允许融合线性子图（无需样本）"))
        projection.pack(side="left", fill="x")
        self.controls.append((projection, "normal"))
        self.silu_panel = tk.Frame(self.scaling_host, bg=SIDEBAR)
        self._help(self.silu_panel, tr(
            "无需训练样本。对部分 SiLU 激活临时使用 16 位，权重仍用 INT8。"
            "可减少小信号误差，也可能增加耗时。导出后请比较原模型和 C 的输出。"), sidebar=True)
        silu = ttk.Checkbutton(self.silu_panel, variable=self.mixed_activations,
                               style="Side.TCheckbutton", text=tr("提高 SiLU 精度（INT16）"))
        silu.pack(side="left", fill="x")
        self.controls.append((silu, "normal"))
        self.match_check = ttk.Checkbutton(self.scaling_host, variable=self.match_weights,
                                           style="Side.TCheckbutton", text=tr("用训练样本优化量化"),
                                           command=self._suggest_joint_search)
        self.controls.append((self.match_check, "normal"))
        self.match_fields = tk.Frame(self.scaling_host, bg=SIDEBAR)
        self.joint_check = ttk.Checkbutton(
            self.match_fields, variable=self.joint_search,
            style="Side.TCheckbutton", text=tr("动态量化参数搜索"))
        self.joint_check.pack(fill="x", pady=3)
        self.controls.append((self.joint_check, "normal"))
        self.algebra_panel = tk.Frame(self.match_fields, bg=SIDEBAR)
        self._help(self.algebra_panel, tr("只尝试可合并的相邻运算。用校准样本比较导出 C 的误差、参数和工作区。有设备记录时按实测周期选择，否则只能预估计算量。请另用独立样本复核。"), sidebar=True)
        algebra = ttk.Checkbutton(
            self.algebra_panel, variable=self.algebra, style="Side.TCheckbutton",
            text=tr("自动合并线性层与卷积"))
        algebra.pack(side="left", fill="x")
        self.controls.append((algebra, "normal"))
        self.static_candidate = ttk.Checkbutton(
            self.match_fields, variable=self.allow_static,
            style="Side.TCheckbutton", text=tr("允许搜索静态激活量化方案"))
        self.controls.append((self.static_candidate, "normal"))
        self.sensitivity_check = ttk.Checkbutton(
            self.match_fields, variable=self.sensitivity, style="Side.TCheckbutton",
            text=tr("按矩阵评估混合精度"))
        self.controls.append((self.sensitivity_check, "normal"))
        decision = ttk.Checkbutton(
            self.match_fields, variable=self.protect_decisions,
            style="Side.TCheckbutton", text=tr("保持分类决策（需标签）"))
        self.decision_check = decision
        decision.pack(fill="x", pady=3)
        self.controls.append((decision, "normal"))
        self._field(self.match_fields, tr("训练数据（需 GCC）"), self.ptq_data,
                    help_text=HELP["match"])
        self._button(self.match_fields, tr("选择 .npy 或 .npz…"), self.choose_ptq_data)
        self._field(self.match_fields, tr("最多使用样本数（至少 16）"), self.ptq_samples)
        profile = self._foldout(self.match_fields, "device_profile", tr("使用目标设备实测数据"))
        self.profile_panel = profile.master
        collect = ttk.Checkbutton(
            profile, variable=self.profile_candidates, style="Side.TCheckbutton",
            text=tr("导出性能测试包"))
        collect.pack(fill="x", pady=3)
        self.controls.append((collect, "normal"))
        self._field(profile, tr("已测数据（可选）"), self.device_profile,
                    help_text=HELP["device"])
        self._button(profile, tr("选择实测 JSON…"), self.choose_device_profile)
        self.depthwise_host = tk.Frame(quantization, bg=SIDEBAR)
        self.depthwise_box = self._field(self.depthwise_host, tr("深度卷积激活精度"), self.depthwise_mode,
                                        DEPTHWISE_MODES, help_text=self._option_help("depthwise", self.depthwise_mode))
        self.cnn_options = tk.Frame(quantization, bg=SIDEBAR)
        self.ptq_anchor = self._field(
            self.cnn_options, tr("激活量化"), self.activation_policy,
            {tr("动态 · 逐样本"): "dynamic", tr("静态 · 校准数据"): "static"},
            help_text=self._option_help("activations", self.activation_policy))
        self.ptq_panel = tk.Frame(self.cnn_options, bg=SIDEBAR)
        self.method_box = self._field(self.ptq_panel, tr("校准方法"), self.calibration_method,
                    {tr("最小值与最大值 · MinMax"): "minmax", tr("输出重建 · 无需标签"): "reconstruct",
                     tr("L3 误差最小化"): "lp3",
                     tr("类别均衡校准 · 需标签"): "balanced"},
                    help_text=self._option_help("calibration_method", self.calibration_method))
        self.protection_panel = tk.Frame(self.ptq_panel, bg=SIDEBAR)
        self._field(self.protection_panel, tr("保护类别（可选，如 2,3）"), self.protected_classes)
        head_panel = self._foldout(self.protection_panel, "static_head", tr("使用已拟合的分类头"))
        self._field(head_panel, tr("分类头校准文件（可选）"), self.static_head_profile,
                    help_text=HELP["static_head_profile"])
        self._button(head_panel, tr("选择分类头 JSON…"), self.choose_static_head_profile)
        self._field(self.ptq_panel, tr("训练集或代表性校准子集"), self.ptq_data)
        self._button(self.ptq_panel, tr("选择量化校准文件…"), self.choose_ptq_data)
        self._field(self.ptq_panel, tr("最多使用样本数"), self.ptq_samples)
        kernel_options = self._foldout(deploy, "kernels", tr("内存与算子设置"))
        self.kernel_options_host = kernel_options.master
        self.coefficient_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self.peak_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self._field(self.peak_fields, tr("动态量程计算"), self.peak_policy,
                    {tr("全动态 · 逐帧统计"): "full", tr("上界证明 · 提前停止"): "certified",
                     tr("步长预测 · 失准重算"): "predict"},
                    help_text=self._option_help("peak", self.peak_policy))
        self.fraction_policy = self._field(
            self.coefficient_fields, tr("重定标小数精度"), self.affine_bits,
            {tr("自动 · 基于权重"): "standard", tr("手动 · 固定小数位数"): "manual",
             tr("倍率归一化"): "adaptive"},
            help_text=self._option_help("adaptive", self.affine_bits))
        self.fraction_field = tk.Frame(self.coefficient_fields, bg=SIDEBAR)
        self._field(self.fraction_field, tr("小数位数"), self.manual_bits,
                    tuple(str(i) for i in range(16, 49)))
        self.cache_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self.projection_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self.feedback_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self.feedback_box = self._field(
            self.feedback_fields, tr("循环投影与隐藏状态"), self.recurrent_policy,
            _RECURRENT_POLICIES, help_text=self._option_help("recurrent_policy", self.recurrent_policy))
        self.gate_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self._field(
            self.gate_fields, tr("循环门函数实现"), self.gate_mode,
            {tr("自动 · 按资源预算"): "auto", tr("整数查表"): "q20",
             tr("浮点计算"): "float"}, help_text=self._option_help("gates", self.gate_mode))
        self.cache_box = self._field(
            self.cache_fields, tr("卷积权重访问策略"), self.cache_policy, CACHE_POLICIES,
            help_text=self._option_help("cache", self.cache_policy))
        self.cache_budget_box = self._field(
            self.cache_fields, tr("权重缓存预算（字节，留空用默认值）"), self.cache_budget,
            help_text=HELP["cache_budget"])
        self.recurrent_box = self._field(self.projection_fields, tr("INT8 循环层的输入投影"), self.recurrent_block,
                    {tr("自动 · 按工作区预算"): "auto", tr("单步投影"): "1",
                     tr("双步投影"): "2"}, help_text=self._option_help("recurrent_block", self.recurrent_block))
        self.estimate_button = self._button(deploy, tr("更新资源估算"), self.reanalyze)
        self.limit_button = self._button(deploy, tr("检查部署预算…"), lambda: self._guard(self._open_budget))
        input_options = self._foldout(deploy, "export", tr("输入预处理与 C 接口"))
        self._input_fields(input_options)
        self._field(input_options, tr("C 符号前缀"), self.prefix)
        self._button(input_options, tr("输入输出约定"), lambda: self._guard(lambda: review.edit_contract(self)))
        verify = self._foldout(deploy, "verification", tr("导出前验证 C 代码"))
        self.verify_check = ttk.Checkbutton(verify, variable=self.verify_c, style="Side.TCheckbutton",
                                            text=tr("使用本机 GCC 运行验证"))
        self.verify_check.pack(fill="x")
        self.controls.append((self.verify_check, "normal"))
        self.verification_fields = tk.Frame(verify, bg=SIDEBAR)
        self._field(self.verification_fields, tr("独立验证数据"), self.dataset,
                    help_text=HELP["verify"])
        self._button(self.verification_fields, tr("选择验证文件…"), self.choose_dataset)
        self._field(self.verification_fields, tr("最大绝对误差上限（可选）"), self.verify_max_abs,
                    help_text=HELP["max_error"])
        self._field(self.verification_fields, tr("最低准确率（0 到 1，可选）"), self.verify_min_accuracy,
                    help_text=HELP["min_accuracy"])
        self._view_traces.add(self.verify_c, self._sync_verification)
        self._button(deploy, tr("保存分析 JSON / CSV…"), self.save_report)
        self._sync_method_options()

    def _sync_verification(self, *_):
        if self.verify_c.get():
            self.verification_fields.pack(fill="x")
        else:
            self.verification_fields.pack_forget()
        self._refresh_deployment()

    def _foldout(self, parent, key, title):
        host = tk.Frame(parent, bg=SIDEBAR)
        host.pack(fill="x", pady=(6, 2))
        content = tk.Frame(host, bg=SIDEBAR)
        toggle = tk.Button(host, text="▸  " + title, anchor="w", bg=SIDEBAR, fg="#c5dcff",
                           activebackground=SIDEBAR, activeforeground="white", relief="flat",
                           font=("Microsoft YaHei UI", 9), padx=0, pady=5, cursor="hand2")
        toggle.pack(fill="x")
        def change():
            if content.winfo_manager():
                content.pack_forget()
                toggle.configure(text="▸  " + title)
            else:
                content.pack(fill="x", pady=(2, 3))
                toggle.configure(text="▾  " + title)
        toggle.configure(command=change)
        self.controls.append((toggle, "normal"))
        self.advanced_sections[key] = (toggle, content)
        return content

    def _input_fields(self, parent):
        self._field(parent, tr("输入量化步长"), self.scale, help_text=HELP["input"])
        self._field(parent, tr("输入零点"), self.zero_point,
                    help_text=HELP["zero_point"])

    def _select_step(self, step):
        self.current_step = step
        for key, page in self.side_pages.items():
            page.pack_forget()
            self.step_buttons[key].configure(bg="#2c5187" if key == step else SIDEBAR,
                                             fg="white" if key == step else "#b7c9da")
        self.side_pages[step].pack(fill="x")
        self.side_secondary.pack(fill="x", pady=3)
        primary, secondary, hint = {
            "import": ((tr("量化与导出 →"), lambda: self._select_step("export")), (tr("重新分析当前文件"), self.import_model), ""),
            "optimize": ((tr("生成优化候选"), self.prune), (tr("恢复原始模型"), self.restore),
                         tr("保留导入基线，可随时恢复。")),
            "export": ((tr("导出 C 模型…"), self.export_c), (tr("另存候选 .pth…"), self.save_candidate),
                       tr("将自动建立独立的导出目录。")),
        }[step]
        self.primary_action, self.secondary_action = primary[1], secondary[1]
        self.side_primary.configure(text=primary[0])
        self.side_secondary.configure(text=secondary[0])
        self.step_action_hint.set(hint)
        self.side_canvas.yview_moveto(0)
        active = self.step_tabs[step]
        if step == "import":
            if self.analysis and not self.analysis["supported"]:
                active = (self.inventory_tab, active[2])
            if self.check_view.report:
                active = (*active, self.check_view) if self.analysis else (self.check_view,)
        for tab in self.tabs.tabs():
            self.tabs.tab(tab, state="normal" if any(tab == str(child) for child in active) else "hidden")
        self.tabs.select(active[0])
        self._sync_graph_controls()
        self._refresh_deployment()

    def _import_fields(self):
        return tuple(value.get().strip() for value in (self.model_path, self.input_length, self.seq_length))

    def _sync_import_actions(self, *args):
        if self.current_step != "import":
            return
        fields = self._import_fields()
        ready = self.current is not None and fields == self.loaded_input_fields
        if ready and ((self.current.spec and self.current.spec.architecture == "graph") or
                      (not self.current.spec and not self.analysis["compatibility"]["needs_dimensions"])):
            self.import_dimensions.pack_forget()
        else:
            self.import_dimensions.pack(fill="x", pady=(8, 5))
        if ready:
            if self.current.spec:
                text, command = tr("量化与导出 →"), lambda: self._select_step("export")
                hint = (tr("Ctrl+E 直接导出 C 模型") if self.current.spec.architecture == "graph"
                        else tr("可直接部署，或先进入「压缩与验证」。"))
            else:
                text, command = tr("保存权重清单…"), self.save_report
                hint = tr("JSON 含统计和检查结果，CSV 每行一个张量。")
            self.side_secondary.pack(fill="x", pady=3)
        elif fields[0]:
            text, command = tr("重新分析当前文件"), self.import_model
            hint = tr("输入设置已更改。") if self.current else tr("请检查文件或输入尺寸，再重新分析。")
            self.side_secondary.pack_forget()
        else:
            text, command, hint = tr("打开模型文件…"), self._open_checkpoint, ""
            self.side_secondary.pack_forget()
        self.primary_action = command
        self.side_primary.configure(text=text)
        self.step_action_hint.set(hint)

    @staticmethod
    def _mount_scroll_frame(canvas, body):
        """Let the viewport determine width and the content determine scroll height."""
        # Before a tab is mapped, Tk gives a canvas window its child's requested
        # width by default. Wrapped labels would then resize their own container.
        width = max(1, canvas.winfo_reqwidth())
        window = canvas.create_window(0, 0, window=body, anchor="nw", width=width)
        region = None

        def resize(event):
            nonlocal width
            if event.width != width and event.width > 1:
                width = event.width
                canvas.itemconfigure(window, width=width)

        def update_region(event):
            nonlocal region
            bounds = (0, 0, event.width, event.height)
            if bounds != region:
                region = bounds
                canvas.configure(scrollregion=bounds)

        canvas.bind("<Configure>", resize)
        body.bind("<Configure>", update_region)

    @staticmethod
    def _scrollbar(view, bar, first, last):
        """Keep the full page width when the contents fit without scrolling."""
        if float(first) <= 0 and float(last) >= 1:
            if bar.winfo_manager():
                bar.pack_forget()
        else:
            if not bar.winfo_manager():
                bar.pack(side="right", fill="y", before=view)
            bar.set(first, last)

    def _scroll_body(self, tab):
        canvas = tk.Canvas(tab, bg="white", highlightthickness=0, height=1)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        canvas.pack(fill="both", expand=True)
        canvas.configure(yscrollcommand=lambda first, last: self._scrollbar(canvas, scrollbar, first, last))
        body = tk.Frame(canvas, bg="white")
        self._mount_scroll_frame(canvas, body)
        tag = f"StudioPageWheel{tab.winfo_id()}"
        def wheel(event):
            if canvas.yview() != (0.0, 1.0):
                canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
                return "break"
        self._wheel(tag, wheel)
        def attach(widget):
            widget.bindtags((tag,) + widget.bindtags())
            for child in widget.winfo_children():
                attach(child)
        self.root.after_idle(lambda: attach(body) if body.winfo_exists() else None)
        return body

    def _build_deployment_preview(self, tab):
        panel = tk.Frame(self._scroll_body(tab), bg="white", padx=24, pady=16)
        panel.pack(fill="both", expand=True)
        self.export_receipt = tk.Frame(panel, bg="#e2f2eb", padx=14, pady=10)
        tk.Label(self.export_receipt, text=tr("最近一次导出"), bg="#e2f2eb", fg="#175843",
                 anchor="w", font=("Microsoft YaHei UI", 12, "bold")).pack(fill="x")
        self.export_summary = tk.StringVar(self.root)
        note = tk.Label(self.export_receipt, textvariable=self.export_summary, anchor="w", justify="left",
                        bg="#e2f2eb", fg=INK)
        note.pack(fill="x", pady=(2, 5))
        self.export_receipt.bind("<Configure>", lambda e: note.configure(wraplength=max(100, e.width - 32)))
        ttk.Entry(self.export_receipt, textvariable=self.export_location, state="readonly").pack(fill="x")
        buttons = tk.Frame(self.export_receipt, bg="#e2f2eb")
        buttons.pack(fill="x", pady=(8, 0))
        self.open_export = ttk.Button(buttons, text=tr("打开输出文件夹"), command=self._open_export_folder,
                                      style="Accent.TButton")
        self.open_export.pack(side="left")
        ttk.Button(buttons, text=tr("验收详情与错例"), command=lambda: review.details(
            self.root, self._last_manifest["acceptance"], self._last_manifest["resources"])
        ).pack(side="right")
        ttk.Button(buttons, text=tr("复制路径"), command=self._copy_export_path).pack(side="left", padx=(6, 0))
        self.export_heading = tk.Frame(panel, bg="white")
        self.export_heading.pack(fill="x", pady=(0, 6))
        tk.Label(self.export_heading, text=tr("部署设置"), bg="white", fg=INK,
                 font=("Microsoft YaHei UI", 13, "bold")).pack(side="left")
        self.preview_status = tk.Label(self.export_heading, padx=9, pady=3, font=("Microsoft YaHei UI", 9))
        self.preview_status.pack(side="right")
        self.deploy_values = {}
        for key, title in (("target", tr("目标平台")), ("precision", tr("计算精度")), ("kernel", tr("执行方式")),
                           ("check", tr("本机验证")), ("interface", tr("调用函数")), ("input", tr("输入格式")), ("files", tr("输出文件"))):
            if key == "interface":
                tk.Frame(panel, bg=DIVIDER, height=1).pack(fill="x", pady=(8, 10))
                tk.Label(panel, text=tr("接入 C 工程"), bg="white", fg=INK, anchor="w",
                         font=("Microsoft YaHei UI", 13, "bold")).pack(fill="x", pady=(0, 5))
            line = tk.Frame(panel, bg="white")
            line.pack(fill="x", pady=4)
            tk.Label(line, text=title, bg="white", fg=MUTED, width=10, anchor="w").pack(side="left", anchor="n")
            var = tk.StringVar(self.root)
            self.deploy_values[key] = var
            content = tk.Label(line, textvariable=var, anchor="w", bg="white", fg=INK, justify="left")
            content.pack(side="left", fill="x", expand=True)
            line.bind("<Configure>", lambda e, label=content: label.configure(wraplength=max(150, e.width - 112)))
        self.deploy_guidance = tk.StringVar(self.root)
        note = tk.Label(panel, textvariable=self.deploy_guidance, bg="#edf4ff", fg="#244f8e", justify="left",
                        padx=12, pady=9, anchor="w", wraplength=470)
        note.pack(fill="x", pady=(10, 4))
        panel.bind("<Configure>", lambda e: note.configure(wraplength=max(150, e.width - 84)))

    def _open_export_folder(self):
        def open_folder():
            value = self.export_location.get()
            if not value or not Path(value).is_dir():
                raise ValueError(tr("找不到导出目录，请检查文件夹是否已移动。"))
            path = str(Path(value).resolve())
            if os.name == "nt":
                os.startfile(path)
            else:
                import subprocess
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
        self._guard(open_folder)

    def _copy_export_path(self):
        path = self.export_location.get()
        if path:
            self.root.clipboard_clear()
            self.root.clipboard_append(path)
            self.status.set(tr("已复制导出目录"))

    def _build_target_controls(self, parent: tk.Widget) -> None:
        """Keep a single resolved target ID for preview, export and reload."""
        self.cpu_box = self._field(
            parent, tr("自动适配或指定处理器"), None,
            tuple(TARGETS), help_text=HELP["target"],
        )
        self.cpu_box.set(tr("自动选择后端 · 编译时适配"))
        self.cpu_box.bind("<<ComboboxSelected>>", self._choose_cpu)
        self.arm_options = tk.Frame(parent, bg=SIDEBAR)
        self.arm_integer = self._field(
            self.arm_options, tr("整数运算"), None, ("",), help_text=HELP["arm_integer"],
        )
        self.arm_float = self._field(
            self.arm_options, tr("浮点单元与调用约定"), None, ("",), help_text=HELP["arm_float"],
        )
        self.arm_integer.bind("<<ComboboxSelected>>", self._choose_arm_option)
        self.arm_float.bind("<<ComboboxSelected>>", self._choose_arm_option)
        self._button(parent, tr("实测优化 · Arm…"), lambda: self._open_schedule(measured=True))
        self._view_traces.add(self.runtime_target, self._sync_arm_options)

    def _choose_cpu(self, event: tk.Event) -> None:
        target = self.runtime_target.get()
        current = ARM_TARGETS[target].cpu if target in ARM_TARGETS else target
        chosen = TARGETS[self.cpu_box.get()]
        if chosen != current:
            # Select a schedule without guessing optional floating-point hardware.
            inherited = chosen + "-project"
            self.runtime_target.set(inherited if inherited in ARM_TARGETS else chosen)

    def _choose_arm_option(self, event: tk.Event) -> None:
        key = self.arm_choices[event.widget][event.widget.get()]
        self.runtime_target.set(key)

    def _sync_arm_options(self, *_args) -> None:
        """Only offer changes that preserve the other selector's value."""
        target = self.runtime_target.get()
        profile = ARM_TARGETS.get(target)
        cpu = profile.cpu if profile else target
        self.cpu_box.set(next((k for k, v in TARGETS.items() if v == cpu), cpu))
        if not profile:
            self.arm_options.pack_forget()
            return
        integer, floating = {}, {}
        for key, option in ARM_TARGETS.items():
            if option.cpu != cpu:
                continue
            if (option.precision, option.abi) == (profile.precision, profile.abi):
                integer.setdefault(_integer_label(option), key)
            if option.backend == profile.backend:
                floating.setdefault(_float_label(option), key)
        if len(integer) == len(floating) == 1:
            self.arm_options.pack_forget()
            return
        self.arm_choices = {self.arm_integer: integer, self.arm_float: floating}
        self.arm_integer.configure(values=tuple(integer))
        self.arm_float.configure(values=tuple(floating))
        self.arm_integer.set(_integer_label(profile))
        self.arm_float.set(_float_label(profile))
        self.arm_options.pack(fill="x", after=self.cpu_box)

    def _refresh_deployment(self, *args):
        display = lambda mapping, value: next((label for label, code in mapping.items() if code == value), value)
        target, precision = self.runtime_target.get(), self.precision.get()
        static = self.activation_policy.get() == "static" and precision != "fp32"
        arch = self.current.spec.architecture if self.current and self.current.spec else None
        cache = self.cache_policy.get()
        prefix = self.prefix.get()
        scale = self.scale.get().strip()
        if scale == str(1 / 255):
            scale = "1/255"
        byte_input = tr("{0}_run_int8 接收 uint8，步长 {1}，零点 {2}", prefix, scale, self.zero_point.get())
        files = "model.c, model.h, example.c"
        if arch != "graph":
            files += ", runtime/"
        block = self.recurrent_block.get()
        projection = tr("自动安排输入投影") if block == "auto" else block + tr(" 步输入投影")
        info = {"interface": f"{prefix}_init  /  {prefix}_run",
                "input": "FP32" if precision == "fp32" else tr("{0}_run 接收 FP32\n{1}", prefix, byte_input),
                "target": display(TARGETS, target), "precision": display(PRECISIONS, precision),
                "kernel": "FP32" if precision == "fp32" else
                          ((tr("静态 ") + self.calibration_method.get() if static else tr("动态定标")) + " · " +
                           display(CACHE_POLICIES, cache) if arch == "cnn" else
                           (projection if arch else tr("按模型结构选择"))),
                "files": files + "\nREADME.txt, manifest.json, analysis.json"}
        if target in ARM_TARGETS:
            arm = ARM_TARGETS[target]
            info["target"] = (f"{arm.label} · {_ARM_NAMES[arm.backend]} · "
                              f"{_float_label(arm)}")
        if arch == "graph":
            backend = tr("编译时选择内核") if target == "auto" else tr("可移植标量")
            if target in ARM_TARGETS:
                backend = _ARM_NAMES[ARM_TARGETS[target].backend]
            elif target in RISCV_TARGETS:
                backend = {"portable": tr("RISC-V 标量"), "rvv": tr("RVV 向量"),
                           "nuclei_dsp": tr("芯来 DSP")}[RISCV_TARGETS[target].backend]
            policy = "FP32"
            if precision != "fp32":
                width = "INT16" if precision == "int16" else "INT8"
                policy = (tr("静态 ") if static else tr("动态 ")) + width
                if static and self.calibration_method.get() == "reconstruct":
                    policy += tr(" · 输出重建")
                elif static and self.calibration_method.get() == "lp3":
                    policy += tr(" · L3 误差最小化")
                elif self.projection_fusion.get():
                    policy += tr(" · 允许融合线性子图")
                elif self.mixed_activations.get():
                    policy += tr(" · SiLU 混合精度")
                elif self.algebra.get():
                    policy += tr(" · 算子合并")
                elif self.joint_search.get():
                    policy = width + (tr(" · 动态与静态量化搜索") if self.allow_static.get() else tr(" · 动态量化搜索"))
                elif self.match_weights.get():
                    policy += tr(" · 自动混合精度") if self.sensitivity.get() else tr(" · 权重步长优化")
                if self.depthwise_mode.get() == "fp32":
                    policy += tr(" · 深度卷积 FP32")
                elif self.depthwise_mode.get() == "channel":
                    policy += tr(" · 深度卷积逐通道定标")
                elif self._depthwise_active:
                    policy += tr(" · 深度卷积逐张量量化（需验证精度）")
                policy += " · " + display(DEPLOYMENT_GOALS, self.deployment_goal.get())
                if self.affine_bits.get() == "adaptive":
                    policy += tr(" · 倍率归一化")
                elif self.affine_bits.get() == "manual":
                    policy += tr(" · 重定标小数位数 {0}", self.manual_bits.get())
                if self.recurrent_policy.get() != "dynamic":
                    policy += " · " + display(_RECURRENT_POLICIES, self.recurrent_policy.get())
                if self.gate_fields.winfo_manager():
                    gate = self.gate_mode.get()
                    if gate == "auto" and self.analysis and not self._estimate_changed():
                        choice = self.analysis["deployment"].get("optimization", {})
                        gate = choice.get("gates", {}).get("selected", gate)
                    policy += {"q20": tr(" · 整数查表门函数"), "float": tr(" · 浮点门函数"),
                               "auto": tr(" · 门函数自动")}[gate]
            info["kernel"] = f"{backend} · {policy}"
        if precision != "fp32" and self.scaling_host.winfo_manager():
            info["precision"] += tr("   ·   权重 ") + display(SCALINGS, self.scaling.get())
        verify_path = self.dataset.get().strip()
        info["check"] = tr("未开启")
        if self.verify_c.get():
            info["check"] = "GCC   ·   " + (Path(verify_path).name or tr("请选择验证文件"))
        for key, value in info.items():
            self.deploy_values[key].set(value)
        if not arch:
            note = tr("先导入具有已知计算图的模型，再选择目标平台和导出精度。")
        elif target in ARM_TARGETS:
            flags = " ".join(arm.flags)
            note = tr("{0}。模型编译参数 {1}。", _float_label(arm), flags)
            if arm.abi == "project":
                note += tr("保留工程浮点选项，无 FPU 时使用 soft。")
            if arm.flags != arm.link_flags:
                note += tr("请单独编译模型，固件链接参数见 README.txt。")
            else:
                note += tr("请核对芯片扩展和工程 ABI。")
        elif self.gate_mode.get() == "q20":
            note = tr("Tanh 和 Sigmoid 共用 516 B。连续流验证可比较整数查表和浮点门函数的输出。")
        elif self.recurrent_policy.get() != "dynamic":
            note = tr("实验选项可能改变预测。长期连续输入建议保留逐时间步动态量化。")
        elif (static or self.match_weights.get()) and not self.ptq_data.get().strip():
            note = tr("请选择与推理预处理一致的训练输入。通用图使用 .npy 或 .npz 文件。")
        elif target in RISCV_TARGETS:
            flags = " ".join(RISCV_TARGETS[target].flags)
            note = tr("编译和链接使用 {0}。请核对芯片扩展和启动配置，详见 README.txt。", flags)
        elif arch == "graph" and target == "auto":
            note = tr("目标编译器决定可用指令，按算子选择内核。动态 INT8 包导出后可用“实测优化”比较 Arm 方案。")
        elif arch == "graph":
            note = tr("按 README.txt 编译 model.c，并用训练时的输入布局和预处理核对输出。")
        elif not supports_arm_dsp(target) and cache == "packed":
            note = tr("当前目标使用标量内核。请在内存与算子设置中选择直接读取常量或复制到工作区。")
        else:
            note = tr("导出后按 README 编译运行库，再用独立输入核对 C 模型输出。")
        pending = bool(arch and self.analysis and self._estimate_changed())
        issue = ""
        if (static or self.match_weights.get()) and not self.ptq_data.get().strip():
            issue = tr("缺少校准数据")
        elif self.verify_c.get() and not verify_path:
            issue = tr("缺少验证数据")
            note = tr("请展开“导出前验证 C 代码”，选择独立的验证文件。")
        if self.analysis and arch and not pending:
            search = self.analysis.get("deployment", {}).get("optimization")
            if search:
                choice = search["candidates"][search["selected"]]
                summary = (tr(
                    "工作区 {0:,} B，参数数组 {1:,} B。",
                    choice['workspace_bytes'], choice['parameter_bytes']))
                decision = selection_summary(search)
                if decision:
                    summary = decision + "。" + summary
                if choice["replay_macs"]:
                    summary += tr("预计额外重算 {0:,} 次乘加。", choice['replay_macs'])
                if not choice["fits_budget"]:
                    issue = tr("超出部署预算")
                    summary = tr("全部候选均超出预算，已阻止导出。") + summary
                note = summary + "\n" + note
        if pending or issue:
            self.preview_status.configure(text=issue or tr("请更新资源估算"), bg="#fff1d8", fg="#834600")
        else:
            self.preview_status.configure(text=tr("资源已估算") if arch else tr("等待导入"), bg="#edf4ff", fg=ACCENT)
        self.deploy_guidance.set(note)

    def _sync_method_options(self, *args):
        if self.current and self.current.spec and self.current.spec.architecture == "graph":
            self.method_hint.set(tr(GRAPH_CANDIDATE_HINT))
            self.calibration_panel.pack_forget()
            return
        method = METHODS.get(self.pruning.get(), self.pruning.get())
        self.method_hint.set(METHOD_HINTS.get(method, tr("请查看方法帮助，并验证候选精度。")))
        try:
            zero_ratio = float(self.amount.get()) == 0
        except ValueError:
            zero_ratio = False  # The user may still be typing the percentage.
        if zero_ratio and method in ("taylor", "reconstruction", "distillation"):
            self.method_hint.set(tr("0% 保留当前权重与结构，此次不需要校准数据。"))
        if not zero_ratio and method in ("taylor", "reconstruction", "distillation", "head8"):
            self.calibration_panel.pack(fill="x", after=self.calibration_anchor)
        else:
            self.calibration_panel.pack_forget()

    def _scroll_sidebar(self, event):
        self.side_canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def _entry(self, parent, variable, width=None):
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.pack(fill="x", pady=2)
        self.controls.append((entry, "normal"))
        return entry

    @staticmethod
    def _option_help(topic: str, variable: tk.StringVar):
        """Read the live choice when the hint opens, including after loading a project."""
        def explain() -> str:
            return HELP.get(f"{topic}.{variable.get()}", HELP[topic])

        return explain

    def _pruning_help(self) -> str:
        if self.current and self.current.spec and self.current.spec.architecture == "graph":
            return tr(GRAPH_CANDIDATE_HINT)
        value = self.pruning.get()
        return HELP.get(f"pruning.{METHODS.get(value, value)}", HELP["pruning"])

    def _help(self, parent, text, sidebar=False):
        background = parent.cget("background") if isinstance(parent, tk.Frame) else BACKGROUND
        icon, tip = help_icon(parent, text, background, "#a9d6d9" if sidebar else ACCENT)
        icon.pack(side="right", padx=(5, 0))
        self.help_tips.append(tip)
        return tip

    def _field(self, parent, label, variable, values=None, help_text=None):
        row = tk.Frame(parent, bg=SIDEBAR)
        row.pack(fill="x", pady=(3, 2))
        caption = tk.Label(row, text=label, anchor="w", justify="left", bg=SIDEBAR,
                           fg="#b8ccd9", font=("Microsoft YaHei UI", 9))
        caption.pack(side="left")
        reserve = 32 if help_text else 0
        row.bind("<Configure>", lambda event: caption.configure(wraplength=max(96, event.width - reserve)))
        tip = self._help(row, help_text, sidebar=True) if help_text else None
        if values:
            display = variable
            if isinstance(values, dict):
                reverse = {value: label for label, value in values.items()}
                display = tk.StringVar(self.root, reverse.get(variable.get(), variable.get()))
                self._view_traces.add(variable, lambda *_: display.set(reverse.get(variable.get(), variable.get())))
            widget = ttk.Combobox(parent, textvariable=display, values=tuple(values), state="readonly")
            if isinstance(values, dict):
                widget.display_variable = display
                widget.bind("<<ComboboxSelected>>", lambda event: variable.set(values[display.get()]))
            widget.pack(fill="x", pady=2)
            self.controls.append((widget, "readonly"))
        else:
            widget = self._entry(parent, variable)
        if tip is not None:
            widget.help_tip = tip
        return widget

    def _button(self, parent, text, command, accent=False):
        button = ttk.Button(parent, text=text, command=command, style="Accent.TButton" if accent else "Side.TButton")
        button.pack(fill="x", pady=3)
        self.controls.append((button, "normal"))
        return button

    @staticmethod
    def _text(parent, **options):
        options.setdefault("wrap", "word")
        return tk.Text(parent, bg="white", fg=INK, relief="flat", padx=14, pady=12,
                       font=("Microsoft YaHei UI", 10), state="disabled", **options)

    @staticmethod
    def _set_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    @staticmethod
    def _tree(parent, columns, height=None, expand=True):
        frame = ttk.Frame(parent)
        frame.pack(fill="both" if expand else "x", expand=expand)
        tree = ttk.Treeview(frame, columns=[c[0] for c in columns], show="headings", selectmode="browse",
                            **({"height": height} if height is not None else {}))
        for name, title, width in columns:
            tree.heading(name, text=title)
            tree.column(name, width=width, minwidth=70, stretch=False)
        vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return tree

    def _reset_dimensions_on_file_change(self, *_):
        # Compare names lexically: this trace also runs while a path is being typed.
        name = self.model_path.get()
        path = Path(os.path.abspath(os.path.expanduser(name))) if name else None
        if path != self._dimension_path:
            self._dimension_path = path
            self.input_length.set("")
            self.seq_length.set("")

    def _import_options(self):
        def optional(value, label):
            if not value.strip():
                return None
            result = int(value)
            if result <= 0:
                raise ValueError(tr("{0}必须为正整数", label))
            return result
        return {"input_length": optional(self.input_length.get(), tr("CNN 输入宽度")),
                "seq_length": optional(self.seq_length.get(), tr("序列长度"))}

    def _identity(self):
        return (str(Path(self.model_path.get()).expanduser().resolve()), self._import_options())

    def _require_model(self, supported=True):
        if self.current is None:
            raise ValueError(tr("请先导入模型。"))
        if self._identity() != self.import_identity:
            raise ValueError(tr("导入设置已更改，请先重新分析当前文件。"))
        if supported and self.current.spec is None:
            raise ValueError(tr("当前为张量查看模式；需要受支持的图语义才能剪枝、验证或导出 C。"))

    def _require_candidate_tools(self):
        self._require_model()
        if self.current.spec.architecture == "graph":
            raise ValueError(tr(GRAPH_CANDIDATE_HINT))

    def _auto_goal(self):
        spec = self.current.spec if self.current else None
        if (spec and spec.architecture in ("rnn", "lstm")
                and self.precision.get() in ("int8", "both")
                and self.recurrent_block.get() != "auto"):
            return "manual"
        return self.deployment_goal.get()

    def _report_options(self):
        budget = self.cache_budget.get().strip()
        options = {
            "precision": self.precision.get(), "weight_scaling": self.scaling.get(),
            "cache_policy": self.cache_policy.get(), "cache_budget_bytes": int(budget) if budget else None,
            "recurrent_block": (None if self.recurrent_block.get() == "auto"
                                else int(self.recurrent_block.get())),
            "activation_policy": self.activation_policy.get(),
        }
        if self.runtime_target.get() != "auto":
            options["runtime_target"] = self.runtime_target.get()
        if self.mixed_activations.get():
            options["mixed_activations"] = True
        if options["activation_policy"] == "static":
            options["calibration_method"] = self.calibration_method.get()
        elif self.peak_policy.get() != "full":
            options["peak_policy"] = self.peak_policy.get()
        elif self.projection_fusion.get():
            options["projection_fusion"] = True
        elif self.algebra.get():
            options["calibration_method"] = "algebra"
        elif self.joint_search.get():
            options["calibration_method"] = "joint" if self.allow_static.get() else "dynamic_fit"
        elif self.match_weights.get():
            options["calibration_method"] = "sensitivity" if self.sensitivity.get() else "match"
        if self.recurrent_policy.get() != "dynamic":
            options["recurrent_policy"] = self.recurrent_policy.get()
        if self.gate_mode.get() != "auto":
            options["fixed_gates"] = self.gate_mode.get() == "q20"
        if self.affine_bits.get() == "adaptive":
            options["adaptive_q28"] = True
        elif self.affine_bits.get() == "manual":
            options["fraction_bits"] = int(self.manual_bits.get())
        options["optimize"] = self._auto_goal()
        for key in ("flash_budget_bytes", "ram_budget_bytes", "usage", "instances", "device"):
            if key in self.export_limits:
                options[key] = self.export_limits[key]
        if self.depthwise_mode.get() == "fp32":
            options["fp32_depthwise"] = True
        elif self.depthwise_mode.get() == "channel":
            options["depthwise_per_channel"] = True
        elif self._depthwise_active:
            options["depthwise_per_channel"] = False
        return options

    def _has_resize(self):
        spec = self.current.spec if self.current else None
        return bool(spec and spec.architecture == "graph" and
                    any(node["op"] == "resize" for node in spec.metadata["nodes"]))

    def _suggest_joint_search(self) -> None:
        """Suggest the richer search only on an explicit opt-in to calibration."""
        self.joint_search.set(self.match_weights.get())

    def _sync_fraction_field(self, *args):
        if self.affine_bits.get() == "manual":
            self.fraction_field.pack(fill="x")
        else:
            self.fraction_field.pack_forget()

    def _sync_ptq_options(self, *args):
        arch = self.current.spec.architecture if self.current and self.current.spec else None
        quantized = self.precision.get() != "fp32"
        int8 = self.precision.get() in ("int8", "both")
        graph = arch == "graph"
        spec = self.current.spec if self.current else None
        sequence = int8 and _can_pair(spec)
        nodes = _sequence_nodes(spec) if int8 else []
        if (int8 and graph and self.activation_policy.get() == "dynamic"
                and len(spec.metadata.get("ports", {}).get("outputs", ())) <= 1
                and self.analysis["summary"].get("weight_sparsity") is not None):
            self.match_check.pack(fill="x", pady=3)
        else:
            self.match_check.pack_forget()
            if self.match_weights.get():
                self.match_weights.set(False)
        if self.match_weights.get():
            self.match_fields.pack(fill="x")
        else:
            self.match_fields.pack_forget()
            if self.joint_search.get():
                self.joint_search.set(False)
        sample_free = (graph and not nodes and self.precision.get() == "int8" and not self.match_weights.get()
                       and self.activation_policy.get() == "dynamic"
                       and self.export_limits.get("usage", "once") == "once")
        if sample_free:
            self.projection_panel.pack(fill="x", pady=3)
        else:
            self.projection_panel.pack_forget()
            if self.projection_fusion.get():
                self.projection_fusion.set(False)
        if (sample_free and not self.projection_fusion.get() and self.depthwise_mode.get() != "fp32"
                and any(node["op"] == "silu" and len(node["shape"]) == 4 and min(node["shape"][2:]) > 1
                        for node in spec.metadata["nodes"])):
            self.silu_panel.pack(fill="x", pady=3)
        else:
            self.silu_panel.pack_forget()
            if self.mixed_activations.get():
                self.mixed_activations.set(False)
        can_fuse = (self.match_weights.get() and self.precision.get() == "int8"
                    and not nodes and self.export_limits.get("usage", "once") == "once")
        if can_fuse:
            self.algebra_panel.pack(fill="x", pady=3, before=self.joint_check)
        else:
            self.algebra_panel.pack_forget()
            if self.algebra.get():
                self.algebra.set(False)
        if self.algebra.get() and self.joint_search.get():
            if args and args[0] == str(self.joint_search):
                self.algebra.set(False)
            else:
                self.joint_search.set(False)
        if self.joint_search.get() and not nodes:
            self.static_candidate.pack(fill="x", pady=3, after=self.joint_check)
        else:
            self.static_candidate.pack_forget()
            if self.allow_static.get():
                self.allow_static.set(False)
        if self.joint_search.get() or not self.match_weights.get():
            self.decision_check.pack_forget()
            if self.protect_decisions.get():
                self.protect_decisions.set(False)
        else:
            self.decision_check.pack(fill="x", pady=3, after=self.joint_check)
        if (self.match_weights.get() and not self.joint_search.get() and nodes
                and self.recurrent_policy.get() == "dynamic"):
            self.sensitivity_check.pack(fill="x", pady=3)
        else:
            self.sensitivity_check.pack_forget()
            if self.sensitivity.get():
                self.sensitivity.set(False)
        if self.match_weights.get() and (self.sensitivity.get() or self.joint_search.get() or self.algebra.get()):
            self.profile_panel.pack(fill="x", pady=(6, 2))
        else:
            self.profile_panel.pack_forget()
        eligible = False
        static = self.activation_policy.get() == "static"
        if int8 and graph:
            from model_converter.graph_q28 import available
            from model_converter.schema import ConversionError

            try:
                eligible = available(self.current.spec, static, self.depthwise_mode.get())
            except ConversionError:
                # During import the previous graph's channel mode may still be active.
                eligible = False
        if (eligible and not nodes and self.precision.get() == "int8" and not static
                and not self.match_weights.get() and not self.projection_fusion.get()
                and self.export_limits.get("usage", "once") == "once"
                and any(node["op"] == "conv2d" for node in spec.metadata["nodes"])):
            self.peak_fields.pack(fill="x")
        else:
            self.peak_fields.pack_forget()
            if self.peak_policy.get() != "full":
                self.peak_policy.set("full")
        if eligible:
            self.coefficient_fields.pack(fill="x")
        else:
            self.coefficient_fields.pack_forget()
            if self.affine_bits.get() != "standard":
                self.affine_bits.set("standard")
        if ((graph and (int8 or self._has_resize()))
                or (sequence and self.recurrent_block.get() == "auto")):
            self.goal_host.pack(fill="x", after=self.precision_box)
        else:
            self.goal_host.pack_forget()
            if self.deployment_goal.get() != "balanced":
                self.deployment_goal.set("balanced")
        if quantized and (arch == "cnn" or (arch == "graph" and _static_graph(self.current.spec))):
            self.cnn_options.pack(fill="x")
        else:
            self.cnn_options.pack_forget()
        if int8 and arch == "cnn":
            self.cache_fields.pack(fill="x")
        else:
            self.cache_fields.pack_forget()
        if sequence:
            self.projection_fields.pack(fill="x")
        else:
            self.projection_fields.pack_forget()
        if nodes:
            bounded = all(n["attrs"].get("nonlinearity") != "relu" for n in nodes)
            from model_converter.recurrent_schedule import MIXED_MAX_WIDTH
            mixed = all(n["attrs"]["hidden_size"] <= MIXED_MAX_WIDTH for n in nodes)
            allowed = {name: value for name, value in _RECURRENT_POLICIES.items()
                       if (bounded or value != "bounded")
                       and (mixed or value != "mixed")}
            if self.recurrent_policy.get() not in allowed.values():
                self.recurrent_policy.set("dynamic")
            self.feedback_box.configure(values=tuple(allowed))
            self.feedback_fields.pack(fill="x")
        else:
            self.feedback_fields.pack_forget()
        gates = False
        if quantized and graph:
            from model_converter.recurrent_schedule import gate_owner
            gates = gate_owner(spec) is not None
        if gates:
            self.gate_fields.pack(fill="x", pady=3)
        else:
            self.gate_fields.pack_forget()
            if self.gate_mode.get() != "auto":
                self.gate_mode.set("auto")
        if any(panel.winfo_manager() for panel in (self.scaling_host, self.depthwise_host, self.cnn_options)):
            self.quantization_host.pack(fill="x", before=self.estimate_button, pady=(6, 2))
        else:
            self.quantization_host.pack_forget()
        if eligible or sequence or nodes or gates or (int8 and arch == "cnn"):
            self.kernel_options_host.pack(fill="x", before=self.estimate_button, pady=(8, 5))
        else:
            self.kernel_options_host.pack_forget()
        if self.calibration_method.get() == "balanced":
            self.protection_panel.pack(fill="x")
        else:
            self.protection_panel.pack_forget()
        if self.activation_policy.get() == "static":
            self.ptq_panel.pack(fill="x", after=self.ptq_anchor)
        else:
            self.ptq_panel.pack_forget()

    def _sync_graph_controls(self, *args):
        arch = self.current.spec.architecture if self.current and self.current.spec else None
        export = self.step_buttons["export"]
        if not arch:
            export.pack_forget()
        elif not export.winfo_manager():
            export.pack(fill="x", pady=2)
        optimize = self.step_buttons["optimize"]
        if arch == "graph" or not arch:
            optimize.pack_forget()
        elif not optimize.winfo_manager():
            optimize.pack(fill="x", pady=2, before=self.step_buttons["export"])
        choices = [label for label, method in METHODS.items()
                   if not (arch in ("rnn", "lstm") and method in ("svd", "reconstruction", "head8"))]
        self.pruning_box.configure(values=choices)
        spec = self.current.spec if self.current else None
        fp32_only = _fp32_only_graph(spec)
        wide = False
        if arch == "graph":
            from model_converter.model_types import supports_int16
            wide = supports_int16(spec)
        choices = tuple(label for label, value in PRECISIONS.items()
                        if (not fp32_only or value == "fp32") and (wide or value != "int16"))
        self.precision_box.configure(values=choices)
        if not wide and self.precision.get() == "int16":
            self.precision.set("int8")
        if fp32_only and self.precision.get() != "fp32":
            self.precision.set("fp32")
        quantized = self.precision.get() != "fp32"
        weighted = arch != "graph" or self.analysis["summary"].get("weight_sparsity") is not None
        if quantized and weighted:
            self.scaling_host.pack(fill="x")
        else:
            self.scaling_host.pack_forget()
        modes = _depthwise_choices(self.current.spec, self.precision.get()) if quantized and arch == "graph" else ()
        if modes:
            self.depthwise_box.configure(values=modes)
            self.depthwise_host.pack(fill="x")
        else:
            self.depthwise_host.pack_forget()
        was_active = self._depthwise_active
        self._depthwise_active = bool(modes)
        if modes and (not was_active or self.depthwise_box.get() not in modes):
            self.depthwise_mode.set("channel")
        elif not modes and self.depthwise_mode.get() != "tensor":
            self.depthwise_mode.set("tensor")
        convolution = quantized and arch in (None, "cnn")
        recurrent = self.precision.get() in ("int8", "both") and (arch is None or _can_pair(spec))
        if self.precision.get() not in ("int8", "both") or not _sequence_nodes(spec):
            if self.recurrent_policy.get() != "dynamic":
                self.recurrent_policy.set("dynamic")
        graph_ptq = quantized and arch == "graph" and _static_graph(self.current.spec)
        methods = {tr("最小值与最大值 · MinMax"): "minmax"}
        if graph_ptq and weighted and self.precision.get() in ("int8", "both"):
            methods[tr("输出重建 · 无需标签")] = "reconstruct"
            methods[tr("L3 误差最小化")] = "lp3"
        elif convolution:
            methods[tr("类别均衡校准 · 需标签")] = "balanced"
        self.method_box.configure(values=tuple(methods))
        if self.calibration_method.get() not in methods.values():
            self.calibration_method.set("minmax")
        if not (convolution or graph_ptq) and self.activation_policy.get() != "dynamic":
            self.activation_policy.set("dynamic")
        if not convolution:
            if self.cache_budget.get():
                self.cache_budget.set("")
        if not convolution or (not supports_arm_dsp(self.runtime_target.get()) and self.cache_policy.get() == "packed"):
            if self.cache_policy.get() != "none":
                self.cache_policy.set("none")
        if not recurrent:
            inactive = "auto" if _can_pair(spec) else "1"
            if self.recurrent_block.get() != inactive:
                self.recurrent_block.set(inactive)
        self.cache_box.configure(values=tuple(label for label, value in CACHE_POLICIES.items()
                                             if supports_arm_dsp(self.runtime_target.get()) or value != "packed"))
        for widget, enabled, state in ((self.scaling_box, quantized and weighted, "readonly"),
                                       (self.ptq_anchor, convolution or graph_ptq, "readonly"),
                                       (self.cache_box, convolution, "readonly"),
                                       (self.cache_budget_box, convolution, "normal"),
                                       (self.recurrent_box, recurrent, "readonly"),
                                       (self.pruning_box, arch != "graph", "readonly"),
                                       (self.calibration_anchor, arch != "graph", "normal"),
                                       (self.evaluate_button, arch != "graph", "normal")):
            widget.configure(state=state if enabled and not self.busy else "disabled")
        candidate_step = self.current_step == "optimize"
        if candidate_step:
            self.step_action_hint.set(tr(GRAPH_CANDIDATE_HINT) if arch == "graph" else tr("保留导入基线，可随时恢复。"))
        self.side_primary.configure(state="disabled" if self.busy or (candidate_step and arch == "graph") else "normal")
        self.side_secondary.configure(state="disabled" if self.busy or (arch == "graph" and self.current_step != "import") else "normal")
        if arch == "graph" and self.current_step == "export":
            self.side_secondary.pack_forget()
        self._sync_method_options()
        self._sync_ptq_options()
        self._sync_import_actions()

    def _start(self, title, work, complete, *, failed=None):
        if self.busy or self.closed:
            return
        self.busy = True
        self.menu.entryconfigure("end", state="disabled")
        self.status.set(title + "…")
        for control, _ in self.controls:
            control.configure(state="disabled")
        self.progress.pack(side="right")
        self.progress.start(14)
        try:
            future = self.executor.submit(work)
        except Exception as error:
            # Submission itself can fail before a worker owns the job. Restore
            # the controls through the same path as a failed background task.
            self.events.put((failed, error, traceback.format_exc()))
            self._poll()
            return

        def finished(result):
            try:
                self.events.put((complete, result.result(), None))
            except Exception as error:
                self.events.put((failed, error, traceback.format_exc()))
        future.add_done_callback(finished)
        self.poll_id = self.root.after(12, self._poll)

    def _poll(self, delay: int = 12) -> None:
        self.poll_id = None
        if self.closed:
            return
        try:
            complete, result, detail = self.events.get_nowait()
        except queue.Empty:
            delay = min(delay * 2, 80)
            self.poll_id = self.root.after(delay, self._poll, delay)
            return
        self.busy = False
        self.menu.entryconfigure("end", state="normal")
        self.progress.stop()
        self.progress.pack_forget()
        for control, state in self.controls:
            control.configure(state=state)
        try:
            if detail:
                self.status.set(tr("操作失败 · 可修正设置后重试"))
                message = i18n.diagnostic(result)
                self.append_log(tr("操作失败：") + message, detail=detail)
                if complete is not None:
                    complete(result)
                messagebox.showerror(tr("操作未完成"), message[:800], parent=self.root)
                if hasattr(result, "acceptance"):
                    review.details(self.root, result.acceptance)
            else:
                complete(result)
        except Exception as error:
            self.append_log(tr("界面更新失败：") + str(error), detail=traceback.format_exc())
            self.status.set(tr("界面更新失败"))
            messagebox.showerror(tr("界面更新失败"), str(error), parent=self.root)
        self._sync_graph_controls()

    def _guard(self, action):
        try:
            action()
        except (ValueError, OSError) as error:
            message = i18n.diagnostic(error)
            self.status.set(message)
            messagebox.showerror(tr("请检查设置"), message, parent=self.root)

    def choose_model(self):
        path = filedialog.askopenfilename(parent=self.root, title=tr("打开模型…"),
                                         filetypes=[("PyTorch / ONNX / Safetensors", "*.pth *.pt *.ckpt *.bin *.safetensors *.onnx"),
                                                    (tr("PyTorch 模型"), "*.pth *.pt *.ckpt *.bin *.safetensors"),
                                                    ("ONNX", "*.onnx"), (tr("所有文件"), "*.*")])
        if path:
            self.model_path.set(path)
        return path

    def _open_checkpoint(self):
        if not self.busy and self.choose_model():
            self.import_model()
        return "break"

    def choose_dataset(self):
        path = filedialog.askopenfilename(parent=self.root, title=tr("选择验证输入"),
                                         filetypes=[(tr("验证数据"), "*.npy *.npz *.csv"), (tr("所有文件"), "*.*")])
        if path:
            self.dataset.set(path)

    def choose_calibration(self):
        path = filedialog.askopenfilename(parent=self.root, title=tr("选择独立校准输入（请勿选择最终验证集）"),
                                         filetypes=[(tr("校准数据"), "*.npy *.npz *.csv"), (tr("所有文件"), "*.*")])
        if path:
            self.calibration.set(path)

    def choose_ptq_data(self):
        formats = "*.npy *.npz" if self.current and _static_graph(self.current.spec) else "*.npy *.npz *.csv"
        path = filedialog.askopenfilename(parent=self.root, title=tr("选择量化校准样本"),
                                          filetypes=[(tr("校准输入"), formats)])
        if path:
            self.ptq_data.set(path)

    def choose_device_profile(self):
        path = filedialog.askopenfilename(
            parent=self.root, title=tr("选择填好的设备实测记录"),
            filetypes=[(tr("设备实测记录"), "*.json")])
        if path:
            self.profile_candidates.set(False)
            self.device_profile.set(path)

    def choose_static_head_profile(self):
        path = filedialog.askopenfilename(parent=self.root, title=tr("选择与当前模型及校准样本配套的分类头"),
                                         filetypes=[(tr("分类头校准文件"), "*.json")])
        if path:
            self.static_head_profile.set(path)

    def open_preparation(self):
        if not self.busy:
            source = self.model_path.get().strip()
            previous = self.last_preparation
            if previous and Path(source).expanduser().absolute() != previous.source:
                previous = None
            return PreparationDialog(self.root, source, self.prepare_from_weights, previous)

    @staticmethod
    def _read_import(path, options, report_options):
        from .analysis import analyze_session, load_session
        session = load_session(path, **options)
        settings = dict(report_options)
        if settings.get("calibration_method") in ("match", "sensitivity", "dynamic_fit", "joint", "algebra"):
            settings.pop("calibration_method")
        settings.pop("usage", None)
        settings.pop("fp32_depthwise", None)
        settings.pop("depthwise_per_channel", None)
        settings.pop("projection_fusion", None)
        settings.pop("mixed_activations", None)
        settings.pop("peak_policy", None)
        settings.pop("adaptive_q28", None)
        settings.pop("fraction_bits", None)
        settings["optimize"] = "balanced"
        from model_converter.model_types import supports_int16
        if settings["precision"] == "int16" and not supports_int16(session.spec):
            settings["precision"] = "int8"
        if _fp32_only_graph(session.spec):
            settings["precision"] = "fp32"
        if session.spec and (session.spec.architecture != "cnn" or settings["precision"] == "fp32"):
            settings["activation_policy"] = "dynamic"
            settings.pop("calibration_method", None)
            settings.update(cache_policy="none", cache_budget_bytes=None)
        settings["recurrent_block"] = None
        settings.pop("recurrent_policy", None)
        settings.pop("fixed_gates", None)
        return session, analyze_session(session, **settings), settings

    def _accept_import(self, result, identity):
        session, analysis, settings = result
        self.loaded_project = None
        self.verify_c.set(False)
        self.io_contract = None
        self.verify_max_abs.set("")
        self.verify_min_accuracy.set("")
        self.match_weights.set(False)
        self.projection_fusion.set(False)
        self.mixed_activations.set(False)
        self.peak_policy.set("full")
        self.gate_mode.set("auto")
        if not analysis["deployment"].get("streaming"):
            self.export_limits.pop("usage", None)
        self.original = self.current = session
        self.analysis = self.baseline = analysis
        self._depthwise_active = False
        self.deployment_goal.set("balanced")
        self.affine_bits.set("standard")
        self.precision.set(settings["precision"])
        self.activation_policy.set(settings["activation_policy"])
        recurrent = _can_pair(session.spec)
        self.recurrent_policy.set("dynamic")
        self.recurrent_block.set("auto" if recurrent else "1")
        self.cache_policy.set(settings["cache_policy"])
        if settings["cache_budget_bytes"] is None:
            self.cache_budget.set("")
        self.import_identity = identity
        self.loaded_input_fields = self._import_fields()
        method = METHODS.get(self.pruning.get(), self.pruning.get())
        if session.spec and session.spec.architecture in ("rnn", "lstm") and method in ("svd", "reconstruction", "head8"):
            self.pruning.set(tr("几何中位数剪枝 · FPGM"))
        self._render()
        self._select_step("import")
        self.append_log(tr("导入成功：") + Path(identity[0]).name + (tr(" · 权重概览") if not session.spec else ""),
                        detail={"warnings": session.warnings, "source": identity[0]})
        self.status.set(tr("导入完成") if session.spec else tr("权重已读取 · 可查看统计或补充模型结构"))

    def _show_failed_import(self, source, error, progress=None):
        """Keep a failed attempt tied to its own file, including on first launch."""
        report = failed_import(source, error, progress)
        retry = progress is not None
        if self.current and (self.current.spec or self.current.source != source.resolve()):
            # A different file or a working graph must retain its own analysis.
            window = tk.Toplevel(self.root)
            window.title(tr("兼容性报告 · ") + source.name)
            window.geometry("740x510")
            def reopen():
                window.destroy()
                PreparationDialog(self.root, str(source), self.prepare_from_weights, self.last_preparation)
            view = CheckView(window, reopen)
            view.pack(fill="both", expand=True)
            view.show(report, retry=retry)
            return
        if self.current:
            previous = self.analysis["compatibility"]
            report["needs_dimensions"] = previous["needs_dimensions"]
            self.analysis["compatibility"] = report
        else:
            self.model_path.set(str(source))
            self.workspace_heading.set(source.name)
            self.subtitle.configure(text=tr("请查看本次检查结果。"))
            self._show_workspace()
        self.check_view.show(report, retry=retry)
        self._select_step("import")
        self.tabs.select(self.check_view)

    def prepare_from_weights(self, request):
        def begin():
            report_options = self._report_options()
            self.last_preparation = request
            progress = {}
            def work():
                with prepared_checkpoint(request, report=progress) as staged:
                    result = self._read_import(staged, {"architecture": "graph", "allow_inventory": False},
                                               report_options)
                result[0].source = request.output.resolve()
                result[1]["source"]["path"] = str(result[0].source)
                result[0].preparation = progress
                result[1]["compatibility"] = import_report(result[0], result[1]["deployment"]["precision"])
                return result
            def done(result):
                self.original = self.current = self.analysis = self.baseline = self.validation = None
                self._clear()
                self.model_path.set(str(result[0].source))
                self._accept_import(result, self._identity())
                self.status.set(tr("新计算图已保存并打开 · 可分析与导出 C"))
            self._start(tr("运行训练模型构造函数并检查计算图"), work, done,
                        failed=lambda error: self._show_failed_import(request.source, error, progress))
        self._guard(begin)

    def import_model(self, *, demo_root=None):
        if self.busy:
            return
        def begin():
            self.original = self.current = self.analysis = self.baseline = self.validation = None
            self.import_identity = None
            self._clear()
            if not self.model_path.get().strip():
                raise ValueError(tr("请选择模型文件。"))
            identity = self._identity()
            path, options = identity
            report_options = self._report_options()

            def accept(result):
                self._accept_import(result, identity)
                if demo_root is not None:
                    self.io_contract = json.loads((demo_root / "io.json").read_text(encoding="utf-8"))
                    self.dataset.set(str(demo_root / "samples.npz"))
                    self.verify_max_abs.set("0.01")
                    self.verify_min_accuracy.set("1")

            self._start(tr("加载与分析模型"), lambda: self._read_import(path, options, report_options),
                        accept,
                        failed=lambda error: self._show_failed_import(Path(path), error))
        self._guard(begin)

    def _clear(self):
        self.loaded_input_fields = None
        self.check_view.show(None)
        self._depthwise_active = False
        self.depthwise_mode.set("tensor")
        self.visible_layers.clear()
        self.selected_layer = None
        self.layer_query.set("")
        self.overview_button.pack_forget()
        self.inspector_title.set(tr("模型概览"))
        self.quality_tag.pack_forget()
        self.prepare_button.pack_forget()
        self.metric_cards.pack_forget()
        if self.model_path.get().strip():
            self._show_workspace()
            self._select_step("import")
        else:
            self._show_welcome()
        self.workspace_heading.set(tr("模型工作台"))
        self.export_location.set("")
        self._last_manifest = None
        self.export_receipt.pack_forget()
        self.export_summary.set("")
        self._refresh_deployment()
        for value in self.card_values.values():
            value.set("—")
        for value in self.benefit_values.values():
            value.set("—")
        self.report_tables.reset()
        self.tensor_rows = []
        self.tensor_query.set("")
        self.quality.set(tr("质量尚未评估"))
        self.subtitle.configure(text=tr("尚未载入当前模型"))
        self._draw_empty(tr("等待分析结果"))
        self._set_text(self.details, "")
        self._set_text(self.layer_details, "")
        self._set_text(self.tensor_details, "")
        self._set_text(self.compare, "")
        self.compare_table.delete(*self.compare_table.get_children())
        self.compare_headline.set(tr("尚未生成优化候选"))
        self.compare_quality.set(tr("请先导入模型。"))
        self.log_events.clear()
        self.diagnostic_events.clear()
        self._set_text(self.log, "")
        self._set_text(self.diagnostics, "")
        self.activity_title.set(tr("查看操作记录"))
        self.show_activity.set(False)
        self.show_diagnostics.set(False)
        self._toggle_activity()
        self.deployment_note.set(tr("以上为资源估算。请在目标设备上核对实际耗时、Flash 和 RAM 占用。"))
        self._render_validation()

    def _invalidate_validation(self, *args):
        if self.validation is not None:
            self.validation = None
            self.quality.set(tr("验证设置已改变 · 请重新验证"))
            if self.analysis:
                self._render()

    def _mark_estimate_pending(self, *args):
        if self.analysis and not self.busy:
            self._update_estimate_label()
            self._refresh_deployment()

    def reanalyze(self):
        def begin():
            self._require_model(False)
            current, original, options = self.current, self.original, self._report_options()
            def done(result):
                self.analysis, self.baseline = result
                self._render()
                self.status.set(tr("当前精度估算已更新"))
            def work():
                from .analysis import analyze_session
                report = analyze_session(current, **options)
                return report, report if original is current else analyze_session(original, **options)
            self._start(tr("更新资源估算"), work, done)
        self._guard(begin)

    def prune(self):
        def begin():
            self._require_candidate_tools()
            amount = float(self.amount.get()) / 100
            if not 0 <= amount <= 1:
                raise ValueError(tr("请求压缩比例必须在 0%～100% 之间。"))
            method = METHODS.get(self.pruning.get(), self.pruning.get())
            calibration_options = {}
            if method == "head8":
                spec = self.current.spec
                width = spec.dimensions.get("flatten_size", 0)
                if "ai4c_linear_head" in spec.metadata:
                    raise ValueError(tr("分类头合并需要先恢复原模型。"))
                if amount and (width < 16 or width % 8 or spec.dimensions.get("eca_kernel_size")
                               or spec.schema == "cnn_voice_gap_v1"):
                    raise ValueError(tr("分类特征数须为 8 的倍数且至少有两组。可填 0 仅合并分类头。"))
                if amount and not 1 <= int((width // 8) * amount) < width // 8:
                    raise ValueError(tr("剪枝后至少保留一组。若只需合并两层，请填 0。"))
            if method == "reconstruction" and self.current.spec.architecture != "cnn":
                raise ValueError(tr("基于重建的通道剪枝当前仅支持本工程 CNN；RNN/LSTM 请使用其他结构化方法。"))
            if amount > 0 and method in ("taylor", "reconstruction", "distillation", "head8"):
                if not self.calibration.get().strip():
                    raise ValueError(tr("此方法需要独立校准输入，请先在左侧选择校准数据。"))
                count = int(self.calibration_samples.get())
                minimum = 16 if method == "head8" else 8 if method == "distillation" else 1
                if not minimum <= count <= 128:
                    raise ValueError(tr("校准样本数必须在 {0}～128 之间。", minimum))
                calibration_options = {"data_path": self.calibration.get(),
                    "max_samples": count,
                    "input_scale": float(self.scale.get()), "input_zero_point": int(self.zero_point.get())}
                if self.dataset.get().strip() and self._same_dataset(self.calibration.get(), self.dataset.get()):
                    raise ValueError(tr("校准数据与验证数据指向同一文件。请分别准备校准集和独立验证集。"))
            current, original, options = self.current, self.original, self._report_options()
            def work():
                from .analysis import analyze_session
                from .compression import prune_session
                candidate, report = prune_session(current, amount, method, **calibration_options)
                return candidate, report, analyze_session(candidate, **options), analyze_session(original, **options)
            def done(result):
                self.current, report, self.analysis, self.baseline = result
                self.validation = None
                self.quality.set(tr("剪枝候选 · 质量待验证"))
                self._render()
                self.append_log(tr("候选已生成：") + change_description(report), detail=report)
                self._select_step("optimize")
                self.status.set(tr("候选已生成 · 原始模型保留，可恢复"))
            self._start(tr("生成剪枝候选"), work, done)
        self._guard(begin)

    def restore(self):
        def begin():
            self._require_model(False)
            original, options = self.original, self._report_options()
            def done(analysis):
                self.current = original
                self.analysis = self.baseline = analysis
                self.validation = None
                self.quality.set(tr("原始模型 · 质量尚未评估"))
                self._render()
                self.append_log(tr("已恢复原始模型。"))
                self.status.set(tr("已恢复原始模型"))
            from .analysis import analyze_session
            self._start(tr("恢复原始模型"), lambda: analyze_session(original, **options), done)
        self._guard(begin)

    def evaluate(self):
        def begin():
            self._require_candidate_tools()
            if not self.dataset.get().strip():
                raise ValueError(tr("请选择代表性验证数据。"))
            reference, candidate = self.original, self.current
            path, count = self.dataset.get(), int(self.samples.get())
            scale, zp = float(self.scale.get()), int(self.zero_point.get())
            overlap = any(self._same_dataset(path, change.get("calibration", {}).get("path", ""))
                          for change in self._history(candidate) if isinstance(change.get("calibration"), dict))
            def done(result):
                self.validation = result
                self.validation["evaluation_context"] = {"scale": scale, "zero_point": zp,
                                                         "dataset": path, "calibration_overlap": overlap}
                self.quality.set(tr("已比较 {0} 个样本 · 仅此数据范围", result['samples']))
                self._render()
                view = validation_view(result)
                self.append_log(tr(
                    "验证完成：{0} 个样本 · 候选准确率 {1} · {2}",
                    result['samples'], view['candidate'], view['delta']),
                                detail=result)
                self._select_step("optimize")
                self.tabs.select(self.verify_tab)
                self.status.set(tr("原始/候选 FP32 比较完成；INT8 C 仍需单独验证"))
            def work():
                from .validation import evaluate_sessions
                return evaluate_sessions(reference, candidate, path, max_samples=count,
                                         input_scale=scale, input_zero_point=zp)
            self._start(tr("验证候选输出"), work, done)
        self._guard(begin)

    def save_candidate(self):
        def begin():
            self._require_candidate_tools()
            path = filedialog.asksaveasfilename(parent=self.root, title=tr("另存候选（请选择新文件名）"),
                    initialfile="candidate.pth", defaultextension=".pth", filetypes=[("Checkpoint", "*.pth")])
            if path:
                from .compression import save_checkpoint
                session = self.current
                self._start(tr("保存候选"), lambda: save_checkpoint(session, path),
                            lambda result: self._saved(result))
        self._guard(begin)

    def _saved(self, result):
        self.append_log(tr("候选已保存：") + str(result.get("path", "")), detail=result)
        self.status.set(tr("候选 checkpoint 已另存；源文件未修改"))

    def _export_settings(self):
        """Collect the same settings for export, a saved project or a host experiment."""
        self._require_model()
        options = self._report_options()
        calibration = {}
        target = self.runtime_target.get()
        if not supports_arm_dsp(target) and options["cache_policy"] == "packed":
            raise ValueError(tr("无 DSP 目标请使用直接读取常量或复制到工作区。"))
        if options["activation_policy"] == "static" or self.match_weights.get():
            path = self.ptq_data.get().strip()
            if not path:
                raise ValueError(tr("请先选择具有代表性的训练样本作为校准数据。"))
            calibration = dict(calibration_data=path, calibration_samples=int(self.ptq_samples.get()))
            if self.match_weights.get() and self.protect_decisions.get():
                calibration["protect_decisions"] = True
            if self.match_weights.get() and (self.sensitivity.get() or self.joint_search.get() or self.algebra.get()):
                if self.profile_candidates.get():
                    calibration["profile_candidates"] = True
                elif self.device_profile.get().strip():
                    calibration["device_profile"] = self.device_profile.get().strip()
            if self.match_weights.get() and calibration["calibration_samples"] < 16:
                raise ValueError(tr("权重步长优选至少需要 16 个训练样本。"))
            if options["calibration_method"] == "reconstruct" and calibration["calibration_samples"] < 16:
                raise ValueError(tr("输出重建至少需要 16 个训练样本。样本较少时请选择范围定标。"))
            if options["calibration_method"] == "balanced":
                profile = self.static_head_profile.get().strip()
                if profile:
                    calibration["static_head_profile"] = profile
                protected = self.protected_classes.get().strip()
                if protected:
                    values = [part.strip() for part in protected.replace("，", ",").split(",")]
                    if any(not part.isascii() or not part.isdecimal() for part in values):
                        raise ValueError(tr("请输入从 0 开始的类别索引，用逗号分隔。"))
                    calibration["calibration_protected_classes"] = tuple(map(int, values))
            if self._same_dataset(path, self.dataset.get()):
                if self.verify_c.get():
                    raise ValueError(tr("校准和 C 验证需要两份独立数据，请更换验证文件。"))
                self.append_log(tr("量化校准与验证使用同一文件。要衡量泛化误差，请另选独立验证样本。"))
        limits = {k: v for k, v in self.export_limits.items() if k not in options}
        if self.io_contract:
            limits["io_contract"] = dict(self.io_contract)
        if self.verify_c.get():
            path = self.dataset.get().strip()
            if not path:
                raise ValueError(tr("请展开“导出前验证 C 代码”，选择独立验证文件或取消勾选验证。"))
            if not Path(path).expanduser().is_file():
                raise ValueError(tr("找不到验证文件，请重新选择。"))
            limits["verify_data"] = path
            limits.update(review.thresholds(self.verify_max_abs.get(), self.verify_min_accuracy.get()))
        return options, calibration, limits

    def export_c(self):
        def begin():
            options, calibration, limits = self._export_settings()
            parent = filedialog.askdirectory(parent=self.root, title=tr("选择导出父目录（将创建独立子目录）"))
            if not parent:
                return
            precision = options["precision"]
            name = f"model_{self.current.spec.architecture}_{precision}_{datetime.now():%Y%m%d_%H%M%S_%f}"
            destination = Path(parent) / name
            candidate, reference, validation = self.current, self.original, self.validation
            project = self.loaded_project
            prefix, scale, zp = self.prefix.get(), float(self.scale.get()), int(self.zero_point.get())
            def work():
                from .analysis import analyze_session
                from .services import export_session
                workflow.check_assets(project)
                result = export_session(candidate, destination, prefix=prefix,
                        input_scale=scale, input_zero_point=zp, validation=validation,
                        **options, **calibration, **limits)
                result["baseline"] = (result["analysis"] if candidate is reference
                                      else analyze_session(reference, **options))
                return result
            def done(result):
                self.analysis = result["analysis"]
                self.baseline = result["baseline"]
                self._render()
                manifest = result["manifest"]
                self.export_location.set(result["directory"])
                self._select_step("export")
                self._last_manifest = manifest
                self._show_receipt(manifest)
                self.append_log(tr("导出目录：") + result["directory"] + tr("\n候选质量：") + manifest["quality_status"],
                                detail=manifest.get("activation_calibration"))
                self.status.set(tr("C 模型已导出"))
            self._start(tr("生成候选 C 模型"), work, done)
        self._guard(begin)

    def _show_receipt(self, manifest: dict) -> None:
        summary = tr("已生成 model.c、model.h 和编译说明 README.txt。")
        policy = manifest.get("peak_policy", "full")
        if policy != "full":
            key = "predicted_layers" if policy == "predict" else "certified_layers"
            count = len(manifest["peak_search"][key])
            summary += (tr(" 已为 {0} 层生成可选量程路径，实际执行取决于目标后端。", count)
                        if count else tr(" 本次没有符合条件的层，全部使用当前帧统计。"))
        optimizations = manifest.get("graph_optimizations", {})
        if "int16_activation_nodes" in optimizations:
            count = len(optimizations["int16_activation_nodes"])
            handoffs = len(optimizations.get("silu_plane_readers", {}))
            summary += " " + (tr("已提高 {0} 处 SiLU 的精度，其中 {1} 处直接传递编码。", count, handoffs)
                              if count else tr("未找到适合提高精度的 SiLU，已保留原有精度。"))
        if "projection_fusion" in manifest:
            if manifest["projection_fusion"]["selected"]:
                summary += " " + tr("已融合线性子图，INT8 结果可能变化。请用独立样本与原图比较。")
            else:
                summary += " " + tr("未找到符合资源和计算量要求的合并方案，保留原图。")
        if "graph_algebra" in manifest:
            report = manifest["graph_algebra"]
            before = report["trials"][0]
            chosen = report["trials"][report["selected"]]
            if "profiling" in report:
                summary += tr(" 待测模型和填写模板见 benchmark.zip。")
            if "device_profile" in report:
                device = report["device_profile"]
                ticks = device["measurement"]["p95_cycles"]
                summary += tr(" {0} 实测 P95 为 {1} 周期。", device["device"], ticks)
            if chosen["changes"]:
                summary += tr(" 已合并 {0} 处，参数 {1:,} → {2:,} B，复核集 RMSE {3:.4g} → {4:.4g}。",
                              len(chosen["changes"]), before["parameter_bytes"],
                              chosen["parameter_bytes"], before["holdout_rmse"],
                              chosen["holdout_rmse"])
                summary += (tr(" 已按设备实测周期选择。") if "device_profile" in report
                            else tr(" 未提供设备计时，按乘加次数估算。"))
            else:
                summary += tr(" 保留原图。没有满足全部条件的合并方案。")
            summary += tr(" 详细选择依据见 manifest.json 的 graph_algebra。")
        if "weight_matching" in manifest:
            report = manifest["weight_matching"]
            selected = report["selected"]
            before = report["trials"][0]["holdout_rmse"]
            after = report["trials"][selected]["holdout_rmse"]
            trial = report["trials"][selected]
            if "joint" in report:
                policy = tr("静态") if manifest["activation_policy"] == "static" else tr("动态")
                summary += (tr(
                    " 联合优选采用{0}激活，工作区 {1:,} B，参数及常量 {2:,} B。",
                    policy, trial['workspace_bytes'], trial['parameter_bytes']))
            if "profiling" in report:
                summary += tr(" 待测模型和填写模板见 benchmark.zip。")
            if "device_profile" in report:
                device = report["device_profile"]
                ticks = device["measurement"]["p95_cycles"]
                summary += tr(" {0} 实测 P95 为 {1} 周期。", device['device'], ticks)
                if device.get("veto"):
                    summary += tr(" 加速幅度或精度未达要求，沿用通过验证的配置。")
            if trial.get("output_method") == "decision_guard":
                summary += tr(" 已按分类边界校准输出层。")
            elif trial.get("output_method") == "group_codes":
                summary += tr(" 已按场景校准输出层，分组误差见清单。")
            elif trial.get("output_method") == "trajectory":
                summary += tr(" 已根据量化模型的实际隐藏状态优化输出层。")
            elif trial.get("output_method") == "output_balance":
                if report["output_reconstruction"]["task_balanced"]:
                    summary += tr(" 已同时考虑浮点输出和真实目标，调整输出层步长。")
                else:
                    summary += tr(" 已根据整网输出误差调整输出层步长。")
            elif report.get("veto", "").startswith("output_"):
                summary += tr(" 输出层调整未通过复核，已保留原先通过的方案。")
            elif report.get("veto", "").startswith("joint_"):
                summary += tr(" 新候选未通过复核，沿用已验证的配置。")
            elif report.get("veto") and selected:
                summary += tr(" 提高精度后未通过复核，保留已验证的权重量化方案。")
            elif report.get("veto"):
                summary += tr(" 候选方案未通过复核，已保留原参数。")
            elif "activation_projection" in trial["methods"].values():
                summary += tr(" 已按实际输入分布优化权重。")
            elif "stream_projection" in trial["methods"].values():
                summary += tr(" 已按隐藏状态优化投影。")
            else:
                summary += tr(" 已优选权重步长。") if selected else tr(" 保留原权重步长。")
            summary += tr(" 相对浮点输出的复核集 RMSE {0:.4g} → {1:.4g}。", before, after)
            if "task" in trial:
                base_loss = report["trials"][0]["task"]["holdout"]
                final_loss = trial["task"]["holdout"]
                if report["task_metric"] == "class_error":
                    summary += tr(" 复核集分类错误率 {0:.2%} → {1:.2%}。", base_loss, final_loss)
                else:
                    summary += tr(" 复核集回归 RMSE {0:.5g} → {1:.5g}。", base_loss, final_loss)
            else:
                summary += tr(" 未提供任务真值，请用独立数据验证实际效果。")
            if "sensitivity" in report:
                selection = report["sensitivity"]
                count = len(selection["selected_matrices"])
                size = selection["selected_workspace_bytes"]
                summary += tr(" {0} 个矩阵使用 INT16 输入，实际工作区 {1:,} B。", count, size)
        if "sparse_linear" in manifest:
            sparse = manifest["sparse_linear"]
            summary += tr(" {0} 个全连接层省下 {1:,} B，读取位置会增加计算。",
                          len(sparse["layers"]), sparse["saved_bytes"])
        if "q28" in manifest:
            count = len(manifest["q28"]["paths"])
            shift = manifest.get("integer_rescale", {})
            bits = shift.get("fraction_bits")
            summary += tr(" {0} 段使用整数重定标。", count)
            if bits is not None:
                summary += tr(" 基准小数位数为 {0}。", bits)
            elif shift.get("selection") == "normalize":
                summary += tr(" 按通道归一化倍率。")
            buffers = manifest["q28"].get("dynamic_buffers", {})
            replay = sum(item["dot_passes"] == 2 for item in buffers.values())
            if replay:
                summary += tr("为满足工作区预算，{0} 层可能重算点积。", replay)
                partial = sum(item.get("mode") == "partial" for item in buffers.values())
                if partial:
                    summary += tr("其中 {0} 层最多只需重算部分通道。", partial)
            summary += tr("请核对验证集输出。")
        if "resize" in manifest:
            items = manifest["resize"].values()
            compact = sum(item["strategy"] == "fused_window" for item in items)
            saved = sum(item["saved_macs"] for item in items)
            summary += tr(" {0} 个插值节点。", len(items))
            if saved:
                summary += tr(" 提前执行 1×1 卷积，减少 {0:,} MAC。", saved)
            if compact:
                summary += tr(" {0} 处卷积直接读取原图以节省 RAM。", compact)
        if manifest.get("depthwise_per_channel_nodes"):
            summary += tr(" {0} 个深度卷积的输入逐通道定标。", len(manifest['depthwise_per_channel_nodes']))
        elif manifest.get("depthwise_activation") == "per_tensor":
            summary += tr(" 深度卷积使用逐张量量化，部署前请核对逐通道与浮点预测。")
        elif manifest.get("fp32_depthwise_nodes"):
            summary += tr(" {0} 个深度卷积保留 FP32。", len(manifest['fp32_depthwise_nodes']))
        if "activation_calibration" in manifest:
            record = manifest["activation_calibration"]
            summary += tr(" 静态校准使用 {0} 个样本，逐层尺度见 manifest.json。", record['samples'])
            if record.get("q28_step_adjustments"):
                summary += tr(" 为避免整数溢出，部分步长已增大，请检查校准覆盖范围。")
            if record.get("warnings"):
                summary += "\n" + "\n".join(record["warnings"])
        if "host_check" in manifest:
            check = manifest["host_check"]
            detail = tr("主机 C 已运行 {0} 个样本", check['samples'])
            if "stream" in check:
                stream = check["stream"]
                detail = (tr("已验证 {0} 条连续流，最长 {1} 步", stream['sequences'], stream['longest_steps']))
            if "q20_vs_default_gates" in check:
                gate = check["q20_vs_default_gates"]
                detail += (tr(
                    "，整数查表相对浮点门函数的输出 RMSE {0:.4g}（末段 {1:.4g}）",
                    gate['rmse'], gate['last_quarter_rmse']))
            if "hidden_vs_fp32_c" in check:
                drift = check["hidden_vs_fp32_c"]
                detail += tr("，隐藏状态相对浮点 C 的 RMSE {0:.4g}", drift['rmse'])
            summary = detail + tr("。完整数据见 manifest.json。\n") + summary
        if "acceptance" in manifest:
            summary = review.summary(manifest["acceptance"]) + "\n" + summary
        self.export_summary.set(summary)
        self.export_receipt.pack(fill="x", pady=(0, 13), before=self.export_heading)

    def save_report(self):
        def begin():
            self._require_model(False)
            inventory = self.current.spec is None
            path = filedialog.asksaveasfilename(parent=self.root, title=tr("保存当前分析报告（新文件名）"),
                    initialfile="weights.json" if inventory else "model_analysis.json", defaultextension=".json",
                    filetypes=[("JSON", "*.json"), (tr("逐张量 CSV") if inventory else tr("逐层 CSV"), "*.csv")])
            if not path:
                return
            if inventory:
                report = self.analysis
                def save_inventory():
                    from .services import write_analysis_report
                    return write_analysis_report(report, path)
                self._start(tr("保存权重清单"), save_inventory, lambda file: self.status.set(tr("权重清单已保存：") + file))
                return
            session, original, options = self.current, self.original, self._report_options()
            def work():
                from .analysis import analyze_session
                from .services import write_analysis_report
                report = analyze_session(session, **options)
                baseline = report if original is session else analyze_session(original, **options)
                return report, write_analysis_report(report, path), baseline
            def done(result):
                self.analysis = result[0]
                self.baseline = result[2]
                self._render()
                self.status.set(tr("分析报告已保存：") + result[1])
            self._start(tr("导出分析报告"), work, done)
        self._guard(begin)

    def _draw_empty(self, message):
        self._painted_view = None
        self._row_items.clear()
        self.graph.delete("all")
        width = max(220, self.graph.winfo_width())
        self.graph.create_text(width // 2, 95, text=message, fill=MUTED, justify="center",
                               font=("Microsoft YaHei UI", 11), width=width - 20)
        self.graph.configure(scrollregion=(0, 0, width, 180))

    def _estimate_changed(self) -> bool:
        """Check whether the displayed estimate still matches the export policy."""
        deployment = self.analysis.get("deployment", {})
        changed = deployment.get("precision") != self.precision.get()
        changed |= deployment.get("runtime_target", "auto") != self.runtime_target.get()
        changed |= deployment.get("cache_policy", "none") != self.cache_policy.get()
        changed = changed or deployment.get("weight_scaling", self.scaling.get()) != self.scaling.get()
        changed |= deployment.get("fp32_depthwise", False) != (self.depthwise_mode.get() == "fp32")
        changed |= deployment.get("depthwise_per_channel", False) != (self.depthwise_mode.get() == "channel")
        budget = self.cache_budget.get().strip()
        changed |= budget != ("" if deployment.get("cache_budget_bytes") is None else str(deployment["cache_budget_bytes"]))
        search = deployment.get("optimization", {})
        if search:
            changed |= search["goal"] != self._auto_goal()
        if self.recurrent_block.get() != "auto":
            changed |= str(deployment.get("recurrent_block", 1)) != self.recurrent_block.get()
        changed |= deployment.get("recurrent", {}).get("policy", "dynamic") != self.recurrent_policy.get()
        changed |= deployment.get("activation_policy", "dynamic") != self.activation_policy.get()
        changed |= deployment.get("peak_policy", "full") != self.peak_policy.get()
        if "gates" in search:
            changed |= search["gates"]["requested"] != self.gate_mode.get()
        else:
            changed |= bool(deployment.get("fixed_gates")) != (self.gate_mode.get() == "q20")
        adaptive = deployment.get("q28", {}).get("adaptive_affine_bits", False)
        changed |= adaptive != (self.affine_bits.get() == "adaptive")
        requested = int(self.manual_bits.get()) if self.affine_bits.get() == "manual" else None
        changed |= deployment.get("q28", {}).get("requested_fraction_bits") != requested
        if self.export_limits.get("device"):
            sizes = deployment.get("resources", {})
            changed |= any(sizes.get(k) != v for k, v in vars(self.export_limits["device"]).items())
        elif search:
            for key in ("ram_budget_bytes", "flash_budget_bytes"):
                changed |= deployment.get(key) != self.export_limits.get(key)
        if self.activation_policy.get() == "static":
            changed |= deployment.get("calibration_method") != self.calibration_method.get()
        else:
            method = deployment.get("calibration_method")
            changed |= (method in ("match", "sensitivity", "dynamic_fit", "joint", "algebra")) != self.match_weights.get()
            changed |= (method in ("dynamic_fit", "joint")) != self.joint_search.get()
            changed |= (method == "joint") != self.allow_static.get()
            changed |= (method == "algebra") != self.algebra.get()
            changed |= ("projection_fusion" in deployment) != self.projection_fusion.get()
            changed |= deployment.get("mixed_activations", False) != self.mixed_activations.get()
            changed |= (method == "sensitivity") != self.sensitivity.get()
        return changed

    def _update_estimate_label(self):
        """Reflect edits without repopulating the tensor tables and graph on every keystroke."""
        report = self.analysis
        if not report["supported"]:
            self.subtitle.configure(text=report["compatibility"]["title"])
            return
        precision = report.get("deployment", {}).get("precision")
        report_precision = {"fp32": "FP32", "int8": "INT8", "int16": "INT16",
                            "both": "INT8 + FP32"}.get(precision, precision or tr("未标明"))
        changed = self._estimate_changed()
        pending = tr("（设置已改，请更新估算）") if changed else ""
        subtitle = tr("{0} 个计算节点   ·   {1} 资源估算{2}", len(report['layers']), report_precision, pending)
        # Do not present the last estimate as the cost of the new settings.
        for key in ("deployed_parameter_bytes", "workspace_bytes_lower_bound"):
            value = report["summary"][key]
            self.card_values[key].set(tr("待更新") if changed and report["supported"] else size_text(value))
        if self.current.changes:
            subtitle += tr("   ·   {0} 次优化", len(self.current.changes))
        search = report.get("deployment", {}).get("optimization")
        if search and not changed:
            decision = selection_summary(search)
            if decision:
                subtitle += "   ·   " + decision
        self.subtitle.configure(text=subtitle)
        self.estimate_button.configure(style="Accent.TButton" if changed else "Side.TButton")

    def _metric_help(self):
        if self.analysis and not self.analysis["supported"]:
            return HELP["inventory"]
        return HELP["metrics"]

    def _build_inventory(self):
        """Give weights their own landing page without displaying an empty graph."""
        tab = self.inventory_tab = ttk.Frame(self.tabs, padding=(14, 12))
        self.tabs.insert(0, tab, text=tr("权重概览"))
        row = ttk.Frame(tab)
        row.pack(fill="x")
        self.prepare_button = ttk.Button(row, text=tr("补充模型结构…"), command=self.open_preparation,
                                         style="Accent.TButton")
        self.controls.append((self.prepare_button, "normal"))
        ttk.Label(row, text=tr("权重文件包含哪些数据"), font=("Microsoft YaHei UI", 12, "bold")).pack(side="left")
        self.dtype_label = ttk.Label(tab, foreground=ACCENT)
        self.dtype_label.pack(fill="x", pady=(8, 4))
        info = self.weight_note = ttk.Label(tab, foreground=MUTED, justify="left")
        info.pack(fill="x", pady=(0, 14))

        def wrap_labels(event):
            for label in (info, self.dtype_label):
                label.configure(wraplength=max(240, event.width - 36))

        tab.bind("<Configure>", wrap_labels)
        ttk.Label(tab, text=tr("按张量名称首段分组，按占用降序排列   ·   双击查看组内张量"),
                  foreground=MUTED).pack(anchor="w", pady=(0, 6))
        self.groups = self._tree(tab, (
            ("name", tr("名称首段"), 170), ("count", tr("张量数"), 85), ("elements", tr("元素数"), 105),
            ("bytes", tr("占用 (B)"), 108), ("share", tr("占用比例"), 85), ("zeros", tr("零值比例"), 82)))
        self.groups.column("name", stretch=True)
        self.groups.bind("<Double-Button-1>", self._open_group)
        self.groups.bind("<Return>", self._open_group)
        for column in ("count", "elements", "bytes", "share", "zeros"):
            self.groups.column(column, anchor="center")

    def _group_values(self, group):
        total = self.analysis["summary"]["state_bytes"]
        return (group["name"] if group["name"] is not None else tr("（无前缀）"),
                number(group["tensors"]), number(group["elements"]), number(group["bytes"]),
                f"{100 * group['bytes'] / total:.1f}%", f"{100 * group['zero_elements'] / group['elements']:.1f}%")

    def _show_inventory(self, report):
        summary, inventory = report["summary"], report["inventory"]
        metrics = (
            (tr("张量数"), number(inventory["tensor_count"])),
            (tr("元素总数"), number(summary["state_elements"])),
            (tr("张量数据占用"), size_text(summary["state_bytes"])),
            (tr("数据类型数"), number(len(inventory["dtypes"]))),
        )
        for key, (title, value) in zip(self.card_titles, metrics):
            self.card_titles[key][0].set(title)
            self.card_values[key].set(value)
        self.dtype_label.configure(text="     ·     ".join(
            tr("{0}    {1:,} 个张量 / {2:,} B", row['name'].removeprefix('torch.'), row['tensors'], row['bytes'])
            for row in inventory["dtypes"]))
        stats = inventory["running_stat_names"]
        note = (tr("其中 {0:,} 个张量符合运行统计的命名习惯，含 {1:,} 个元素。", stats['tensors'], stats['elements'])
                if stats["tensors"] else tr("元素总数包含权重和可能的运行统计。"))
        self.weight_note.configure(text=note + tr("需要模型结构才能确认参数用途、乘加次数和工作区。"))
        self.prepare_button.pack(side="right")

    def _layer_values(self, layer):
        total = self.analysis["summary"]["macs"]
        macs = layer["macs"]
        share = f"{100 * macs / total:.1f}%" if total and macs is not None else "—"
        return (layer["name"], layer["op"], shape_text(layer["input_shape"]),
                shape_text(layer["output_shape"]), number(layer["parameters"]), number(macs),
                share, size_text(layer["weight_bytes"]))

    @staticmethod
    def _tensor_values(tensor):
        return (tensor["name"], shape_text(tensor["shape"]), tensor["dtype"],
                number(tensor["elements"]), size_text(tensor["bytes"]),
                f"{100 * tensor['zero_fraction']:.1f}%", number(tensor["min"]), number(tensor["max"]))

    def _render(self):
        report = self.analysis
        if not self.metric_cards.winfo_manager():
            self.metric_cards.pack(fill="x", before=self.tabs, pady=(0, 10))
        self._show_workspace()
        self.workspace_heading.set(Path(self.current.source).name if self.current.source else tr("当前模型"))
        if self.current.changes or self.validation:
            self.quality_tag.pack(side="right")
        else:
            self.quality_tag.pack_forget()
        self._refresh_deployment()
        summary = report["summary"]
        if report["supported"]:
            self.prepare_button.pack_forget()
            for label, title in self.card_titles.values():
                label.set(title)
            for key in ("total_parameters", "macs"):
                self.card_values[key].set(number(summary[key]))
        else:
            self._show_inventory(report)
        self._update_estimate_label()
        deployment = report.get("deployment", {})
        self._set_text(self.layer_details, "")
        self._set_text(self.tensor_details, "")
        evidence = report.get("compatibility")
        self.check_view.show(evidence, retry=bool(evidence and (
            not report["supported"] or any(row["status"] == "review" for row in evidence["checks"]))))
        if self.tensor_query.get():
            self.tensor_query.set("")
        self.tensor_rows = report["tensors"]
        self.report_tables.reset(dict(report, groups=report.get("inventory", {}).get("groups", [])))
        if not report["supported"]:
            return
        total = summary["macs"] or 0
        self.selected_layer = None
        self._filter_layers()
        heavy = nlargest(3, (layer for layer in report["layers"] if layer.get("macs")),
                         key=lambda layer: layer["macs"])
        graph = self.current.spec is not None and self.current.spec.architecture == "graph"
        layers = report["layers"]
        dimensions = report.get("dimensions", {})
        input_shape = dimensions.get("input_shape") or (layers[0]["input_shape"] if layers else None)
        output_shape = dimensions.get("output_shape") or (layers[-1]["output_shape"] if layers else None)
        explanations = (tr(
            "输入    {0}\n输出    {1}\n\n选择左侧节点查看参数和连接。",
            shape_text(input_shape), shape_text(output_shape)))
        ports = report["deployment"].get("ports")
        if ports:
            explanations += tr("\n\n各路数据在连续数组中的起点（按元素计）")
            for direction, label in (("inputs", tr("输入")), ("outputs", tr("输出"))):
                for row in ports[direction]:
                    explanations += (tr(
                        "\n{0} {1}    {2}    偏移 {3}",
                        label, row['name'], shape_text(row['shape']), row['offset']))
        if heavy:
            explanations += tr("\n\n理论计算量最大的层")
            for layer in heavy:
                share = 100 * layer["macs"] / total
                percent = f"{share:.1f}%" if share >= .1 else "<0.1%"
                explanations += f"\n{percent}    {layer['name']}"
        if not graph and report["supported"] and hasattr(self.current, "metadata") and not self.current.metadata.get("schema"):
            explanations += (tr("\n\n权重与 {0} 的参数布局匹配。请确认训练模型的 forward 与上图一致。", report['schema']))
        if self.current.warnings:
            explanations += tr("\n\n{0} 条导入提示，可在工具菜单查看诊断。", len(self.current.warnings))
        self.overview = explanations
        self._show_overview()
        self.compare_table.delete(*self.compare_table.get_children())
        for key, label in (("total_parameters", tr("部署图参数量") if graph else tr("可训练参数")), ("macs", tr("理论乘加运算量")),
                           ("deployed_parameter_bytes", tr("导出常量大小")),
                           ("workspace_bytes_lower_bound", tr("工作区下限"))):
            old, new = self.baseline["summary"][key], summary[key]
            formatter = size_text if "bytes" in key else number
            self.compare_table.insert("", "end", iid=key,
                                      values=(label, formatter(old), formatter(new), reduction(old, new)))
        self.compare_headline.set(tr("当前为导入基线") if not self.current.changes else
                                  tr("已生成候选 · 累计 {0} 次压缩 / 剪枝", len(self.current.changes)))
        for key, variable in self.benefit_values.items():
            before, after = self.baseline["summary"][key], summary[key]
            variable.set(reduction(before, after))
            color = "#b04b22" if before is not None and after is not None and after > before else ACCENT
            self.benefit_labels[key].configure(foreground=color)
        view = validation_view(self.validation)
        self.compare_quality.set(view["headline"] + (tr("\n下一步：使用独立验证数据检查准确率与输出差异。") if not self.validation else
            tr("\n原始 {0} → 候选 {1} · {2}", view['reference'], view['candidate'], view['delta'])))
        self.compare_quality_label.configure(foreground={"warning": "#b04b22", "good": ACCENT,
                                                        "pending": INK}[view["tone"]])
        cache = deployment.get("weight_cache") or {}
        if deployment.get("cache_policy") in ("packed", "copy"):
            strategy = tr("DSP 权重预打包") if deployment["cache_policy"] == "packed" else tr("复制到工作区")
            cache_note = tr("{0}：卷积权重缓存 {1} 已含在工作区下限。", strategy, size_text(cache.get('bytes')))
        else:
            cache_note = tr("直接读取常量，无需额外的卷积权重缓存。")
        self.deployment_note.set(cache_note + tr(" 设备速度与完整 Flash / RAM 需编译、实测。"))
        steps = [f"{index + 1}. {change_description(change)}" for index, change in enumerate(self.current.changes)]
        inherited = len(self._history(self.current)) - len(self.current.changes)
        history_note = tr("导入文件另含 {0} 条历史压缩记录；上表以本次导入文件为基线。\n\n", inherited) if inherited else ""
        self._set_text(self.compare, tr(GRAPH_CANDIDATE_HINT) if graph else history_note + tr("本次已应用的方法\n") +
                       ("\n".join(steps) if steps else tr("尚未应用压缩。CNN 可先尝试线性头 SVD；通道剪枝需验证精度。")))
        if graph:
            self.compare_quality.set(tr("导出后可用相同输入逐项核对 C 与 PyTorch 的输出。"))
        self._render_validation()

    @staticmethod
    def _history(session):
        inherited = getattr(session, "metadata", {}).get("studio_history", [])
        inherited = [item for item in inherited if isinstance(item, dict)] if isinstance(inherited, list) else []
        return inherited + session.changes

    @staticmethod
    def _same_dataset(first, second):
        if not isinstance(first, (str, os.PathLike)) or not isinstance(second, (str, os.PathLike)) or not first or not second:
            return False
        a, b = Path(first).expanduser().resolve(), Path(second).expanduser().resolve()
        a = a / "manifest.csv" if a.is_dir() else a
        b = b / "manifest.csv" if b.is_dir() else b
        return a == b or (a.exists() and b.exists() and os.path.samefile(a, b))

    def _render_validation(self):
        view = validation_view(self.validation)
        self.verdict.set(view["headline"])
        self.verdict_label.configure(foreground={"warning": "#b04b22", "good": ACCENT, "pending": INK}[view["tone"]])
        for key, variable in self.validation_values.items():
            variable.set(view[key])
        self.validation_scope.set(view["scope"])
        if self.current and self.current.spec and self.current.spec.architecture == "graph":
            self.validation_scope.set(tr(GRAPH_CANDIDATE_HINT))
        self.validation_errors.set(view["errors"])

    def _build_layer_search(self, parent):
        bar = tk.Frame(parent, bg="white", padx=12, pady=9)
        bar.pack(fill="x")
        tk.Label(bar, text=tr("查找"), fg=MUTED, bg="white").pack(side="left", padx=(0, 6))
        self.search_count = tk.StringVar(self.root)
        tk.Label(bar, textvariable=self.search_count, fg=MUTED, bg="white",
                 font=("Segoe UI", 9)).pack(side="right", padx=(7, 0))
        self.layer_search = ttk.Entry(bar, textvariable=self.layer_query, width=12)
        self.layer_search.pack(side="left", fill="x", expand=True)
        self.layer_search.bind("<Escape>", lambda _: self.layer_query.set(""))
        self.layer_search.bind("<Return>", lambda _: self._move_graph_selection(1))
        self.layer_search.bind("<Down>", lambda _: self._move_graph_selection(1))
        self.layer_search.bind("<Up>", lambda _: self._move_graph_selection(-1))
        self._view_traces.add(self.layer_query, self._filter_layers)
        self.graph_font = font.Font(root=self.root, family="Microsoft YaHei UI", size=10, weight="bold")
        self.shape_font = font.Font(root=self.root, family="Segoe UI", size=10)
        self.row_height = max(80, 3 * self.graph_font.metrics("linespace") + 24)

    def _build_tensor_search(self, tab):
        self.tensors_tab = tab
        bar = ttk.Frame(tab, padding=(10, 6))
        bar.pack(fill="x")
        ttk.Label(bar, text=tr("查找张量")).pack(side="left")
        self.tensor_query = tk.StringVar(self.root)
        self.tensor_search = ttk.Entry(bar, textvariable=self.tensor_query)
        self.tensor_search.pack(side="left", fill="x", expand=True, padx=8)
        self.tensor_search.bind("<Escape>", lambda _: self.tensor_query.set(""))
        ttk.Button(bar, text=tr("显示全部"), command=lambda: self.tensor_query.set("")).pack(side="right")
        self._view_traces.add(self.tensor_query, self._filter_tensors)

    def _open_group(self, event=None):
        selected = self.groups.selection()
        if not selected or not self.analysis or self.busy:
            return
        key = self.analysis["inventory"]["groups"][int(selected[0])]["name"]
        self.tensor_query.set(key + "." if key is not None else "")
        items = self.analysis["tensors"]
        if key is None:
            rows = [row for row in items if "." not in row["name"]]
        else:
            rows = [row for row in items if row["name"].startswith(key + ".")]
        self._show_tensors(rows)
        self.tabs.select(self.tensors_tab)

    def _filter_tensors(self, *_):
        if not self.analysis:
            return
        query = self.tensor_query.get().strip().casefold()
        rows = self.analysis["tensors"]
        if query:
            rows = [row for row in rows if query in row["name"].casefold()]
        self._show_tensors(rows)

    def _show_tensors(self, rows):
        self._set_text(self.tensor_details, "")
        self.tensor_rows = rows
        self.report_tables.replace_rows(self.tensors_tab, rows)
        if not rows:
            self._set_text(self.tensor_details, tr("没有匹配的张量。请更换关键词，或点击“显示全部”。"))

    def _find_layer(self, event=None):
        if self.analysis and not self.busy and (
                not self.analysis["supported"] or self.tabs.select() == str(self.tensors_tab)):
            self._select_step("import")
            self.tabs.select(self.tensors_tab)
            self.tensor_search.focus_set()
            self.tensor_search.selection_range(0, "end")
        elif self.analysis and self.analysis["layers"] and not self.busy:
            self._select_step("import")
            self.layer_search.focus_set()
            self.layer_search.selection_range(0, "end")
        return "break"

    def _filter_layers(self, *_):
        self._painted_view = None
        query = self.layer_query.get().strip().casefold()
        rows = self.analysis["layers"] if self.analysis else []
        self.visible_layers = [i for i, layer in enumerate(rows)
                               if not query or query in layer["name"].casefold() or query in layer["op"].casefold()]
        self.search_count.set(f"{len(self.visible_layers)} / {len(rows)}" if query else "Ctrl+F")
        if self.selected_layer is not None and self.selected_layer not in self.visible_layers:
            self._show_overview()
        self.graph.yview_moveto(0)
        self._draw_graph()

    def _move_graph_selection(self, direction):
        if self.visible_layers:
            if self.selected_layer in self.visible_layers:
                row = self.visible_layers.index(self.selected_layer) + direction
            else:
                row = 0 if direction > 0 else -1
            row %= len(self.visible_layers)
            self.graph.yview_moveto(row / len(self.visible_layers))
            self.show_layer(self.visible_layers[row])
        return "break"

    def _select_graph_row(self, event):
        self.graph.focus_set()
        row = int(self.graph.canvasy(event.y) // self.row_height)
        if 0 <= row < len(self.visible_layers):
            self.show_layer(self.visible_layers[row])

    def _scroll_graph(self, first, last):
        self._scrollbar(self.graph, self.graph_scroll, first, last)
        if self.visible_layers:
            self._paint_rows()

    def _draw_graph(self):
        if not self.analysis:
            return
        if not self.visible_layers:
            if self.analysis["layers"]:
                self._draw_empty(tr("没有匹配的节点\n按 Esc 清除搜索条件"))
            elif self.analysis.get("architecture") == "graph":
                self._draw_empty(tr("输出直接引用输入，此图没有中间算子"))
            else:
                self._draw_empty(tr("暂时无法还原计算图\n可在“张量参数”中查看权重"))
            return
        self.graph.configure(scrollregion=(0, 0, self.graph.winfo_width(), self.row_height * len(self.visible_layers)))
        self._paint_rows()

    @staticmethod
    def _fit_label(label, face, width):
        if face.measure(label) <= width:
            return label
        left, right = 0, len(label)
        while right - left > 1:
            pivot = (left + right) // 2
            if face.measure(label[:pivot] + "…") <= width:
                left = pivot
            else:
                right = pivot
        return label[:left] + "…"

    def _paint_rows(self) -> None:
        """Keep only the viewport. Scrolling by one row measures one new set of labels."""
        graph = self.graph
        right = max(140, graph.winfo_width() - 12)
        height = self.row_height
        first = max(0, int(graph.canvasy(0) // height))
        end = min(len(self.visible_layers), first + graph.winfo_height() // height + 2)
        view = (first, end, right, height, self.selected_layer)
        previous = self._painted_view
        if previous == view:
            return

        # A new model, filter, language or geometry invalidates row coordinates.
        if previous is None or previous[2:4] != view[2:4]:
            graph.delete("all")
            self._row_items.clear()
        else:
            for row in tuple(self._row_items):
                if not first <= row < end:
                    graph.delete(*self._row_items.pop(row))
                elif previous[-1] != self.selected_layer:
                    index = self.visible_layers[row]
                    if index in (previous[-1], self.selected_layer):
                        graph.itemconfigure(self._row_items[row][0], **self._row_style(index))

        for row in range(first, end):
            if row not in self._row_items:
                self._row_items[row] = self._draw_row(row, right)
        self._painted_view = view

    def _row_style(self, index: int) -> dict[str, str]:
        if self.selected_layer == index:
            return {"fill": "#eaf2ff", "outline": ACCENT}
        return {"fill": "white", "outline": DIVIDER}

    def _draw_row(self, row: int, right: int) -> list[int]:
        """Return canvas IDs with the selection background first."""
        graph = self.graph
        index = self.visible_layers[row]
        layer = self.analysis["layers"][index]
        height = self.row_height
        y = row * height
        items = [graph.create_rectangle(12, y, right, y + height - 3, **self._row_style(index))]
        share = (layer["macs"] or 0) / (self.analysis["summary"]["macs"] or 1)
        if share:
            items.append(graph.create_rectangle(
                12, y + height - 6, 12 + (right - 12) * share, y + height - 3, fill=ACCENT, outline=""))

        name, op = layer["name"], layer["op"]
        title = op if name.casefold() == op.casefold() else f"{op}    {name}"
        shapes = f"{shape_text(layer['input_shape'])}  →  {shape_text(layer['output_shape'])}"
        metrics = tr("MAC  {0}      参数  {1}", number(layer['macs']), number(layer['parameters']))
        lines = ((title, self.graph_font, INK), (shapes, self.shape_font, MUTED),
                 (metrics, self.shape_font, ACCENT))
        for line, (label, face, color) in enumerate(lines):
            items.append(graph.create_text(
                24, y + (line + 0.5) * (height - 12) / 3 + 4, anchor="w", font=face,
                text=self._fit_label(label, face, right - 35), fill=color))
        return items
    def _show_overview(self):
        self.inspector_title.set(tr("模型概览"))
        self.overview_button.pack_forget()
        self._set_text(self.details, self.overview)
        if self.selected_layer is not None:
            self.selected_layer = None
            self._draw_graph()

    def show_layer(self, index):
        if self.analysis and 0 <= index < len(self.analysis["layers"]):
            layer = self.analysis["layers"][index]
            self.selected_layer = index
            self.inspector_title.set(tr("节点详情"))
            self.overview_button.pack(side="right")
            if self.visible_layers:
                self._paint_rows()
            text = (tr(
                "{0} · {1}\n\n输入  {2}\n输出  {3}\n\n参数  {4}\n理论 MAC  {5}\n常量大小  {6}\n逻辑输出大小  {7}",
                layer['name'], layer['op'], shape_text(layer['input_shape']),
                shape_text(layer['output_shape']), number(layer['parameters']),
                number(layer['macs']), size_text(layer['weight_bytes']),
                size_text(layer.get('activation_bytes'))))
            if layer.get("attributes"):
                text += tr("\n\n算子设置\n") + "\n".join(f"{key}：{value}" for key, value in layer["attributes"].items())
            if layer.get("input_nodes"):
                text += tr("\n\n输入来自 ") + "、".join(layer["input_nodes"])
            if layer.get("parameter_roles"):
                text += tr("\n\n权重与张量名称\n") + "\n".join(f"{role} → {name}" for role, name
                                                       in layer["parameter_roles"].items())
            if layer.get("notes"):
                text += tr("\n\n部署备注\n") + "\n".join(layer["notes"])
            self._set_text(self.details, text)
            self._set_text(self.layer_details, text)

    def select_layer(self, event=None):
        selection = self.layers.selection()
        if selection:
            self.show_layer(int(selection[0]))

    def select_tensor(self, event=None):
        selection = self.tensors.selection()
        if selection and self.current:
            tensor = self.tensor_rows[int(selection[0])]
            values = self.current.state[tensor["name"]].detach().cpu().reshape(-1)[:32].tolist()
            self._set_text(self.tensor_details,
                           tr(
                               "{0}  ·  {1}  ·  {2}\n"
                               "{3} 个元素，{4}，零值 {5:.1f}%\n"
                               "取值范围 {6} ～ {7}\n"
                               "前 32 个值（预览）：",
                               tensor['name'], tensor['dtype'], shape_text(tensor['shape']),
                               number(tensor['elements']), size_text(tensor['bytes']),
                               100 * tensor['zero_fraction'], number(tensor['min']),
                               number(tensor['max'])) + json.dumps(values, ensure_ascii=False))

    def append_log(self, text, detail=None):
        timestamp = f"[{datetime.now():%H:%M:%S}] "
        self.log_events.append(timestamp + text.replace("\n", " · "))
        self.log_events = self.log_events[-8:]
        self.activity_title.set(tr("查看操作记录（最近 {0} 条）", len(self.log_events)))
        self._set_text(self.log, "\n".join(self.log_events))
        self.log.see("end")
        if detail is not None:
            if not isinstance(detail, str):
                detail = json.dumps(detail, ensure_ascii=False, indent=2)
            self.diagnostic_events.append(timestamp + text + "\n" + detail)
            self.diagnostic_events = self.diagnostic_events[-20:]
            self._set_text(self.diagnostics, "\n\n".join(self.diagnostic_events)[-100000:])

    def _open_joint(self):
        if self.busy:
            return
        self._require_model()
        if (self.current.spec.architecture != "graph" or self.precision.get() != "int8"
                or self.activation_policy.get() != "dynamic" or self.runtime_target.get() != "auto"):
            raise ValueError(tr("联合规划需要卷积或全连接图、INT8、动态激活与自动平台。静态整数重定标部署包请使用 Arm 编译与调度。"))
        if (self.export_limits.get("usage", "once") != "once"
                or self.export_limits.get("instances", 1) != 1):
            raise ValueError(tr("联合规划仅适用于单实例、单次推理。"))
        from .joint import JointDialog

        return JointDialog(self)

    def _open_schedule(self, *, measured=False):
        if not self.busy:
            from .scheduling import ScheduleDialog

            return ScheduleDialog(self, measured=measured)

    def _open_budget(self):
        """Compare the active model estimate with user-supplied device capacities."""
        if self.busy:
            return
        self._require_model()
        if self._estimate_changed():
            raise ValueError(tr("部署设置已更改，请在“量化与导出”中点击“更新资源估算”。"))

        window = tk.Toplevel(self.root, background=BACKGROUND, padx=18, pady=14)
        window.title(tr("检查部署预算"))
        window.transient(self.root)
        window.geometry("720x640")
        window.minsize(520, 380)
        title = f"{Path(self.current.source).name if self.current.source else tr('当前模型')}  ·  {self.precision.get().upper()}"
        ttk.Label(window, text=title, foreground=INK, font=("Microsoft YaHei UI", 11, "bold")).pack(fill="x")
        previous = self.export_limits.get("device")
        whole = tk.BooleanVar(window, previous is not None)
        reuse_input = tk.BooleanVar(window, bool(previous and previous.reuse_input))
        reuse_output = tk.BooleanVar(window, bool(previous and previous.reuse_output))
        stack = tk.StringVar(window, str(previous.stack_bytes / 1024)
                             if previous and previous.stack_bytes is not None else "")
        modes = ttk.Frame(window)
        modes.pack(fill="x", pady=(8, 0))
        ttk.Radiobutton(modes, text=tr("模型可用空间"), variable=whole, value=False).pack(side="left")
        ttk.Radiobutton(modes, text=tr("从设备总量估算"), variable=whole, value=True).pack(side="left", padx=12)
        form = ttk.Frame(window)
        form.pack(fill="x", pady=10)
        for column, heading in enumerate((tr("存储"), tr("总容量 (KiB)"), tr("预留 (KiB)"))):
            ttk.Label(form, text=heading, foreground=MUTED).grid(row=0, column=column, sticky="w", padx=4)
            form.columnconfigure(column, weight=int(column > 0))
        fields = []
        for row, label in enumerate(("Flash", "SRAM"), 1):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=4)
        for index, initial in enumerate(self.budget_values):
            entry = ttk.Entry(form, width=14)
            entry.insert(0, initial)
            entry.grid(row=1 + index % 2, column=1 + index // 2, padx=4, pady=3, sticky="ew")
            fields.append(entry)
        mode = tk.BooleanVar(window, self.export_limits.get("usage") == "stream")
        count = tk.StringVar(window, str(self.export_limits.get("instances", 1)))
        ttk.Label(form, text=tr("并发数")).grid(row=3, column=0, sticky="w", padx=4)
        number = ttk.Spinbox(form, from_=1, to=2147483647, textvariable=count, width=14)
        number.grid(row=3, column=1, sticky="ew", padx=4)
        streamed = ttk.Checkbutton(form, text=tr("连续流（包含状态）"), variable=mode)
        streamed.grid(row=3, column=2, sticky="w", padx=4)
        if not self.analysis["deployment"].get("streaming") and not mode.get():
            streamed.state(["disabled"])
        description = (tr("请预留代码、栈、输入输出等空间。参数共享，每个并发实例单独计算工作区。应用后，本次会话每次导出都将重新检查，超限时停止导出。"))
        if self._auto_goal() != "manual":
            description += tr(" 先排除超预算方案，再按当前目标比较，结果不代表实测耗时。")

        if self._has_resize():
            description += tr(" 空间不足时尝试让卷积直接读取放大前的数据，耗时可能增加。")
        extra = ttk.Frame(form)
        extra.grid(row=4, columnspan=3, sticky="ew", pady=6)
        ttk.Label(extra, text=tr("栈预留 (KiB)")).pack(side="left")
        ttk.Entry(extra, textvariable=stack, width=10).pack(side="left", padx=6)
        ttk.Checkbutton(extra, text=tr("复用输入缓冲区"), variable=reuse_input).pack(side="left")
        ttk.Checkbutton(extra, text=tr("复用输出缓冲区"), variable=reuse_output).pack(side="left")
        hint = ttk.Label(window, foreground=MUTED, wraplength=630)
        hint.pack(fill="x")
        actions = ttk.Frame(window)
        actions.pack(side="bottom", fill="x", pady=(8, 0))
        status = ttk.Label(actions, text=tr("请填写总容量。1 KiB = 1024 B"), foreground=MUTED)
        status.pack(side="left")
        output = self._text(window, height=7, wrap="char")
        scroll = ttk.Scrollbar(window, command=output.yview)
        output.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y", pady=(10, 0))
        output.pack(fill="both", expand=True, pady=(10, 0))

        def calculate(event=None, *, apply=False):
            values = tuple(entry.get() for entry in fields)
            try:
                limits = (review.device_limits(values, stack.get(), reuse_input.get(), reuse_output.get())
                          if whole.get() else export_limits(*values))
                from .analysis import analyze_session
                if not count.get().isascii() or not count.get().isdecimal():
                    raise ValueError(tr("并发数必须为正整数。"))
                instances = int(count.get())
                if not 1 <= instances <= 2147483647:
                    raise ValueError(tr("并发数超出范围。"))
                if instances != 1:
                    limits["instances"] = instances
                if mode.get():
                    limits["usage"] = "stream"
                report = self.analysis
                replan = bool(report["deployment"].get("optimization")) or any(
                    self.export_limits.get(key) != limits.get(key)
                    for key in ("instances", "usage", "device"))
                if replan:
                    options = self._report_options()
                    for key in ("instances", "usage", "ram_budget_bytes", "flash_budget_bytes", "device"):
                        options.pop(key, None)
                    report = analyze_session(self.current, **options | limits)
                if whole.get():
                    sizes = report["deployment"]["resources"]
                    text, exceeded = review.resource_text(sizes), sizes["status"] == "exceeded"
                    search = report["deployment"].get("optimization")
                    if search:
                        candidate = tr("候选方案 {0} / {1}   {2}",
                                       search["selected"] + 1, len(search["candidates"]), selection_summary(search))
                        text = candidate + "\n" + text
                else:
                    text, exceeded = deployment_budget(report, *values)
            except ValueError as error:
                self._set_text(output, str(error))
                status.configure(text=tr("请检查输入"), foreground="#b04b22")
                return
            # Reopening the dialog must show the limits used by the next export.
            if apply or not self.export_limits:
                self.budget_values = values
            if apply:
                self.export_limits = limits
                self.limit_button.configure(text=tr("部署预算已启用 · 修改…"))
                window.destroy()
                if replan:
                    self.reanalyze()
                return
            self._set_text(output, text)
            status.configure(text=tr("下界已超出预算") if exceeded else tr("下界未超限，仍需核对整机"),
                             foreground="#b04b22" if exceeded else ACCENT)

        def invalidate():
            self._set_text(output, "")
            status.configure(text=tr("输入已更改，请重新检查"), foreground=MUTED)
            return True

        validation = window.register(invalidate)
        def change_scope(*_):
            if whole.get():
                extra.grid()
                hint.configure(text=tr("输入输出按每实例独立的浮点缓冲区计算。已复用的缓冲区必须计入应用预留，栈单独填写。空白容量不检查。"))
            else:
                extra.grid_remove()
                hint.configure(text=description)
            invalidate()

        traces = WriteTraces(window)
        traces.add(whole, change_scope)
        change_scope()
        for var in (stack, reuse_input, reuse_output, count, mode):
            traces.add(var, lambda *_: invalidate())
        for entry in fields:
            entry.configure(validate="key", validatecommand=validation)

        def clear_limits():
            replan = bool(self.analysis["deployment"].get("optimization")) or any(
                key in self.export_limits for key in ("instances", "usage", "device"))
            self.export_limits = {}
            self.limit_button.configure(text=tr("检查部署预算…"))
            window.destroy()
            if replan:
                self.reanalyze()

        ttk.Button(actions, text=tr("应用到导出"), command=lambda: calculate(apply=True)).pack(side="right")
        if self.export_limits:
            ttk.Button(actions, text=tr("解除限制"), command=clear_limits).pack(side="right")
        ttk.Button(actions, text=tr("检查预算"), command=calculate, style="Accent.TButton").pack(side="right", padx=6)
        window.bind("<Return>", calculate)
        window.bind("<Escape>", lambda event: window.destroy())
        window.grab_set()
        fields[0].focus_set()
        if self.budget_values[0] or self.budget_values[1]:
            calculate()
        return window

    def _open_diagnostics(self):
        if self.diagnostic_window and self.diagnostic_window.winfo_exists():
            self.diagnostic_window.destroy()
        window = self.diagnostic_window = tk.Toplevel(self.root)
        window.title(tr("操作记录与诊断"))
        window.transient(self.root)
        window.geometry("680x420")
        body = self._text(window, wrap="char")
        scroll = ttk.Scrollbar(window, orient="vertical", command=body.yview)
        body.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        body.pack(fill="both", expand=True)
        history = "\n".join(self.log_events) if self.log_events else tr("暂无操作记录")
        self._set_text(body, tr("运行环境    {0}\n\n{1}\n\n", sys.executable, history) +
                       "\n\n".join(self.diagnostic_events)[-100000:])
        window.bind("<Escape>", lambda event: window.destroy())

    def _toggle_diagnostics(self):
        if self.show_diagnostics.get():
            self.show_activity.set(True)
            self._toggle_activity()
            self.diagnostics.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        else:
            self.diagnostics.pack_forget()

    def _toggle_activity(self):
        if self.show_activity.get():
            self.activity_panel.pack(fill="both", expand=True)
        else:
            self.activity_panel.pack_forget()
            self.show_diagnostics.set(False)
            self.diagnostics.pack_forget()

    def close(self):
        if self.closed:
            return
        if self.busy:
            messagebox.showinfo(tr("任务正在运行"), tr("请等待当前分析、验证或导出完成后关闭。"), parent=self.root)
            return
        self.closed = True
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
            self.poll_id = None
        # No model task remains. Release bound callbacks while Tcl is alive.
        self.executor.shutdown(wait=True, cancel_futures=True)
        self._discard_view()
        self.primary_action = self.secondary_action = None
        self.report_tables = None
        self.root.destroy()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Model Studio: analyze, prune, validate and export C")
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--input-length", type=int)
    parser.add_argument("--seq-length", type=int)
    parser.add_argument("--language", choices=tuple(i18n.LANGUAGES),
                        help="Start in Chinese (zh) or English (en) for this session")
    args = parser.parse_args(argv)
    root = tk.Tk()
    path = i18n.preference_path()
    language = args.language or i18n.read_language(path)
    application = ModelStudio(root, language=language, preferences=path)
    if args.checkpoint:
        application.model_path.set(args.checkpoint)
    if args.input_length is not None:
        application.input_length.set(str(args.input_length))
    if args.seq_length is not None:
        application.seq_length.set(str(args.seq_length))
    if args.checkpoint:
        root.after(100, application.import_model)
    root.mainloop()
    return 0
