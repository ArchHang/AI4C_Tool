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

from library_sources import RISCV_TARGETS
from .help_ui import help_icon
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
TARGETS = {"自动选择后端": "auto", "通用 C · 标量内核": "portable",
           "STM32F407 · 严格无 DSP": "stm32f407-no-dsp"}
TARGETS.update({f"RISC-V · {target.upper()}": target for target in RISCV_TARGETS})


def number(value):
    if value is None:
        return "未知"
    return f"{value:,}" if isinstance(value, int) else f"{value:.4g}"


def size_text(value):
    if value is None:
        return "未知"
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


_RECURRENT_POLICIES = {
    "逐步动态定标（推荐）": "dynamic",
    "固定隐藏步长（实验）": "bounded",
    "双路 Q28（实验）": "q28",
    "固定步长 + Q28（实验）": "bounded_q28",
}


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
    def __init__(self, root):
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
        self.activity_title = tk.StringVar(root, "查看操作记录")
        self.model_path = tk.StringVar(root)
        self.input_length = tk.StringVar(root)
        self.seq_length = tk.StringVar(root)
        self._dimension_path = None
        self.model_path.trace_add("write", self._reset_dimensions_on_file_change)
        self.precision = tk.StringVar(root, "int8")
        self.depthwise_mode = tk.StringVar(root, "tensor")
        self._depthwise_active = False
        self.deployment_goal = tk.StringVar(root, "balanced")
        self.affine_bits = tk.StringVar(root, "standard")
        self.scaling = tk.StringVar(root, "maxabs")
        self.cache_policy = tk.StringVar(root, "none")
        self.cache_budget = tk.StringVar(root)
        self.recurrent_block = tk.StringVar(root, "1")
        self.recurrent_policy = tk.StringVar(root, "dynamic")
        self.fixed_gates = tk.BooleanVar(root, False)
        self.activation_policy = tk.StringVar(root, "dynamic")
        self.runtime_target = tk.StringVar(root, "auto")
        self.calibration_method = tk.StringVar(root, "minmax")
        self.match_weights = tk.BooleanVar(root, False)
        self.protected_classes = tk.StringVar(root)
        self.static_head_profile = tk.StringVar(root)
        self.export_location = tk.StringVar(root)
        self.ptq_data = tk.StringVar(root)
        self.ptq_samples = tk.StringVar(root, "256")
        self.prefix = tk.StringVar(root, "ai_model")
        self.scale = tk.StringVar(root, str(1 / 255))
        self.zero_point = tk.StringVar(root, "0")
        self.pruning = tk.StringVar(root, "线性头 SVD（CNN）")
        self.amount = tk.StringVar(root, "20")
        self.dataset = tk.StringVar(root)
        self.verify_c = tk.BooleanVar(root, value=False)
        self.samples = tk.StringVar(root, "256")
        self.calibration = tk.StringVar(root)
        self.calibration_samples = tk.StringVar(root, "128")
        self.status = tk.StringVar(root, "就绪 · 导入模型开始分析")
        self.quality = tk.StringVar(root, "质量尚未评估")
        self.layer_query = tk.StringVar(root)
        self._painted_view = None
        self.visible_layers = []
        self.selected_layer = None
        self.diagnostic_window = None
        self.budget_values = ("", "", "0", "0")
        self.export_limits = {}
        self._build()
        for variable in (self.model_path, self.input_length, self.seq_length):
            variable.trace_add("write", self._sync_import_actions)
        for variable in (self.scale, self.zero_point, self.dataset, self.samples):
            variable.trace_add("write", self._invalidate_validation)
        for variable in (self.precision, self.depthwise_mode, self.scaling, self.cache_policy, self.cache_budget,
                         self.recurrent_block, self.activation_policy, self.calibration_method,
                         self.deployment_goal, self.affine_bits, self.recurrent_policy,
                         self.match_weights, self.fixed_gates):
            variable.trace_add("write", self._mark_estimate_pending)
        self.pruning.trace_add("write", self._sync_method_options)
        self.amount.trace_add("write", self._sync_method_options)
        self.activation_policy.trace_add("write", self._sync_ptq_options)
        self.calibration_method.trace_add("write", self._sync_ptq_options)
        self.match_weights.trace_add("write", self._sync_ptq_options)
        for variable in (self.runtime_target, self.prefix, self.ptq_data, self.scale, self.zero_point, self.dataset):
            variable.trace_add("write", self._refresh_deployment)
        for variable in (self.runtime_target, self.precision):
            variable.trace_add("write", self._sync_graph_controls)
        self.depthwise_mode.trace_add("write", self._sync_ptq_options)
        self.recurrent_block.trace_add("write", self._sync_ptq_options)
        self.root.bind("<Control-o>", lambda event: self._open_checkpoint())
        self.root.bind("<Control-f>", self._find_layer)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_id = None

    def _build(self):
        self.root.title("Model Studio · 模型分析与 C 部署")
        menu = tk.Menu(self.root)
        files_menu = tk.Menu(menu, tearoff=False)
        files_menu.add_command(label="打开模型…", accelerator="Ctrl+O", command=self._open_checkpoint)
        files_menu.add_command(label="导出 C 模型…", accelerator="Ctrl+E", command=self._export_shortcut)
        menu.add_cascade(label="文件", menu=files_menu)
        tools_menu = tk.Menu(menu, tearoff=False)
        tools_menu.add_command(label="从训练权重准备计算图…", command=self.open_preparation)
        tools_menu.add_command(label="查找算子", accelerator="Ctrl+F", command=self._find_layer)
        tools_menu.add_command(label="检查部署预算…", command=lambda: self._guard(self._open_budget))
        tools_menu.add_command(label="RAM 与 Flash 联合规划…", command=lambda: self._guard(self._open_joint))
        tools_menu.add_command(label="Arm 编译与调度…", command=lambda: self._guard(self._open_schedule))
        tools_menu.add_command(label="操作记录与诊断…", command=self._open_diagnostics)
        menu.add_cascade(label="工具", menu=tools_menu)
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
        outer = ttk.Frame(self.root)
        outer.pack(fill="both", expand=True)
        self._build_sidebar(outer)

        main = self.workspace = ttk.Frame(outer, padding=(18, 12))
        main.pack(side="left", fill="both", expand=True)
        head = ttk.Frame(main)
        head.pack(fill="x")
        self.workspace_heading = tk.StringVar(self.root, "模型工作台")
        ttk.Label(head, textvariable=self.workspace_heading, font=("Microsoft YaHei UI", 16, "bold")).pack(side="left")
        self.quality_tag = ttk.Label(head, textvariable=self.quality, foreground=ACCENT,
                                     wraplength=260, justify="right")
        self.subtitle = ttk.Label(main, text="导入模型，查看结构和资源，再比较优化候选。", wraplength=950)
        self.subtitle.configure(foreground=MUTED)
        self.subtitle.pack(fill="x", pady=(3, 10))
        cards = self.metric_cards = ttk.Frame(main)
        self.card_values = {}
        self.metric_font = font.Font(root=self.root, family="Segoe UI", size=16, weight="bold")
        for index, (key, title) in enumerate((
            ("total_parameters", "模型参数"),
            ("macs", "乘加次数 MAC"),
            ("deployed_parameter_bytes", "参数占用"),
            ("workspace_bytes_lower_bound", "工作区下限"),
        )):
            cards.columnconfigure(index, weight=1, uniform="metrics")
            card = tk.Frame(cards, bg="white", highlightbackground=DIVIDER, highlightcolor=DIVIDER, highlightthickness=1,
                            padx=11, pady=7)
            card.grid(row=0, column=index, sticky="nsew", padx=(0, 8 if index < 3 else 0))
            header = tk.Frame(card, bg="white")
            header.pack(fill="x")
            tk.Label(header, text=title, bg="white", fg=MUTED, anchor="w").pack(side="left")
            if index == 3:
                self._help(header, HELP["metrics"])
            value = tk.StringVar(self.root, "—")
            self.card_values[key] = value
            tk.Label(card, textvariable=value, bg="white", fg=INK, font=self.metric_font, anchor="w").pack(fill="x")
        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill="both", expand=True)
        graph_tab, layers_tab, tensors_tab, compare_tab, verify_tab, deploy_tab = [ttk.Frame(self.tabs) for _ in range(6)]
        for tab, title in zip((graph_tab, layers_tab, tensors_tab, compare_tab, verify_tab, deploy_tab),
                              ("模型结构", "逐层分析", "张量参数", "优化对比", "验证结果", "部署预览")):
            self.tabs.add(tab, text=title)
        self.graph_tab, self.verify_tab, self.compare_tab = graph_tab, verify_tab, compare_tab
        self.step_tabs = {"import": (graph_tab, layers_tab, tensors_tab),
                          "optimize": (compare_tab, verify_tab), "export": (deploy_tab,)}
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
        self.inspector_title = tk.StringVar(self.root, "模型概览")
        inspector_header = tk.Frame(inspector, bg="white", padx=13, pady=8)
        inspector_header.pack(fill="x")
        self.overview_button = ttk.Button(inspector_header, text="返回概览", command=self._show_overview)
        tk.Label(inspector_header, textvariable=self.inspector_title, fg=INK, bg="white",
                 font=("Microsoft YaHei UI", 11, "bold")).pack(side="left")
        ttk.Separator(inspector).pack(fill="x")
        self.prepare_button = ttk.Button(inspector, text="补充训练模型结构…",
                                         command=self.open_preparation, style="Accent.TButton")
        self.controls.append((self.prepare_button, "normal"))
        self.details = self._text(inspector, width=20, wrap="char")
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
            ("name", "层", 130), ("op", "算子", 150), ("input", "输入", 125),
            ("output", "输出", 125), ("params", "参数", 90), ("macs", "MAC", 110),
            ("share", "MAC占比", 85), ("weights", "常量负载", 110)))
        self.layers.bind("<<TreeviewSelect>>", self.select_layer)
        self.layer_details = self._text(layers_tab, height=5)
        self.layer_details.pack(fill="x", pady=7)
        self.tensors = self._tree(tensors_tab, (
            ("name", "张量", 220), ("shape", "维度", 140), ("dtype", "类型", 110),
            ("elements", "元素", 90), ("bytes", "字节", 100), ("zeros", "零比例", 85),
            ("min", "最小", 100), ("max", "最大", 100)))
        self.tensor_details = self._text(tensors_tab, height=6)
        self.tensor_details.pack(fill="x", pady=7)
        self.tensors.bind("<<TreeviewSelect>>", self.select_tensor)
        self.report_tables = ReportTables(
            self.tabs,
            (layers_tab, self.layers, "layers", self._layer_values),
            (tensors_tab, self.tensors, "tensors", self._tensor_values),
        )
        self.compare_headline = tk.StringVar(self.root, "尚未生成优化候选")
        comparison_head = ttk.Frame(compare_tab, padding=(10, 9))
        comparison_head.pack(fill="x")
        ttk.Label(comparison_head, textvariable=self.compare_headline,
                  font=("Microsoft YaHei UI", 12, "bold")).pack(side="left")
        button = ttk.Button(comparison_head, text="验证当前候选 →", command=lambda: self.tabs.select(self.verify_tab))
        button.pack(side="right")
        self.controls.append((button, "normal"))
        benefits = ttk.Frame(compare_tab, padding=(10, 0))
        benefits.pack(fill="x")
        self.benefit_values = {}
        self.benefit_labels = {}
        for index, (key, title) in enumerate((("deployed_parameter_bytes", "常量负载变化"),
                                             ("macs", "理论乘加变化"),
                                             ("workspace_bytes_lower_bound", "工作区下界变化"))):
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
        self.compare_quality = tk.StringVar(self.root, "质量尚未验证")
        self.compare_quality_label = ttk.Label(compare_tab, textvariable=self.compare_quality,
                                               wraplength=850, padding=(12, 9))
        self.compare_quality_label.pack(fill="x")
        self.compare_table = self._tree(compare_tab, (
            ("metric", "资源指标", 140), ("original", "导入基线", 140),
            ("candidate", "当前候选", 140), ("change", "变化", 160)), height=4, expand=False)
        for column in self.compare_table["columns"]:
            self.compare_table.column(column, stretch=True)
        note = ttk.Frame(compare_tab, padding=(10, 6))
        note.pack(fill="x")
        self.deployment_note = tk.StringVar(self.root, "静态资源估算 · 设备速度、Flash 与整机 RAM 需编译和实测。")
        ttk.Label(note, textvariable=self.deployment_note, foreground="#65778c", wraplength=790).pack(side="left")
        self._help(note, HELP["metrics"])
        self.compare = self._text(compare_tab, height=3)
        self.compare.pack(fill="both", expand=True, padx=10, pady=(0, 9))
        ttk.Label(verify_tab, text="独立数据验证", font=("Microsoft YaHei UI", 13, "bold"),
                  padding=(10, 12)).pack(anchor="w")
        data = ttk.Frame(verify_tab, padding=10)
        data.pack(fill="x")
        ttk.Label(data, text="验证数据 (.npy / .npz / manifest.csv)").grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(data, textvariable=self.dataset)
        entry.grid(row=1, column=0, sticky="ew", padx=(0, 8))
        self.controls.append((entry, "normal"))
        data.columnconfigure(0, weight=1)
        button = ttk.Button(data, text="选择…", command=self.choose_dataset)
        button.grid(row=1, column=1)
        self.controls.append((button, "normal"))
        ttk.Label(data, text="最多样本").grid(row=0, column=2, padx=12)
        entry = ttk.Entry(data, textvariable=self.samples, width=8)
        entry.grid(row=1, column=2, padx=12)
        self.controls.append((entry, "normal"))
        button = self.evaluate_button = ttk.Button(data, text="运行 FP32 对比", command=self.evaluate, style="Accent.TButton")
        button.grid(row=1, column=3)
        self.controls.append((button, "normal"))
        check = ttk.Checkbutton(
            data, variable=self.verify_c,
            text="导出前用本机 GCC 验证生成的 C，使用上方文件的全部样本（可选）",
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
        for key, title in (("reference", "原始准确率"), ("candidate", "候选准确率"),
                           ("delta", "准确率变化"), ("agreement", "预测一致率")):
            item = tk.Frame(quality_cards, bg="white", padx=10, pady=10)
            item.pack(side="left", fill="both", expand=True, padx=(0, 6))
            tk.Label(item, text=title, bg="white", fg="#65778c").pack(anchor="w")
            variable = tk.StringVar(self.root, "—")
            self.validation_values[key] = variable
            tk.Label(item, textvariable=variable, bg="white", fg=INK,
                     font=("Microsoft YaHei UI", 15, "bold")).pack(anchor="w", pady=(7, 0))
        self.validation_scope = tk.StringVar(self.root)
        self.validation_errors = tk.StringVar(self.root)
        ttk.Label(verify_tab, textvariable=self.validation_scope, padding=(10, 8), wraplength=900).pack(fill="x")
        ttk.Label(verify_tab, textvariable=self.validation_errors, padding=(10, 0), foreground="#65778c").pack(fill="x")
        history_head = ttk.Frame(verify_tab, padding=(10, 3))
        history_head.pack(fill="x")
        ttk.Checkbutton(history_head, textvariable=self.activity_title, variable=self.show_activity,
                        command=self._toggle_activity).pack(side="left")
        ttk.Checkbutton(history_head, text="展开技术诊断", variable=self.show_diagnostics,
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
        self._set_text(self.details, "导入由 save_graph_checkpoint 保存的模型，查看每个算子的输入、输出、权重和计算量。")
        self._draw_empty("导入模型开始分析")
        # Tk does not bubble wheel events through parent frames. Give every
        # sidebar child a shared bindtag so entries/buttons also scroll it.
        wheel_tag = "StudioSidebarWheel"
        self.root.bind_class(wheel_tag, "<MouseWheel>", self._scroll_sidebar)
        def tag_children(widget):
            widget.bindtags((wheel_tag,) + widget.bindtags())
            for child in widget.winfo_children():
                tag_children(child)
        tag_children(self.side_host)
        self._select_step("import")
        self._show_welcome()
        self.root.bind("<Control-e>", self._export_shortcut)
        self.root.bind("<Configure>", self._responsive_sidebar, add="+")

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
        tk.Label(form, text="将 PyTorch 模型导出为 C", bg=BACKGROUND, fg=INK,
                 font=("Microsoft YaHei UI", 22, "bold")).pack()
        tk.Label(form, text="打开模型，查看内存用量，再导出可编译的 C 代码。", bg=BACKGROUND,
                 fg=MUTED, font=("Microsoft YaHei UI", 11)).pack(pady=(6, 24))
        choices = tk.Frame(form, bg=BACKGROUND)
        choices.pack()
        for index, (title, detail, action, command) in enumerate((
            ("打开 .pth 或 .pt", "先自动识别模型结构。\n识别不了时，仍可查看权重。", "选择模型文件…   Ctrl+O",
             self._open_checkpoint),
            ("用训练代码补全结构", "适用于只保存了权重的文件。\n需要模型构造函数和输入形状。", "选择训练代码和权重…",
             self.open_preparation),
        )):
            choices.columnconfigure(index, weight=1, uniform="choices")
            card = tk.Frame(choices, bg="white", highlightbackground=DIVIDER, highlightcolor=DIVIDER, highlightthickness=1,
                            padx=21, pady=20)
            card.grid(row=0, column=index, padx=7, sticky="nsew")
            tk.Label(card, text=title, bg="white", fg=INK,
                     font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
            tk.Label(card, text=detail, bg="white", fg=MUTED, justify="left",
                     anchor="nw").pack(fill="x", pady=(7, 20))
            style = "Accent.TButton" if index == 0 else "Side.TButton"
            button = ttk.Button(card, text=action, style=style, command=command)
            button.pack(side="bottom", fill="x")
            self.controls.append((button, "normal"))
            if index == 0:
                self.welcome_open = button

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
            if int(self.side_host.cget("width")) != width:
                self.side_host.configure(width=width)
                self.brand_label.configure(font=("Segoe UI", 13 if narrow else 15, "bold"))
                self.metric_font.configure(size=13 if narrow else 16)
                self.workspace.configure(padding=(10, 9) if narrow else (18, 12))

    def _build_sidebar(self, outer):
        """Only the current step scrolls; its primary actions stay visible."""
        self.side_host = tk.Frame(outer, bg=SIDEBAR, width=286)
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
        for key, label in (("import", "导入与分析"), ("optimize", "压缩与验证"), ("export", "量化与导出")):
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
        self.side_primary = self._button(actions, "导入并分析", lambda: self.primary_action(), accent=True)
        self.side_secondary = self._button(actions, "重新分析当前文件", lambda: self.secondary_action())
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
        self._button(source, "打开其他模型…", self._open_checkpoint)
        source_path = self._foldout(source, "path", "模型路径")
        path_entry = self._entry(source_path, self.model_path)
        path_entry.bind("<Return>", lambda event: self.import_model())
        import_options = self._foldout(source, "import", "补充权重文件的输入尺寸")
        self.import_dimensions = import_options.master
        self._field(import_options, "一维 CNN 输入宽度（可选）", self.input_length)
        self._field(import_options, "RNN / LSTM 序列长度（可选）", self.seq_length)

        optimize = self.side_pages["optimize"]
        self.pruning_box = self._field(optimize, "压缩 / 剪枝方法", self.pruning, tuple(METHODS), help_text=HELP["pruning"])
        self.method_hint = tk.StringVar(self.root)
        method_label = tk.Label(optimize, textvariable=self.method_hint, bg=SIDEBAR, fg="#bacfe9", justify="left",
                                anchor="w", font=("Microsoft YaHei UI", 9))
        method_label.pack(fill="x", pady=(5, 9))
        optimize.bind("<Configure>", lambda e: method_label.configure(wraplength=max(100, e.width - 4)))
        self.calibration_anchor = self._field(optimize, "请求压缩比例 (%)", self.amount, help_text=HELP["amount"])
        self.calibration_panel = tk.Frame(optimize, bg=SIDEBAR)
        self._field(self.calibration_panel, "独立校准输入", self.calibration, help_text=HELP["calibration"])
        self._button(self.calibration_panel, "选择校准数据…", self.choose_calibration)
        calibration_options = self._foldout(self.calibration_panel, "calibration", "校准与输入预处理")
        self._field(calibration_options, "最多校准样本 (1～128)", self.calibration_samples)
        self._input_fields(calibration_options)

        deploy = self.side_pages["export"]
        self._field(deploy, "部署平台", self.runtime_target, TARGETS, help_text=HELP["target"])
        self.precision_box = self._field(deploy, "导出精度", self.precision, PRECISIONS, help_text=HELP["precision"])
        self.goal_host = tk.Frame(deploy, bg=SIDEBAR)
        self.goal_box = self._field(self.goal_host, "优化目标", self.deployment_goal,
                                    DEPLOYMENT_GOALS, help_text=HELP["goal"])
        quantization = self._foldout(deploy, "quantization", "量化与校准")
        self.quantization_host = quantization.master
        self.scaling_host = tk.Frame(quantization, bg=SIDEBAR)
        self.scaling_host.pack(fill="x")
        self.scaling_box = self._field(self.scaling_host, "权重量化方法", self.scaling, SCALINGS,
                                      help_text=lambda: HELP[self.scaling.get()])
        self.match_check = ttk.Checkbutton(self.scaling_host, variable=self.match_weights,
                                           style="Side.TCheckbutton", text="用训练样本优化权重步长")
        self.controls.append((self.match_check, "normal"))
        self.match_fields = tk.Frame(self.scaling_host, bg=SIDEBAR)
        self._field(self.match_fields, "独立训练样本（需 GCC）", self.ptq_data,
                    help_text="导出时编译多份 C，用输出误差对比权重步长。每四条留一条复核，"
                              "没有改善就保留所选方法。每条输入均清空状态，不适合连续流。")
        self._button(self.match_fields, "选择 .npy 或 .npz…", self.choose_ptq_data)
        self._field(self.match_fields, "最多使用样本数（至少 16）", self.ptq_samples)
        self.depthwise_host = tk.Frame(quantization, bg=SIDEBAR)
        self.depthwise_box = self._field(self.depthwise_host, "深度卷积", self.depthwise_mode,
                                        DEPTHWISE_MODES, help_text=HELP["depthwise"])
        self.cnn_options = tk.Frame(quantization, bg=SIDEBAR)
        self.ptq_anchor = self._field(self.cnn_options, "激活量化", self.activation_policy,
            {"动态 · 逐样本": "dynamic", "静态 · 训练样本校准": "static"}, help_text=HELP["activations"])
        self.ptq_panel = tk.Frame(self.cnn_options, bg=SIDEBAR)
        self.method_box = self._field(self.ptq_panel, "校准方法", self.calibration_method,
                    {"范围定标 · MinMax": "minmax", "输出重建 · 免标签": "reconstruct",
                     "范围搜索 · LP3": "lp3",
                     "均衡校准 · 需标签": "balanced"},
                    help_text=HELP["calibration_method"])
        self.protection_panel = tk.Frame(self.ptq_panel, bg=SIDEBAR)
        self._field(self.protection_panel, "保护类别（可选，如 2,3）", self.protected_classes)
        head_panel = self._foldout(self.protection_panel, "static_head", "使用已拟合的分类头")
        self._field(head_panel, "分类头校准文件（可选）", self.static_head_profile,
                    help_text=HELP["static_head_profile"])
        self._button(head_panel, "选择分类头 JSON…", self.choose_static_head_profile)
        self._field(self.ptq_panel, "训练集或代表性校准子集", self.ptq_data)
        self._button(self.ptq_panel, "选择量化校准文件…", self.choose_ptq_data)
        self._field(self.ptq_panel, "最多使用样本数", self.ptq_samples)
        kernel_options = self._foldout(deploy, "kernels", "内存与算子设置")
        self.kernel_options_host = kernel_options.master
        self.coefficient_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self._field(self.coefficient_fields, "静态 INT8 定点系数", self.affine_bits,
                    {"按优化目标选择": "standard", "要求自适应小数位": "adaptive"},
                    help_text=HELP["adaptive"])
        self.cache_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self.projection_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self.feedback_fields = tk.Frame(kernel_options, bg=SIDEBAR)
        self.feedback_box = self._field(
            self.feedback_fields, "循环投影与隐藏状态", self.recurrent_policy,
            _RECURRENT_POLICIES, help_text=HELP["recurrent_policy"])
        self.gate_check = ttk.Checkbutton(kernel_options, variable=self.fixed_gates,
                                          style="Side.TCheckbutton", text="门函数查表（增加 1,028 B）")
        self.controls.append((self.gate_check, "normal"))
        self.cache_box = self._field(self.cache_fields, "INT8 卷积权重读取", self.cache_policy, CACHE_POLICIES, help_text=HELP["cache"])
        self.cache_budget_box = self._field(self.cache_fields, "权重缓存预算（字节，留空用默认值）", self.cache_budget)
        self.recurrent_box = self._field(self.projection_fields, "INT8 循环层的输入投影", self.recurrent_block,
                    {"自动 · 按预算复用": "auto", "逐步 · 最小工作区": "1",
                     "两步 · 复用权重": "2"}, help_text=HELP["recurrent_block"])
        self.estimate_button = self._button(deploy, "更新资源估算", self.reanalyze)
        self.limit_button = self._button(deploy, "检查部署预算…", lambda: self._guard(self._open_budget))
        input_options = self._foldout(deploy, "export", "输入预处理与 C 接口")
        self._input_fields(input_options)
        self._field(input_options, "C 符号前缀", self.prefix)
        verify = self._foldout(deploy, "verification", "导出前验证 C 代码")
        self.verify_check = ttk.Checkbutton(verify, variable=self.verify_c, style="Side.TCheckbutton",
                                            text="使用本机 GCC 运行验证")
        self.verify_check.pack(fill="x")
        self.controls.append((self.verify_check, "normal"))
        self.verification_fields = tk.Frame(verify, bg=SIDEBAR)
        self._field(self.verification_fields, "独立验证数据", self.dataset,
                    help_text="验证使用全部样本。请选择与校准数据分开的文件，结果会写入 manifest.json。")
        self._button(self.verification_fields, "选择验证文件…", self.choose_dataset)
        self.verify_c.trace_add("write", self._sync_verification)
        self._button(deploy, "保存分析 JSON / CSV…", self.save_report)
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
        self._field(parent, "输入量化步长 scale", self.scale, help_text=HELP["input"])
        self._field(parent, "输入零点 zero point", self.zero_point)

    def _select_step(self, step):
        self.current_step = step
        for key, page in self.side_pages.items():
            page.pack_forget()
            self.step_buttons[key].configure(bg="#2c5187" if key == step else SIDEBAR,
                                             fg="white" if key == step else "#b7c9da")
        self.side_pages[step].pack(fill="x")
        self.side_secondary.pack(fill="x", pady=3)
        primary, secondary, hint = {
            "import": (("量化与导出 →", lambda: self._select_step("export")), ("重新分析当前文件", self.import_model), ""),
            "optimize": (("生成优化候选", self.prune), ("恢复原始模型", self.restore),
                         "保留导入基线，可随时恢复。"),
            "export": (("导出 C 模型…", self.export_c), ("另存候选 .pth…", self.save_candidate),
                       "将自动建立独立的导出目录。"),
        }[step]
        self.primary_action, self.secondary_action = primary[1], secondary[1]
        self.side_primary.configure(text=primary[0])
        self.side_secondary.configure(text=secondary[0])
        self.step_action_hint.set(hint)
        self.side_canvas.yview_moveto(0)
        active = self.step_tabs[step]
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
        if ready and self.current.spec and self.current.spec.architecture == "graph":
            self.import_dimensions.pack_forget()
        else:
            self.import_dimensions.pack(fill="x", pady=(8, 5))
        if ready:
            if self.current.spec:
                text, command = "量化与导出 →", lambda: self._select_step("export")
                hint = ("Ctrl+E 直接导出 C 模型" if self.current.spec.architecture == "graph"
                        else "可直接部署，或先进入「压缩与验证」。")
            else:
                text, command, hint = "补充训练模型结构…", self.open_preparation, "已读取参数，补充模型结构后即可部署。"
            self.side_secondary.pack(fill="x", pady=3)
        elif fields[0]:
            text, command = "重新分析当前文件", self.import_model
            hint = "输入设置已更改。" if self.current else "请检查文件或输入尺寸，再重新分析。"
            self.side_secondary.pack_forget()
        else:
            text, command, hint = "打开模型文件…", self._open_checkpoint, ""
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
        self.root.bind_class(tag, "<MouseWheel>", wheel)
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
        tk.Label(self.export_receipt, text="最近一次导出", bg="#e2f2eb", fg="#175843",
                 anchor="w", font=("Microsoft YaHei UI", 12, "bold")).pack(fill="x")
        self.export_summary = tk.StringVar(self.root)
        note = tk.Label(self.export_receipt, textvariable=self.export_summary, anchor="w", justify="left",
                        bg="#e2f2eb", fg=INK)
        note.pack(fill="x", pady=(2, 5))
        self.export_receipt.bind("<Configure>", lambda e: note.configure(wraplength=max(100, e.width - 32)))
        ttk.Entry(self.export_receipt, textvariable=self.export_location, state="readonly").pack(fill="x")
        buttons = tk.Frame(self.export_receipt, bg="#e2f2eb")
        buttons.pack(fill="x", pady=(8, 0))
        self.open_export = ttk.Button(buttons, text="打开输出文件夹", command=self._open_export_folder,
                                      style="Accent.TButton")
        self.open_export.pack(side="left")
        ttk.Button(buttons, text="复制路径", command=self._copy_export_path).pack(side="left", padx=(6, 0))
        self.export_heading = tk.Frame(panel, bg="white")
        self.export_heading.pack(fill="x", pady=(0, 6))
        tk.Label(self.export_heading, text="部署设置", bg="white", fg=INK,
                 font=("Microsoft YaHei UI", 13, "bold")).pack(side="left")
        self.preview_status = tk.Label(self.export_heading, padx=9, pady=3, font=("Microsoft YaHei UI", 9))
        self.preview_status.pack(side="right")
        self.deploy_values = {}
        for key, title in (("target", "目标平台"), ("precision", "计算精度"), ("kernel", "执行方式"),
                           ("check", "本机验证"), ("interface", "调用函数"), ("input", "输入格式"), ("files", "输出文件")):
            if key == "interface":
                tk.Frame(panel, bg=DIVIDER, height=1).pack(fill="x", pady=(8, 10))
                tk.Label(panel, text="接入 C 工程", bg="white", fg=INK, anchor="w",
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
                raise ValueError("找不到导出目录，请检查文件夹是否已移动。")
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
            self.status.set("已复制导出目录")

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
        byte_input = f"{prefix}_run_int8 接收 uint8，步长 {scale}，零点 {self.zero_point.get()}"
        files = "model.c、model.h、example.c"
        if arch != "graph":
            files += "、runtime/"
        block = self.recurrent_block.get()
        projection = "自动安排输入投影" if block == "auto" else block + " 步输入投影"
        info = {"interface": f"{prefix}_init  /  {prefix}_run",
                "input": "FP32" if precision == "fp32" else f"{prefix}_run 接收 FP32\n{byte_input}",
                "target": display(TARGETS, target), "precision": display(PRECISIONS, precision),
                "kernel": "FP32" if precision == "fp32" else
                          (("静态 " + self.calibration_method.get() if static else "动态定标") + " · " +
                           display(CACHE_POLICIES, cache) if arch == "cnn" else
                           (projection if arch else "按模型结构选择")),
                "files": files + "\nREADME.txt、manifest.json、analysis.json"}
        if arch == "graph":
            backend = "编译时选择内核" if target == "auto" else "可移植标量"
            if target in RISCV_TARGETS:
                backend = {"portable": "RISC-V 标量", "rvv": "RVV 向量",
                           "nuclei_dsp": "芯来 DSP"}[RISCV_TARGETS[target].backend]
            policy = "FP32"
            if precision != "fp32":
                width = "INT16" if precision == "int16" else "INT8"
                policy = ("静态 " if static else "动态 ") + width
                if static and self.calibration_method.get() == "reconstruct":
                    policy += " · 输出重建"
                elif static and self.calibration_method.get() == "lp3":
                    policy += " · LP3 范围搜索"
                elif self.match_weights.get():
                    policy += " · 权重步长优选"
                if self.depthwise_mode.get() == "fp32":
                    policy += " · 深度卷积 FP32"
                elif self.depthwise_mode.get() == "channel":
                    policy += " · 深度卷积逐通道定标"
                elif self._depthwise_active:
                    policy += " · 深度卷积整张量（需验证精度）"
                policy += " · " + display(DEPLOYMENT_GOALS, self.deployment_goal.get())
                if self.affine_bits.get() == "adaptive":
                    policy += " · 自适应小数位"
                if self.recurrent_policy.get() != "dynamic":
                    policy += " · " + display(_RECURRENT_POLICIES, self.recurrent_policy.get())
                if self.fixed_gates.get():
                    policy += " · Q20 门函数"
            info["kernel"] = f"{backend} · {policy}"
        if precision != "fp32" and self.scaling_host.winfo_manager():
            info["precision"] += "   ·   权重 " + display(SCALINGS, self.scaling.get())
        verify_path = self.dataset.get().strip()
        info["check"] = "未开启"
        if self.verify_c.get():
            info["check"] = "GCC   ·   " + (Path(verify_path).name or "请选择验证文件")
        for key, value in info.items():
            self.deploy_values[key].set(value)
        if not arch:
            note = "先导入具有已知计算图的模型，再选择目标平台和导出精度。"
        elif self.fixed_gates.get():
            note = "量化分支用同一张表近似 Tanh 和 Sigmoid。请用独立数据验证，连续流还需测试长时间状态累积。"
        elif self.recurrent_policy.get() != "dynamic":
            note = "实验选项可能改变预测。长期连续输入建议保留逐步动态定标。"
        elif (static or self.match_weights.get()) and not self.ptq_data.get().strip():
            note = "请选择与推理预处理一致的训练输入。通用图使用 .npy 或 .npz 文件。"
        elif target in RISCV_TARGETS:
            flags = " ".join(RISCV_TARGETS[target].flags)
            note = f"编译和链接使用 {flags}。请核对芯片扩展和启动配置，详见 README.txt。"
        elif arch == "graph" and target != "stm32f407-no-dsp":
            note = "按 README.txt 编译 model.c，并用训练时的输入布局和预处理核对输出。"
        elif target != "auto" and cache == "packed":
            note = "当前目标使用标量内核。请在内核设置中选择常量直读或复制到 RAM。"
        elif target == "stm32f407-no-dsp":
            note = "F407 使用标量 Thumb-2。按导出 README 中的 CPU 和软浮点 ABI 参数编译、链接整个固件。"
        else:
            note = "导出后按 README 编译运行库，再用独立输入核对 C 模型输出。"
        pending = bool(arch and self.analysis and self._estimate_changed())
        issue = ""
        if (static or self.match_weights.get()) and not self.ptq_data.get().strip():
            issue = "缺少校准数据"
        elif self.verify_c.get() and not verify_path:
            issue = "缺少验证数据"
            note = "请展开“导出前验证 C 代码”，选择独立的验证文件。"
        if self.analysis and arch and not pending:
            search = self.analysis.get("deployment", {}).get("optimization")
            if search:
                choice = search["candidates"][search["selected"]]
                summary = (f"工作区 {choice['workspace_bytes']:,} B，"
                           f"参数数组 {choice['parameter_bytes']:,} B。")
                decision = selection_summary(search)
                if decision:
                    summary = decision + "。" + summary
                if choice["replay_macs"]:
                    summary += f"预计额外重算 {choice['replay_macs']:,} 次乘加。"
                if not choice["fits_budget"]:
                    issue = "超出部署预算"
                    summary = "全部候选均超出预算，已阻止导出。" + summary
                note = summary + "\n" + note
        if pending or issue:
            self.preview_status.configure(text=issue or "请更新资源估算", bg="#fff1d8", fg="#834600")
        else:
            self.preview_status.configure(text="资源已估算" if arch else "等待导入", bg="#edf4ff", fg=ACCENT)
        self.deploy_guidance.set(note)

    def _sync_method_options(self, *args):
        if self.current and self.current.spec and self.current.spec.architecture == "graph":
            self.method_hint.set(GRAPH_CANDIDATE_HINT)
            self.calibration_panel.pack_forget()
            return
        method = METHODS.get(self.pruning.get(), self.pruning.get())
        self.method_hint.set(METHOD_HINTS.get(method, "请查看方法帮助，并验证候选精度。"))
        try:
            zero_ratio = float(self.amount.get()) == 0
        except ValueError:
            zero_ratio = False  # The user may still be typing the percentage.
        if zero_ratio and method in ("taylor", "reconstruction", "distillation"):
            self.method_hint.set("0% 保留当前权重与结构，此次不需要校准数据。")
        if not zero_ratio and method in ("taylor", "reconstruction", "distillation"):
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

    def _help(self, parent, text, sidebar=False):
        background = parent.cget("background") if isinstance(parent, tk.Frame) else BACKGROUND
        icon, tip = help_icon(parent, text, background, "#a9d6d9" if sidebar else ACCENT)
        icon.pack(side="right", padx=(5, 0))
        self.help_tips.append(tip)
        return icon

    def _field(self, parent, label, variable, values=None, help_text=None):
        row = tk.Frame(parent, bg=SIDEBAR)
        row.pack(fill="x", pady=(3, 2))
        tk.Label(row, text=label, anchor="w", bg=SIDEBAR, fg="#b8ccd9",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        if help_text:
            self._help(row, help_text, sidebar=True)
        if values:
            display = variable
            if isinstance(values, dict):
                reverse = {value: label for label, value in values.items()}
                display = tk.StringVar(self.root, reverse.get(variable.get(), variable.get()))
                variable.trace_add("write", lambda *args: display.set(reverse.get(variable.get(), variable.get())))
            widget = ttk.Combobox(parent, textvariable=display, values=tuple(values), state="readonly")
            if isinstance(values, dict):
                widget.display_variable = display
                widget.bind("<<ComboboxSelected>>", lambda event: variable.set(values[display.get()]))
            widget.pack(fill="x", pady=2)
            self.controls.append((widget, "readonly"))
        else:
            widget = self._entry(parent, variable)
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
                raise ValueError(f"{label}必须为正整数")
            return result
        return {"input_length": optional(self.input_length.get(), "CNN 输入宽度"),
                "seq_length": optional(self.seq_length.get(), "序列长度")}

    def _identity(self):
        return (str(Path(self.model_path.get()).expanduser().resolve()), self._import_options())

    def _require_model(self, supported=True):
        if self.current is None:
            raise ValueError("请先导入模型。")
        if self._identity() != self.import_identity:
            raise ValueError("导入设置已更改，请先重新分析当前文件。")
        if supported and self.current.spec is None:
            raise ValueError("当前为张量查看模式；需要受支持的图语义才能剪枝、验证或导出 C。")

    def _require_candidate_tools(self):
        self._require_model()
        if self.current.spec.architecture == "graph":
            raise ValueError(GRAPH_CANDIDATE_HINT)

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
        if options["activation_policy"] == "static":
            options["calibration_method"] = self.calibration_method.get()
        elif self.match_weights.get():
            options["calibration_method"] = "match"
        if self.recurrent_policy.get() != "dynamic":
            options["recurrent_policy"] = self.recurrent_policy.get()
        if self.fixed_gates.get():
            options["fixed_gates"] = True
        if self.affine_bits.get() == "adaptive":
            options["adaptive_q28"] = True
        options["optimize"] = self._auto_goal()
        for key in ("flash_budget_bytes", "ram_budget_bytes", "usage", "instances"):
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

    def _sync_ptq_options(self, *args):
        arch = self.current.spec.architecture if self.current and self.current.spec else None
        quantized = self.precision.get() != "fp32"
        int8 = self.precision.get() in ("int8", "both")
        graph = arch == "graph"
        spec = self.current.spec if self.current else None
        sequence = int8 and _can_pair(spec)
        nodes = _sequence_nodes(spec) if int8 else []
        if (int8 and graph and self.activation_policy.get() == "dynamic"
                and self.export_limits.get("usage") != "stream"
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
        eligible = False
        if int8 and graph and self.activation_policy.get() == "static":
            from model_converter.graph_q28 import available
            from model_converter.schema import ConversionError

            try:
                eligible = available(self.current.spec, True, self.depthwise_mode.get())
            except ConversionError:
                # During import the previous graph's channel mode may still be active.
                eligible = False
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
            labels = tuple(name for name, value in _RECURRENT_POLICIES.items()
                           if bounded or not value.startswith("bounded"))
            self.feedback_box.configure(values=labels)
            self.feedback_fields.pack(fill="x")
        else:
            self.feedback_fields.pack_forget()
        gates = False
        if quantized and graph:
            from model_converter.recurrent_schedule import gate_owner
            gates = gate_owner(spec) is not None
        if gates:
            self.gate_check.pack(fill="x", pady=3)
        else:
            self.gate_check.pack_forget()
            if self.fixed_gates.get():
                self.fixed_gates.set(False)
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
                   if not (arch in ("rnn", "lstm") and method in ("svd", "reconstruction"))]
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
        methods = {"范围定标 · MinMax": "minmax"}
        if graph_ptq and weighted and self.precision.get() in ("int8", "both"):
            methods["输出重建 · 免标签"] = "reconstruct"
            methods["范围搜索 · LP3"] = "lp3"
        elif convolution:
            methods["均衡校准 · 需标签"] = "balanced"
        self.method_box.configure(values=tuple(methods))
        if self.calibration_method.get() not in methods.values():
            self.calibration_method.set("minmax")
        if not (convolution or graph_ptq) and self.activation_policy.get() != "dynamic":
            self.activation_policy.set("dynamic")
        if not convolution:
            if self.cache_budget.get():
                self.cache_budget.set("")
        if not convolution or (self.runtime_target.get() != "auto" and self.cache_policy.get() == "packed"):
            if self.cache_policy.get() != "none":
                self.cache_policy.set("none")
        if not recurrent:
            inactive = "auto" if _can_pair(spec) else "1"
            if self.recurrent_block.get() != inactive:
                self.recurrent_block.set(inactive)
        self.cache_box.configure(values=tuple(label for label, value in CACHE_POLICIES.items()
                                             if self.runtime_target.get() == "auto" or value != "packed"))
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
            self.step_action_hint.set(GRAPH_CANDIDATE_HINT if arch == "graph" else "保留导入基线，可随时恢复。")
        self.side_primary.configure(state="disabled" if self.busy or (candidate_step and arch == "graph") else "normal")
        self.side_secondary.configure(state="disabled" if self.busy or (arch == "graph" and self.current_step != "import") else "normal")
        if arch == "graph" and self.current_step == "export":
            self.side_secondary.pack_forget()
        self._sync_method_options()
        self._sync_ptq_options()
        self._sync_import_actions()

    def _start(self, title, work, complete):
        if self.busy or self.closed:
            return
        self.busy = True
        self.status.set(title + "…")
        for control, _ in self.controls:
            control.configure(state="disabled")
        self.progress.pack(side="right")
        self.progress.start(14)
        future = self.executor.submit(work)

        def finished(result):
            try:
                self.events.put((complete, result.result(), None))
            except Exception as error:
                self.events.put((None, error, traceback.format_exc()))
        future.add_done_callback(finished)
        self.poll_id = self.root.after(80, self._poll)

    def _poll(self):
        self.poll_id = None
        if self.closed:
            return
        try:
            complete, result, detail = self.events.get_nowait()
        except queue.Empty:
            self.poll_id = self.root.after(80, self._poll)
            return
        self.busy = False
        self.progress.stop()
        self.progress.pack_forget()
        for control, state in self.controls:
            control.configure(state=state)
        try:
            if detail:
                self.status.set("操作失败 · 可修正设置后重试")
                self.append_log("操作失败：" + str(result), detail=detail)
                messagebox.showerror("操作未完成", str(result), parent=self.root)
            else:
                complete(result)
        except Exception as error:
            self.append_log("界面更新失败：" + str(error), detail=traceback.format_exc())
            self.status.set("界面更新失败")
            messagebox.showerror("界面更新失败", str(error), parent=self.root)
        self._sync_graph_controls()

    def _guard(self, action):
        try:
            action()
        except (ValueError, OSError) as error:
            self.status.set(str(error))
            messagebox.showerror("请检查设置", str(error), parent=self.root)

    def choose_model(self):
        path = filedialog.askopenfilename(parent=self.root, title="打开 PyTorch 模型",
                                         filetypes=[("PyTorch 模型", "*.pth *.pt"), ("所有文件", "*.*")])
        if path:
            self.model_path.set(path)
        return path

    def _open_checkpoint(self):
        if not self.busy and self.choose_model():
            self.import_model()
        return "break"

    def choose_dataset(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择验证输入",
                                         filetypes=[("验证数据", "*.npy *.npz *.csv"), ("所有文件", "*.*")])
        if path:
            self.dataset.set(path)

    def choose_calibration(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择独立校准输入（请勿选择最终验证集）",
                                         filetypes=[("校准数据", "*.npy *.npz *.csv"), ("所有文件", "*.*")])
        if path:
            self.calibration.set(path)

    def choose_ptq_data(self):
        formats = "*.npy *.npz" if self.current and _static_graph(self.current.spec) else "*.npy *.npz *.csv"
        path = filedialog.askopenfilename(parent=self.root, title="选择量化校准样本",
                                          filetypes=[("校准输入", formats)])
        if path:
            self.ptq_data.set(path)

    def choose_static_head_profile(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择与当前模型及校准样本配套的分类头",
                                         filetypes=[("分类头校准文件", "*.json")])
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
        if settings.get("calibration_method") == "match":
            settings.pop("calibration_method")
        settings.pop("usage", None)
        settings.pop("fp32_depthwise", None)
        settings.pop("depthwise_per_channel", None)
        settings.pop("adaptive_q28", None)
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
        self.verify_c.set(False)
        self.match_weights.set(False)
        self.fixed_gates.set(False)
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
        if session.spec and session.spec.architecture in ("rnn", "lstm") and method in ("svd", "reconstruction"):
            self.pruning.set("FPGM 冗余通道")
        self._render()
        self._select_step("import")
        self.append_log("导入成功：" + Path(identity[0]).name + (" · 仅张量查看" if not session.spec else ""),
                        detail={"warnings": session.warnings, "source": identity[0]})
        self.status.set("导入完成" if session.spec else "仅张量查看 · 可补充训练模型结构")

    def prepare_from_weights(self, request):
        def begin():
            report_options = self._report_options()
            self.last_preparation = request
            def work():
                with prepared_checkpoint(request) as staged:
                    result = self._read_import(staged, {"architecture": "graph", "allow_inventory": False},
                                               report_options)
                result[0].source = request.output.resolve()
                result[1]["source"]["path"] = str(result[0].source)
                return result
            def done(result):
                self.original = self.current = self.analysis = self.baseline = self.validation = None
                self._clear()
                self.model_path.set(str(result[0].source))
                self._accept_import(result, self._identity())
                self.status.set("新计算图已保存并打开 · 可分析与导出 C")
            self._start("运行训练模型构造函数并检查计算图", work, done)
        self._guard(begin)

    def import_model(self):
        if self.busy:
            return
        def begin():
            self.original = self.current = self.analysis = self.baseline = self.validation = None
            self.import_identity = None
            self._clear()
            if not self.model_path.get().strip():
                raise ValueError("请选择模型文件。")
            identity = self._identity()
            path, options = identity
            report_options = self._report_options()

            self._start("加载与分析模型", lambda: self._read_import(path, options, report_options),
                        lambda result: self._accept_import(result, identity))
        self._guard(begin)

    def _clear(self):
        self.loaded_input_fields = None
        self._depthwise_active = False
        self.depthwise_mode.set("tensor")
        self.visible_layers.clear()
        self.selected_layer = None
        self.layer_query.set("")
        self.overview_button.pack_forget()
        self.inspector_title.set("模型概览")
        self.quality_tag.pack_forget()
        self.prepare_button.pack_forget()
        self.metric_cards.pack_forget()
        if self.model_path.get().strip():
            self._show_workspace()
            self._select_step("import")
        else:
            self._show_welcome()
        self.workspace_heading.set("模型工作台")
        self.export_location.set("")
        self.export_receipt.pack_forget()
        self.export_summary.set("")
        self._refresh_deployment()
        for value in self.card_values.values():
            value.set("—")
        for value in self.benefit_values.values():
            value.set("—")
        self.report_tables.reset()
        self.quality.set("质量尚未评估")
        self.subtitle.configure(text="尚未载入当前模型")
        self._draw_empty("等待分析结果")
        self._set_text(self.details, "")
        self._set_text(self.layer_details, "")
        self._set_text(self.tensor_details, "")
        self._set_text(self.compare, "")
        self.compare_table.delete(*self.compare_table.get_children())
        self.compare_headline.set("尚未生成优化候选")
        self.compare_quality.set("请先导入模型。")
        self.log_events.clear()
        self.diagnostic_events.clear()
        self._set_text(self.log, "")
        self._set_text(self.diagnostics, "")
        self.activity_title.set("查看操作记录")
        self.show_activity.set(False)
        self.show_diagnostics.set(False)
        self._toggle_activity()
        self.deployment_note.set("静态资源估算 · 设备速度、Flash 与整机 RAM 需编译和实测。")
        self._render_validation()

    def _invalidate_validation(self, *args):
        if self.validation is not None:
            self.validation = None
            self.quality.set("验证设置已改变 · 请重新验证")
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
                self.status.set("当前精度估算已更新")
            def work():
                from .analysis import analyze_session
                report = analyze_session(current, **options)
                return report, report if original is current else analyze_session(original, **options)
            self._start("更新资源估算", work, done)
        self._guard(begin)

    def prune(self):
        def begin():
            self._require_candidate_tools()
            amount = float(self.amount.get()) / 100
            if not 0 <= amount <= 1:
                raise ValueError("请求压缩比例必须在 0%～100% 之间。")
            method = METHODS.get(self.pruning.get(), self.pruning.get())
            calibration_options = {}
            if method == "reconstruction" and self.current.spec.architecture != "cnn":
                raise ValueError("重建引导通道剪枝当前仅支持本工程 CNN；RNN/LSTM 请使用其他结构化方法。")
            if amount > 0 and method in ("taylor", "reconstruction", "distillation"):
                if not self.calibration.get().strip():
                    raise ValueError("此方法需要独立校准输入，请先在左侧选择校准数据。")
                count = int(self.calibration_samples.get())
                minimum = 8 if method == "distillation" else 1
                if not minimum <= count <= 128:
                    raise ValueError(f"校准样本数必须在 {minimum}～128 之间。")
                calibration_options = {"data_path": self.calibration.get(),
                    "max_samples": count,
                    "input_scale": float(self.scale.get()), "input_zero_point": int(self.zero_point.get())}
                if self.dataset.get().strip() and self._same_dataset(self.calibration.get(), self.dataset.get()):
                    raise ValueError("校准数据与验证数据指向同一文件。请分别准备校准集和独立验证集。")
            current, original, options = self.current, self.original, self._report_options()
            def work():
                from .analysis import analyze_session
                from .compression import prune_session
                candidate, report = prune_session(current, amount, method, **calibration_options)
                return candidate, report, analyze_session(candidate, **options), analyze_session(original, **options)
            def done(result):
                self.current, report, self.analysis, self.baseline = result
                self.validation = None
                self.quality.set("剪枝候选 · 质量待验证")
                self._render()
                self.append_log("候选已生成：" + change_description(report), detail=report)
                self._select_step("optimize")
                self.status.set("候选已生成 · 原始模型保留，可恢复")
            self._start("生成剪枝候选", work, done)
        self._guard(begin)

    def restore(self):
        def begin():
            self._require_model(False)
            original, options = self.original, self._report_options()
            def done(analysis):
                self.current = original
                self.analysis = self.baseline = analysis
                self.validation = None
                self.quality.set("原始模型 · 质量尚未评估")
                self._render()
                self.append_log("已恢复原始模型。")
                self.status.set("已恢复原始模型")
            from .analysis import analyze_session
            self._start("恢复原始模型", lambda: analyze_session(original, **options), done)
        self._guard(begin)

    def evaluate(self):
        def begin():
            self._require_candidate_tools()
            if not self.dataset.get().strip():
                raise ValueError("请选择代表性验证数据。")
            reference, candidate = self.original, self.current
            path, count = self.dataset.get(), int(self.samples.get())
            scale, zp = float(self.scale.get()), int(self.zero_point.get())
            overlap = any(self._same_dataset(path, change.get("calibration", {}).get("path", ""))
                          for change in self._history(candidate) if isinstance(change.get("calibration"), dict))
            def done(result):
                self.validation = result
                self.validation["evaluation_context"] = {"scale": scale, "zero_point": zp,
                                                         "dataset": path, "calibration_overlap": overlap}
                self.quality.set(f"已比较 {result['samples']} 个样本 · 仅此数据范围")
                self._render()
                view = validation_view(result)
                self.append_log(f"验证完成：{result['samples']} 个样本 · 候选准确率 {view['candidate']} · {view['delta']}",
                                detail=result)
                self._select_step("optimize")
                self.tabs.select(self.verify_tab)
                self.status.set("原始/候选 FP32 比较完成；INT8 C 仍需单独验证")
            def work():
                from .validation import evaluate_sessions
                return evaluate_sessions(reference, candidate, path, max_samples=count,
                                         input_scale=scale, input_zero_point=zp)
            self._start("验证候选输出", work, done)
        self._guard(begin)

    def save_candidate(self):
        def begin():
            self._require_candidate_tools()
            path = filedialog.asksaveasfilename(parent=self.root, title="另存候选（请选择新文件名）",
                    initialfile="candidate.pth", defaultextension=".pth", filetypes=[("Checkpoint", "*.pth")])
            if path:
                from .compression import save_checkpoint
                session = self.current
                self._start("保存候选", lambda: save_checkpoint(session, path),
                            lambda result: self._saved(result))
        self._guard(begin)

    def _saved(self, result):
        self.append_log("候选已保存：" + str(result.get("path", "")), detail=result)
        self.status.set("候选 checkpoint 已另存；源文件未修改")

    def export_c(self):
        def begin():
            self._require_model()
            options = self._report_options()
            calibration = {}
            target = self.runtime_target.get()
            if target != "auto" and options["cache_policy"] == "packed":
                raise ValueError("无 DSP 目标请使用常量直读或复制到 RAM。")
            if options["activation_policy"] == "static" or self.match_weights.get():
                path = self.ptq_data.get().strip()
                if not path:
                    raise ValueError("请先选择具有代表性的训练样本作为校准数据。")
                calibration = dict(calibration_data=path, calibration_samples=int(self.ptq_samples.get()))
                if self.match_weights.get() and calibration["calibration_samples"] < 16:
                    raise ValueError("权重步长优选至少需要 16 个训练样本。")
                if options["calibration_method"] == "reconstruct" and calibration["calibration_samples"] < 16:
                    raise ValueError("输出重建至少需要 16 个训练样本。样本较少时请选择范围定标。")
                if options["calibration_method"] == "balanced":
                    profile = self.static_head_profile.get().strip()
                    if profile:
                        calibration["static_head_profile"] = profile
                    protected = self.protected_classes.get().strip()
                    if protected:
                        values = [part.strip() for part in protected.replace("，", ",").split(",")]
                        if any(not part.isascii() or not part.isdecimal() for part in values):
                            raise ValueError("请输入从 0 开始的类别索引，用逗号分隔。")
                        calibration["calibration_protected_classes"] = tuple(map(int, values))
                if self._same_dataset(path, self.dataset.get()):
                    if self.verify_c.get():
                        raise ValueError("校准和 C 验证需要两份独立数据，请更换验证文件。")
                    self.append_log("量化校准与验证使用同一文件。要衡量泛化误差，请另选独立验证样本。")
            limits = {k: v for k, v in self.export_limits.items() if k not in options}
            if self.verify_c.get():
                path = self.dataset.get().strip()
                if not path:
                    raise ValueError("请展开“导出前验证 C 代码”，选择独立验证文件或取消勾选验证。")
                if not Path(path).expanduser().is_file():
                    raise ValueError("找不到验证文件，请重新选择。")
                limits["verify_data"] = path
            parent = filedialog.askdirectory(parent=self.root, title="选择导出父目录（将创建独立子目录）")
            if not parent:
                return
            precision = options["precision"]
            name = f"model_{self.current.spec.architecture}_{precision}_{datetime.now():%Y%m%d_%H%M%S_%f}"
            destination = Path(parent) / name
            candidate, reference, validation = self.current, self.original, self.validation
            prefix, scale, zp = self.prefix.get(), float(self.scale.get()), int(self.zero_point.get())
            def work():
                from .analysis import analyze_session
                from .services import export_session
                result = export_session(candidate, destination, prefix=prefix,
                        input_scale=scale, input_zero_point=zp, validation=validation, runtime_target=target,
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
                summary = "已生成 model.c、model.h 和编译说明 README.txt。"
                if "weight_matching" in manifest:
                    report = manifest["weight_matching"]
                    selected = report["selected"]
                    before = report["trials"][0]["holdout_rmse"]
                    after = report["trials"][selected]["holdout_rmse"]
                    summary += " 已优选权重步长。" if selected else " 保留原权重步长。"
                    summary += f" 复核集 RMSE {before:.4g} → {after:.4g}。请另测准确率。"
                if "q28" in manifest:
                    summary += f" {len(manifest['q28']['paths'])} 段使用 Q28。"
                    buffers = manifest["q28"].get("dynamic_buffers", {})
                    replay = sum(item["dot_passes"] == 2 for item in buffers.values())
                    if replay:
                        summary += f"为满足工作区预算，{replay} 层会重算点积。"
                        partial = sum(item.get("mode") == "partial" for item in buffers.values())
                        if partial:
                            summary += f"其中 {partial} 层只需重算部分通道。"
                    summary += "请核对验证集输出。"
                if "resize" in manifest:
                    items = manifest["resize"].values()
                    compact = sum(item["strategy"] == "fused_window" for item in items)
                    saved = sum(item["saved_macs"] for item in items)
                    summary += f" {len(items)} 个插值节点。"
                    if saved:
                        summary += f" 提前执行 1×1 卷积，减少 {saved:,} MAC。"
                    if compact:
                        summary += f" {compact} 处卷积直接读取原图以节省 RAM。"
                if manifest.get("depthwise_per_channel_nodes"):
                    summary += f" {len(manifest['depthwise_per_channel_nodes'])} 个深度卷积的输入逐通道定标。"
                elif manifest.get("depthwise_activation") == "per_tensor":
                    summary += " 深度卷积使用整张量定标，部署前请核对逐通道与浮点预测。"
                elif manifest.get("fp32_depthwise_nodes"):
                    summary += f" {len(manifest['fp32_depthwise_nodes'])} 个深度卷积保留 FP32。"
                if "activation_calibration" in manifest:
                    record = manifest["activation_calibration"]
                    summary += f" 静态校准使用 {record['samples']} 个样本，逐层尺度见 manifest.json。"
                    if record.get("q28_step_adjustments"):
                        summary += " 为避免整数溢出，部分步长已增大，请检查校准覆盖范围。"
                    if record.get("warnings"):
                        summary += "\n" + "\n".join(record["warnings"])
                if "host_check" in manifest:
                    check = manifest["host_check"]
                    metrics = check["candidate"]
                    detail = f"主机 C 已运行 {check['samples']} 个样本"
                    if "accuracy" in metrics:
                        detail += f"，准确率 {metrics['accuracy']:.2%}"
                    if "vs_reference" in check:
                        detail += f"，与参考输出的最大绝对差 {check['vs_reference']['max_abs']:.4g}"
                    elif "vs_fp32_c" in check:
                        detail += f"，与浮点 C 的最大绝对差 {check['vs_fp32_c']['max_abs']:.4g}"
                    summary = detail + "。完整数据见 manifest.json。\n" + summary
                self.export_summary.set(summary)
                self.export_receipt.pack(fill="x", pady=(0, 13), before=self.export_heading)
                self.append_log("导出目录：" + result["directory"] + "\n候选质量：" + manifest["quality_status"],
                                detail=manifest.get("activation_calibration"))
                self.status.set("C 模型已导出")
            self._start("生成候选 C 模型", work, done)
        self._guard(begin)

    def save_report(self):
        def begin():
            self._require_model(False)
            path = filedialog.asksaveasfilename(parent=self.root, title="保存当前分析报告（新文件名）",
                    initialfile="model_analysis.json", defaultextension=".json",
                    filetypes=[("JSON", "*.json"), ("逐层 CSV", "*.csv")])
            if not path:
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
                self.status.set("分析报告已保存：" + result[1])
            self._start("导出分析报告", work, done)
        self._guard(begin)

    def _draw_empty(self, message):
        self._painted_view = None
        self.graph.delete("all")
        width = max(220, self.graph.winfo_width())
        self.graph.create_text(width // 2, 95, text=message, fill=MUTED, justify="center",
                               font=("Microsoft YaHei UI", 11), width=width - 20)
        self.graph.configure(scrollregion=(0, 0, width, 180))

    def _estimate_changed(self) -> bool:
        """Check whether the displayed estimate still matches the export policy."""
        deployment = self.analysis.get("deployment", {})
        changed = deployment.get("precision") != self.precision.get()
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
        changed |= bool(deployment.get("fixed_gates")) != self.fixed_gates.get()
        adaptive = deployment.get("q28", {}).get("adaptive_affine_bits", False)
        changed |= adaptive != (self.affine_bits.get() == "adaptive")
        if search:
            for key in ("ram_budget_bytes", "flash_budget_bytes"):
                changed |= deployment.get(key) != self.export_limits.get(key)
        if self.activation_policy.get() == "static":
            changed |= deployment.get("calibration_method") != self.calibration_method.get()
        else:
            changed |= (deployment.get("calibration_method") == "match") != self.match_weights.get()
        return changed

    def _update_estimate_label(self):
        """Reflect edits without repopulating the tensor tables and graph on every keystroke."""
        report = self.analysis
        report_precision = report.get("deployment", {}).get("precision", "未标明")
        changed = self._estimate_changed()
        pending = "（设置已改，请更新估算）" if changed else ""
        subtitle = (f"{len(report['layers'])} 个计算节点   ·   资源报告 {report_precision}{pending}"
                    if report["supported"] else "仅查看权重   ·   请补充模型结构")
        # Do not present the last estimate as the cost of the new settings.
        for key in ("deployed_parameter_bytes", "workspace_bytes_lower_bound"):
            value = report["summary"][key]
            self.card_values[key].set("待更新" if changed and report["supported"] else size_text(value))
        if self.current.changes:
            subtitle += f"   ·   {len(self.current.changes)} 次优化"
        search = report.get("deployment", {}).get("optimization")
        if search and not changed:
            decision = selection_summary(search)
            if decision:
                subtitle += "   ·   " + decision
        self.subtitle.configure(text=subtitle)
        self.estimate_button.configure(style="Accent.TButton" if changed else "Side.TButton")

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
        self.workspace_heading.set(Path(self.current.source).name if self.current.source else "当前模型")
        if self.current.changes or self.validation:
            self.quality_tag.pack(side="right")
        else:
            self.quality_tag.pack_forget()
        self._refresh_deployment()
        summary = report["summary"]
        for key in ("total_parameters", "macs"):
            self.card_values[key].set(number(summary[key]))
        self._update_estimate_label()
        deployment = report.get("deployment", {})
        self._set_text(self.layer_details, "")
        self._set_text(self.tensor_details, "")
        self.report_tables.reset(report)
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
        explanations = (f"输入    {shape_text(input_shape)}\n输出    {shape_text(output_shape)}"
                        "\n\n选择左侧节点查看参数和连接。" if report["supported"] else (
                            "当前为张量查看模式\n\n计算图语义尚未确认，暂不估算连接关系、计算量与部署内存。\n"
                            "点击“补充训练模型结构”，指定原模型构造函数和输入样例。生成的新图可直接分析与导出。"))
        ports = report["deployment"].get("ports")
        if ports:
            explanations += "\n\n各路数据在连续数组中的起点（按元素计）"
            for direction, label in (("inputs", "输入"), ("outputs", "输出")):
                for row in ports[direction]:
                    explanations += (f"\n{label} {row['name']}    {shape_text(row['shape'])}"
                                     f"    偏移 {row['offset']}")
        if heavy:
            explanations += "\n\n理论计算量最大的层"
            for layer in heavy:
                share = 100 * layer["macs"] / total
                percent = f"{share:.1f}%" if share >= .1 else "<0.1%"
                explanations += f"\n{percent}    {layer['name']}"
        if not graph and report["supported"] and hasattr(self.current, "metadata") and not self.current.metadata.get("schema"):
            explanations += (f"\n\n权重与 {report['schema']} 的参数布局匹配。"
                             "请确认训练模型的 forward 与上图一致。")
        if (not report["supported"] and getattr(self.current, "metadata", {}).get("schema") == "torch_graph_v1"
                and self.current.warnings):
            explanations = "计算图无法导出。请根据诊断修改模型或导入设置。\n\n" + self.current.warnings[-1]
        if self.current.warnings:
            explanations += f"\n\n{len(self.current.warnings)} 条导入提示，可在工具菜单查看诊断。"
        if not report["supported"]:
            self.prepare_button.pack(fill="x", pady=(2, 6), before=self.details)
        else:
            self.prepare_button.pack_forget()
        self.overview = explanations
        self._show_overview()
        self.compare_table.delete(*self.compare_table.get_children())
        for key, label in (("total_parameters", "部署图参数" if graph else "可训练参数"), ("macs", "理论 MAC"),
                           ("deployed_parameter_bytes", "导出常量负载"),
                           ("workspace_bytes_lower_bound", "工作区下界")):
            old, new = self.baseline["summary"][key], summary[key]
            formatter = size_text if "bytes" in key else number
            self.compare_table.insert("", "end", iid=key,
                                      values=(label, formatter(old), formatter(new), reduction(old, new)))
        self.compare_headline.set("当前为导入基线" if not self.current.changes else
                                  f"已生成候选 · 累计 {len(self.current.changes)} 次压缩 / 剪枝")
        for key, variable in self.benefit_values.items():
            before, after = self.baseline["summary"][key], summary[key]
            variable.set(reduction(before, after))
            color = "#b04b22" if before is not None and after is not None and after > before else ACCENT
            self.benefit_labels[key].configure(foreground=color)
        view = validation_view(self.validation)
        self.compare_quality.set(view["headline"] + ("\n下一步：使用独立验证数据检查准确率与输出差异。" if not self.validation else
            f"\n原始 {view['reference']} → 候选 {view['candidate']} · {view['delta']}"))
        self.compare_quality_label.configure(foreground={"warning": "#b04b22", "good": ACCENT,
                                                        "pending": INK}[view["tone"]])
        cache = deployment.get("weight_cache") or {}
        if deployment.get("cache_policy") in ("packed", "copy"):
            strategy = "SRAM 预打包" if deployment["cache_policy"] == "packed" else "工作区原样复制"
            cache_note = f"{strategy}：卷积权重缓存 {size_text(cache.get('bytes'))} 已含在工作区下界。"
        else:
            cache_note = "常量直读：未增加卷积权重缓存。"
        self.deployment_note.set(cache_note + " 设备速度与完整 Flash / RAM 需编译、实测。")
        steps = [f"{index + 1}. {change_description(change)}" for index, change in enumerate(self.current.changes)]
        inherited = len(self._history(self.current)) - len(self.current.changes)
        history_note = f"导入文件另含 {inherited} 条历史压缩记录；上表以本次导入文件为基线。\n\n" if inherited else ""
        self._set_text(self.compare, GRAPH_CANDIDATE_HINT if graph else history_note + "本次已应用的方法\n" +
                       ("\n".join(steps) if steps else "尚未应用压缩。CNN 可先尝试线性头 SVD；通道剪枝需验证精度。"))
        if graph:
            self.compare_quality.set("导出后可用相同输入逐项核对 C 与 PyTorch 的输出。")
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
            self.validation_scope.set(GRAPH_CANDIDATE_HINT)
        self.validation_errors.set(view["errors"])

    def _build_layer_search(self, parent):
        bar = tk.Frame(parent, bg="white", padx=12, pady=9)
        bar.pack(fill="x")
        tk.Label(bar, text="查找", fg=MUTED, bg="white").pack(side="left", padx=(0, 6))
        self.search_count = tk.StringVar(self.root)
        tk.Label(bar, textvariable=self.search_count, fg=MUTED, bg="white",
                 font=("Segoe UI", 9)).pack(side="right", padx=(7, 0))
        self.layer_search = ttk.Entry(bar, textvariable=self.layer_query, width=12)
        self.layer_search.pack(side="left", fill="x", expand=True)
        self.layer_search.bind("<Escape>", lambda _: self.layer_query.set(""))
        self.layer_search.bind("<Return>", lambda _: self._move_graph_selection(1))
        self.layer_search.bind("<Down>", lambda _: self._move_graph_selection(1))
        self.layer_search.bind("<Up>", lambda _: self._move_graph_selection(-1))
        self.layer_query.trace_add("write", self._filter_layers)
        self.graph_font = font.Font(root=self.root, family="Microsoft YaHei UI", size=10, weight="bold")
        self.shape_font = font.Font(root=self.root, family="Segoe UI", size=10)
        self.row_height = max(80, 3 * self.graph_font.metrics("linespace") + 24)

    def _find_layer(self, event=None):
        if self.analysis and self.analysis["layers"] and not self.busy:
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
                self._draw_empty("没有匹配的节点\n按 Esc 清除搜索条件")
            elif self.analysis.get("architecture") == "graph":
                self._draw_empty("输出直接引用输入，此图没有中间算子")
            else:
                self._draw_empty("暂时无法还原计算图\n可在“张量参数”中查看权重")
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

    def _paint_rows(self):
        """Only draw viewport rows. A single canvas binding handles clicks, including after a resize."""
        graph = self.graph
        right = max(140, graph.winfo_width() - 12)
        row_height = self.row_height
        first = max(0, int(graph.canvasy(0) // row_height))
        end = min(len(self.visible_layers), first + graph.winfo_height() // row_height + 2)
        # Tk may notify both a resize and a scroll for the same visible rows.
        # Canvas scrolling itself moves the existing items between row boundaries.
        view = (first, end, right, row_height, self.selected_layer)
        if self._painted_view == view:
            return
        self._painted_view = view
        graph.delete("all")
        total = self.analysis["summary"]["macs"] or 1
        for row in range(first, end):
            index = self.visible_layers[row]
            layer = self.analysis["layers"][index]
            y = row * row_height
            selected = self.selected_layer == index
            fill = "#eaf2ff" if selected else "white"
            graph.create_rectangle(12, y, right, y + row_height - 3, fill=fill,
                                   outline=ACCENT if selected else DIVIDER)
            share = (layer["macs"] or 0) / total
            if share:
                graph.create_rectangle(12, y + row_height - 6, 12 + (right - 12) * share, y + row_height - 3,
                                       fill=ACCENT, outline="")
            name = layer["name"]
            op = layer["op"]
            title = op if name.casefold() == op.casefold() else f"{op}    {name}"
            shapes = f"{shape_text(layer['input_shape'])}  →  {shape_text(layer['output_shape'])}"
            metrics = f"MAC  {number(layer['macs'])}      参数  {number(layer['parameters'])}"
            for line, (label, face, color) in enumerate(((title, self.graph_font, INK),
                                                        (shapes, self.shape_font, MUTED),
                                                        (metrics, self.shape_font, ACCENT))):
                graph.create_text(24, y + (line + 0.5) * (row_height - 12) / 3 + 4, anchor="w", font=face,
                                  text=self._fit_label(label, face, right - 35), fill=color)

    def _show_overview(self):
        self.inspector_title.set("模型概览")
        self.overview_button.pack_forget()
        self._set_text(self.details, self.overview)
        if self.selected_layer is not None:
            self.selected_layer = None
            self._draw_graph()

    def show_layer(self, index):
        if self.analysis and 0 <= index < len(self.analysis["layers"]):
            layer = self.analysis["layers"][index]
            self.selected_layer = index
            self.inspector_title.set("节点详情")
            self.overview_button.pack(side="right")
            if self.visible_layers:
                self._paint_rows()
            text = (f"{layer['name']} · {layer['op']}\n\n"
                    f"输入  {shape_text(layer['input_shape'])}\n输出  {shape_text(layer['output_shape'])}\n\n"
                    f"参数  {number(layer['parameters'])}\n理论 MAC  {number(layer['macs'])}\n"
                    f"常量负载  {size_text(layer['weight_bytes'])}\n"
                    f"逻辑输出大小  {size_text(layer.get('activation_bytes'))}")
            if layer.get("attributes"):
                text += "\n\n算子设置\n" + "\n".join(f"{key}：{value}" for key, value in layer["attributes"].items())
            if layer.get("input_nodes"):
                text += "\n\n输入来自 " + "、".join(layer["input_nodes"])
            if layer.get("parameter_roles"):
                text += "\n\n权重与张量名称\n" + "\n".join(f"{role} → {name}" for role, name
                                                       in layer["parameter_roles"].items())
            if layer.get("notes"):
                text += "\n\n部署备注\n" + "\n".join(layer["notes"])
            self._set_text(self.details, text)
            self._set_text(self.layer_details, text)

    def select_layer(self, event=None):
        selection = self.layers.selection()
        if selection:
            self.show_layer(int(selection[0]))

    def select_tensor(self, event=None):
        selection = self.tensors.selection()
        if selection and self.current:
            tensor = self.analysis["tensors"][int(selection[0])]
            values = self.current.state[tensor["name"]].detach().cpu().reshape(-1)[:32].tolist()
            self._set_text(self.tensor_details,
                           f"{tensor['name']}  ·  {tensor['dtype']}  ·  {shape_text(tensor['shape'])}\n"
                           f"{number(tensor['elements'])} 个元素，{size_text(tensor['bytes'])}，"
                           f"零值 {100 * tensor['zero_fraction']:.1f}%\n"
                           f"取值范围 {number(tensor['min'])} ～ {number(tensor['max'])}\n"
                           "前 32 个值（预览）：" + json.dumps(values, ensure_ascii=False))

    def append_log(self, text, detail=None):
        timestamp = f"[{datetime.now():%H:%M:%S}] "
        self.log_events.append(timestamp + text.replace("\n", " · "))
        self.log_events = self.log_events[-8:]
        self.activity_title.set(f"查看操作记录（最近 {len(self.log_events)} 条）")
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
            raise ValueError("联合规划需要通用卷积图、INT8、动态激活与自动平台。"
                             "静态 Q28 部署包请使用 Arm 编译与调度。")
        if (self.export_limits.get("usage", "once") != "once"
                or self.export_limits.get("instances", 1) != 1):
            raise ValueError("联合规划仅适用于单实例、单次推理。")
        from .joint import JointDialog

        return JointDialog(self)

    def _open_schedule(self):
        if not self.busy:
            from .scheduling import ScheduleDialog

            return ScheduleDialog(self)

    def _open_budget(self):
        """Compare the active model estimate with user-supplied device capacities."""
        if self.busy:
            return
        self._require_model()
        if self._estimate_changed():
            raise ValueError("部署设置已更改，请在“量化与导出”中点击“更新资源估算”。")

        window = tk.Toplevel(self.root, background=BACKGROUND, padx=18, pady=14)
        window.title("检查部署预算")
        window.transient(self.root)
        window.geometry("640x540")
        window.minsize(520, 380)
        title = f"{Path(self.current.source).name if self.current.source else '当前模型'}  ·  {self.precision.get().upper()}"
        ttk.Label(window, text=title, foreground=INK, font=("Microsoft YaHei UI", 11, "bold")).pack(fill="x")
        form = ttk.Frame(window)
        form.pack(fill="x", pady=10)
        for column, heading in enumerate(("存储", "总容量 (KiB)", "预留 (KiB)")):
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
        ttk.Label(form, text="并发数").grid(row=3, column=0, sticky="w", padx=4)
        number = ttk.Spinbox(form, from_=1, to=2147483647, textvariable=count, width=14)
        number.grid(row=3, column=1, sticky="ew", padx=4)
        streamed = ttk.Checkbutton(form, text="连续流（包含状态）", variable=mode)
        streamed.grid(row=3, column=2, sticky="w", padx=4)
        if not self.analysis["deployment"].get("streaming") and not mode.get():
            streamed.state(["disabled"])
        description = ("请预留代码、栈、输入输出等空间。参数共享，每个并发实例单独计算工作区。"
                       "应用后，本次会话每次导出都将重新检查，超限时停止导出。")
        if self._auto_goal() != "manual":
            description += " 先排除超预算方案，再按当前目标比较，结果不代表实测耗时。"

        if self._has_resize():
            description += " 空间不足时尝试让卷积直接读取放大前的数据，耗时可能增加。"
        ttk.Label(window, text=description, foreground=MUTED, wraplength=470).pack(fill="x")
        actions = ttk.Frame(window)
        actions.pack(side="bottom", fill="x", pady=(8, 0))
        status = ttk.Label(actions, text="请填写总容量。1 KiB = 1024 B", foreground=MUTED)
        status.pack(side="left")
        output = self._text(window, height=7, wrap="char")
        scroll = ttk.Scrollbar(window, command=output.yview)
        output.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y", pady=(10, 0))
        output.pack(fill="both", expand=True, pady=(10, 0))

        def calculate(event=None, *, apply=False):
            values = tuple(entry.get() for entry in fields)
            try:
                limits = export_limits(*values)
                from .analysis import analyze_session
                if not count.get().isascii() or not count.get().isdecimal():
                    raise ValueError("并发数必须为正整数。")
                instances = int(count.get())
                if not 1 <= instances <= 2147483647:
                    raise ValueError("并发数超出范围。")
                if instances != 1:
                    limits["instances"] = instances
                if mode.get():
                    limits["usage"] = "stream"
                report = self.analysis
                replan = bool(report["deployment"].get("optimization")) or any(
                    self.export_limits.get(key) != limits.get(key)
                    for key in ("instances", "usage"))
                if replan:
                    options = self._report_options()
                    for key in ("instances", "usage", "ram_budget_bytes", "flash_budget_bytes"):
                        options.pop(key, None)
                    report = analyze_session(self.current, **options | limits)
                text, exceeded = deployment_budget(report, *values)
            except ValueError as error:
                self._set_text(output, str(error))
                status.configure(text="请检查输入", foreground="#b04b22")
                return
            # Reopening the dialog must show the limits used by the next export.
            if apply or not self.export_limits:
                self.budget_values = values
            if apply:
                self.export_limits = limits
                self.limit_button.configure(text="部署预算已启用 · 修改…")
                window.destroy()
                if replan:
                    self.reanalyze()
                return
            self._set_text(output, text)
            status.configure(text="下界已超出预算" if exceeded else "下界未超限，仍需核对整机",
                             foreground="#b04b22" if exceeded else ACCENT)

        def invalidate():
            self._set_text(output, "")
            status.configure(text="输入已更改，请重新检查", foreground=MUTED)
            return True

        validation = window.register(invalidate)
        count.trace_add("write", lambda *_: invalidate())
        mode.trace_add("write", lambda *_: invalidate())
        for entry in fields:
            entry.configure(validate="key", validatecommand=validation)

        def clear_limits():
            replan = bool(self.analysis["deployment"].get("optimization")) or any(
                key in self.export_limits for key in ("instances", "usage"))
            self.export_limits = {}
            self.limit_button.configure(text="检查部署预算…")
            window.destroy()
            if replan:
                self.reanalyze()

        ttk.Button(actions, text="应用到导出", command=lambda: calculate(apply=True)).pack(side="right")
        if self.export_limits:
            ttk.Button(actions, text="解除限制", command=clear_limits).pack(side="right")
        ttk.Button(actions, text="检查预算", command=calculate, style="Accent.TButton").pack(side="right", padx=6)
        window.bind("<Return>", calculate)
        window.bind("<Escape>", lambda event: window.destroy())
        window.grab_set()
        fields[0].focus_set()
        if self.budget_values[0]:
            calculate()
        return window

    def _open_diagnostics(self):
        if self.diagnostic_window and self.diagnostic_window.winfo_exists():
            self.diagnostic_window.destroy()
        window = self.diagnostic_window = tk.Toplevel(self.root)
        window.title("操作记录与诊断")
        window.transient(self.root)
        window.geometry("680x420")
        body = self._text(window, wrap="char")
        scroll = ttk.Scrollbar(window, orient="vertical", command=body.yview)
        body.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        body.pack(fill="both", expand=True)
        history = "\n".join(self.log_events) if self.log_events else "暂无操作记录"
        self._set_text(body, f"运行环境    {sys.executable}\n\n{history}\n\n" +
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
        if self.busy:
            messagebox.showinfo("任务正在运行", "请等待当前分析、验证或导出完成后关闭。", parent=self.root)
            return
        self.closed = True
        self.report_tables.cancel()
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
            self.poll_id = None
        self.executor.shutdown(wait=False, cancel_futures=True)
        for tip in self.help_tips:
            tip.hide()
        self.root.destroy()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Model Studio: analyze, prune, validate and export C")
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--input-length", type=int)
    parser.add_argument("--seq-length", type=int)
    args = parser.parse_args(argv)
    root = tk.Tk()
    application = ModelStudio(root)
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
