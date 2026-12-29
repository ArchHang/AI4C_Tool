"""Desktop controls for portable projects and repeatable host experiments."""

from datetime import datetime
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .i18n import tr
from .tables import ReportTables


def attach(app, files, tools):
    """Keep slow imports and all model work outside Tk callbacks."""
    def bind(menu, label, callback):
        def invoke():
            if not app.busy:
                app._guard(lambda: callback(app))
        menu.add_command(label=tr(label), command=invoke)

    files.add_separator()
    bind(files, "打开部署项目…", open_project)
    bind(files, "另存为部署项目…", save_project)
    tools.add_separator()
    bind(tools, "比较部署方案…", lambda a: run(a, "--compare"))
    bind(tools, "逐层误差与耗时…", lambda a: run(a, "--diagnose"))


def _settings(app):
    options, calibration, limits = app._export_settings()
    return dict(**options, **calibration, **limits, bundle_runtime=True,
                prefix=app.prefix.get(), input_scale=float(app.scale.get()),
                input_zero_point=int(app.zero_point.get()))


def check_assets(project):
    """Never silently substitute files changed since opening a project."""
    if project:
        from model_converter.projects import read

        if read(project.root).fingerprint != project.fingerprint:
            raise ValueError(tr("项目已变更，请重新打开。"))


def save_project(app):
    settings = _settings(app)
    session, project = app.current, app.loaded_project
    parent = filedialog.askdirectory(parent=app.root, title=tr("选择保存项目的父目录"))
    if not parent:
        return
    paths = [str(settings[k]) for k in ("calibration_data", "verify_data") if settings.get(k)]
    if paths and not messagebox.askokcancel(
            tr("确认复制数据"),
            tr("项目会包含模型和下列数据文件的完整副本。分享前请检查隐私。")
            + "\n\n" + "\n".join(paths), parent=app.root):
        return
    destination = Path(parent) / f"ai4c_project_{datetime.now():%Y%m%d_%H%M%S_%f}"

    def work():
        from model_converter.projects import create

        check_assets(project)
        return create(destination, session.state, session.spec, settings)

    def done(saved):
        text = tr("项目已保存。换电脑时请复制整个目录。")
        app.append_log(text + " " + str(saved.root))
        app.status.set(text)
        messagebox.showinfo(text, str(saved.root), parent=app.root)

    app._start(tr("保存部署项目"), work, done)


def _load(path):
    from model_converter import projects
    from model_converter.deployment import DeploymentOptions, plan_deployment
    from .analysis import analyze_deployment, load_session

    project = projects.read(path)
    policy = project.policy
    defaults = DeploymentOptions()
    if (project.extras.get("verify_protect") or policy.ram_regions or policy.q28
            or policy.resize_policy != defaults.resize_policy or policy.mse_steps != defaults.mse_steps
            or policy.mse_min_ratio != defaults.mse_min_ratio):
        raise ValueError(tr("该项目包含命令行专用设置。请使用 --project 复现。"))
    session = load_session(project.model, allow_inventory=False, auto_legacy=False)
    if session.sha256 != project.model_digest:
        raise ValueError(tr("项目已变更，请重新打开。"))
    return project, session, analyze_deployment(session, plan_deployment(session.spec, policy))


def _restore(app, result):
    """Replace the active session only after checking the entire snapshot."""
    project, session, analysis = result
    p, settings = project.policy, project.settings()
    app.original = app.current = app.analysis = app.baseline = app.validation = None
    app.import_identity = None
    app.input_length.set("")
    app.seq_length.set("")
    app.model_path.set(str(project.model))
    app.export_limits = {k: settings[k] for k in ("ram_budget_bytes", "flash_budget_bytes", "device")
                         if settings[k] is not None}
    if p.usage != "once":
        app.export_limits["usage"] = p.usage
    if p.instances != 1:
        app.export_limits["instances"] = p.instances
    sizes = ((p.device.device_flash_bytes, p.device.device_ram_bytes,
              p.device.reserved_flash_bytes, p.device.reserved_ram_bytes) if p.device else
             (p.flash_budget_bytes, p.ram_budget_bytes, 0, 0))
    app.budget_values = tuple("" if n is None else str(n / 1024) for n in sizes)
    app.limit_button.configure(text=tr("部署预算已启用 · 修改…") if app.export_limits else tr("检查部署预算…"))
    app._clear()
    app._accept_import((session, analysis, settings), app._identity())
    app.io_contract = settings.get("io_contract") or None
    method = p.calibration_method
    # Leave an unspecified mode at the imported graph's own default. A
    # transient invalid depthwise setting would clear other Tk fields.
    depthwise = app.depthwise_mode.get()
    if p.fp32_depthwise:
        depthwise = "fp32"
    elif p.depthwise_per_channel is not None:
        depthwise = "channel" if p.depthwise_per_channel else "tensor"
    values = dict(
        runtime_target=p.runtime_target, prefix=p.prefix, scale=str(p.input_scale),
        zero_point=p.input_zero_point, scaling=p.weight_scaling, deployment_goal=p.optimize,
        cache_budget=p.cache_budget_bytes, recurrent_policy=p.recurrent_policy,
        recurrent_block=p.recurrent_block or "auto",
        gate_mode="auto" if p.fixed_gates is None else ("q20" if p.fixed_gates else "float"),
        depthwise_mode=depthwise,
        affine_bits="adaptive" if p.adaptive_q28 else ("manual" if p.fraction_bits else "standard"),
        manual_bits=p.fraction_bits or 28, calibration_method=method if p.activation_policy == "static" else "minmax",
        match_weights=method in ("match", "sensitivity", "dynamic_fit", "joint", "algebra"),
        algebra=method == "algebra", projection_fusion=p.projection_fusion, peak_policy=p.peak_policy,
        mixed_activations=p.mixed_activations,
        joint_search=method in ("dynamic_fit", "joint"), sensitivity=method == "sensitivity",
        allow_static=method == "joint", protect_decisions=settings.get("protect_decisions", False),
        profile_candidates=False, device_profile="", static_head_profile="", calibration="",
        protected_classes=",".join(map(str, settings.get("calibration_protected_classes", ()))),
        ptq_data=settings.get("calibration_data"), ptq_samples=settings.get("calibration_samples", 256),
        dataset=settings.get("verify_data"), verify_max_abs=settings.get("verify_max_abs"),
        verify_min_accuracy=settings.get("verify_min_accuracy"), verify_c="verify_data" in settings)
    for name, value in values.items():
        getattr(app, name).set("" if value is None else value)
    app.loaded_project = project
    app._render()
    app.status.set(tr("项目已加载并校验文件。导出时会重新执行所选验证。"))


def open_project(app):
    path = filedialog.askopenfilename(parent=app.root, filetypes=[("AI4C", "*.ai4c")])
    if path:
        app._start(tr("检查部署项目"), lambda: _load(path),
                   lambda result: _restore(app, result))


def run(app, action):
    settings = _settings(app)
    compare = action == "--compare"
    if not compare:
        settings.pop("verify_max_abs", None)
        settings.pop("verify_min_accuracy", None)
    if not settings.get("verify_data"):
        choose = messagebox.askyesnocancel(
            tr("比较部署方案"),
            tr("选择验证样本并运行主机 C 测试？选择“否”仅比较预计资源，无需数据。"),
            parent=app.root) if compare else True
        if choose is None:
            return
        if choose:
            path = filedialog.askopenfilename(parent=app.root, title=tr("选择独立验证样本"),
                                              filetypes=[("NumPy", "*.npz *.npy")])
            if not path:
                return
            settings["verify_data"] = path
    session, project = app.current, app.loaded_project

    def work():
        from model_converter.workflow import experiment

        check_assets(project)
        report = experiment(action, session.spec, settings)
        report["checkpoint_sha256"] = None if session.changes else session.sha256
        return report

    app._start(tr("比较部署方案") if compare else tr("分析执行段"),
               work, lambda report: show(app, report))


def _number(value):
    return "—" if value is None else f"{value:.5g}"


def _show_layers(tree: ttk.Treeview, layers: list[dict]) -> None:
    """Yield to Tk between batches and cancel any pending work on close."""
    job = None

    def append(start: int = 0) -> None:
        nonlocal job
        job = None
        end = min(start + ReportTables.BATCH_SIZE, len(layers))
        for index in range(start, end):
            row = layers[index]
            err = row.get("error", {})
            tree.insert("", "end", values=(
                f"{row['index']}–{row['end']} {row['op']}", row["name"],
                _number(row["median_us"]), _number(err.get("max_abs")), _number(err.get("rmse")),
                err.get("worst_sample", "—")))
        if end < len(layers):
            job = tree.after(1, append, end)

    def cancel(_event) -> None:
        if job is not None:
            tree.after_cancel(job)

    tree.bind("<Destroy>", cancel, add="+")
    append()


def show(app, report):
    window = tk.Toplevel(app.root)
    window.geometry("890x450")
    compare = "candidates" in report
    title = tr("比较部署方案") if compare else tr("逐层误差与耗时")
    window.title(title)
    body = ttk.Frame(window, padding=14)
    body.pack(fill="both", expand=True)
    if compare:
        headers = [tr("部署方案"), tr("评估状态"), tr("已知 RAM (B)"),
                   tr("参数 (B)"), tr("主机 µs"), tr("最大绝对差"),
                   tr("分类正确率"), tr("回归 RMSE")]
        message = tr("★ 表示没有其他方案在全部可比指标上都不差且至少一项更好。采用各精度默认策略，资源为估算，主机耗时仅供参考。选中行查看说明。")
    else:
        headers = [tr("执行段"), tr("末端节点"), tr("主机 µs"),
                   tr("最大绝对差"), "RMSE", tr("最差样本索引")]
        message = tr("{0} 个输入 · 相对 FP32 C 的输出最大绝对差 {1} · 整网主机耗时 {2} µs。融合段仅比较可读取的边界，计时含探针开销。",
                     report["samples"], _number(report["output_error"]["max_abs"]), _number(report["latency"]["median_us"]))
    ttk.Label(body, text=message, wraplength=805).pack(fill="x", pady=(0, 10))
    footer = ttk.Frame(body)
    footer.pack(side="bottom", fill="x", pady=(10, 0))

    def save():
        path = filedialog.asksaveasfilename(parent=window, defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if path:
            with Path(path).open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)

    ttk.Button(footer, text=tr("保存报告副本…"), command=lambda: app._guard(save)).pack(side="right")
    hint = tr("— 表示没有可比数据。主机时间为七轮每样本均值的中位数。")
    if report.get("scope") == "output_only":
        hint = tr("当前模型只能比较整网输出。")
    detail = ttk.Label(footer, text=hint, wraplength=640)
    detail.pack(side="left", fill="x", expand=True)
    tree = ttk.Treeview(body, columns=list(range(len(headers))), show="headings", selectmode="browse")
    scroll = ttk.Scrollbar(body, command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    tree.pack(fill="both", expand=True)
    for i, label in enumerate(headers):
        tree.heading(i, text=label)
        tree.column(i, width=130 if i < 2 else 90, minwidth=54, anchor="center")
    if compare:
        statuses = dict(planned=tr("仅估算"), measured=tr("主机已测"),
                        over_budget=tr("超过预算"), rejected=tr("未通过验收"),
                        unavailable=tr("不可用"))
        rows = report["candidates"]
        for i, row in enumerate(rows):
            size, check = row.get("resources", {}), row.get("acceptance", {})
            task = check.get("task", {})
            accuracy = task.get("accuracy")
            tree.insert("", "end", iid=str(i), values=(
                ("★ " if row["candidate"] in report["frontier"]["candidates"] else "") + row["candidate"],
                statuses[row["status"]], size.get("known_ram_bytes", "—"),
                size.get("parameter_bytes", "—"), _number(row.get("host_latency", {}).get("median_us")),
                _number(check.get("numerical", {}).get("max_abs")),
                "—" if accuracy is None else f"{accuracy:.2%}", _number(task.get("rmse"))))

        def selected(_):
            if tree.selection():
                row = rows[int(tree.selection()[0])]
                detail.configure(text=row.get("reason", hint))

        tree.bind("<<TreeviewSelect>>", selected)
    else:
        _show_layers(tree, report["layers"])
    app.status.set(title)
