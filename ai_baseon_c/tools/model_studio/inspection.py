"""Summarize validated tensors and explain what an import actually checked."""

from __future__ import annotations

from pathlib import Path

from .i18n import message as tr


def inventory_summary(tensors: list[dict]) -> dict:
    """Group existing statistics without reading or copying any weights again."""
    groups = {}
    dtypes = {}
    statistics = {"tensors": 0, "elements": 0, "bytes": 0}
    for tensor in tensors:
        # A prefix is just part of a key. One group may span several layers.
        prefix, dot, _ = tensor["name"].partition(".")
        suffix = tensor["name"].rsplit(".", 1)[-1]
        if suffix in ("running_mean", "running_var", "num_batches_tracked"):
            statistics["tensors"] += 1
            for field in ("elements", "bytes"):
                statistics[field] += tensor[field]
        for table, key in ((groups, prefix if dot else None), (dtypes, tensor["dtype"])):
            entry = table.setdefault(key, {
                "name": key, "tensors": 0, "elements": 0, "bytes": 0, "zero_elements": 0,
            })
            entry["tensors"] += 1
            for field in ("elements", "bytes", "zero_elements"):
                entry[field] += tensor[field]

    def largest_first(table):
        return sorted(table.values(), key=lambda item: (-item["bytes"], item["name"] or ""))

    return {
        "tensor_count": len(tensors),
        "running_stat_names": statistics,
        "dtypes": largest_first(dtypes),
        "groups": largest_first(groups),
    }


def import_report(session, precision: str) -> dict:
    """Separate graph evidence, a schema match and a failed graph import."""
    declared = session.metadata.get("schema")
    spec = session.spec
    checks = [{"name": tr("读取权重"), "status": "passed",
               "detail": tr("已读取并检查 {0:,} 个张量。", len(session.state))}]
    dimensions = False
    if spec is None:
        # Import the tensor backend only after opening a file, not at GUI startup.
        from model_converter.schema import matches_cnn_weights

        reason = str(session.warnings[-1]) if session.warnings else ""
        dimensions = declared != "torch_graph_v1" and (
            matches_cnn_weights(session.state) or
            any(key.endswith("weight_hh_l0") for key in session.state) or
            any(token in reason for token in ("seq_length", "input_length", "input length", "fc1 input")))
        if declared:
            title = tr("权重可读，文件中的结构未通过检查")
            action = tr("核对下方报错和保存时的模型配置，必要时用原训练代码重新生成计算图。")
        else:
            title = tr("权重可读，缺少可确认的计算图")
            action = (tr("选择定义模型的 Python 文件和原模型入口，提供输入形状或样例。仅凭张量名和尺寸无法确定前向连接、步长和分支。"))
        if dimensions and "does not encode its activation" not in reason:
            action = tr("可先在左侧补充训练时的输入尺寸并重新分析，或用导入向导指定原模型。")
        detail = reason.split("A state_dict stores tensors only.")[0].strip()
        if detail.startswith("Cannot identify a supported CNN/RNN/LSTM state_dict"):
            detail = tr("文件未提供可用的计算图，权重名称也没有匹配到已知结构。")
        elif "does not encode its activation" in detail:
            detail = tr("循环权重没有记录实际使用的激活函数，请提供原训练模型。")
        checks.append({"name": tr("模型结构"), "status": "failed" if declared else "needs_input",
                       "detail": detail, "diagnostic": reason})
    else:
        inferred = not declared and spec.architecture != "graph"
        title = tr("参数布局匹配，请确认前向结构") if inferred else tr("结构检查通过，已生成部署估算")
        action = (tr("请对照训练代码核对连接、激活函数和输入尺寸。如不一致，请使用导入向导。")
                  if inferred else tr("可继续导出。请用相同的预处理输入对比 PyTorch 与生成的 C 输出。"))
        checks.append({"name": tr("模型结构"), "status": "review" if inferred else "passed",
                       "detail": f"{spec.schema} · {tr('依据权重布局识别') if inferred else tr('已解析模型结构')}"})
    checks.append({"name": tr("部署规划"), "status": "passed" if spec else "not_run",
                   "detail": tr("{0} · 已估算计算量和常量占用。", precision) if spec else tr('需要有效的计算图。')})
    checks.append({"name": tr("C 数值与设备性能"), "status": "not_run",
                   "detail": tr("导入检查不含 C 执行、精度评估或设备测速。")})
    report = {
        "file": Path(session.source).name if session.source else None,
        "sha256": session.sha256, "title": title, "action": action, "checks": checks,
        "needs_dimensions": dimensions,
    }
    if session.preparation:
        prepared = session.preparation
        report["factory"] = prepared["factory"]
        report["weights_file"] = prepared["file"]
        for field in ("path_checks", "path_observed", "source_hints"):
            if field in prepared:
                report[field] = prepared[field]
        report["checks"] = prepared["checks"] + checks[1:]
    return report


def failed_import(source: Path, error: Exception, progress: dict | None = None) -> dict:
    """Preserve worker evidence, including when the worker or publication failed."""
    report = dict(progress or {})
    report.setdefault("file", source.name)
    checks = list(report.get("checks", []))
    if not any(check["status"] == "failed" for check in checks):
        stage = tr("打开或保存计算图") if checks else tr("读取与分析文件") if progress is None else tr("运行导入向导")
        checks.append({"status": "failed", "name": stage, "detail": str(error)[:4000]})
        report.update(title=stage + tr("未通过"),
                      action=tr("请核对文件、导入设置和下方的错误信息。原文件已保留。"))
    checks.append({"name": tr("C 数值与设备性能"), "status": "not_run", "detail": ""})
    report["checks"] = checks
    return report
