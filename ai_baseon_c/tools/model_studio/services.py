"""Transactional export of the current in-memory candidate and analysis reports."""

import csv
import hashlib
import json
import os
from pathlib import Path

import torch

from model_converter.budget import enforce_budget
from model_converter.emitter import emit_model
from model_converter.publication import staged_export
from model_converter.schema import ConversionError

from .analysis import analyze_session


def state_digest(session):
    """Fingerprint tensor identity, not the source checkpoint or optimizer state."""
    digest = hashlib.sha256()
    for name, value in sorted(session.state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)],
                                 ensure_ascii=False).encode("utf-8"))
        digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def export_session(session, output_dir, prefix="ai_model", precision="int8",
                   input_scale=1 / 255, input_zero_point=0, weight_scaling="maxabs",
                   bundle_runtime=True, validation=None, cache_policy="none", cache_budget_bytes=None,
                   recurrent_block=1, activation_policy="dynamic", calibration_data=None,
                   calibration_samples=256, calibration_method="minmax", runtime_target="auto",
                   calibration_protected_classes=None, static_head_profile=None, fp32_depthwise=False,
                   depthwise_per_channel=False, flash_budget_bytes: int | None = None,
                   ram_budget_bytes: int | None = None, q28: bool = False) -> dict:
    """Publish a complete new directory; never reload the original checkpoint."""
    if session.spec is None:
        raise ConversionError("当前仅能查看张量；缺少受支持的计算图，不能生成 C。")
    if session.spec.architecture == "graph" and validation is not None:
        raise ConversionError("导出通用图时请省略 FP32 候选验证记录，并用相同输入对比 C 与原模型。")
    from library_sources import RUNTIME_TARGETS
    if runtime_target not in RUNTIME_TARGETS:
        raise ConversionError("未知部署目标：" + str(runtime_target))
    if runtime_target != "auto" and cache_policy == "packed":
        raise ConversionError("当前目标使用可移植 C，请选择常量直读或复制到 RAM。")
    bundle_runtime = bundle_runtime or runtime_target != "auto"
    destination = Path(output_dir).expanduser().absolute()
    deployment = dict(precision=precision, weight_scaling=weight_scaling, cache_policy=cache_policy,
                      cache_budget_bytes=cache_budget_bytes, recurrent_block=recurrent_block,
                      activation_policy=activation_policy, fp32_depthwise=fp32_depthwise,
                      depthwise_per_channel=depthwise_per_channel, q28=q28,
                      ram_budget_bytes=ram_budget_bytes)
    with staged_export(destination) as staging:
        analysis = analyze_session(session, calibration_method=calibration_method, **deployment)
        manifest = emit_model(session.spec, staging, prefix=prefix,
                              input_scale=input_scale, input_zero_point=input_zero_point,
                              checkpoint_sha256=session.sha256 if not session.changes else None,
                              calibration_data=calibration_data, calibration_samples=calibration_samples,
                              calibration_method=calibration_method,
                              calibration_protected_classes=calibration_protected_classes,
                              static_head_profile=static_head_profile,
                              bundled_target=runtime_target if bundle_runtime else None,
                              **deployment)
        enforce_budget(staging, manifest, flash_budget_bytes, ram_budget_bytes)
        manifest["studio_provenance"] = {
            "source_checkpoint": str(session.source) if session.source else None,
            "source_checkpoint_sha256": session.sha256,
            "candidate_state_sha256": state_digest(session),
            "changes": session.changes,
            "inherited_history": session.metadata.get("studio_history", []),
        }
        manifest["studio_analysis"] = analysis["summary"]
        manifest["candidate_fp32_comparison"] = validation
        manifest["quality_status"] = ("sample_comparison_only" if validation else "not_evaluated")
        manifest["target_performance"] = "not_measured"
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        (staging / "analysis.json").write_text(
            json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        readme = staging / "README.txt"
        text = readme.read_text(encoding="utf-8")
        text += "\nModel Studio: analysis.json contains theoretical batch-one MAC counts.\n"
        if session.spec.architecture == "graph":
            text += "Use the same preprocessed tensors and compare C outputs with the original PyTorch model.\n"
        else:
            text += ("Pruning comparison, when present, compares PyTorch FP32 candidates only;\n"
                     "it does not validate generated INT8 C or target performance.\n")
        readme.write_text(text, encoding="utf-8")
    return {"directory": str(destination), "manifest": manifest, "analysis": analysis}


def write_analysis_report(analysis, path, overwrite=False):
    """Export JSON or per-layer CSV; create exclusively unless explicitly allowed."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".json", ".csv"):
        raise ConversionError("分析报告格式必须为 .json 或 .csv。")
    source = analysis.get("source", {}).get("path")
    if source:
        same_path = path.resolve() == Path(source).resolve()
        same_file = path.exists() and Path(source).exists() and os.path.samefile(path, source)
        if same_path or same_file:
            raise ConversionError("报告不能覆盖源模型。")
    mode = "w" if overwrite else "x"
    if suffix == ".json":
        text = json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        with path.open(mode, encoding="utf-8") as stream:
            stream.write(text)
    else:
        columns = ["name", "op", "input_shape", "output_shape", "parameters", "weight_bytes",
                   "macs", "activation_bytes", "notes"]
        if analysis.get("architecture") == "graph":
            columns.extend(("input_nodes", "parameter_roles"))
        with path.open(mode, encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for layer in analysis["layers"]:
                row = {name: layer.get(name) for name in columns}
                for name, value in row.items():
                    if isinstance(value, (list, dict)):
                        row[name] = json.dumps(value, ensure_ascii=False)
                    elif isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
                        row[name] = "'" + value
                writer.writerow(row)
    return str(path)
