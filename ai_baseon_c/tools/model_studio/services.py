"""Transactional export of the current in-memory candidate and analysis reports."""

import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import torch

from model_converter.deployment import DeploymentOptions, plan_deployment
from model_converter.emitter import emit_resolved
from model_converter.optimization import DEFAULT_GOAL
from model_converter.publication import staged_export
from model_converter.schema import ConversionError

from .i18n import tr
from .analysis import analyze_deployment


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
                   recurrent_block=None, activation_policy="dynamic", calibration_data=None,
                   calibration_samples=256, calibration_method="minmax", runtime_target="auto",
                   calibration_protected_classes=None, static_head_profile=None, fp32_depthwise=False,
                   depthwise_per_channel=None, flash_budget_bytes: int | None = None,
                   ram_budget_bytes: int | None = None, q28: bool = False, resize_policy="auto",
                   optimize: str = DEFAULT_GOAL, adaptive_q28: bool = False,
                   fraction_bits: int | None = None,
                   verify_data: str | Path | None = None, usage: str = "once",
                   instances: int = 1, ram_regions: tuple[int, ...] = (),
                   recurrent_policy: str = "dynamic", fixed_gates: bool | None = None,
                   protect_decisions: bool = False, profile_candidates: bool = False,
                   device_profile: str | Path | None = None,
                   device=None, io_contract: str | Path | dict | None = None,
                   verify_max_abs: float | None = None,
                   verify_min_accuracy: float | None = None, projection_fusion: bool = False,
                   peak_policy: str = "full", mixed_activations: bool = False) -> dict:
    """Publish a complete new directory; never reload the original checkpoint."""
    if session.spec is None:
        raise ConversionError(tr("当前仅能查看张量；缺少受支持的计算图，不能生成 C。"))
    if session.spec.architecture == "graph" and validation is not None:
        raise ConversionError(tr("导出通用图时请省略 FP32 候选验证记录，并用相同输入对比 C 与原模型。"))
    destination = Path(output_dir).expanduser().absolute()
    options = DeploymentOptions(
        prefix=prefix, precision=precision, input_scale=input_scale, input_zero_point=input_zero_point,
        weight_scaling=weight_scaling, cache_policy=cache_policy, cache_budget_bytes=cache_budget_bytes,
        recurrent_block=recurrent_block, activation_policy=activation_policy,
        recurrent_policy=recurrent_policy, fixed_gates=fixed_gates,
        calibration_method=calibration_method, fp32_depthwise=fp32_depthwise,
        depthwise_per_channel=depthwise_per_channel, q28=q28, resize_policy=resize_policy,
        ram_budget_bytes=ram_budget_bytes, flash_budget_bytes=flash_budget_bytes,
        optimize=optimize, adaptive_q28=adaptive_q28, fraction_bits=fraction_bits,
        usage=usage, instances=instances, ram_regions=ram_regions,
        runtime_target=runtime_target, bundle_runtime=bundle_runtime, device=device,
        projection_fusion=projection_fusion, peak_policy=peak_policy,
        mixed_activations=mixed_activations,
    )
    with staged_export(destination) as staging:
        plan = plan_deployment(session.spec, options)
        manifest, plan = emit_resolved(
            plan, staging, checkpoint_sha256=session.sha256 if not session.changes else None,
            calibration_data=calibration_data, calibration_samples=calibration_samples,
            calibration_protected_classes=calibration_protected_classes,
            static_head_profile=static_head_profile,
            protect_decisions=protect_decisions, profile_candidates=profile_candidates,
            device_profile=device_profile,
            verify_data=verify_data, verify_max_abs=verify_max_abs,
            verify_min_accuracy=verify_min_accuracy, io_contract=io_contract,
        )
        sensitivity = manifest.get("weight_matching", {}).get("sensitivity")
        if (plan.layout is not None and plan.memory["workspace_bytes_lower_bound"]
                != manifest["workspace_bytes_lower_bound"]):
            raise ConversionError("Studio workspace differs from the measured model")
        analyzed = session
        if "graph_algebra" in manifest and session.spec is not plan.spec:
            # Keep the open checkpoint and its digest unchanged. Only the deployed
            # tensor inventory and the graph for the analysis pane have changed.
            state = {k: torch.from_numpy(v) for k, v in plan.spec.arrays.items()}
            analyzed = replace(session, spec=plan.spec, state=state, metadata=plan.spec.metadata)
        analysis = analyze_deployment(analyzed, plan)
        if sensitivity:
            analysis["deployment"]["sensitivity"] = sensitivity
        manifest["studio_provenance"] = {
            "source_checkpoint": Path(session.source).name if session.source else None,
            "source_checkpoint_sha256": session.sha256,
            "candidate_state_sha256": state_digest(session),
            "changes": session.changes,
            "inherited_history": session.metadata.get("studio_history", []),
        }
        manifest["studio_analysis"] = analysis["summary"]
        manifest["candidate_fp32_comparison"] = validation
        manifest["quality_status"] = ("sample_comparison_only" if validation else "not_evaluated")
        matching = manifest.get("weight_matching") or manifest.get("graph_algebra", {})
        if matching:
            manifest["quality_status"] = "calibration_c_replayed"
        if "host_check" in manifest:
            manifest["quality_status"] = "host_c_replayed"
        manifest["target_performance"] = (
            "supplied_device_profile" if matching.get("device_profile") else "not_measured")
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
    """Export JSON or CSV of known layers or, for an inventory, actual tensors."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".json", ".csv"):
        raise ConversionError(tr("分析报告格式必须为 .json 或 .csv。"))
    source = analysis.get("source", {}).get("path")
    if source:
        same_path = path.resolve() == Path(source).resolve()
        same_file = path.exists() and Path(source).exists() and os.path.samefile(path, source)
        if same_path or same_file:
            raise ConversionError(tr("报告不能覆盖源模型。"))
    mode = "w" if overwrite else "x"
    if suffix == ".json":
        text = json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        with path.open(mode, encoding="utf-8") as stream:
            stream.write(text)
    else:
        columns = ["name", "op", "input_shape", "output_shape", "parameters", "weight_bytes",
                   "macs", "activation_bytes", "notes"]
        rows = analysis["layers"]
        if not analysis.get("supported", True):
            columns = ["name", "shape", "dtype", "elements", "bytes", "zero_elements",
                       "zero_fraction", "min", "max", "mean", "std"]
            rows = analysis["tensors"]
        elif analysis.get("architecture") == "graph":
            columns.extend(("input_nodes", "parameter_roles"))
        with path.open(mode, encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for item in rows:
                row = {name: item.get(name) for name in columns}
                for name, value in row.items():
                    if isinstance(value, (list, dict)):
                        row[name] = json.dumps(value, ensure_ascii=False)
                    elif isinstance(value, str) and (
                            value.lstrip().startswith(("=", "+", "-", "@")) or
                            value.startswith(("\t", "\r", "\n"))):
                        row[name] = "'" + value
                writer.writerow(row)
    return str(path)
