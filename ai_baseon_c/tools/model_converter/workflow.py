"""File-based workflows shared by the CLI and desktop, without any GUI imports."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
import json
from pathlib import Path
import tempfile

from ai4c_version import VERSION
from . import host_check, projects
from .acceptance import VerificationError
from .deployment import DeploymentOptions, plan_deployment
from .emitter import emit_resolved
from .loaders import load_checkpoint
from .model_types import ConversionError, ModelSpec
from .publication import staged_export
from .schema import parse_spec


def _policies(options: DeploymentOptions, calibrated: bool):
    """Compare bit widths with the same caller constraints and input encoding."""
    common = replace(options, activation_policy="dynamic", calibration_method="minmax",
                     adaptive_q28=False, fraction_bits=None, q28=False, fixed_gates=None,
                     depthwise_per_channel=None, fp32_depthwise=False, mixed_activations=False,
                     cache_policy="none", cache_budget_bytes=None, recurrent_policy="dynamic",
                     recurrent_block=None, projection_fusion=False, peak_policy="full",
                     replay_profile=None)
    yield "fp32", replace(common, precision="fp32")
    dynamic = replace(common, precision="int8", peak_policy=options.peak_policy,
                      replay_profile=options.replay_profile)
    if options.mixed_activations:
        dynamic = replace(dynamic, q28=options.q28)
    yield "int8_dynamic", dynamic
    if options.mixed_activations:
        yield "int8_mixed_activations", replace(dynamic, mixed_activations=True)
    if options.projection_fusion:
        yield "int8_projection", replace(common, precision="int8", projection_fusion=True)
    yield "int16", replace(common, precision="int16")
    if calibrated:
        yield "int8_static", replace(common, precision="int8", activation_policy="static")


def _frontier(rows: list, measured: bool) -> dict:
    """Only compare like-for-like metrics. Keep every non-dominated choice."""
    eligible = [r for r in rows if r["status"] == ("measured" if measured else "planned")]
    metrics = ["known_ram_bytes", "parameter_bytes"]
    values = {r["candidate"]: [r["resources"][k] for k in metrics] for r in eligible}
    if eligible and measured:
        # Without external reference scores FP32 C defines the origin of the
        # quantization delta. It has no independent parity verdict of its own.
        def delta(row):
            numerical = row["acceptance"]["numerical"]
            if row["candidate"] == "fp32" and numerical["reference"] is None:
                return 0.0
            return numerical["max_abs"]

        reference = "reference" if eligible[0]["evidence"]["independent_reference"] else "fp32_c"
        extra = {
            "host_median_us": lambda r: r.get("host_latency", {}).get("median_us"),
            "max_abs_vs_" + reference: delta,
            "accuracy": lambda r: r["acceptance"]["task"]["accuracy"],
            "task_rmse": lambda r: r["acceptance"]["task"]["rmse"],
        }
        for key, read in extra.items():
            if all(read(r) is not None for r in eligible):
                metrics.append(key)
                for row in eligible:
                    value = read(row)
                    values[row["candidate"]].append(-value if key == "accuracy" else value)

    def dominates(left, right):
        return left != right and all(a <= b for a, b in zip(left, right))

    keep = [name for name, vector in values.items()
            if not any(dominates(other, vector) for other in values.values())]
    return dict(metrics=metrics, candidates=keep, scope="host" if measured else "resources_only")


@host_check.reuse_graph_objects()
def compare(spec: ModelSpec, policy: DeploymentOptions, **inputs) -> dict:
    """Price each candidate. Only score candidates with an independent data set."""
    from .diagnostics import benchmark

    verify = inputs.get("verify_data")
    calibration = inputs.get("calibration_data")
    if not verify and (inputs.get("verify_protect") or any(inputs.get(k) is not None
                       for k in ("verify_max_abs", "verify_min_accuracy"))):
        raise ConversionError("Verification thresholds require --verify-data")
    evidence = {}
    common = {k: inputs[k] for k in ("verify_data", "verify_max_abs", "verify_min_accuracy",
                                     "verify_protect", "io_contract") if k in inputs}
    rows = []
    for name, candidate in _policies(policy, bool(calibration)):
        row = {"candidate": name, "status": "unavailable", "policy": asdict(candidate)}
        rows.append(row)
        try:
            plan = plan_deployment(spec, candidate)
            row.update(resources=plan.resources, fits_budget=plan.fits_budget,
                       budget=plan.budget, status="planned" if plan.fits_budget else "over_budget")
            if candidate.mixed_activations:
                count = len(plan.layout.plan.wide_activations)
                row["int16_activation_count"] = count
                if not count:
                    row.update(status="unavailable", reason="No eligible spatial SiLU boundary")
                    continue
            if candidate.projection_fusion:
                row["projection_fusion"] = plan.memory["projection_fusion"]
                if not row["projection_fusion"]["selected"]:
                    row.update(status="unavailable", reason=row["projection_fusion"]["reason"])
                    continue
            if not plan.fits_budget or not verify:
                continue
            checks = dict(common)
            if candidate.activation_policy == "static":
                checks.update(calibration_data=calibration,
                              calibration_samples=inputs.get("calibration_samples", 256))
            with tempfile.TemporaryDirectory(prefix="ai4c-compare-") as temp:
                root = Path(temp)
                package = root / "model"
                package.mkdir()
                manifest, resolved = emit_resolved(plan, package, **checks)
                check = manifest["host_check"]
                evidence = {k: check[k] for k in ("compiler", "flags", "inputs_sha256",
                                                   "labels_sha256", "reference_sha256",
                                                   "samples", "independent_reference") if k in check}
                if check.get("task_regression"):
                    evidence["targets_sha256"] = check["task_regression"]["targets_sha256"]
                row.update(status="measured", acceptance=manifest["acceptance"],
                           resources=resolved.resources, evidence=evidence)
                if candidate.usage == "once":
                    row["host_latency"] = benchmark(resolved, package, root, Path(verify))
        except VerificationError as exc:
            row.update(status="rejected", reason=str(exc), acceptance=exc.acceptance)
        except ConversionError as exc:
            row.update(status="unavailable", reason=str(exc))
    if any(row.get("evidence", evidence) != evidence for row in rows):
        raise ConversionError("Verification inputs or compiler changed during comparison")
    return dict(format="ai4c_comparison_v1", tool_version=VERSION, candidates=rows,
                frontier=_frontier(rows, bool(verify)),
                target_performance="not_measured", has_verification_data=bool(verify))


def experiment(action: str, spec: ModelSpec, settings: dict) -> dict:
    """Run a private host experiment without touching a deployed model."""
    values = dict(settings)
    options = {f.name: values.pop(f.name) for f in fields(DeploymentOptions) if f.name in values}
    policy = DeploymentOptions(**options)
    selected = [Path(values[k]).expanduser() for k in ("calibration_data", "verify_data")
                if values.get(k)]
    for path in selected:
        if not path.is_file():
            raise ConversionError(f"Data file not found: {path.name}")
    if len(selected) == 2 and selected[0].samefile(selected[1]):
        raise ConversionError("Use separate calibration and verification data")
    if any(values.get(k) for k in ("profile_candidates", "device_profile", "static_head_profile")):
        raise ConversionError("Use a regular export to evaluate a device or head profile")
    if action == "--compare":
        return compare(spec, policy, **values)
    if action == "--diagnose":
        from .diagnostics import diagnose

        if values.get("verify_protect") or any(values.get(k) is not None
                for k in ("verify_max_abs", "verify_min_accuracy")):
            raise ConversionError("Use --compare or export to enforce acceptance thresholds")
        return diagnose(spec, policy, **values)
    raise ConversionError(f"Unsupported experiment {action}")


def run(action: str, args: dict) -> dict:
    """Convert CLI options to a portable snapshot or a JSON-only host report."""
    settings = dict(args)
    model = settings.pop("checkpoint")
    output = settings.pop("output_dir")
    settings.pop("plan")
    state, meta, digest = load_checkpoint(model, settings.pop("trusted_module"))
    spec = parse_spec(state, meta, settings.pop("architecture"),
                      settings.pop("input_length"), settings.pop("seq_length"))
    if action == "--save-project":
        settings["bundle_runtime"] = True
        project = projects.create(output, state, spec, settings)
        return dict(format=projects.FORMAT, project=projects.FILENAME,
                    sha256=project.fingerprint, tool_version=VERSION)
    report = experiment(action, spec, settings)
    report["checkpoint_sha256"] = digest
    with staged_export(output) as stage:
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report
