"""File-based Python API. Planning never stages a directory or evaluates calibration samples."""

from dataclasses import asdict
from pathlib import Path

from ai4c_version import VERSION
from library_sources import runtime_sources, target_metadata

from .deployment import DeploymentOptions, DeploymentPlan, plan_deployment
from .device import DeviceBudget
from .loaders import load_checkpoint
from .optimization import DEFAULT_GOAL
from .planning import MATCHING_METHODS
from .schema import ConversionError, parse_spec

PLAN_FORMAT = "ai4c_plan_v1"
_DEFAULT_OPTIONS = DeploymentOptions()


def _prepare(checkpoint, architecture, input_length, seq_length, trusted_module, options):
    if not isinstance(options, DeploymentOptions):
        raise ConversionError("options must be DeploymentOptions")
    state, metadata, digest = load_checkpoint(checkpoint, trusted_module)
    spec = parse_spec(state, metadata, architecture, input_length, seq_length)
    return plan_deployment(spec, options), digest


def describe_plan(plan: DeploymentPlan, digest: str) -> dict:
    """Return stable JSON fields without serializing tensor values or C source."""
    spec, o, layout = plan.spec, plan.options, plan.layout
    report = {
        "format": PLAN_FORMAT, "ok": True, "fits_budget": plan.fits_budget,
        "tool_version": VERSION, "resources": plan.resources,
        "checkpoint_sha256": digest, "architecture": spec.architecture, "schema": spec.schema,
        "dimensions": spec.dimensions, "options": asdict(o), "budget": plan.budget,
        "calibration_required": o.activation_policy == "static" or o.calibration_method in MATCHING_METHODS,
        "runtime_sources": runtime_sources(spec.architecture),
        **target_metadata(o.runtime_target),
        "runtime_bundled": o.bundled_target is not None and layout is None,
        "memory": plan.memory, "array_payload_bytes": plan.payload,
        "inferred_from_weights": not bool(spec.metadata.get("schema")),
    }
    if layout is not None:
        nodes = spec.metadata["nodes"]
        if "ports" in spec.metadata:
            report["ports"] = spec.metadata["ports"]
        report.update(nodes=nodes, output_node=spec.metadata["output"],
                      graph_optimizations=layout.plan.describe(nodes),
                      depthwise_per_channel_nodes=[nodes[i]["name"] for i in sorted(layout.plan.per_channel)],
                      fp32_depthwise_nodes=[nodes[i]["name"] for i in sorted(layout.plan.floating)])
    return report


def plan_checkpoint(checkpoint: str | Path, *, architecture: str = "auto",
                    input_length: int | None = None, seq_length: int | None = None,
                    trusted_module: bool = False, options: DeploymentOptions = _DEFAULT_OPTIONS) -> dict:
    """Inspect one checkpoint. A valid but oversized plan returns fits_budget=False."""
    plan, digest = _prepare(checkpoint, architecture, input_length, seq_length, trusted_module, options)
    return describe_plan(plan, digest)


def convert_checkpoint(checkpoint, output_dir, architecture="auto", precision="int8",
                       prefix="ai_model", input_length=None, seq_length=None,
                       input_scale=1 / 255, input_zero_point=0, trusted_module=False,
                       bundle_runtime=False, weight_scaling="maxabs", mse_min_ratio=0.5,
                       mse_steps=101, cache_policy="none", cache_budget_bytes=None,
                       activation_policy="dynamic", calibration_data=None, calibration_samples=256,
                       recurrent_block=None, recurrent_policy: str = "dynamic",
                       calibration_method="minmax", runtime_target="auto",
                       calibration_protected_classes=None, static_head_profile=None, fp32_depthwise=False,
                       depthwise_per_channel=None, flash_budget_bytes: int | None = None,
                       ram_budget_bytes: int | None = None, q28: bool = False,
                       resize_policy: str = "auto", optimize: str = DEFAULT_GOAL,
                       adaptive_q28: bool = False, fraction_bits: int | None = None,
                       verify_data: str | Path | None = None,
                       verify_max_abs: float | None = None,
                       verify_min_accuracy: float | None = None,
                       verify_protect: tuple[int, ...] = (),
                       usage: str = "once", instances: int = 1,
                       ram_regions: tuple[int, ...] = (), fixed_gates: bool | None = None,
                       protect_decisions: bool = False, profile_candidates: bool = False,
                       device_profile: str | Path | None = None,
                       device: DeviceBudget | None = None,
                       io_contract: str | Path | dict | None = None,
                       projection_fusion: bool = False,
                       full_range_relu: bool = False,
                       replay_profile: str | Path | None = None,
                       peak_policy: str = "full", mixed_activations: bool = False) -> dict:
    """Write a validated checkpoint's C package atomically and return its manifest.

    Use save_graph_checkpoint in the training environment to capture a custom
    model's operators, parameters and fixed input shape. For a supported weight
    layout without input dimensions, supply input_length or seq_length.
    Depthwise convolutions in quantized graphs use per-channel input scales.
    Set depthwise_per_channel=False for a verified shared scale, or
    fp32_depthwise to keep these convolutions in floating point.
    Automatic planning keeps the requested precision and activation policy.
    Use optimize="manual" to pin the floating rescale path, or q28=True
    to require a compatible fixed-point path.
    projection_fusion=True allows a graph rewrite selected without samples.
    mixed_activations=True protects standalone spatial SiLU with dynamic INT16 codes.
    full_range_relu=True uses 256 levels on proven private dynamic ReLU edges.
    Its INT8 decisions may change. Use verify_data to check the original FP32 C.
    fraction_bits=16..48 requests a shared affine shift. Dynamic channels
    retain integer overflow protection. None selects the shift automatically.
    Leave fixed_gates=None for budget-aware integer gates on INT8 recurrent graphs.
    True requires the table. False uses the regular floating gates.
    With usage="stream", verification and weight matching use ordered NPZ
    blocks with explicit stream_start flags and optional stream_steps.
    With calibration_method="dynamic_fit", supply representative training inputs
    to fit INT8 weights to the dynamic C graph. Ranges remain data-dependent.
    "joint" also allows static feed-forward ranges. Both can select mixed
    recurrent projections and protect correct decisions when labels are given.
    For dynamic_fit, joint or sensitivity
    search, export a fresh profiling archive with profile_candidates,
    then supply its completed device_profile on a second conversion.
    replay_profile accepts a separate 256-byte depthwise timing record. It
    requires the same execution backend and workspace placement as the probe.
    """
    from .emitter import emit_deployment
    from .publication import staged_export
    from .replay_profile import load_record

    options = DeploymentOptions(
        replay_profile=load_record(replay_profile), peak_policy=peak_policy,
        prefix=prefix, precision=precision, input_scale=input_scale, input_zero_point=input_zero_point,
        weight_scaling=weight_scaling, mse_min_ratio=mse_min_ratio, mse_steps=mse_steps,
        cache_policy=cache_policy, cache_budget_bytes=cache_budget_bytes, recurrent_block=recurrent_block,
        recurrent_policy=recurrent_policy, fixed_gates=fixed_gates,
        activation_policy=activation_policy, calibration_method=calibration_method,
        mixed_activations=mixed_activations,
        fp32_depthwise=fp32_depthwise, depthwise_per_channel=depthwise_per_channel,
        optimize=optimize, adaptive_q28=adaptive_q28, fraction_bits=fraction_bits,
        usage=usage, instances=instances, ram_regions=ram_regions,
        q28=q28, ram_budget_bytes=ram_budget_bytes, flash_budget_bytes=flash_budget_bytes,
        resize_policy=resize_policy, runtime_target=runtime_target, bundle_runtime=bundle_runtime,
        device=device, projection_fusion=projection_fusion, full_range_relu=full_range_relu,
    )
    plan, digest = _prepare(checkpoint, architecture, input_length, seq_length, trusted_module, options)
    with staged_export(output_dir, allow_existing=not profile_candidates) as staging:
        manifest = emit_deployment(
            plan, staging, checkpoint_sha256=digest, calibration_data=calibration_data,
            calibration_samples=calibration_samples, static_head_profile=static_head_profile,
            calibration_protected_classes=calibration_protected_classes,
            verify_data=verify_data, verify_max_abs=verify_max_abs,
            verify_min_accuracy=verify_min_accuracy,
            verify_protect=verify_protect, io_contract=io_contract,
            protect_decisions=protect_decisions,
            profile_candidates=profile_candidates, device_profile=device_profile,
        )
        return manifest
