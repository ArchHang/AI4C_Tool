"""Single read-only planning boundary for automation, Studio and the C renderers."""

from __future__ import annotations

import re
from dataclasses import replace
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
from library_sources import ARM_TARGETS, RUNTIME_TARGETS, supports_arm_dsp

from . import graph_order, recurrent_schedule
from .budget import assess_budget, context_limit
from .device import constrain
from .model_types import (
    ConversionError,
    ModelSpec,
    depthwise_default,
    validate_precision,
)
from .optimization import GOALS, choose_plan
from .planning import (
    MATCHING_METHODS,
    PEAK_POLICIES,
    RECURRENT_POLICIES,
    DeploymentOptions,
    DeploymentPlan,
)
from .quantization import WEIGHT_SCALINGS
from .template_resources import template_resources

if TYPE_CHECKING:
    from .graph_resources import GraphLayout


def validate_graph_options(cache_policy, cache_budget_bytes, recurrent_block, activation_policy,
                           calibration_method):
    """Check which optimizations an operator graph supports."""
    if cache_policy != "none" or cache_budget_bytes is not None:
        raise ConversionError("Operator graphs read constant weights directly. Use cache_policy=none without a cache budget.")
    if type(recurrent_block) is not int or recurrent_block not in (1, 2):
        raise ConversionError("recurrent_block must be 1 or 2")
    if activation_policy not in ("dynamic", "static") or calibration_method not in (
            "minmax", "reconstruct", "lp3", *MATCHING_METHODS):
        raise ConversionError("Operator graphs support MinMax, reconstruction, LP3 or output matching.")


def validate_depthwise_options(spec, fp32_depthwise, depthwise_per_channel):
    """Validate shared API options before dispatch to the selected model type."""
    for name, enabled in (("fp32_depthwise", fp32_depthwise),
                          ("depthwise_per_channel", depthwise_per_channel)):
        if type(enabled) is not bool:
            raise ConversionError(f"{name} must be boolean")
        if enabled and (spec is None or spec.architecture != "graph"):
            raise ConversionError(f"{name} requires a PyTorch operator graph")
    if fp32_depthwise and depthwise_per_channel:
        raise ConversionError("fp32_depthwise and depthwise_per_channel cannot be used together")


def resolve_options(spec: ModelSpec | None, options: DeploymentOptions) -> DeploymentOptions:
    """Check cross-cutting policy, including the Studio inventory-only case."""
    o = (replace(options, recurrent_block=1)
         if options.recurrent_block is None else options)
    validate_precision(spec, o.precision)
    if type(o.full_range_relu) is not bool:
        raise ConversionError("full_range_relu must be boolean")
    if o.full_range_relu and (
            o.precision != "int8" or o.activation_policy != "dynamic"
            or o.replay_profile is not None or o.projection_fusion or o.peak_policy != "full"
            or o.usage != "once" or o.calibration_method != "minmax"
            or (spec is not None and spec.architecture != "graph")):
        raise ConversionError("full_range_relu requires a dynamic INT8 graph with current-frame peaks")
    if type(o.mixed_activations) is not bool:
        raise ConversionError("mixed_activations must be boolean")
    if o.mixed_activations and (
            o.precision != "int8" or o.activation_policy != "dynamic" or o.fp32_depthwise
            or o.calibration_method != "minmax" or o.projection_fusion or o.usage != "once"
            or (spec is not None and spec.architecture != "graph")):
        raise ConversionError("Mixed activations require a single-use dynamic INT8 graph without "
                              "calibration, FP32 depthwise overrides or projection fusion")
    if type(o.projection_fusion) is not bool:
        raise ConversionError("projection_fusion must be boolean")
    if o.projection_fusion and (
            o.precision != "int8" or o.activation_policy != "dynamic"
            or o.calibration_method != "minmax" or o.usage != "once"
            or (spec is not None and spec.architecture != "graph")):
        raise ConversionError("Projection fusion requires a dynamic INT8 graph without calibration")
    if type(o.bundle_runtime) is not bool:
        raise ConversionError("bundle_runtime must be boolean")
    if o.runtime_target not in RUNTIME_TARGETS:
        raise ConversionError("Unknown runtime target: " + str(o.runtime_target))
    if not supports_arm_dsp(o.runtime_target) and o.cache_policy == "packed":
        raise ConversionError("DSP-packed weights require auto or a DSP-capable Cortex-M. Select none or copy for portable C.")
    if not isinstance(o.prefix, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", o.prefix):
        raise ConversionError("prefix must be a lowercase C identifier beginning with a letter")
    if (not isinstance(o.input_scale, Real) or isinstance(o.input_scale, bool)
            or not 0 < o.input_scale <= float(np.finfo(np.float32).max)
            or np.float32(o.input_scale) <= 0 or type(o.input_zero_point) is not int
            or not 0 <= o.input_zero_point <= 255):
        raise ConversionError("uint8 input requires positive finite float32 scale and zero point in [0,255]")
    if o.weight_scaling not in WEIGHT_SCALINGS:
        raise ConversionError(f"weight_scaling must be one of {WEIGHT_SCALINGS}")
    if (not isinstance(o.mse_min_ratio, Real) or isinstance(o.mse_min_ratio, bool)
            or not 0 < o.mse_min_ratio <= 1):
        raise ConversionError("mse_min_ratio must be finite in (0,1]")
    if type(o.mse_steps) is not int or not 2 <= o.mse_steps <= 10001:
        raise ConversionError("mse_steps must be an integer in [2,10001]")
    if o.cache_policy not in ("none", "packed", "copy"):
        raise ConversionError("cache_policy must be none, packed or copy")
    if o.activation_policy not in ("dynamic", "static"):
        raise ConversionError("activation_policy must be dynamic or static")
    if o.calibration_method not in ("minmax", "balanced", "reconstruct", "lp3", *MATCHING_METHODS):
        raise ConversionError("calibration_method must be minmax, balanced, reconstruct, lp3, "
                              "match, algebra, sensitivity, dynamic_fit or joint")
    if o.calibration_method == "balanced" and o.activation_policy != "static":
        raise ConversionError("Balanced calibration requires activation_policy=static")
    graph = spec is not None and spec.architecture == "graph"
    if o.peak_policy not in PEAK_POLICIES:
        raise ConversionError(f"peak_policy must be one of {PEAK_POLICIES}")
    if o.peak_policy != "full":
        if (not graph or o.activation_policy != "dynamic" or o.precision != "int8"
                or o.calibration_method != "minmax" or o.usage != "once" or o.projection_fusion):
            raise ConversionError("Peak search needs a dynamic INT8 graph, usage=once, "
                                  "without calibration or projection fusion")
        o = replace(o, q28=True)
    if o.fixed_gates is None:
        # A single table serves all quantized tanh/sigmoid cells. Leave the
        # full-precision controls and explicit minimum-Flash plans unchanged.
        enabled = (o.precision in ("int8", "both")
                   and o.optimize not in ("flash", "manual")
                   and recurrent_schedule.gate_owner(spec) is not None)
        o = replace(o, fixed_gates=enabled)
    if type(o.fixed_gates) is not bool:
        raise ConversionError("fixed_gates must be boolean or None")
    if o.fixed_gates and (o.precision == "fp32" or recurrent_schedule.gate_owner(spec) is None):
        raise ConversionError("Fixed gates require a quantized graph with a tanh RNN, GRU or LSTM")
    if o.calibration_method in MATCHING_METHODS:
        if not graph or o.activation_policy != "dynamic" or o.precision not in ("int8", "both"):
            raise ConversionError("Output matching requires a dynamic INT8 operator graph")
        if len(spec.metadata.get("ports", {}).get("outputs", ())) > 1:
            raise ConversionError("Output matching requires a single graph output")
    if o.calibration_method == "algebra" and (
            o.precision != "int8" or o.usage != "once" or recurrent_schedule.layers(spec)):
        raise ConversionError("Graph algebra requires a feed-forward INT8 graph and usage=once")
    if o.calibration_method == "sensitivity" and (
            not recurrent_schedule.layers(spec) or o.recurrent_policy != "dynamic"):
        raise ConversionError("Sensitivity search requires graph RNN, GRU or LSTM "
                              "with recurrent_policy=dynamic")
    if o.recurrent_policy not in RECURRENT_POLICIES:
        raise ConversionError(f"recurrent_policy must be one of {RECURRENT_POLICIES}")
    if o.recurrent_policy != "dynamic" or (graph and o.recurrent_block == 2):
        recurrent_schedule.validate(spec, o.precision, o.recurrent_block, o.recurrent_policy)
    if o.calibration_method == "lp3" and (
            not graph or o.activation_policy != "static" or o.precision not in ("int8", "both")):
        raise ConversionError("LP3 requires a static INT8 operator graph")
    if o.calibration_method == "reconstruct" and (
            not graph or o.activation_policy != "static" or o.precision not in ("int8", "both")):
        raise ConversionError("Reconstruction requires a static INT8 operator graph")
    if type(o.q28) is not bool or (o.q28 and not graph):
        raise ConversionError("q28 is a boolean option for INT8 operator graphs")
    if o.optimize not in GOALS:
        raise ConversionError(f"optimize must be one of {GOALS}")
    if type(o.adaptive_q28) is not bool:
        raise ConversionError("adaptive_q28 must be boolean")
    if o.fraction_bits is not None:
        if type(o.fraction_bits) is not int or not 16 <= o.fraction_bits <= 48:
            raise ConversionError("fraction_bits must be an integer from 16 to 48")
        if o.adaptive_q28:
            raise ConversionError("Choose either fraction_bits or per-channel normalization")
    if o.adaptive_q28 or o.fraction_bits is not None:
        if not graph or o.precision not in ("int8", "both"):
            raise ConversionError("Integer rescaling requires an INT8 operator graph")
        o = replace(o, q28=True)
    if o.resize_policy != "auto" and not graph:
        raise ConversionError("resize_policy requires an operator graph")
    if graph:
        validate_graph_options(o.cache_policy, o.cache_budget_bytes, o.recurrent_block,
                               o.activation_policy, o.calibration_method)
    channel = depthwise_default(spec, o.precision, o.fp32_depthwise, o.depthwise_per_channel)
    validate_depthwise_options(spec, o.fp32_depthwise, channel)
    return replace(o, depthwise_per_channel=channel)


def plan_deployment(spec: ModelSpec, options: DeploymentOptions) -> DeploymentPlan:
    """Resolve all storage decisions once. No rendering, calibration, or file I/O."""
    if options.full_range_relu:
        from .graph_q28 import full_range_edges

        options = replace(options, q28=True)
        base = graph_order.plan_dynamic(spec, options, _plan_order)
        layout = base.layout
        if layout is None:
            raise ConversionError("No integer graph for full_range_relu")
        grids = full_range_edges(base.spec, layout.plan)
        if not grids:
            raise ConversionError("No private ReLU or ReLU6 edge to a supported 1x1 convolution")
        nodes = base.spec.metadata["nodes"]
        sizes = {f"relu_offset:{i}": 4 * nodes[i]["shape"][1] for i in grids}
        extra = sum(sizes.values())
        total = layout.memory["parameter_array_bytes"] + extra
        if total > 2147483647:
            raise ConversionError("Full-range INT8 parameter arrays exceed the C99 limit")
        memory = dict(layout.memory, parameter_array_bytes=total)
        layout = replace(layout, plan=replace(layout.plan, relu_grids=grids),
                         payload={**layout.payload, **sizes}, memory=memory)
        report = {"edges": [{"producer": p, "consumer": c} for c, p in grids.items()],
                      "logical_range": [0, 255], "stored_zero_point": -128, "correction_bytes": extra}
        updated = dict(base.memory, parameter_array_bytes=total, full_range_relu=report)
        return _finish(base.spec, base.options, layout, layout.payload, updated)
    if options.replay_profile is not None:
        options = replace(options, q28=True)
        return _cost_replay(_plan_one(spec, options), options.replay_profile)
    if not options.projection_fusion:
        return graph_order.plan_dynamic(spec, options, _plan_order)

    # A projection boundary can change INT8 rounding. Preserve the unmodified
    # graph for reference verification, including when its arrays exceed budget.
    from . import graph_algebra

    return graph_algebra.plan_projections(_plan_one(spec, options), options, _plan_one)


def _plan_order(spec: ModelSpec, options: DeploymentOptions) -> DeploymentPlan:
    """Compare execution orders after each has its final budget and replay schedule."""
    return _range_schedule(_plan_one(spec, options))


def _range_schedule(base: DeploymentPlan) -> DeploymentPlan:
    """Inspect the winning layout only. Do not trade RAM or precision for a prediction."""
    from . import replay_cost

    layout, o = base.layout, base.options
    if layout is None or not base.fits_budget or not o.q28 or o.precision != "int8":
        return base
    if (o.activation_policy != "dynamic" or o.calibration_method != "minmax"
            or o.optimize in ("ram", "flash") or o.usage != "once" or o.flash_budget_bytes
            or (o.device and (o.device.device_flash_bytes or o.device.stack_bytes is not None))):
        return base
    selected = replay_cost.range_schedule(base.spec, layout, o.peak_policy, o.runtime_target)
    if selected is layout:
        return base
    return _record_layout(base, selected, base.memory.get("optimization"))


def _cost_replay(base: DeploymentPlan, record: str) -> DeploymentPlan:
    """Apply a measured replay policy, then reprice the winning layout once."""
    from . import replay_cost, replay_profile
    from .graph_resources import reclaim_replay

    o = base.options
    profile = replay_profile.decode(record)
    if (o.precision != "int8" or o.activation_policy != "dynamic" or not o.q28
            or base.layout is None or o.usage != "once" or o.optimize in ("ram", "flash")
            or o.projection_fusion or o.calibration_method != "minmax"):
        raise ConversionError("Replay profiling needs a dynamic integer INT8 graph "
                              "and a speed, balanced or manual goal")
    arm = ARM_TARGETS.get(o.runtime_target)
    if o.runtime_target != "auto" and not (arm and (
            (arm.backend == "arm_dsp" and arm.schedule == 7 and profile.backend == "m7_dsp")
            or (arm.backend == "neon" and arm.cpu == "cortex-a35" and profile.backend == "aarch64_neon"))):
        raise ConversionError("Replay profile does not match the selected processor")
    layout = replay_cost.select(base.spec, base.layout, profile)
    search = base.memory.get("optimization")
    # The older three-point record promises stable offsets. Keep that contract
    # and never reinterpret a partial replay forced by an earlier RAM limit.
    if (profile.version == 2 and base.fits_budget and not base.layout.plan.recompute
            and layout.plan.recompute):
        resized = reclaim_replay(base.spec, layout)
        if resized is not layout:
            trial = with_layout(base, resized, o)
            if trial.fits_budget:
                base, layout = trial, resized

    if (o.peak_policy == "certified" and not o.flash_budget_bytes and base.fits_budget
            and not (o.device and (o.device.device_flash_bytes or o.device.stack_bytes is not None))):
        layout = replay_cost.specialize(base.spec, layout, profile)

    result = _record_layout(base, layout, search)
    return result if o.peak_policy == "certified" else _range_schedule(result)


def _record_layout(base: DeploymentPlan, layout: GraphLayout, search: dict | None) -> DeploymentPlan:
    """Synchronize the final workspace, replay cost and optimization report."""
    memory = dict(base.memory, **layout.locations)
    memory["q28"] = {**base.memory["q28"], **layout.locations["q28"]}
    if search is not None:
        rows = list(search["candidates"])
        winner = search["selected"]
        actual = sum(row["extra_macs"] for row in memory["q28"]["dynamic_buffers"].values())
        rows[winner] = dict(rows[winner], replay_macs=actual,
                            workspace_bytes=base.budget["workspace_bytes_aligned"],
                            ram_required_bytes=base.budget["ram_required_bytes"])
        memory["optimization"] = dict(search, candidates=rows)
    return replace(base, memory=memory, layout=layout)


def _plan_one(spec: ModelSpec, options: DeploymentOptions) -> DeploymentPlan:
    """Plan one graph independently, preserving its original device limits."""
    if options.device is not None:
        limits = constrain(spec, options.device, options.instances,
                           ram=options.ram_budget_bytes, flash=options.flash_budget_bytes)
        options = replace(options, **limits)
    o = resolve_options(spec, options)
    if o.optimize == "manual":
        return _evaluate(spec, o)
    group = options.recurrent_block is None
    plan = choose_plan(spec, o, _evaluate, auto_projection=group)
    if (options.fixed_gates is None and o.fixed_gates
            and plan.budget["flash_shortfall_bytes"]):
        # Replan the actual placements. Removing the table can also make
        # previously rejected integer schedules feasible.
        plan = choose_plan(spec, replace(o, fixed_gates=False), _evaluate,
                           auto_projection=group)
    if (o.precision != "fp32"
            and recurrent_schedule.gate_owner(spec) is not None):
        gate = {
            "requested": {None: "auto", False: "float", True: "q20"}[options.fixed_gates],
            "selected": "q20" if plan.options.fixed_gates else "float",
            "flash_fallback": o.fixed_gates and not plan.options.fixed_gates,
        }
        search = dict(plan.memory["optimization"], gates=gate)
        plan = replace(plan, memory=dict(plan.memory, optimization=search))
    return plan


def _evaluate(spec, o, *, minimize_workspace=False, float_outputs=frozenset(), fusion=None):
    """Cost a single resolved variant with the real allocator."""
    layout = None
    limit = context_limit(o.ram_budget_bytes, o.instances, o.ram_regions)
    if o.usage == "stream":
        from . import graph_stream

        stream = graph_stream.select(spec) if spec.architecture == "graph" else None
        if stream is None:
            raise ConversionError("usage=stream requires a streamable graph")
        if limit is not None:
            limit = max(0, limit - stream.describe()["additional_bytes"]) & ~3
    if spec.architecture == "graph":
        from .graph_resources import plan_layout

        arm = ARM_TARGETS.get(o.runtime_target)
        replay_tables = o.runtime_target == "auto" or bool(arm and (
            (arm.backend == "arm_dsp" and arm.schedule == 7)
            or (arm.backend == "neon" and arm.cpu == "cortex-a35")))
        layout = plan_layout(spec, o.precision, o.fp32_depthwise, o.depthwise_per_channel,
                             o.activation_policy, o.q28, limit, o.resize_policy,
                             minimize_workspace=minimize_workspace, float_outputs=float_outputs,
                             fusion=fusion, mixed_activations=o.mixed_activations,
                             recurrent_block=o.recurrent_block, recurrent_policy=o.recurrent_policy,
                             fixed_gates=o.fixed_gates, allow_compact=o.optimize != "flash",
                             allow_post_gates=replay_tables,
                             allow_mean_sums=(o.optimize not in ("ram", "flash")
                                              and o.device is None
                                              and o.flash_budget_bytes is None),
                             allow_row_bands=(replay_tables and o.device is None
                                              and o.flash_budget_bytes is None),
                             retention_profile=("portable" if o.runtime_target == "auto" else
                                                "m7" if replay_tables and arm.schedule == 7 else
                                                "a35" if replay_tables else None),
                             m7_sum_schedule=bool(arm and arm.schedule == 7 and arm.backend == "arm_dsp"),
                             sum_encoder=((o.weight_scaling, o.mse_min_ratio, o.mse_steps)
                                          if o.calibration_method not in MATCHING_METHODS
                                          or o.calibration_method == "algebra" else None))
        if o.calibration_method in MATCHING_METHODS and not layout.kinds[1]:
            raise ConversionError("Output matching requires quantized weight matrices")
        if o.optimize == "flash":
            from . import graph_indexed, graph_sparse
            layout = graph_sparse.select(spec, layout, o)
            layout = graph_indexed.select(spec, layout, o)
        payload, memory = layout.payload, {**layout.memory, **layout.locations}
        custom_scaling = o.adaptive_q28 or o.fraction_bits is not None
        if custom_scaling and not layout.plan.scales and not any(
                unit.activation not in ("sigmoid", "tanh") for unit in layout.plan.q28.values()):
            raise ConversionError("Selecting K needs a compatible INT8 affine connection")
    else:
        payload, memory = template_resources(spec, o.precision, o.cache_policy, o.cache_budget_bytes,
                                             o.recurrent_block, o.activation_policy, o.calibration_method)
    return _finish(spec, o, layout, payload, memory)


def with_layout(base: DeploymentPlan, layout: GraphLayout,
                options: DeploymentOptions) -> DeploymentPlan:
    """Bind a verified alternative to the same graph and refresh its budget."""
    memory = {**layout.memory, **layout.locations}
    return _finish(base.spec, options, layout, layout.payload, memory)


def _finish(spec, o, layout, payload, memory):
    if "q28" in memory:
        projection = dict(memory["q28"])
        if o.fraction_bits is not None:
            projection["requested_fraction_bits"] = o.fraction_bits
        if o.adaptive_q28:
            projection["adaptive_affine_bits"] = True
        if projection["mode"] == "dynamic":
            projection["dynamic_affine"] = {
                "policy": ("normalize" if o.adaptive_q28 else
                           "manual" if o.fraction_bits is not None else "auto"),
                "multiplier_bits": 32, "max_fraction_bits": 48, "per_output_channel": True,
                "zero_relu": True, "excluded_activations": ["sigmoid", "tanh"],
            }
        memory = dict(memory, q28=projection)
    budget = assess_budget(memory["parameter_array_bytes"], memory["workspace_members"],
                           o.flash_budget_bytes, o.ram_budget_bytes, usage=o.usage,
                           instances=o.instances, regions=o.ram_regions,
                           streaming=memory.get("streaming"))
    return DeploymentPlan(spec, o, payload, memory, budget, layout)
