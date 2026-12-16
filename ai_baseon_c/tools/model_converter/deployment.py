"""Single read-only planning boundary for automation, Studio and the C renderers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Real
import re
from typing import TYPE_CHECKING

import numpy as np

from library_sources import RUNTIME_TARGETS
from .budget import assess_budget, context_limit
from .model_types import ConversionError, ModelSpec, depthwise_default, validate_precision
from .optimization import GOALS, choose_plan
from .quantization import WEIGHT_SCALINGS
from .template_resources import template_resources

if TYPE_CHECKING:
    from .graph_resources import GraphLayout


@dataclass(frozen=True, kw_only=True)
class DeploymentOptions:
    """Value-only deployment policy. No paths, calibration samples or output handles."""

    precision: str = "int8"
    weight_scaling: str = "maxabs"
    mse_min_ratio: float = 0.5
    mse_steps: int = 101
    activation_policy: str = "dynamic"
    calibration_method: str = "minmax"
    cache_policy: str = "none"
    cache_budget_bytes: int | None = None
    recurrent_block: int = 1
    fp32_depthwise: bool = False
    depthwise_per_channel: bool | None = None
    q28: bool = False
    adaptive_q28: bool = False
    optimize: str = "manual"
    resize_policy: str = "auto"
    ram_budget_bytes: int | None = None
    usage: str = "once"
    instances: int = 1
    ram_regions: tuple[int, ...] = ()
    flash_budget_bytes: int | None = None
    runtime_target: str = "auto"
    bundle_runtime: bool = False
    prefix: str = "ai_model"
    input_scale: float = 1 / 255
    input_zero_point: int = 0

    @property
    def bundled_target(self) -> str | None:
        return self.runtime_target if self.bundle_runtime or self.runtime_target != "auto" else None


@dataclass(frozen=True)
class DeploymentPlan:
    """One export's resolved policy and placement. References the original, read-only arrays."""

    spec: ModelSpec
    options: DeploymentOptions
    payload: dict
    memory: dict
    budget: dict
    layout: GraphLayout | None

    @property
    def fits_budget(self) -> bool:
        return not (self.budget["flash_shortfall_bytes"] or self.budget["ram_shortfall_bytes"])


def validate_graph_options(cache_policy, cache_budget_bytes, recurrent_block, activation_policy,
                           calibration_method):
    """Check which optimizations an operator graph supports."""
    if cache_policy != "none" or cache_budget_bytes is not None:
        raise ConversionError("Operator graphs read constant weights directly. Use cache_policy=none without a cache budget.")
    if type(recurrent_block) is not int or recurrent_block != 1:
        raise ConversionError("Operator graphs process one recurrent step at a time. Use recurrent_block=1.")
    if activation_policy not in ("dynamic", "static") or calibration_method not in (
            "minmax", "reconstruct", "lp3"):
        raise ConversionError("Operator graphs support MinMax, static INT8 reconstruction or LP3.")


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
    o = options
    validate_precision(spec, o.precision)
    if type(o.bundle_runtime) is not bool:
        raise ConversionError("bundle_runtime must be boolean")
    if o.runtime_target not in RUNTIME_TARGETS:
        raise ConversionError("Unknown runtime target: " + str(o.runtime_target))
    if o.runtime_target != "auto" and o.cache_policy == "packed":
        raise ConversionError("DSP-packed weights require the automatic target. Select none or copy for portable C.")
    if not isinstance(o.prefix, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", o.prefix):
        raise ConversionError("prefix must be a lowercase C identifier beginning with a letter")
    if (not isinstance(o.input_scale, Real) or isinstance(o.input_scale, bool)
            or not 0 < o.input_scale <= float(np.finfo(np.float32).max)
            or np.float32(o.input_scale) <= 0 or type(o.input_zero_point) is not int
            or not 0 <= o.input_zero_point <= 255):
        raise ConversionError("uint8 input requires positive finite float32 scale and zero point in [0,255]")
    if o.weight_scaling not in WEIGHT_SCALINGS:
        raise ConversionError("weight_scaling must be maxabs, mse or refine")
    if (not isinstance(o.mse_min_ratio, Real) or isinstance(o.mse_min_ratio, bool)
            or not 0 < o.mse_min_ratio <= 1):
        raise ConversionError("mse_min_ratio must be finite in (0,1]")
    if type(o.mse_steps) is not int or not 2 <= o.mse_steps <= 10001:
        raise ConversionError("mse_steps must be an integer in [2,10001]")
    if o.cache_policy not in ("none", "packed", "copy"):
        raise ConversionError("cache_policy must be none, packed or copy")
    if o.activation_policy not in ("dynamic", "static"):
        raise ConversionError("activation_policy must be dynamic or static")
    if o.calibration_method not in ("minmax", "balanced", "reconstruct", "lp3"):
        raise ConversionError("calibration_method must be minmax, balanced, reconstruct or lp3")
    if o.calibration_method == "balanced" and o.activation_policy != "static":
        raise ConversionError("Balanced calibration requires activation_policy=static")
    graph = spec is not None and spec.architecture == "graph"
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
    if o.adaptive_q28:
        if not graph or o.activation_policy != "static" or o.precision not in ("int8", "both"):
            raise ConversionError("adaptive_q28 requires a static INT8 operator graph")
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
    o = resolve_options(spec, options)
    if o.optimize == "manual":
        return _evaluate(spec, o)
    return choose_plan(spec, o, _evaluate)


def _evaluate(spec, o, *, minimize_workspace=False):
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

        layout = plan_layout(spec, o.precision, o.fp32_depthwise, o.depthwise_per_channel,
                             o.activation_policy, o.q28, limit, o.resize_policy,
                             minimize_workspace=minimize_workspace)
        payload, memory = layout.payload, {**layout.memory, **layout.locations}
        if o.adaptive_q28:
            memory["q28"] = {**memory["q28"], "adaptive_affine_bits": True}
    else:
        payload, memory = template_resources(spec, o.precision, o.cache_policy, o.cache_budget_bytes,
                                             o.recurrent_block, o.activation_policy, o.calibration_method)
    budget = assess_budget(memory["parameter_array_bytes"], memory["workspace_members"],
                           o.flash_budget_bytes, o.ram_budget_bytes, usage=o.usage,
                           instances=o.instances, regions=o.ram_regions,
                           streaming=memory.get("streaming"))
    return DeploymentPlan(spec, o, payload, memory, budget, layout)
