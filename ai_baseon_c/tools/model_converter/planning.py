"""Immutable request and selected layout shared by the compiler passes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .model_types import ModelSpec

if TYPE_CHECKING:
    from .graph_resources import GraphLayout


DEFAULT_GOAL = "balanced"
RECURRENT_POLICIES = ("dynamic", "bounded", "q28", "bounded_q28")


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
    # None leaves time grouping to the planner. Explicit 1 or 2 is binding.
    recurrent_block: int | None = None
    recurrent_policy: str = "dynamic"
    fp32_depthwise: bool = False
    depthwise_per_channel: bool | None = None
    q28: bool = False
    adaptive_q28: bool = False
    optimize: str = DEFAULT_GOAL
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
    fixed_gates: bool = False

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
