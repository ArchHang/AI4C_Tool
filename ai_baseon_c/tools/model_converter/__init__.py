"""Export inference graphs to heap-free C without eagerly importing a training framework."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .errors import ConversionError

if TYPE_CHECKING:
    from .api import convert_checkpoint, plan_checkpoint
    from .bottleneck_pruning import prune_bottlenecks
    from .deployment import DeploymentOptions
    from .device import DeviceBudget
    from .graph_ir import save_graph_checkpoint
    from .joint_pruning import PruningPolicy, convert_pruned_checkpoint
    from .lite_int8 import export_lite_int8
    from .pointwise_masks import pointwise_mask
    from .ports import save_named_graph_checkpoint

_FRONTENDS = {
    "convert_checkpoint": "api",
    "plan_checkpoint": "api",
    "DeviceBudget": "device",
    "DeploymentOptions": "deployment",
    "save_graph_checkpoint": "graph_ir",
    "save_named_graph_checkpoint": "ports",
    "prune_bottlenecks": "bottleneck_pruning",
    "pointwise_mask": "pointwise_masks",
    "PruningPolicy": "joint_pruning",
    "convert_pruned_checkpoint": "joint_pruning",
    "export_lite_int8": "lite_int8",
}
__all__ = [
    "ConversionError",
    "DeploymentOptions",
    "DeviceBudget",
    "PruningPolicy",
    "convert_checkpoint",
    "convert_pruned_checkpoint",
    "export_lite_int8",
    "plan_checkpoint",
    "pointwise_mask",
    "prune_bottlenecks",
    "save_graph_checkpoint",
    "save_named_graph_checkpoint",
]


def __getattr__(name: str) -> Any:
    """Resolve a public API on first use, then use normal module lookup."""
    if name not in _FRONTENDS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("." + _FRONTENDS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Keep lazily exported functions discoverable by inspection tools."""
    return sorted(set(globals()).union(__all__))
