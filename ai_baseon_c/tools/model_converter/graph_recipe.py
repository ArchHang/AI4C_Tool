"""Bind named tensor files to data-only, statically checked computation graphs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from .errors import ConversionError
from .graph_ir import _CaptureContext, _identifier, _input_shape, parse_graph
from .graph_ir_lower import fixed_norm

Recipe = dict[str, Any]
_MAX_DOCUMENT = 4 * 1024 * 1024


def _unique(pairs: list[tuple[str, Any]]) -> Recipe:
    result: Recipe = {}
    for key, value in pairs:
        if key in result:
            raise ConversionError(f"Duplicate graph field {key!r}")
        result[key] = value
    return result


def read_recipe(path: Path) -> Recipe:
    """Reject duplicate keys and non-finite JSON before graph construction."""
    try:
        with path.open("rb") as stream:
            content = stream.read(_MAX_DOCUMENT + 1)
        if len(content) > _MAX_DOCUMENT:
            raise ConversionError("Graph description exceeds 4 MiB")
        item = json.loads(content, object_pairs_hook=_unique, parse_constant=_invalid_number)
    except (OSError, ValueError, RecursionError) as exc:
        raise ConversionError(f"Cannot read graph description: {exc}") from exc
    if not isinstance(item, dict):
        raise ConversionError("Expected a JSON object for the graph description")
    return item


def _invalid_number(value: str) -> None:
    raise ConversionError(f"Invalid graph number {value}")


@lru_cache(maxsize=1)
def _catalog() -> Recipe:
    return read_recipe(Path(__file__).with_name("vision_recipes.json"))


def vision_names() -> tuple[str, ...]:
    """Names are choices for explicit binding, never evidence of the model type."""
    return tuple(sorted(_catalog()))


def vision_recipe(name: str) -> Recipe:
    entry = _catalog().get(name)
    if entry is None:
        raise ConversionError(f"Unknown vision model {name!r}")
    return deepcopy({k: v for k, v in entry.items() if k != "sha256"})


def identify_vision(digest: str) -> str | None:
    """Only exact, registered checkpoint bytes can select a forward graph implicitly."""
    return next((name for name, entry in _catalog().items() if entry["sha256"] == digest), None)


def sensitive_gates(nodes: list[dict]) -> bool:
    """Flag compounded rounding exposure, without claiming measured accuracy."""
    operations = {item["op"] for item in nodes}
    return {"silu", "sigmoid", "mul"}.issubset(operations) and any(
        item["op"] == "conv2d" and item["attrs"]["groups"] == item["shape"][1] > 1
        for item in nodes
    )


def _bind_node(ctx: _CaptureContext, item: Recipe, state: Mapping[str, torch.Tensor],
               used: set[str], counters: set[str]) -> None:
    index = len(ctx.nodes)
    if not isinstance(item, dict) or item.keys() - {"name", "op", "inputs", "attrs", "params"}:
        raise ConversionError(f"Malformed graph description at node {index}")
    name, op, refs = item.get("name", f"node_{index}"), item.get("op"), item.get("inputs")
    attrs, keys = item.get("attrs", {}), item.get("params", {})
    if (not _identifier(name) or name in ctx.names or not _identifier(op)
            or not isinstance(refs, list) or not refs
            or any(type(i) is not int or not -1 <= i < index for i in refs)
            or not isinstance(attrs, dict) or not isinstance(keys, dict)
            or any(not _identifier(k) or not isinstance(v, str) for k, v in keys.items())):
        raise ConversionError(f"Invalid graph operator, name or operand at node {index}")
    params = {}
    for role, key in keys.items():
        if key not in state:
            raise ConversionError(f"{name}: missing tensor {key}")
        tensor = state[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32
                or tensor.layout != torch.strided or tensor.device.type != "cpu"):
            raise ConversionError(f"{name}: expected dense FP32 CPU tensor {key}")
        used.add(key)
        params[role] = tensor

    node = _Node(name)
    if op != "frozen_bn":
        ctx.add(node, op, refs, attrs, params)
        return
    if (len(refs) != 1 or set(attrs) != {"eps"}
            or set(keys) != {"weight", "bias", "running_mean", "running_var"}):
        raise ConversionError(f"{name}: incomplete frozen batch normalization")
    variance = params["running_var"]
    if not torch.all(variance.isfinite() & (variance >= 0)):
        raise ConversionError(f"{name}: invalid running variance")
    prefix, sep, leaf = keys["running_mean"].rpartition(".")
    if leaf == "running_mean":
        counters.add(prefix + sep + "num_batches_tracked")
    fixed_norm(ctx, node, refs[0], params["running_mean"], variance,
               params["weight"], params["bias"], attrs["eps"])


class _Node:
    """An identity-keyed name for the same graph builder used by PyTorch capture."""

    def __init__(self, name: str):
        self.name = name


def bind_recipe(state: Mapping[str, torch.Tensor], description: Recipe) -> tuple[dict, dict]:
    """Resolve forward edges, infer each shape, then validate the entire connected IR."""
    if set(description) != {"input_shape", "nodes", "output"}:
        raise ConversionError("Graph requires input_shape, nodes and output")
    nodes, output = description["nodes"], description["output"]
    if (not isinstance(nodes, list) or not 0 < len(nodes) <= 8192
            or type(output) is not int or output != len(nodes) - 1):
        raise ConversionError("Expected 1..8192 ordered nodes with the final node as output")
    ctx = _CaptureContext(_input_shape(description["input_shape"]))
    used: set[str] = set()
    counters: set[str] = set()
    try:
        for item in nodes:
            _bind_node(ctx, item, state, used, counters)
    except (KeyError, IndexError, TypeError, ArithmeticError, RuntimeError, ValueError) as exc:
        raise ConversionError(f"Graph node {len(ctx.nodes)}: {exc}") from exc
    for key in set(state) - used:
        value = state[key]
        if key not in counters or value.shape != () or value.dtype != torch.int64:
            raise ConversionError(f"Unused tensor {key!r} in supplied weights")
    weights, metadata = ctx.finish(output)
    if len(metadata["nodes"]) != len(nodes):
        raise ConversionError("Graph description contains disconnected operators")
    parse_graph(weights, metadata)
    return weights, metadata
