"""Prepare private affine branches and spatial reductions for projection fusion.

Only the explicit data-free projection policy calls this pass. The identities
hold over real numbers. Removing an activation quantizer can change INT8 codes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import prod

import numpy as np
import torch

from . import graph_ir, graph_ops
from .model_types import ConversionError, ModelSpec

_REGIONS = frozenset({"parallel", "global_mean"})
_MAX_ELEMENTS = 4_000_000
_MAX_TOTAL = 16_000_000


@dataclass(frozen=True)
class _Arm:
    """A private affine map with an optional inference-time normalization."""

    start: int
    end: int
    source: int

    @property
    def members(self) -> tuple[int, ...]:
        return (self.start,) if self.start == self.end else (self.start, self.end)


def _arm(nodes: list, end: int, users: Counter) -> _Arm | None:
    if end < 0 or users[end] != 1:
        return None
    start = nodes[end]["inputs"][0] if nodes[end]["op"] == "batchnorm" else end
    if start < 0 or users[start] != 1 or nodes[start]["op"] not in graph_ops.AFFINE:
        return None
    node = nodes[start]
    if end != start and node["op"] == "linear" and len(node["shape"]) != 2:
        return None
    return _Arm(start, end, node["inputs"][0])


def _compatible(branches: list[_Arm], nodes: list, arrays: dict, anchor: dict) -> bool:
    """Require identical sampling origins, group partitions and output axes."""
    shape = arrays[anchor["params"]["weight"]].shape
    for arm in branches:
        node = nodes[arm.start]
        kernel = arrays[node["params"]["weight"]].shape
        if node["op"] != anchor["op"] or shape[:2] != kernel[:2]:
            return False
        if node["op"] == "linear":
            continue
        attrs = node["attrs"]
        if (attrs["groups"] != anchor["attrs"]["groups"]
                or attrs["stride"] != anchor["attrs"]["stride"]):
            return False
        for k, limit, pad, dilation in zip(kernel[2:], shape[2:], attrs["padding"],
                                            attrs["dilation"], strict=True):
            if k % 2 == 0 or k > limit or dilation != 1 or pad != k // 2:
                return False
    return True


def _join(nodes: list, arrays: dict, arms: list[_Arm], anchor: dict) -> dict | None:
    """Align odd kernels at their centers and add one optional identity map."""
    key = anchor["params"]["weight"]
    shape = arrays[key].shape
    total = np.zeros(shape, np.float64)
    offset = np.zeros(shape[0], np.float64)
    bias_key = None
    for arm in arms:
        params = nodes[arm.start]["params"]
        w = arrays[params["weight"]].astype(np.float64)
        b = np.zeros(shape[0], np.float64)
        if "bias" in params:
            bias_key = params["bias"]
            b = arrays[bias_key].astype(np.float64)
        if arm.start != arm.end:
            norm = nodes[arm.end]["params"]
            scale = arrays[norm["scale"]].astype(np.float64)
            w.reshape(len(w), -1)[:] *= scale[:, None]
            bias_key = norm["offset"]
            b = b * scale + arrays[bias_key]
        slices = tuple(slice((m-k)//2, (m+k)//2) for m, k in zip(shape[2:], w.shape[2:]))
        total[(slice(None), slice(None), *slices)] += w
        offset += b

    if len(arms) == 1:
        # Grouped convolution indexes the input within each group.
        row = np.arange(shape[0])
        total[(row, row % shape[1], *(k//2 for k in shape[2:]))] += 1.0

    if any(not np.isfinite(v).all() or np.max(np.abs(v)) > np.finfo(np.float32).max
           for v in (total, offset)):
        return None
    params = {"weight": key}
    arrays[key] = total.astype(np.float32)
    if bias_key is not None:
        params["bias"] = bias_key
        arrays[bias_key] = offset.astype(np.float32)
    return params


def _parallel(nodes: list, at: int, users: Counter, owners: Counter, arrays: dict,
              shapes: dict, remaining: int) -> tuple[list[int], int]:
    node = nodes[at]
    left, right = node["inputs"]
    branches = [arm for ref in (left, right) if (arm := _arm(nodes, ref, users))]
    if not branches:
        return [], 0
    if len(branches) == 2:
        if branches[0].source != branches[1].source:
            return [], 0
    else:
        arm = branches[0]
        bypass = right if arm.end == left else left
        if arm.source != bypass or tuple(shapes[bypass]) != tuple(node["shape"]):
            return [], 0

    removed = [i for arm in branches for i in arm.members]
    if any(owners[k] != 1 for i in removed for k in nodes[i]["params"].values()):
        return [], 0
    # Broadcast addition cannot be replaced by an identity convolution.
    if any(nodes[arm.end]["shape"] != node["shape"] for arm in branches):
        return [], 0
    candidates = [nodes[arm.start] for arm in branches]
    anchor = max(candidates, key=lambda n: arrays[n["params"]["weight"]].size)
    size = arrays[anchor["params"]["weight"]].size
    if size > min(_MAX_ELEMENTS, remaining) or not _compatible(branches, nodes, arrays, anchor):
        return [], 0
    if len(branches) == 1:
        w = arrays[anchor["params"]["weight"]]
        attrs = anchor["attrs"]
        if w.shape[0] != w.shape[1] * attrs.get("groups", 1) or any(
                step != 1 for step in attrs.get("stride", ())):
            return [], 0
    params = _join(nodes, arrays, branches, anchor)
    if params is None:
        return [], 0
    nodes[at] = dict(anchor, name=node["name"], params=params, shape=node["shape"])
    return removed, size


def _move_mean(nodes: list, at: int, users: Counter, owners: Counter, arrays: dict,
               shapes: dict) -> int | None:
    """Exchange only a full spatial mean with a stride-one pointwise map."""
    pool = nodes[at]
    source = pool["inputs"][0]
    if source < 0 or users[source] != 1 or prod(pool["shape"][2:]) != 1:
        return None
    point = nodes[source]
    if point["op"] not in graph_ops.CONVOLUTIONS or prod(point["shape"][2:]) <= 1:
        return None
    if any(owners[key] != 1 for key in point["params"].values()):
        return None
    attrs = point["attrs"]
    kernel = arrays[point["params"]["weight"]]
    if (prod(kernel.shape[2:]) != 1 or any(attrs["padding"])
            or any(step != 1 for step in attrs["stride"])):
        return None
    # When a projection narrows channels, charge the extra reductions.
    # One removed spatial point saves kernel.size MACs, but requires
    # Cin-Cout extra additions. Reject tiny or grouped maps with no margin.
    x = point["inputs"][0]
    if 2 * (shapes[x][1] - point["shape"][1]) >= kernel.size:
        return None
    shape = [*shapes[x][:2], *pool["shape"][2:]]
    nodes[source] = dict(pool, name=point["name"], inputs=[x], shape=shape)
    nodes[at] = dict(point, name=pool["name"], inputs=[source], shape=pool["shape"])
    shapes[source] = shape
    return source


def prepare(spec: ModelSpec, families: frozenset[str] = _REGIONS) -> tuple[ModelSpec, list[dict]]:
    """Return a validated, compact graph and the transformations it used.

    Each rewrite keeps the original region output and never edits a caller's
    tensors. A shared input of two removed arms remains live at the new sink.
    """
    nodes = list(spec.metadata["nodes"])
    output = spec.metadata["output"]
    arrays = spec.arrays.copy()
    owners = Counter(k for n in nodes for k in n["params"].values())
    users = Counter(i for n in nodes for i in n["inputs"])
    users[output] += 1
    shapes = {i: graph_ops.tensor_shape(spec, i) for i in range(-1, len(nodes))}
    removed: set[int] = set()
    changes: list[dict] = []
    remaining = _MAX_TOTAL
    for i, node in enumerate(nodes):
        if node["op"] == "add" and len(node["inputs"]) == 2 and "parallel" in families:
            consumed, cost = _parallel(nodes, i, users, owners, arrays, shapes, remaining)
            if consumed:
                remaining -= cost
                removed.update(consumed)
                changes.append({"family": "parallel", "source": nodes[consumed[0]]["name"],
                                "output": node["name"],
                                "removed": [nodes[k]["name"] for k in consumed]})
        elif node["op"] in ("adaptiveavgpool1d", "adaptiveavgpool2d") and "global_mean" in families:
            source = _move_mean(nodes, i, users, owners, arrays, shapes)
            if source is not None:
                changes.append({"family": "global_mean", "source": nodes[source]["name"],
                                "output": node["name"], "removed": []})

    if not changes:
        return spec, []
    return rebuild(spec, nodes, removed, arrays), changes


def rebuild(spec: ModelSpec, nodes: list, removed: set[int], arrays: dict) -> ModelSpec:
    """Renumber live nodes, discard unused weights and validate the new graph."""
    ids = {-1: -1}
    compact: list[dict] = []
    for i, node in enumerate(nodes):
        if i not in removed:
            ids[i] = len(compact)
            compact.append(dict(node, inputs=[ids[j] for j in node["inputs"]]))
    metadata = dict(spec.metadata, nodes=compact, output=ids[spec.metadata["output"]])
    keys = {key for n in compact for key in n["params"].values()}
    state = {k: torch.from_numpy(v) for k, v in arrays.items() if k in keys}
    result = graph_ir.parse_graph(state, metadata)
    if result.dimensions != spec.dimensions:
        raise ConversionError("Affine region changed the input/output contract")
    return result
