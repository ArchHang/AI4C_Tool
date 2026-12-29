"""Build independent channel and shared-column edits on validated graphs."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from math import prod

import numpy as np
import torch
from torch import Tensor

from . import bottleneck_pruning as se
from .graph_ir import parse_graph
from .model_types import ConversionError, ModelSpec


@dataclass(frozen=True)
class Edit:
    """One alternative for a region. The unchanged region costs nothing to store."""

    family: str
    sites: tuple[int, ...]
    method: str
    fraction: float
    macs_saved: int
    # A49 paired layer observations, cycles saved, linearly scaled within a shape.
    a35: int
    m7: int

    @property
    def key(self) -> str:
        return f"{self.sites[0]}/{self.method}/{self.fraction:g}"


# (input, expansion, SE squeeze, projection, input side, output side, depthwise kernel).
# Paired mean cycle differences from the A49 layer trace at the 8-aligned width.
# Do not extrapolate to other planes or unmeasured cores.
_SE_CYCLES = {
    (40, 240, 64, 40, 14, 14, 5): (56, 7_171_000, 20_187_000),
    (48, 288, 72, 96, 14, 7, 5): (72, 5_133_908, 9_349_208),
    (96, 576, 144, 96, 7, 7, 5): (144, 7_714_962, 87_106_524),
}


def _expansion(spec: ModelSpec, i: int) -> list[Edit]:
    nodes = spec.metadata["nodes"]
    block = nodes[i:i + 14]
    conv = [block[j] for j in (0, 3, 7, 9, 12)]
    matrices = [spec.arrays[n["params"]["weight"]] for n in conv]
    if any(n["shape"][2] != n["shape"][3] for n in conv):
        return []
    hidden, inputs = matrices[0].shape[:2]
    shape = (inputs, hidden, matrices[2].shape[0], matrices[4].shape[0],
             conv[0]["shape"][2], conv[1]["shape"][2], matrices[1].shape[2])
    if shape not in _SE_CYCLES or matrices[1].shape[2] != matrices[1].shape[3]:
        return []
    removed, a35, m7 = _SE_CYCLES[shape]
    width_cost = sum(w.size * prod(n["shape"][2:]) for w, n in zip(matrices, conv)) // hidden
    options = []
    for ratio in (0.125, 0.25):
        count = int(hidden * ratio / 8) * 8
        options.append(Edit("se", (i,), "channels", ratio, width_cost * count,
                            round(a35 * count / removed), round(m7 * count / removed)))
    return options


def _plain(nodes: list[dict], i: int, readers: Counter) -> bool:
    """Only a private Conv-BN-ReLU output can be sliced together with its consumer."""
    part = nodes[i:i + 3]
    return ([n["op"] for n in part] == ["conv2d", "batchnorm", "relu"]
            and all(n["inputs"] == [i + k - 1] for k, n in enumerate(part) if k)
            and all(readers[j] == 1 for j in range(i, i + 3)))


def regions(spec: ModelSpec) -> list[list[Edit]]:
    """Match measured units by topology and geometry, never by model or parameter name."""
    nodes = spec.metadata["nodes"]
    uses = Counter(k for n in nodes for k in n["params"].values())
    readers = Counter(j for n in nodes for j in n["inputs"])
    starts = se._candidates(spec)
    blocked = {i + j for i in starts for j in range(14)}
    groups = [options for i in starts if (options := _expansion(spec, i))]
    small = []
    for i, node in enumerate(nodes):
        if i in blocked or node["op"] != "conv2d" or node["inputs"][0] < 0:
            continue
        key = node["params"]["weight"]
        attrs = node["attrs"]
        matrix = spec.arrays[key]
        if (uses[key] != 1 or attrs["groups"] != 1 or any(attrs["padding"])
                or tuple(attrs["stride"]) != (1, 1) or matrix.shape[-2:] != (1, 1)
                or np.count_nonzero(matrix) <= matrix.size // 2):
            continue
        shape = (*matrix.shape[:2], *node["shape"][2:])
        if shape == (576, 96, 7, 7):
            groups.append([Edit("tail", (i,), method, 0.5, 96 * 576 * 49 // 2,
                                3_713_041, 4_344_994) for method in ("2:4", "block50")])
        elif shape == (64, 64, 8, 8) and _plain(nodes, i, readers):
            small.append(i)

    # Four small projections share the indexed decoder's minimum 6 KiB saving.
    # Keep the group atomic so a single speculative edit cannot claim that saving.
    if len(small) == 4 and not any(i + j in blocked for i in small for j in range(3)):
        sites = tuple(small)
        work = 4 * 64 ** 3
        options = [Edit("pointwise", sites, method, 0.5, work // 2, 1_381_992, 527_722)
                   for method in ("2:4", "block50")]
        if (all(nodes[b]["inputs"] == [a + 2] for a, b in zip(sites[::2], sites[1::2]))
                and all(uses[k] == 1 for i in sites for n in nodes[i:i + 3]
                        for k in n["params"].values())):
            options.extend(Edit("pointwise", sites, "channels", ratio, int(work * ratio),
                                int(981_112 * ratio * 2), int(1_678_471 * ratio * 2))
                           for ratio in (0.25, 0.5))
        groups.append(options)
    if len(groups) > 8 or prod(len(g) + 1 for g in groups) > 8192:
        raise ConversionError("Too many pruning regions for bounded host search")
    return groups


def _masked(weight: Tensor, gram: Tensor, pattern: str) -> Tensor:
    """Select the same input indices in four output rows, then refit surviving columns."""
    result = weight.contiguous().clone()
    columns = weight.size(1)
    indices = torch.arange(columns)
    for group in result.view(-1, 4, columns, 1, 1):
        energy = group[:, :, 0, 0].double().square().sum(0) * gram.diagonal()
        tiles = energy.view(-1, 4)
        if pattern == "2:4":
            kept = tiles.argsort(dim=1, stable=True)[:, -2:] + 4 * torch.arange(len(tiles))[:, None]
        else:
            best = tiles.sum(1).argsort(stable=True)[-len(tiles) // 2:]
            kept = 4 * best[:, None] + torch.arange(4)
        keep = kept.flatten().sort().values
        drop = indices[~torch.isin(indices, keep)]
        group[:, keep] = se._reconstruct(gram, group, keep, drop)
        group[:, drop] = 0
    return result


def _shrink(nodes: list[dict], state: dict[str, Tensor], gram: Tensor,
            first: int, second: int, fraction: float) -> None:
    key = nodes[second]["params"]["weight"]
    width = state[key].size(1)
    order = se._importance(gram, state[key]).argsort(stable=True)
    count = int(width * fraction)
    keep = order[count:].sort().values
    state[key] = se._reconstruct(gram, state[key], keep, order[:count])
    for node in nodes[first:first + 3]:
        for param in node["params"].values():
            state[param] = state[param].index_select(0, keep)
        node["shape"] = [1, len(keep), *node["shape"][2:]]


def moments(spec: ModelSpec, state: dict[str, Tensor], groups: list[list[Edit]],
            samples: np.ndarray, device: str) -> dict[int, Tensor]:
    """Collect each required input Gram matrix once, even for competing edits."""
    starts = [g[0].sites[0] for g in groups if g[0].family == "se"]
    extra = {spec.metadata["nodes"][i]["inputs"][0]
             for g in groups if g[0].family != "se" for i in g[0].sites}
    if not groups:
        return {}
    return se._statistics(spec, state, starts, samples, device, extra=tuple(sorted(extra)))


def apply(spec: ModelSpec, source: dict[str, Tensor], gram: dict[int, Tensor],
          edits: tuple[Edit, ...]) -> tuple[ModelSpec, dict[str, Tensor]]:
    """Apply disjoint replacements, retaining untouched tensor storage read-only."""
    state = source.copy()
    metadata = deepcopy(spec.metadata)
    nodes = metadata["nodes"]
    for edit in edits:
        i = edit.sites[0]
        if edit.family == "se":
            se._reduce(nodes[i:i + 14], state, gram[i + 6], gram[i + 11], edit.fraction)
        elif edit.method == "channels":
            for first, second in zip(edit.sites[::2], edit.sites[1::2]):
                _shrink(nodes, state, gram[first + 2], first, second, edit.fraction)
        else:
            for j in edit.sites:
                key = nodes[j]["params"]["weight"]
                state[key] = _masked(state[key], gram[nodes[j]["inputs"][0]], edit.method)
    return parse_graph(state, metadata), state
