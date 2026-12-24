"""Offline selection of an exact INT16 reduction tree for 4 × 8 pointwise tiles."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


# One order for the entire translation unit keeps lane indices constant. Exclude
# permutations within a triple and swaps of the two triples: 8!/(3! 3! 2! 2!) = 280.
_TRIPLES = tuple(combinations(range(8), 3))
_CHOICES = tuple((i, j) for i, j in combinations(range(len(_TRIPLES)), 2)
                 if set(_TRIPLES[i]).isdisjoint(_TRIPLES[j]))


def _safe_triples(weights: np.ndarray) -> np.ndarray:
    """Prove each three-lane subset for all inputs, including the stored byte -128.

    A flag applies to four complete weight rows. Each eight-channel step in every
    row must pass. Combining signed extrema rather than magnitudes admits some
    sums of absolute coefficients above 255. Every prefix is also safe because
    the input interval contains zero. Never form a product in int8 or int16.
    """
    groups = weights.reshape(weights.shape[0] // 4, -1, 8)
    safe = np.empty((len(_TRIPLES), len(groups)), dtype=bool)
    # Bound the temporary arrays even when exporting a very wide projection.
    batch = max(1, 32768 // groups.shape[1])
    for start in range(0, len(groups), batch):
        block = groups[start:start + batch].astype(np.int32)
        high = np.maximum(127 * block, -128 * block)
        low = np.minimum(127 * block, -128 * block)
        for index, (i, j, k) in enumerate(_TRIPLES):
            upper = high[:, :, i] + high[:, :, j] + high[:, :, k]
            lower = low[:, :, i] + low[:, :, j] + low[:, :, k]
            safe[index, start:start + len(block)] = np.all(
                (lower >= -32768) & (upper <= 32767), axis=1)

    return safe


@dataclass(frozen=True)
class Reduction:
    """One compile-time lane order and one bit per eligible quartet of filters."""

    order: tuple[int, ...]
    masks: dict[str, np.ndarray]
    hits: int
    total: int
    contiguous: int

    def describe(self) -> dict:
        """Keep dispatch constants separate from learned model parameters."""
        return {
            "type": "int16_3_3_2", "condition": "GRAPH_NEON_TRIPLES",
            "input_range": [-128, 127], "partitions": len(_CHOICES),
            "order": list(self.order), "eligible_tiles": self.total,
            "selected_tiles": self.hits, "contiguous_tiles": self.contiguous,
            "mask_bytes": sum((v.size + 7) // 8 for v in self.masks.values() if not v.all()),
            "filters": {key: {"selected": int(mask.sum()), "groups": mask.size}
                        for key, mask in self.masks.items()},
        }


def select(rows: dict[str, np.ndarray], work: dict[str, int]) -> Reduction | None:
    """Choose the order that removes the most widening operations across the graph.

    Args:
        rows: Final INT8 weights keyed by parameter identifier.
        work: Eight-position tiles per output row, including repeated parameter uses.

    Returns:
        A schedule only for substantial, well-covered pointwise workloads. Four
        outputs and eight inputs per step are fixed by graph_neon_prefix.
    """
    if not rows:
        return None

    costs = {}
    total = 0
    for key, weights in rows.items():
        if (weights.dtype != np.int8 or weights.ndim not in (3, 4) or not weights.size
                or weights.shape[0] % 4 or weights.shape[1] % 8
                or any(d != 1 for d in weights.shape[2:]) or weights.min() < -127
                or work.get(key, 0) <= 0):
            return None

        costs[key] = work[key] * (weights.shape[1] // 8)
        total += costs[key] * (weights.shape[0] // 4)

    # Avoid eight-lane planning for small networks where dispatch can dominate.
    if total < 4096:
        return None

    proofs = {}
    scores = [0] * len(_CHOICES)
    for key, weights in rows.items():
        # The remaining two lanes use the existing 2 × 128 × 127 proof.
        safe = _safe_triples(weights)
        proofs[key] = safe
        cost = costs[key]
        for index, (first, second) in enumerate(_CHOICES):
            scores[index] += cost * int(np.count_nonzero(safe[first] & safe[second]))

    best = max(range(len(scores)), key=scores.__getitem__)
    if 2 * scores[best] < total:
        return None

    first, second = _CHOICES[best]
    order = _TRIPLES[first] + _TRIPLES[second]
    order += tuple(i for i in range(8) if i not in order)
    masks = {}
    for key, safe in proofs.items():
        valid = safe[first] & safe[second]
        if valid.any():
            masks[key] = valid

    return Reduction(order, masks, scores[best], total, scores[0])


def emit(plan: Reduction | None, names: dict[str, str]) -> str:
    """Emit a fail-closed lookup once per output quartet, outside the spatial loop."""
    if plan is None:
        return ""

    lines = [
        "#if defined(GRAPH_NEON_PAIR_SAFE) && !defined(__OPTIMIZE_SIZE__) \\",
        "    && (!defined(NN_GRAPH_USE_POINTWISE) || NN_GRAPH_USE_POINTWISE) \\",
        "    && (!defined(NN_GRAPH_WIDE_POINTWISE) || !NN_GRAPH_WIDE_POINTWISE) \\",
        "    && (!defined(NN_GRAPH_NEON_TRIPLES) || NN_GRAPH_NEON_TRIPLES)",
        "#define GRAPH_NEON_TRIPLES 1",
        "enum {",
        *(f"    GRAPH_TAP_{i} = {tap}," for i, tap in enumerate(plan.order)),
        "};",
        "",
        "/**",
        " * @brief 查找离线验证通过的四通道组。其他权重及切片继续使用双乘积。",
        " * @param[in] weights 本层的权重首地址。",
        " * @param[in] group 四通道组序号。",
        " * @return 两个三项局部和都可安全放入 INT16 时返回非零。",
        " */",
        "static inline int32_t graph_can_merge(const int8_t *weights, int32_t group)",
        "{",
    ]
    for key, mask in plan.masks.items():
        lines.append(f"    if (weights == {names[key]}_q) {{")
        if mask.all():
            lines.append(f"        return (uint32_t)group < {mask.size}u;")
        else:
            bits = np.packbits(mask, bitorder="little")
            lines.append("        static const uint8_t bits[] = {")
            for i in range(0, len(bits), 12):
                lines.append("            " + ", ".join(map(str, bits[i:i + 12])) + ",")
            lines.extend(("        };", "",
                          f"        return (uint32_t)group < {mask.size}u",
                          "               && ((bits[group / 8] >> (group % 8)) & 1) != 0;"))
        lines.extend(("    }", ""))
    lines.extend(("    return 0;", "}", "#endif"))
    return "\n".join(lines)
