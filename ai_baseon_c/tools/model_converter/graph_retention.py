"""Offline marginal cycle estimates for lossless dynamic accumulator prefixes.

The fitted coefficients are hot-buffer observations, not ISA throughput limits.
Capacity and sign proofs never use these estimates. See docs/algorithms.md.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Costs:
    """Cycles per logical byte, per encoded value and per repeated signed dot."""

    byte: float
    dot_start: float
    dot_term: float
    tagged: tuple[float, ...]
    packed24: float
    raw: float


# Small hot transfers and continuous dot products. Codec measurements include
# two staging arrays. Subtract their 8 B/value before costing the in-line path.
PROFILES = {
    "a35": Costs(.14, 31, 1.14, (23, 27, 29.5, 31.5, 30), 7.7, 2.3),
    "m7": Costs(.24, 34, 2, (15, 20, 25, 22, 21), 16, 3.9),
}


def _profiles(target):
    return tuple(PROFILES.values()) if target == "portable" else (PROFILES[target],)


def _matrix_case(cost, mode, count, terms, capacity, scenario):
    """Approximate a prefix at a given fraction of four-byte records."""
    if mode == "tagged":
        width = 2 + scenario / 2
        pair = cost.tagged[scenario]
    else:
        width = 3 if mode == "s24" else 4
        pair = cost.packed24 if width == 3 else cost.raw

    kept = min(count, int(capacity / width))
    traffic = 2 * width * kept * cost.byte
    codec = max(0.0, pair - (8 + 2 * width) * cost.byte) * kept
    replay = (count - kept) * (cost.dot_start + terms * cost.dot_term)
    return traffic, codec, replay


def matrix_costs(target, count, terms, capacity):
    """Minimize a blend of mean and worst latency over five record mixtures.

    A short-record fraction is a scenario, never a precondition. Decode tags
    or an independent worst-case bound protect every possible signed input.
    """
    modes = ["tagged", "s32"]
    if terms * 128 * 128 < 1 << 23:
        modes.append("s24")
    estimates = {mode: [] for mode in modes}
    for cost in _profiles(target):
        for scenario in range(5):
            for mode in modes:
                parts = _matrix_case(cost, mode, count, terms, capacity, scenario)
                # Include the common first pass. A near-zero tail alone would
                # otherwise dominate the relative regret of an entire layer.
                first = count * (cost.dot_start + terms * cost.dot_term)
                estimates[mode].append(first + sum(parts))
    best = [min(v) for v in zip(*estimates.values())]
    regret = {mode: max((t - low) / low for t, low in zip(times, best))
              for mode, times in estimates.items()}
    # An all-short prefix is not representative of every inference. Penalize
    # the worst time, not just a ratio to a very cheap all-short reference.
    # Normalize each target by the cost of its first sweep.
    def risk(times):
        scores = []
        for i, cost in enumerate(_profiles(target)):
            group = times[5 * i:5 * (i + 1)]
            first = count * (cost.dot_start + terms * cost.dot_term)
            scores.append((sum(group) / len(group) + max(group)) / (2 * first))
        return max(scores)

    scores = {key: risk(times) for key, times in estimates.items()}
    mode = min(scores, key=scores.get)
    return mode, {
        "profile": target,
        "normalized_cost": {key: round(x, 4) for key, x in scores.items()},
        "max_relative_regret": {key: round(x, 4) for key, x in regret.items()},
        "cycle_range": {key: [round(min(x)), round(max(x))] for key, x in estimates.items()},
    }
