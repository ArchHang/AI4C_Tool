"""Schedule exact accumulator retention using the real aligned arena layout."""

from collections.abc import Callable
from dataclasses import dataclass


# Small graphs allow exact search. Bound conversion work on deep networks by
# the number of allocator calls rather than a machine-dependent time limit.
_EXACT_LAYERS = 7
_MAX_TRIALS = 160
_REFINEMENT_TRIALS = 48


@dataclass(frozen=True)
class Projection:
    """Storage for C output planes, each with P values after any fused pool."""

    channels: int
    plane: int
    macs_per_channel: int
    independent: bool
    splittable: bool
    sum_bytes: int = 4

    def __post_init__(self):
        if self.sum_bytes not in (2, 3, 4) or (self.independent and self.sum_bytes != 4):
            raise ValueError("Unsupported retained sum layout")

    @property
    def minimum_replay(self) -> int:
        """Tail left when only the final C*P bytes are available."""
        if not self.splittable:
            return self.channels
        # Independent steps allow immediate compaction. Otherwise all saved
        # sums remain live until we have the peak of the entire layer.
        if self.independent:
            return min(3, self.channels)
        return self.channels - self.channels // self.sum_bytes

    def write_words(self, replay: int) -> int:
        """Include the transient write peak and the live byte prefix exactly once."""
        saved = self.channels - replay
        live = self.channels * self.plane
        if self.independent and saved:
            transient = (saved + 3) * self.plane
        else:
            transient = saved * self.plane * self.sum_bytes
        return (max(live, transient) + 3) // 4

    def accumulator_bytes(self, replay: int) -> int:
        """Peak retained sums alone, excluding any already packed bytes."""
        saved = self.channels - replay
        return (min(saved, 1) if self.independent else saved) * self.plane * self.sum_bytes


def codec_cost(layer: Projection, replay: int, *, finish: bool = False, m7: bool = False) -> int:
    """Charge both passes in equivalent MACs, including the original prefix.

    A conservative dispatch guard, not a cycle prediction. A halfword needs
    no byte assembly. Three-byte sums pay a higher charge for extraction.
    """
    # Removing the final replay also removes the second-pass dispatcher.
    # Credit it only when the complete graph loses that path and frees RAM.
    if finish:
        per_value = {2: 8, 3: 8 if m7 else 12, 4: 0}[layer.sum_bytes]
    else:
        per_value = {2: 16, 3: 32, 4: 0}[layer.sum_bytes]
    return per_value * layer.plane * (layer.channels - replay)


def sum_traffic(layers: dict[int, Projection], replay: dict[int, int]) -> int:
    """Logical sum writes plus reads. This does not estimate cache misses."""
    return 2 * sum((layer.channels - replay.get(i, 0)) * layer.plane * layer.sum_bytes
                   for i, layer in layers.items())


@dataclass(frozen=True)
class ReplayChoice:
    """A deterministic, measured layout choice for one fixed graph."""

    replay: frozenset[int]
    workspace_bytes: int
    extra_macs: int
    layouts: int
    optimal: bool


def choose_channels(
    layers: dict[int, Projection],
    budget: int,
    measure: Callable[[dict[int, int]], int],
) -> tuple[dict[int, int], ReplayChoice]:
    """Use free prefix storage first, then spend slack on costly channel tails.

    No layout is accepted based on a theoretical byte delta. Binary search is
    bounded and heuristic because moving one buffer can change other placements.
    """
    tails = {i: layer.minimum_replay for i, layer in layers.items()}
    costs = {i: count * layers[i].macs_per_channel for i, count in tails.items()}

    def initial(indices):
        return {i: tails[i] for i in indices}

    choice = choose_replay(costs, budget, lambda indices: measure(initial(indices)))
    replay = initial(choice.replay)
    if not replay:
        return replay, choice
    if choice.workspace_bytes > budget:
        return replay, ReplayChoice(choice.replay, choice.workspace_bytes, choice.extra_macs,
                                    choice.layouts, False)

    # Prefer high MAC savings per extra byte. Ties are deterministic across runs.
    def priority(i):
        layer = layers[i]
        step = layer.plane * (1 if layer.independent else layer.sum_bytes)
        return -layer.macs_per_channel / step, -costs[i], i

    queue = [i for i in replay if layers[i].splittable and replay[i] > 1]
    size, probes = choice.workspace_bytes, 0
    for i in sorted(queue, key=priority):
        low, high = 0, replay[i]
        while high - low > 1 and probes < _REFINEMENT_TRIALS:
            middle = (low + high) // 2
            candidate = measure({**replay, i: middle})
            probes += 1
            if candidate <= budget:
                high, size = middle, candidate
            else:
                low = middle
        replay[i] = high
        if probes == _REFINEMENT_TRIALS:
            break

    cost = sum(layers[i].macs_per_channel * n for i, n in replay.items())
    exact = choice.optimal and not any(
        layer.splittable and layer.minimum_replay > 1 for layer in layers.values()
    )
    return replay, ReplayChoice(frozenset(replay), size, cost, choice.layouts + probes, exact)


def choose_replay(
    costs: dict[int, int],
    budget: int,
    measure: Callable[[frozenset[int]], int],
) -> ReplayChoice:
    """Minimize extra MACs under a byte limit, then minimize workspace.

    A placement can move unrelated tensors, so byte costs are neither additive
    nor assumed monotone. For infeasible budgets return the smallest observed
    allocation for the caller's diagnostic. Only the winning layout is emitted.
    """
    order = sorted(costs, key=lambda i: (-costs[i], i))
    sizes = {}
    best = None
    best_key = None

    def probe(replay):
        nonlocal best, best_key
        key = frozenset(replay)
        if key not in sizes:
            size = sizes[key] = measure(key)
            cost = sum(costs[i] for i in key)
            rank = (max(0, size - budget), cost, size)
            if best_key is None or rank < best_key:
                best_key, best = rank, key
        return sizes[key]

    def result(optimal):
        return ReplayChoice(best, sizes[best], best_key[1], len(sizes), optimal)

    # No positive-cost replay can improve on a feasible single-pass plan.
    if probe(()) <= budget:
        return result(True)

    count = len(order)
    if count <= _EXACT_LAYERS:
        for mask in range(1, 1 << count):
            probe(i for j, i in enumerate(order) if mask & (1 << j))
        return result(True)

    replay = frozenset(order)
    size = probe(replay)
    if count > 32:
        # Keep the previous prefix candidates, even if allocation fragmentation
        # makes a later local search miss one of them.
        low, high = 0, count
        while high - low > 1:
            middle = (low + high) // 2
            if probe(order[middle:]) <= budget:
                low = middle
            else:
                high = middle

    # Try the most expensive projections independently. If one does not fit,
    # smaller layers may still occupy holes outside the live peak.
    if count <= _MAX_TRIALS:
        for i in order:
            if len(sizes) >= _MAX_TRIALS:
                break
            trial = replay - {i}
            required = probe(trial)
            if required <= budget or required <= size:
                replay, size = trial, required
    else:
        # On very deep graphs split only failed groups. Each successful probe
        # may retain many layers at once. Work from the best prefix already seen.
        replay = best
        pending = [tuple(i for i in order if i in replay)]
        while pending and len(sizes) < _MAX_TRIALS:
            group = pending.pop()
            trial = replay.difference(group)
            if probe(trial) <= budget:
                replay = trial
            elif len(group) > 1:
                middle = len(group) // 2
                pending.extend((group[middle:], group[:middle]))

    # With spare trials, test exchanging one retained layer for a costlier
    # replayed layer. Measure every exchange using the real aligned layout.
    if best_key[0] == 0 and count <= 64:
        start = best
        retained = [i for i in reversed(order) if i not in start]
        for i in order:
            if i not in start:
                continue
            for j in retained:
                if len(sizes) >= _MAX_TRIALS or costs[j] >= costs[i]:
                    break
                probe((start - {i}) | {j})
    return result(False)
