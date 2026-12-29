"""Plan connected INT8 regions and generate calibrated fixed-point constants."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from math import prod

import numpy as np

from .graph_ops import AFFINE, VIEWS
from .graph_plan import GraphPlan
from .schema import ConversionError, ModelSpec


LOOKUPS = frozenset({
    "silu", "gelu", "sigmoid", "tanh", "hardswish",
    "leaky_relu", "softplus", "abs", "mish", "softsign", "logsigmoid", "elu", "selu",
})
# Use a finer grid for the preactivation only. The output stays one byte.
LUT_RADIUS = 511
# A transport preserves every input magnitude and introduces at most real zero.
# Only symmetric, per-tensor activations can pass through these nodes unchanged.
TRANSPORT = frozenset({"permute", "pad", "neg"})
LOOKUP_PARITY = {"abs": 1, "tanh": -1, "softsign": -1}
MAXIMUM = {"maxpool1d", "maxpool2d"}
MEAN = {"avgpool1d", "avgpool2d", "adaptiveavgpool1d", "adaptiveavgpool2d"}


@dataclass(frozen=True)
class Unit:
    """One materialized byte tensor plus its fused operations and all readers."""

    end: int
    readers: tuple[int, ...]
    bn: int | None = None
    lookup: int | None = None
    relu: bool = False
    maximum: bool = False
    hard_gate: bool = False
    skip: int | None = None


def _window(nodes, i):
    node = nodes[i]
    if node["op"].startswith("adaptive"):
        return nodes[node["inputs"][0]]["shape"][2:]
    return node["attrs"]["kernel_size"]


def eligible(nodes, i, plan):
    node = nodes[i]
    op, inputs, attrs = node["op"], node["inputs"], node["attrs"]
    if op in AFFINE:
        return i not in plan.floating
    if -1 in inputs:
        return False
    if op in TRANSPORT:
        if len(inputs) != 1:
            return False
        if op == "pad":
            # Cropping can discard a peak. A nonzero constant needs a new scale.
            return (min(attrs["pad"]) >= 0
                    and (attrs["mode"] != "constant" or attrs["value"] in (None, 0)))
        return True
    if op == "resize":
        from .graph_resize import integer_eligible
        return integer_eligible(node, nodes[inputs[0]]["shape"])
    if op in {"add", "mul"} and len(inputs) == 2:
        # The second operand may be one scalar gate per contiguous plane.
        for source in inputs:
            shape = nodes[source]["shape"]
            if shape == node["shape"]:
                continue
            if (len(shape) != len(node["shape"]) or len(shape) < 3
                    or shape[:2] != node["shape"][:2] or prod(shape[2:]) != 1):
                return False
        return True
    if op not in MAXIMUM | MEAN:
        return False
    kernel = _window(nodes, i)
    if op in MEAN and prod(kernel) * 127 > 0x7fffffff:
        return False
    if op.startswith("adaptive"):
        return prod(node["shape"][2:]) == 1
    if op in MAXIMUM and (any(k != 2 for k in kernel)
                          or any(d != 1 for d in attrs.get("dilation", (1,)))):
        return False
    return (tuple(attrs["stride"]) == tuple(kernel) and not any(attrs["padding"])
            and not attrs.get("ceil_mode") and attrs.get("divisor_override") is None)


def transport_unit(nodes, i, uses):
    """Aliases are free, but no activation can be folded into a byte copy."""
    end = i
    while (uses[end] == [end + 1] and end + 1 < len(nodes)
           and nodes[end + 1]["op"] in VIEWS):
        end += 1
    return Unit(end, tuple(uses[end]))


def _unit(nodes, i, uses):
    op = nodes[i]["op"]
    if op in TRANSPORT:
        return transport_unit(nodes, i, uses)
    if op == "resize":
        return Unit(i, tuple(uses[i]))
    end = i

    def follows(allowed):
        return (uses[end] == [end + 1] and end + 1 < len(nodes)
                and nodes[end + 1]["op"] in allowed)

    bn = lookup = None
    if op.startswith("conv") and follows({"batchnorm"}):
        end += 1
        bn = end
    hard_gate = op in AFFINE and follows({"hardsigmoid"})
    relu = ((op not in MAXIMUM and follows({"relu", "relu6"})) or hard_gate)
    if relu:
        end += 1
    elif op in AFFINE and follows(LOOKUPS):
        end += 1
        lookup = end
    while follows(VIEWS):
        end += 1
    return Unit(end, tuple(uses[end]), bn, lookup, relu, op in MAXIMUM, hard_gate)


def select_units(spec: ModelSpec, plan: GraphPlan, *,
                 float_outputs: frozenset[int] = frozenset()) -> dict[int, Unit]:
    """Keep a byte tensor only when every reader understands its exact scale.

    Affine operations can convert at either boundary. A merge or a pool must
    have integer inputs and outputs. Removing one invalid reader may break a
    whole fork, so propagate invalidations through a work queue.
    """
    nodes = spec.metadata["nodes"]
    uses = defaultdict(list)
    for i, node in enumerate(nodes):
        for source in node["inputs"]:
            uses[source].append(i)
    uses[spec.metadata["output"]].append(len(nodes))
    affine = {i for i, node in enumerate(nodes)
              if node["op"] in AFFINE and i not in plan.floating}
    live = {i: _unit(nodes, i, uses) for i in range(len(nodes))
            if i not in float_outputs and eligible(nodes, i, plan)}
    prune_units(nodes, live, affine, plan.per_channel)
    return _merge_residuals(nodes, live, affine)


def prune_units(nodes: list, live: dict, affine: set, per_channel: frozenset) -> None:
    """Remove unsafe byte paths in both directions until all readers agree."""
    owners = {unit.end: i for i, unit in live.items()}
    pending = deque(live)
    while pending:
        i = pending.popleft()
        if i not in live:
            continue
        unit = live[i]
        parents = [owners.get(j) for j in nodes[i]["inputs"]]
        valid = bool(unit.readers)
        if i not in affine:
            valid &= all(p in live for p in parents)
        for target in unit.readers:
            valid &= target in live or target in affine
            if nodes[i]["op"] in TRANSPORT and target not in affine:
                # Move only the quantizer of an existing affine reader. Never
                # round a residual, gate or model output to enable a copy.
                valid &= target in live and nodes[target]["op"] in TRANSPORT
            if target in per_channel:
                # A per-plane tensor cannot be silently reused as per-tensor.
                valid &= (target in live and i in affine and len(unit.readers) == 1
                          and unit.lookup is None and nodes[i]["op"] != "linear"
                          and nodes[i]["shape"] == nodes[unit.end]["shape"])
        if not valid:
            del live[i]
            pending.extend(j for j in parents if j in live)
            pending.extend(j for j in unit.readers if j in live and j not in affine)


def _merge_residuals(nodes, live, affine):
    # Consume the skip tensor while writing the projection. The projection
    # must have no other reader and no intervening nonlinear operation.
    for i, unit in list(live.items()):
        if (i not in affine or len(unit.readers) != 1 or unit.lookup is not None
                or unit.relu or unit.readers[0] != unit.end + 1):
            continue
        j = unit.readers[0]
        if j not in live or nodes[j]["op"] != "add":
            continue
        left, right = nodes[j]["inputs"]
        skip = left if right == unit.end else right
        if (skip < i and nodes[skip]["shape"] == nodes[unit.end]["shape"]
                and nodes[i]["shape"] == nodes[unit.end]["shape"]):
            live[i] = replace(unit, skip=skip)
    return live


def paths(nodes: list, plan: GraphPlan) -> list[list[str]]:
    """Report actual edges, never insert unrelated nodes from another branch."""
    result = []
    units = plan.integer_units or plan.dynamic_units
    for i, unit in units.items():
        for target in dict.fromkeys(unit.readers):
            path = list(range(i, unit.end + 1))
            if i not in plan.q28 and len(unit.readers) == 1:
                continue
            while target in units and target not in plan.q28:
                tail = units[target]
                if len(tail.readers) != 1:
                    break
                path.extend(range(target, tail.end + 1))
                target = tail.readers[0]
            result.append([nodes[j]["name"] for j in (*path, target)])
    return result


def observed_outputs(plan: GraphPlan) -> dict[int, float]:
    """Select peaks needed by integer arithmetic and lookup tables."""
    peaks = {}
    for unit in plan.integer_units.values():
        peaks[unit.end] = 0.0
        if unit.lookup is not None:
            peaks[unit.lookup - 1] = 0.0
    return peaks


def lookup_bytes(op: str) -> int:
    """The logical grid is unchanged. Odd/even tables keep zero and one half."""
    return LUT_RADIUS + 1 if op in LOOKUP_PARITY else 2 * LUT_RADIUS + 1


def common_parity(nodes: list, plan: GraphPlan) -> int | None:
    """Specialize a homogeneous graph. Only a mixed graph needs a per-filter tag."""
    kinds = {LOOKUP_PARITY.get(nodes[u.lookup]["op"], 0)
             for u in plan.integer_units.values() if u.lookup is not None}
    return next(iter(kinds), 0) if len(kinds) <= 1 else None


def extra_bytes(nodes: list, plan: GraphPlan) -> dict[int, int]:
    """Include read-only LUTs and integer multipliers in Flash estimates."""
    sizes = {}
    for i, unit in plan.integer_units.items():
        if unit.lookup is not None:
            sizes[unit.lookup] = lookup_bytes(nodes[unit.lookup]["op"])
        if (i not in plan.q28 and not unit.maximum
                and nodes[i]["op"] not in TRANSPORT | {"resize"}):
            sizes[i] = 16 if nodes[i]["op"] == "add" and i not in plan.merged_sums else 8
    if plan.direct_input and plan.integer_units:
        owner = plan.input_consumer
        sizes[owner] = sizes.get(owner, 0) + 256
    return sizes


def encode_bytes(scale: float, zero_point: int, step: float) -> np.ndarray:
    """Map external bytes directly to signed codes. Reserve -128 for overflow."""
    with np.errstate(over="ignore"):
        x = (np.arange(256, dtype=np.float32) - zero_point) * np.float32(scale)
        codes = np.clip(np.rint(x / np.float32(step)), -127, 127)
    return np.where(np.isfinite(x), codes, -128).astype(np.int8)


def _lookup(node, step, output_step):
    # Evaluate the original function with its exact attributes on the host.
    # Tanh, GELU and Softplus share the calibration evaluator with the graph.
    import torch
    from .graph_calibration import _evaluate

    x = torch.arange(-LUT_RADIUS, LUT_RADIUS + 1, dtype=torch.float64) * step
    y = _evaluate(node, [x], {})
    if not torch.isfinite(y).all():
        raise ConversionError("Non-finite Q28 activation table")
    return torch.round(y / output_step).clamp(-127, 127).numpy().astype(np.int8)


def _stored_lookup(node, step, output_step):
    """Check the actual rounded codes before using symmetry in the target."""
    table = _lookup(node, step, output_step)
    parity = LOOKUP_PARITY.get(node["op"])
    if parity is None:
        return table
    half = table[LUT_RADIUS:]
    # Include zero in both sides. An odd table must encode f(0) as zero.
    if not np.array_equal(table[LUT_RADIUS::-1], parity * half):
        raise ConversionError(f"Activation table symmetry check failed for {node['op']}")
    return half


def _grid(node, peak, sy, samples):
    """Choose a grid on calibration samples without increasing the table size."""
    import torch
    from .graph_calibration import _evaluate

    base = max(peak / LUT_RADIUS, 1e-12)
    if not samples:
        return base
    x = np.concatenate(samples).astype(np.float64)
    target = _evaluate(node, [torch.from_numpy(x)], {}).numpy()
    # Include the full range. An odd subdivision aligns rounding thresholds
    # on the near-linear positive tails of GELU, SiLU and Hardswish.
    candidates = [base, base * .875, base * .75, base * 1.125]
    if node["op"] in {"hardswish", "gelu", "silu", "abs", "softplus", "leaky_relu"}:
        candidates.extend(sy / k for k in (1, 3, 5))

    def error(step):
        table = _lookup(node, step, sy)
        codes = np.rint(x / step).clip(-LUT_RADIUS, LUT_RADIUS).astype(np.int32)
        restored = table[codes + LUT_RADIUS].astype(np.float64) * sy
        return float(np.mean(np.square(restored - target)))

    return min((step for step in candidates if step >= max(1e-12, .75 * base)), key=error)


def _mix(nodes, i, steps, sy):
    op = nodes[i]["op"]
    if op == "add":
        factors, bound = steps, 127
    elif op == "mul":
        factors, bound = [steps[0] * steps[1]], 127**2
    else:
        area = prod(_window(nodes, i))
        factors, bound = [steps[0] / area], area * 127
    # The product and sum must fit even for out-of-calibration inputs.
    lower = sum(factors) * bound * (1 << 28) / 7.9e18
    sy = max(sy, lower)
    coeff = np.rint(np.asarray(factors, np.float64) * (1 << 28) / sy)
    if (not np.isfinite(coeff).all() or np.sum(coeff) * bound >= 8e18
            or sy > float(np.finfo(np.float32).max) / 127):
        raise ConversionError(f"Q28 overflow risk at {nodes[i]['name']}")
    return coeff.astype(np.int64), sy


def _affine_precision(rows: np.ndarray, terms: int, skip: int) -> int:
    """Choose a constant shift using the whole signed INT8 input envelope.

    Work in Q28 units. An extra unit for each coefficient covers rounding
    both at Q28 and at the higher precision. The initial bound has already
    been checked, so none of these int64 products can reach INT64_MAX.
    """
    limit = 127 * 127 * terms
    worst = int(np.max(np.abs(rows[:, 0]) * limit + np.abs(rows[:, 1])))
    padded = worst + abs(skip) * 127 + limit + 128
    headroom = 8_000_000_000_000_000_000 // padded
    return min(48, 28 + max(0, headroom.bit_length() - 1))


def _record_bounds(calibration: dict, rows: np.ndarray, terms: int,
                   skip: int, bits: int) -> None:
    """Prove both narrowing operations over all codes, including saturation.

    static_rows already bounds every product and sum below 9e18. Convert
    extrema to Python ints before testing the shifted signed 32-bit limit.
    """
    gain = np.abs(rows[:, 0])
    worst = int(np.max(gain * (terms * 127**2) + np.abs(rows[:, 1])))
    worst += abs(skip) * 127
    half = 1 << (bits - 1)
    limits = calibration.setdefault("affine_bounds", {
        "max_gain": 0, "max_numerator": 0, "fraction_bits": bits,
    })
    limits["max_gain"] = max(limits["max_gain"], int(gain.max()))
    limits["max_numerator"] = max(limits["max_numerator"], worst)
    limits["gain_int32"] = limits["max_gain"] < 1 << 31
    limits["rounded_int32"] = (
        limits["max_numerator"] + half < min(1 << 63, 1 << (31 + bits))
    )


def dot_bound(codes: np.ndarray) -> int:
    """Bound every signed projection using the actual fitted integer weights."""
    rows = codes.reshape(codes.shape[0], -1)
    magnitude = np.abs(rows.astype(np.int16)).sum(axis=1, dtype=np.int64)
    return 127 * int(magnitude.max())


def preferred_shift(bound: int) -> int:
    """Keep a fast shift when coefficient rounding costs at most 1/256 code.

    For a normalized input, the symmetric step is 1/127. The integer bound
    remains valid for any finite input once its dynamic codes are clipped.
    Round up to a word boundary when the projection needs 29 to 32 bits.
    """
    required = bound.bit_length() + 7
    if required <= 28:
        return 28
    return min(48, max(32, required))


def compact_coefficients(rows: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Pack signed columns losslessly, keeping the low word first regardless of host ABI."""
    table = np.asarray(rows, dtype=np.int64).reshape(-1, 2)
    gain, bias = table.T

    def width(column):
        return 32 if int(column.min()) >= -(1 << 31) and int(column.max()) < 1 << 31 else 64

    bits = width(gain), width(bias)
    if bits == (64, 64):
        return table, bits
    words = []
    for column, size in zip((gain, bias), bits):
        words.append(column.astype(np.int32))
        if size == 64:
            words.append((column >> 32).astype(np.int32))
    return np.column_stack(words), bits


def constants(spec, plan, weights, calibration, peaks, samples, affine_rows, *,
              adaptive=False, fraction_bits=None, preferred=28):
    """Emit tables in graph order, propagating adjusted scales to all readers."""
    nodes = spec.metadata["nodes"]
    steps = {}
    deferred = {}
    bits = 48 if adaptive else preferred
    if fraction_bits is not None:
        bits = fraction_bits
    # A manual shift must constrain the output step before any downstream
    # reader consumes it. Only automatic widening requires a second pass.
    defer = fraction_bits is None and (adaptive or bits != 28)
    initial_bits = 28 if defer else bits
    calibration["affine_fraction_bits"] = initial_bits
    for i, unit in plan.integer_units.items():
        node = nodes[i]
        dest = unit.readers[0]
        sy = max(peaks[unit.end] / 127, 1e-12)
        if i in plan.merged_sums:
            sy = steps[i - 1]
        elif i in plan.q28:
            if dest in plan.per_channel:
                sy = plan.scales[dest].astype(np.float64)
            residual = 0.0
            if unit.skip is not None:
                residual = steps[unit.skip]
                sy = max(peaks[plan.integer_units[dest].end] / 127, 1e-12)
            step = sy
            if unit.lookup is not None:
                step = _grid(nodes[unit.lookup], peaks[unit.lookup - 1], sy,
                             samples[unit.lookup])
            weight = weights[node["params"]["weight"]]
            rows, actual = affine_rows(spec, plan, i, weight, step, residual,
                                       fraction_bits=initial_bits)
            terms = prod(spec.arrays[node["params"]["weight"]].shape[1:])
            skip = round(residual * (1 << initial_bits) / actual) if residual else 0
            if defer:
                # Keep only per-edge scale metadata. The second pass neither
                # runs calibration again nor touches the original weight codes.
                bits = min(bits, _affine_precision(rows, terms, skip))
                deferred[i] = (actual, residual)
            else:
                _record_bounds(calibration, rows, terms, skip, initial_bits)
                yield f"q28_rows_{i}", rows
                if unit.skip is not None:
                    yield f"q28_mix_{dest}", np.array([skip], dtype=np.int64)
            if unit.lookup is None:
                sy = actual
            else:
                key = nodes[unit.lookup]["name"]
                calibration.setdefault("lookup_steps", {})[key] = {
                    "input": actual, "output": sy, "radius": LUT_RADIUS,
                }
                yield f"q28_lut_{i}", _stored_lookup(nodes[unit.lookup], actual, sy)
        else:
            inputs = [steps[j] for j in node["inputs"]]
            if unit.maximum or node["op"] in TRANSPORT | {"resize"}:
                sy = inputs[0]
            else:
                coeff, sy = _mix(nodes, i, inputs, sy)
                yield f"q28_mix_{i}", coeff
        steps[unit.end] = sy
        if plan.stage_observer is not None:
            plan.stage_observer.record_scale(i, sy)
        for target in unit.readers:
            if target not in plan.scales:
                continue
            old = plan.scales[target]
            new = np.broadcast_to(np.float32(sy), old.shape).copy()
            if not np.array_equal(old, new):
                key = nodes[target]["name"]
                if not np.allclose(old, new, rtol=2e-7, atol=0):
                    calibration.setdefault("q28_step_adjustments", {})[key] = {
                        "observed": old.item() if old.size == 1 else old.tolist(),
                        "deployed": new.item() if new.size == 1 else new.tolist(),
                        "reason": ("shared transport scale" if node["op"] in TRANSPORT else
                                   "shared resize scale" if node["op"] == "resize" else
                                   "shared pool scale" if unit.maximum else "INT64 bound"),
                    }
                plan.scales[target] = new
                calibration["input_scales"][key] = new.tolist()

    if defer:
        calibration["affine_fraction_bits"] = bits
        for i, (step, residual) in deferred.items():
            weight = weights[nodes[i]["params"]["weight"]]
            rows, actual = affine_rows(spec, plan, i, weight, step, residual,
                                       fraction_bits=bits)
            terms = prod(spec.arrays[nodes[i]["params"]["weight"]].shape[1:])
            skip = round(residual * (1 << bits) / actual) if residual else 0
            _record_bounds(calibration, rows, terms, skip, bits)
            yield f"q28_rows_{i}", rows
            unit = plan.integer_units[i]
            if unit.skip is not None:
                yield f"q28_mix_{unit.readers[0]}", np.array([skip], dtype=np.int64)


def stage(nodes: list, i: int, unit: Unit, buffers: dict[int, str], *,
          gate: int | None = None) -> str:
    """Emit a byte-domain merge or nonoverlapping average with one rounding."""
    node = nodes[i]
    dst = buffers[i]
    relu = int(unit.relu)
    sources = node["inputs"]
    if node["op"] in MEAN:
        kernel = _window(nodes, i)
        shape = nodes[sources[0]]["shape"]
        dims = [prod(shape[:2]), prod(shape[2:-1]), shape[-1],
                prod(kernel[:-1]), kernel[-1], relu]
        args = ", ".join(map(str, dims))
        return (f"static const graph_q28_mean_t mean_{i} = {{{args}}};\n\n"
                f"graph_q28_mean(&mean_{i}, {buffers[sources[0]]}, "
                f"q28_mix_{i}[0], {dst});")
    terms = []
    for source in sources:
        index = "i"
        if nodes[source]["shape"] != node["shape"]:
            index = f"i / {prod(node['shape'][2:])}u"
        terms.append(f"{buffers[source]}[{index}]")
    left, right = terms
    if node["op"] == "add":
        value = (f"q28_mix_{i}[0] * {left}\n"
                 f"                        + q28_mix_{i}[1] * {right}")
    else:
        value = f"q28_mix_{i}[0] * ({left} * {right})"
    scalar = (f"for (size_t i = 0; i < {prod(node['shape'])}u; i++) {{\n"
              f"    const int64_t value = {value};\n\n"
              f"    {dst}[i] = graph_q28_code(value, {relu});\n}}")
    if gate is None:
        return scalar

    data = next(source for source in sources if source != gate)
    planes, area = prod(node["shape"][:2]), prod(node["shape"][2:])
    # The coefficient is a constant array entry. Leave wider gains on the
    # original INT64 path, even when other gates in this graph fit in INT32.
    return (
        "#if defined(GRAPH_CHANNEL_GATE)\n"
        f"if (GRAPH_LAYER_AUTO({i}) && q28_mix_{i}[0] >= INT32_MIN "
        f"&& q28_mix_{i}[0] <= INT32_MAX) {{\n"
        f"    const graph_gate_t gate = {{{planes}u, {area}u, (int32_t)q28_mix_{i}[0]}};\n\n"
        f"    graph_channel_gate(&gate, {buffers[gate]}, {buffers[data]}, {dst});\n"
        "} else\n#endif\n{\n"
        + "\n".join("    " + line if line else "" for line in scalar.splitlines()) + "\n}"
    )
