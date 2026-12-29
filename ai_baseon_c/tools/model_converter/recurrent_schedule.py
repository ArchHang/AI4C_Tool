"""Describe the legal recurrent paths and full-chunk projection traffic."""

from __future__ import annotations

from .model_types import ModelSpec, RECURRENT_CELLS, RECURRENT_GATES
from .schema import ConversionError

GATE_TABLE_BYTES = 129 * 4
# A signed byte may reach -128. 512 * 128 * 32767 still fits in INT32.
MIXED_MAX_WIDTH = 512
FIXED_GATE_PREAMBLE = """#ifndef NN_GRAPH_FIXED_GATES
#define NN_GRAPH_FIXED_GATES 1
#elif NN_GRAPH_FIXED_GATES != 1
#error "This export requires NN_GRAPH_FIXED_GATES=1"
#endif

"""


def layers(spec: ModelSpec | None) -> list[dict]:
    """Find captured cells, excluding their state views and selections."""
    if spec is None or spec.architecture != "graph":
        return []
    return [n for n in spec.metadata["nodes"] if n["op"] in RECURRENT_CELLS]


def gate_owner(spec: ModelSpec | None) -> int | None:
    """Charge the shared Q20 table once to the first layer using sigmoid or tanh."""
    if spec is None or spec.architecture != "graph":
        return None
    return next((i for i, node in enumerate(spec.metadata["nodes"])
                 if node["op"] in RECURRENT_CELLS and node["attrs"].get("nonlinearity") != "relu"), None)


def can_pair(spec: ModelSpec | None) -> bool:
    """At least one projection must have a second input step."""
    return any(n["attrs"]["steps"] >= 2 for n in layers(spec))


def validate(spec: ModelSpec | None, precision: str, block: int,
             policy: str) -> None:
    """Check the preconditions of non-default graph options."""
    nodes = layers(spec)
    if not nodes or precision not in ("int8", "both"):
        raise ConversionError("Recurrent graph options require an INT8 RNN, GRU or LSTM")
    if block == 2 and not can_pair(spec):
        raise ConversionError("recurrent_block=2 requires at least two input steps")
    if policy == "mixed" and any(
            n["attrs"]["hidden_size"] > MIXED_MAX_WIDTH for n in nodes):
        raise ConversionError(f"Mixed feedback requires hidden_size <= {MIXED_MAX_WIDTH}")
    if policy == "bounded" and any(
            n["attrs"].get("nonlinearity") == "relu" for n in nodes):
        raise ConversionError("Bounded hidden codes require tanh RNN, GRU or LSTM, not ReLU")


def _compact_directions(cells: list[dict], block: int) -> bool:
    """Limit constant propagation to small, aligned, unidirectional stacks."""
    if len(cells) != 1:
        return False
    attrs = cells[0]["attrs"]
    width = attrs["hidden_size"]
    inputs = attrs["input_size"]
    depth = attrs["num_layers"]
    if (attrs["bidirectional"] or width % 4 or inputs % 4
            or not 4 <= inputs <= 32 or not 8 <= width <= 32):
        return False
    # A third copy of the paired projection costs substantially more code.
    return depth == 2 or (depth == 3 and block == 1 and width <= 16)


def describe(spec: ModelSpec, block: int, policy: str) -> dict:
    """Estimate traffic before caching. Each pair saves one weight read.

    Each step in a pair writes then reads one INT32 dot product per output.
    An odd final step uses no staging. Both directions read the previous
    layer's concatenated features independently.
    """
    groups = saved = staging = calls = 0
    shapes = set()
    cells = layers(spec)
    for node in cells:
        attrs = node["attrs"]
        directions = 2 if attrs["bidirectional"] else 1
        depth = attrs["num_layers"]
        hidden = attrs["hidden_size"]
        gates = RECURRENT_GATES[node["op"]]
        rows = hidden * gates
        shapes.add((hidden, gates, attrs.get("nonlinearity") == "relu"))
        calls += depth * directions
        steps = attrs["steps"]
        pairs = steps // 2 if block == 2 else 0
        widths = attrs["input_size"] + (depth - 1) * directions * hidden
        groups += (steps - pairs) * depth * directions
        saved += pairs * directions * rows * widths
        staging += pairs * directions * depth * rows * 2 * 2 * 4
    if not groups:
        return {}
    schedule = {
        "block": block,
        "policy": policy,
        "state_storage": "fp32",
        "hidden_scale": 1 / 127 if policy == "bounded" else "dynamic",
        "merge": "fp32",
        "input_projection_groups": groups,
        "weight_reads_saved_bytes": saved,
        "projection_io_bytes": staging,
        "experimental": policy != "dynamic",
    }
    if block == 2:
        schedule["feedback_storage"] = "reuse_input_codes"
    if policy == "mixed":
        schedule["int16_activations"] = sorted({key for node in layers(spec)
                                              for role, key in node["params"].items()
                                              if role.startswith("weight_hh")})
        schedule["matrix_weight_bits"] = 8
    # Several call sites can prevent the compiler from propagating the
    # common dimensions into the shared dot product and state update loops.
    if any(gates == 3 for _, gates, _ in shapes):
        schedule["gru_candidate"] = "reset_after_hidden_projection_fp32"
    if calls > 1 and len(shapes) == 1:
        width, gates, relu = shapes.pop()
        schedule["uniform_cell"] = {"hidden": width, "gates": gates, "relu": relu}
        # The first input and the previous layer's output can have
        # different widths even when all recurrent cells are identical.
        if _compact_directions(cells, block):
            schedule["compact_directions"] = True
    elif calls == 2 and block == 2:
        # Keep the code size bound explicit. Two different cells cannot
        # share constants, but each direction still has a fixed descriptor.
        schedule["two_distinct_cells"] = True
    return schedule
