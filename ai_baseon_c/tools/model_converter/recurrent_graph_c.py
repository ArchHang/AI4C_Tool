"""Lower validated recurrent layers and fixed tensor selections to portable C."""

from math import prod, tanh
from pathlib import Path

from .c_layout import embedded_source
from .model_types import RECURRENT_CELLS, RECURRENT_GATES
from .recurrent_schedule import GATE_TABLE_BYTES


def _gate_table() -> list[int]:
    """Pack a Q20 knot and nonnegative curvature in each 32-bit entry.

    At an interval's midpoint, t*(1-t) is 1/4. Fit the bend to the
    unrounded midpoint gap. Bounding it by the endpoint difference keeps
    the integer interpolator monotone even in the nearly flat tail.
    """
    knots = [i / 32 for i in range(64)]
    knots.extend(i / 16 for i in range(32, 64))
    knots.extend(i / 8 for i in range(32, 65))
    values = [tanh(x) * (1 << 20) for x in knots]
    codes = [round(y) for y in values]
    packed = []
    for i, (left, right) in enumerate(zip(knots, knots[1:])):
        midpoint = tanh((left + right) * 0.5) * (1 << 20)
        gap = midpoint - (values[i] + values[i + 1]) * 0.5
        delta = codes[i + 1] - codes[i]
        bend = min(delta, max(0, round(4 * gap)))
        if not 0 <= bend < (1 << 11) or not 0 <= delta <= 32768:
            raise ValueError("Q20 gate coefficients exceed the C kernel limits")
        packed.append(codes[i] | (bend << 21))
    packed.append(codes[-1])
    if len(packed) * 4 != GATE_TABLE_BYTES:
        raise ValueError("Q20 gate table does not match its Flash budget")
    return packed


def recurrent_source(ops: set[str], *, int8: bool = False) -> str:
    """Generate Q20 samples on the host. The C compiler removes unused tables."""
    if ops & RECURRENT_CELLS:
        source = Path(__file__).with_name("recurrent_graph_kernel.h")
        samples = [f"{word}u" for word in _gate_table()]
        rows = ["    " + ", ".join(samples[i:i + 6]) + ","
                for i in range(0, len(samples), 6)]
        code = embedded_source(source).replace(
            "/* GRAPH_TANH_SAMPLES */", "\n".join(rows)
        )
        feedback = source.with_name("graph_feedback.h")
        return code.replace("/* GRAPH_FEEDBACK */",
                            embedded_source(feedback).strip() if int8 else "")
    return ""


def recurrent_code_count(node, input_shape):
    """Size one direction's input and previous hidden codes, reused across layers."""
    if node["op"] not in RECURRENT_CELLS:
        return 0
    a = node["attrs"]
    hidden = a["hidden_size"]
    widest = (2 if a["bidirectional"] else 1) * hidden if a["num_layers"] > 1 else 0
    return max(input_shape[-1], widest) + hidden


def _code_bytes(inputs: int, feedback: int, block: int) -> int:
    """Mirror graph_recurrent_step in bytes, including mixed 8/16-bit directions."""
    # Projected pairs release their second input. The first input stays
    # disjoint from feedback even on the unpaired tail of an odd sequence.
    return max(block * inputs, inputs + feedback)


def recurrent_scratch(node, input_shape, quantized=True, *, block=1, promoted=()):
    """Shared peak scratch in float slots. Include byte codes only for INT8 builds."""
    if node["op"] not in RECURRENT_CELLS:
        return 0
    a = node["attrs"]
    hidden = a["hidden_size"]
    width = (2 if a["bidirectional"] else 1) * hidden
    intermediate = a["steps"] * width if a["num_layers"] > 1 else 0
    # The next input projection can be saved in the same arena as the
    # current gates. Only one copy of the previous hidden codes is live.
    gates = RECURRENT_GATES[node["op"]] * hidden
    if not quantized:
        return intermediate + gates
    if not promoted:
        inputs = recurrent_code_count(node, input_shape) - hidden
        return intermediate + block * gates + (_code_bytes(inputs, hidden, block) + 3) // 4
    # A direction reads exactly one input matrix and one feedback matrix.
    # Reserve their joint peak, not a sum of unrelated maxima across layers.
    peak = 0
    for role, key in node["params"].items():
        if not role.startswith("weight_ih"):
            continue
        suffix = role[len("weight_ih"):]
        inputs = input_shape[-1] if suffix in ("_l0", "_l0_reverse") else width
        feedback = node["params"]["weight_hh" + suffix]
        codes = inputs * (2 if key in promoted else 1)
        state = hidden * (2 if feedback in promoted else 1)
        peak = max(peak, _code_bytes(codes, state, block))
    return intermediate + block * gates + (peak + 3) // 4


def _select(a, source, out):
    shape, sizes = a["input_shape"], a["sizes"]
    count = prod(sizes)
    start = sum(n * prod(shape[i + 1:]) for i, n in enumerate(a["starts"]))
    # A rectangular selection is contiguous iff every increment between its
    # selected elements is one in flattened storage. This includes a single row.
    terms, contiguous = [], True
    for axis, (size, step) in enumerate(zip(sizes, a["steps"])):
        if size == 1:
            continue
        source_stride = step * prod(shape[axis + 1:])
        result_stride = prod(sizes[axis + 1:])
        contiguous &= source_stride == result_stride
        terms.append(f"((i / {result_stride}u) % {size}u) * {source_stride}u")
    if contiguous:
        return f"memmove({out}, {source} + {start}u, {count}u * sizeof(float));"
    offset = " + ".join([f"{start}u", *terms])
    return (f"for (size_t i = 0; i < {count}u; ++i) {{\n"
            f"    {out}[i] = {source}[{offset}];\n}}")


def _matrix(params, part, suffix):
    name = "weight_" + part + suffix
    bias = params.get("bias_" + part + suffix, "NULL")
    if name + "_scale" in params:
        return f"{{NULL, {params[name]}, {params[name + '_scale']}, {bias}}}"
    return f"{{{params[name]}, NULL, NULL, {bias}}}"


def recurrent_stages(node, inputs, out, params, scratch, *, halfwords=False,
                     streaming=False, external=False, state_only=False, promoted=()):
    """Keep both directions of a layer together. Only workspace data crosses layers."""
    op, a, source = node["op"], node["attrs"], inputs[0]
    if op == "tensor_slice":
        return [_select(a, source, out)]
    if op == "recurrent_view":
        return [f"memmove({out}, {source} + {a['start']}u, {prod(a['shape'])}u * sizeof(float));"]

    steps, hidden, layers = a["steps"], a["hidden_size"], a["num_layers"]
    directions = 2 if a["bidirectional"] else 1
    gates = RECURRENT_GATES[op]
    seq_size = steps * hidden * directions
    state_start = 0 if state_only else seq_size
    all_hidden = hidden * directions * layers
    gate_ptr = f"({scratch} + {seq_size if layers > 1 else 0}u)"
    codes = ", workspace->codes" if halfwords else ""
    stages = []
    chunk = "chunk" if external else "NULL"
    if external:
        source = "NULL"
    if not streaming:
        size = all_hidden * (2 if op == "lstm" else 1)
        stages.append(f"graph_clear_state({out} + {state_start}u, {size}u);")
    # Four direction descriptors fit in one helper. Keep their common scope
    # so the compiler can reuse addresses across consecutive layer calls.
    layers_per_block = 4 // directions
    # Finish both directions before passing that layer's sequence to the next.
    # Choose parity so the final layer writes straight into the result.
    for layer in range(layers):
        if layer % layers_per_block == 0:
            body = ["{"]
        dest = out if (layers - 1 - layer) % 2 == 0 else scratch
        if state_only:
            # A unidirectional middle layer consumes every feature of t
            # before replacing row t. Its input and output widths are equal.
            dest = "NULL" if layer + 1 == layers else scratch
        width = a["input_size"] if layer == 0 else directions * hidden
        for d in range(directions):
            suffix = f"_l{layer}" + ("_reverse" if d else "")
            name = f"direction_{layer}_{d}"
            h_start = state_start + (layer * directions + d) * hidden
            cell = f"{out} + {h_start + all_hidden}u" if op == "lstm" else "NULL"
            relu = int(a.get("nonlinearity") == "relu")
            widths = ""
            if promoted:
                wide_x = node["params"]["weight_ih" + suffix] in promoted
                wide_h = node["params"]["weight_hh" + suffix] in promoted
                widths = f", {int(wide_x)}, {int(wide_h)}"
            if layer % layers_per_block or d:
                body.append("")
            body.extend([
                f"    static const graph_direction_t {name} = {{",
                f"        {_matrix(params, 'ih', suffix)},",
                f"        {_matrix(params, 'hh', suffix)},",
                f"        {steps}u, {width}u, {hidden}u, {directions}u, {d}u, {gates}u, {relu}{widths}",
                "    };",
                f"    const graph_state_t state_{layer}_{d} = {{",
                f"        {out} + {h_start}u, {cell}, {gate_ptr}{codes}",
                "    };",
                "",
                f"    if (graph_run_direction(&{name}, {source}, {dest}, "
                f"state_{layer}_{d}, {chunk}) != CNN_NORMAL) {{",
                "        return CNN_DATA_EXCEPTION;",
                "    }",
            ])
        if (layer + 1) % layers_per_block == 0 or layer + 1 == layers:
            stages.append("\n".join([*body, "}"]))
        source = dest
    return stages
