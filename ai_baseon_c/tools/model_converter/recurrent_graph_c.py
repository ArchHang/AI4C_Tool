"""Lower validated recurrent layers and fixed tensor selections to portable C."""

from math import prod
from pathlib import Path


def recurrent_source(ops):
    if ops & {"rnn", "lstm"}:
        return Path(__file__).with_name("recurrent_graph_kernel.h").read_text(encoding="utf-8")
    return ""


def recurrent_code_count(node, input_shape):
    """Size one direction's input and previous hidden codes, reused across layers."""
    if node["op"] not in ("rnn", "lstm"):
        return 0
    a = node["attrs"]
    hidden = a["hidden_size"]
    widest = (2 if a["bidirectional"] else 1) * hidden if a["num_layers"] > 1 else 0
    return max(input_shape[-1], widest) + hidden


def recurrent_scratch(node, input_shape, quantized=True):
    """Shared peak scratch in float slots. Include byte codes only for INT8 builds."""
    if node["op"] not in ("rnn", "lstm"):
        return 0
    a = node["attrs"]
    hidden = a["hidden_size"]
    width = (2 if a["bidirectional"] else 1) * hidden
    intermediate = a["steps"] * width if a["num_layers"] > 1 else 0
    code_slots = (recurrent_code_count(node, input_shape) + 3) // 4 if quantized else 0
    return intermediate + (4 if node["op"] == "lstm" else 1) * hidden + code_slots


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


def recurrent_stages(node, inputs, out, params, scratch, *, halfwords=False):
    """Keep both directions of a layer together. Only workspace data crosses layers."""
    op, a, source = node["op"], node["attrs"], inputs[0]
    if op == "tensor_slice":
        return [_select(a, source, out)]
    if op == "recurrent_view":
        return [f"memmove({out}, {source} + {a['start']}u, {prod(a['shape'])}u * sizeof(float));"]

    steps, hidden, layers = a["steps"], a["hidden_size"], a["num_layers"]
    directions = 2 if a["bidirectional"] else 1
    gates = 4 if op == "lstm" else 1
    seq_size = steps * hidden * directions
    all_hidden = hidden * directions * layers
    gate_ptr = f"({scratch} + {seq_size if layers > 1 else 0}u)"
    codes = ", workspace->codes" if halfwords else ""
    stages = []
    # Four direction descriptors fit in one helper. Keep their common scope
    # so the compiler can reuse addresses across consecutive layer calls.
    layers_per_block = 4 // directions
    # Finish both directions before passing that layer's sequence to the next.
    # Choose parity so the final layer writes straight into the result.
    for layer in range(layers):
        if layer % layers_per_block == 0:
            body = ["{"]
        dest = out if (layers - 1 - layer) % 2 == 0 else scratch
        width = a["input_size"] if layer == 0 else directions * hidden
        for d in range(directions):
            suffix = f"_l{layer}" + ("_reverse" if d else "")
            name = f"direction_{layer}_{d}"
            h_start = seq_size + (layer * directions + d) * hidden
            cell = f"{out} + {h_start + all_hidden}u" if op == "lstm" else "NULL"
            relu = int(a.get("nonlinearity") == "relu")
            if layer % layers_per_block or d:
                body.append("")
            body.extend([
                f"    static const graph_direction_t {name} = {{",
                f"        {_matrix(params, 'ih', suffix)},",
                f"        {_matrix(params, 'hh', suffix)},",
                f"        {steps}u, {width}u, {hidden}u, {directions}u, {d}u, {gates}u, {relu}",
                "    };",
                f"    const graph_state_t state_{layer}_{d} = {{",
                f"        {out} + {h_start}u, {cell}, {gate_ptr}{codes}",
                "    };",
                "",
                f"    if (graph_run_direction(&{name}, {source}, {dest}, state_{layer}_{d}) != CNN_NORMAL) {{",
                "        return CNN_DATA_EXCEPTION;",
                "    }",
            ])
        if (layer + 1) % layers_per_block == 0 or layer + 1 == layers:
            stages.append("\n".join([*body, "}"]))
        source = dest
    return stages
