"""Lower planned data dependencies to C stages and checked inference entry points."""

import math
from collections import Counter
from dataclasses import replace
from textwrap import indent

import numpy as np

from . import graph_integer, graph_q28, graph_resize, graph_stream
from .c_graph import entry_signature, float_literal
from .graph_comments import stage_comment
from .graph_ops import (
    ADAPTIVE,
    ADAPTIVE_MAX,
    AFFINE,
    BINARY,
    CHECK_FINITE,
    POOL,
    PROBABILITIES,
    RECURRENT,
    REDUCTIONS,
    SILU_TABLE_MIN_ELEMENTS,
    VIEWS,
    tensor_elements,
    tensor_shape,
    weight_fields,
)
from .graph_specialization import dispatch, patch_terms
from .model_types import GRAPH_INT8_POINTWISE, RECURRENT_CELLS, ConversionError
from .quantization import INT8, INT16


def _pointer(offset):
    return f"(workspace->arena + {offset}u)"


def _permute(source, destination, shape, axes, *, encoded=False):
    """Copy maximal contiguous runs in output order; both buffers are disjoint."""
    output = [shape[axis] for axis in axes]
    block = 1
    first = len(axes)
    while first:
        axis = axes[first - 1]
        if shape[axis] != 1 and math.prod(shape[axis + 1:]) != block:
            break
        block *= shape[axis]
        first -= 1
    runs = math.prod(output[:first])
    width = "sizeof(int8_t)" if encoded else "sizeof(float)"
    if runs == 1:
        return f"memcpy({destination}, {source}, {block}u * {width});"
    offsets = []
    for index, axis in enumerate(axes[:first]):
        if shape[axis] != 1:
            stride = math.prod(output[index + 1:first])
            source_stride = math.prod(shape[axis + 1:])
            offsets.append(f"((i / {stride}u) % {shape[axis]}u) * {source_stride}u")
    address = " + ".join(offsets)
    if block == 1:
        copy = f"{destination}[i] = {source}[{address}];"
    else:
        copy = f"memcpy({destination} + i * {block}u, {source} + ({address}), {block}u * {width});"
    return f"for (size_t i = 0; i < {runs}u; i++) {{\n    {copy}\n}}"


def _concat(sources, destination, shapes, axis):
    # Each source contributes a contiguous run for every shared outer index.
    runs = math.prod(shapes[0][:axis])
    widths = [math.prod(shape[axis:]) for shape in shapes]
    stride = sum(widths)
    offset = 0
    copies = []
    for source, width in zip(sources, widths):
        write = f"{destination} + {offset}u"
        if runs > 1:
            write += f" + i * {stride}u"
            source += f" + i * {width}u"
        copies.append(f"memcpy({write}, {source}, {width}u * sizeof(float));")
        offset += width
    # The destination is disjoint from every input. A wide concat can therefore
    # be grouped by whole input tensors without changing their output offsets.
    stages = []
    copies_per_block = 24  # allow up to three lines per wrapped memcpy
    for start in range(0, len(copies), copies_per_block):
        block = "\n".join(copies[start:start + copies_per_block])
        if runs > 1:
            block = f"for (size_t i = 0; i < {runs}u; i++) {{\n{indent(block, '    ')}\n}}"
        stages.append(block)
    return stages


def _pointwise_int8(op, index, src, dst, count, plan):
    if plan.wide_activations and index in plan.wide_activations:
        return [f"graph_silu16({src}, {dst}, {count}u);"]
    scale = f"scale_{index}"
    step = f"activation_step_{index}[0]" if plan.scales else f"graph_symmetric_scale({src}, {count}u)"
    setup = f"const float {scale} = {step};"
    if op == "abs":
        expression = "nn_abs_s8_code(input_code)"
    else:
        key = f"silu_scale_{index}"
        setup += f"\nconst uint64_t {key} = nn_silu_scale_q48({scale});"
        if count >= SILU_TABLE_MIN_ELEMENTS:
            table = plan.buffer(index, "silu_table")
            setup += f"\n\nnn_build_silu_s8_table({key}, {table});"
            expression = f"{table}[(int32_t)input_code + 128]"
        else:
            expression = f"nn_silu_s8_code(input_code, {key})"
    # The largest finite FP32 input can round its scale upward. Saturate the reconstruction.
    return [(f"{setup}\n\nfor (size_t i = 0; i < {count}u; i++) {{\n"
            f"    const int8_t input_code = graph_symmetric_code({src}[i], {scale});\n"
            f"    const int8_t code = {expression};\n    const float value = (float)code * {scale};\n\n"
            f"    {dst}[i] = value > FLT_MAX ? FLT_MAX : value;\n}}")]


def _broadcast_stage(left, right, destination, left_shape, right_shape, shape, symbol):
    """Compile singleton dimensions into fixed strides. Never materialize expanded operands."""
    def load(pointer, axes):
        padded = [1] * (len(shape) - len(axes)) + list(axes)
        terms = []
        for axis, size in enumerate(padded):
            if size == 1:
                continue
            stride = math.prod(padded[axis + 1:])
            name = f"axis_{axis}"
            terms.append(name if stride == 1 else f"{name} * {stride}u")
        return f"{pointer}[{' + '.join(terms) or '0u'}]"

    lhs = load(left, left_shape)
    rhs = load(right, right_shape)
    result = f"{load(destination, shape)} = {lhs} {symbol} {rhs};"
    for axis in reversed(range(len(shape))):
        if shape[axis] > 1:
            name = f"axis_{axis}"
            result = (f"for (size_t {name} = 0; {name} < {shape[axis]}u; {name}++) {{\n"
                      f"{indent(result, '    ')}\n}}")
    return result


def _post_filter(nodes, index, plan, names):
    """BN remains an affine operation after the biased dot product, even in INT8."""
    chain = plan.fused.get(index)
    if not chain or index in plan.deferred:
        return "", "NULL"
    first, last = nodes[chain[0]], nodes[chain[-1]]
    scale = offset = "NULL"
    if first["op"] == "batchnorm":
        scale, offset = (names[first["params"][key]] for key in ("scale", "offset"))
    op = last["op"] if last["op"] != "batchnorm" else "none"
    text = f"static const graph_post_t post_{index} = {{{scale}, {offset}, GRAPH_ACT_{op.upper()}}};\n"
    return text, f"&post_{index}"


def _contiguous_post(nodes, chain, dst, names):
    """A narrow 1x1 writes raw channels. Run BN and activation in one contiguous pass."""
    bn, act = (nodes[i] for i in chain)
    scale, bias = (names[bn["params"][key]] for key in ("scale", "offset"))
    plane = math.prod(bn["shape"][2:])
    if act["op"] == "relu":
        expr = "value > 0.0f ? value : 0.0f"
    elif act["op"] == "relu6":
        expr = "value <= 0.0f ? 0.0f : (value >= 6.0f ? 6.0f : value)"
    else:
        expr = f"nn_math_{act['op']}(value)"
    return ("/* 小通道逐点卷积沿平面连续执行归一化与激活，避免在乘加循环内分派。 */\n"
            f"for (size_t j = 0; j < {math.prod(bn['shape'][:2])}u; j++) {{\n"
            f"    const size_t c = j % {bn['shape'][1]}u;\n"
            f"    float *channel = {dst} + j * {plane}u;\n\n"
            f"    for (size_t i = 0; i < {plane}u; i++) {{\n"
            f"        const float value = channel[i] * {scale}[c] + {bias}[c];\n\n"
            "        if (!isfinite(value)) {\n            return CNN_DATA_EXCEPTION;\n        }\n\n"
            f"        channel[i] = {expr};\n    }}\n}}")


def _dense_rows(index, node, src, dst, plan):
    """Encode one row at a time without changing calibration or the reduction axis."""
    rows, width = plan.dense_rows[index]
    outputs = node["shape"][-1]
    setup = ""
    if plan.direct_input and index == plan.input_consumer:
        step = "reader->step"
        encode = f"graph_encode_s16(reader, row * {width}u, {width}u, workspace->codes);"
    else:
        if plan.scales:
            step = f"activation_step_{index}[0]"
        elif index in plan.consumers_with_scale:
            step = "workspace->code_scale[0]"
        else:
            step = f"scale_{index}"
            setup = f"const float {step} = graph_symmetric_scale({src}, {rows * width}u);\n\n"
        encode = f"graph_encode({src} + row * {width}u, {width}u, workspace->codes, {step});"
    return setup + f"""/* 同一行的所有输出共用输入编码，写完这一行后才覆盖。 */
for (size_t row = 0; row < {rows}u; row++) {{
    {encode}
    graph_linear_int16(&graph_cfg_{index}, workspace->codes, &filter_{index}, {step},
                       {dst} + row * {outputs}u);
}}"""


def _affine_stage(spec, index, node, params, src, dst, quantized, plan, names, offsets, prefix):
    weight, bias = params["weight"], params.get("bias", "NULL")
    config = f"&graph_cfg_{index}"
    kernel = "graph_linear" if node["op"] == "linear" else "graph_conv"
    nodes = spec.metadata["nodes"]
    fixed = quantized and index in plan.q28
    setup, post = ("", "NULL") if fixed else _post_filter(nodes, index, plan, names)
    direct = index == plan.input_consumer and plan.direct_input
    if not quantized:
        src = "input" if direct else src
        return (setup + f"static const graph_filter_fp32_t filter_{index} = "
                f"{{{weight}, {bias}, {post}}};\n\n"
                f"{kernel}_fp32({config}, {src}, &filter_{index}, {dst});")
    kind = plan.numeric.name
    planes = ""
    if plan.per_channel and plan.scales:
        planes = f"activation_step_{index}, " if index in plan.per_channel else "NULL, "
    if not fixed:
        setup += (f"static const graph_filter_{kind}_t filter_{index} = {{\n"
                  f"    {weight}, {bias}, {params['weight_scale']}, {planes}{post}\n}};\n\n")
    if index in plan.dense_rows:
        return setup + _dense_rows(index, node, src, dst, plan)
    codes = plan.buffer(index)
    if index in plan.per_channel and not fixed:
        if any(plan.silu_planes[act] == index for act in plan.packed_silu.values()):
            area = math.prod(nodes[node["inputs"][0]]["shape"][2:])
            return (setup + f"graph_depthwise_{kind}({config}, {src}, &filter_{index}, "
                    f"NULL, {dst}, {area // 4 + 1}u);")
        if index in plan.silu_planes.values():
            # A diagnostic run still has the FP32 output. It can consume its
            # private planes in place after the observer has read the values.
            codes = (graph_q28.codes(offsets[node["inputs"][0]])
                     if plan.stage_observer is not None or plan.trace_inputs else "NULL")
        stride = ", 0u" if plan.packed_silu else ""
        return (setup + f"graph_depthwise_{kind}({config}, {src}, &filter_{index}, "
                f"{codes}, {dst}{stride});")
    elements = tensor_elements(tensor_shape(spec, node["inputs"][0]))
    if node["op"] == "linear" and node["params"]["weight"] in plan.recurrent.get("int16_activations", ()):
        width = spec.arrays[node["params"]["weight"]].shape[1]
        return (setup + f"const float scale_{index} = graph_encode_mixed_rows(\n"
                f"    {src}, {elements}u, {width}u, {codes});\n\n"
                f"graph_linear_mixed({config}, {codes}, &filter_{index}, scale_{index}, {dst});")
    if index in plan.resize_convs:
        elements //= plan.resize_convs[index].ratio
    if index in plan.encoded_inputs:
        codes = graph_q28.codes(offsets[node["inputs"][0]])
        step = (f"activation_step_{index}[0]" if plan.scales else
                f"workspace->q28_step[{plan.scale_slots[plan.encoded_inputs[index]]}]")
    elif plan.direct_planes and index == plan.input_consumer:
        # The entry has already written both codes and channel_steps.
        step = "1.0f"
    elif index in plan.channel_readers:
        shape = tensor_shape(spec, node["inputs"][0])
        plane = elements // math.prod(shape[:2])
        step = "1.0f"
        setup += (f"for (size_t c = 0; c < {shape[1]}u; c++) {{\n"
                  f"    const size_t offset = c * {plane}u;\n\n"
                  f"    workspace->channel_steps[c] = graph_quantize({src} + offset,\n"
                  f"        {plane}u, {codes} + offset);\n"
                  "}\n\n")
    elif index in plan.per_channel:
        shape = tensor_shape(spec, node["inputs"][0])
        plane = elements // math.prod(shape[:2])
        step = ""
        setup += (f"for (size_t c = 0; c < {shape[0] * shape[1]}u; c++) {{\n"
                  f"    const size_t offset = c * {plane}u;\n\n"
                  f"    graph_encode({src} + offset, {plane}u,\n"
                  f"                 {codes} + offset, activation_step_{index}[c % {shape[1]}u]);\n"
                  "}\n\n")
    elif direct:
        step = "input_step"
        if fixed and plan.scales:
            setup += "(void)input_step;\n"
    elif plan.scales:
        step = f"activation_step_{index}[0]"
        if index not in plan.reused:
            setup += f"graph_encode({src}, {elements}u, {codes}, {step});\n"
    elif index in plan.reused:
        step = "workspace->code_scale[0]"
        setup += "/* 输入张量未改变，直接读取上个分支保留的编码和步长。 */\n"
    elif index in plan.consumers_with_scale:
        step = "workspace->code_scale[0]"
        setup += f"graph_encode({src}, {elements}u, {codes}, {step});\n"
    else:
        step = f"scale_{index}"
        setup += f"const float {step} = graph_quantize({src}, {elements}u, {codes});\n\n"
    if not plan.scales and index in plan.shared_producers and step != "workspace->code_scale[0]":
        setup += f"workspace->code_scale[0] = {step};\n"
    if index in plan.trace_inputs:
        # Read the exact C codes before their storage can be reused. Linked
        # depthwise planes have independent steps, not a tensor-wide scale.
        domains = 1
        scale = f"&(const float){{{step}}}"
        if index in plan.channel_readers:
            domains = node["attrs"]["groups"]
            scale = f"workspace->channel_steps + {plan.channel_offsets[index]}u"
        setup += (
            "extern int32_t ai4c_trace_input(uint32_t, const int8_t *, size_t, "
            "const float *, size_t);\n\n"
            f"if (ai4c_trace_input({index}u, {codes}, {elements}u, "
            f"{scale}, {domains}u) != 0) {{\n"
            "    return CNN_DATA_EXCEPTION;\n}\n\n"
        )
    if fixed:
        if index in plan.channel_tiles:
            from . import graph_channel_tiles

            reader = plan.channel_tiles[index].reader
            return setup + graph_channel_tiles.stage(
                nodes, index, plan, names, codes, graph_q28.codes(offsets[index]),
                graph_q28.codes(offsets[reader]),
            )
        return setup + graph_q28.stage(spec, index, plan, names, weight, codes, offsets, step)
    if index in plan.plane_outputs:
        reader = plan.plane_outputs[index]
        output = graph_q28.codes(offsets[index])
        return (setup + f"const graph_plane_output_t planes = {{\n"
                f"    {output}, activation_step_{reader}\n}};\n\n"
                f"return graph_write_planes({config}, {codes}, &filter_{index},\n"
                f"                          {step}, planes);")
    if index in plan.pool_bands:
        from .pool_bands import stage

        return setup + stage(plan.pool_bands[index], index, codes, step, dst, prefix)
    args = f"{config}, {codes}, &filter_{index}, {step}, {dst}"
    if index in plan.packed_silu:
        return (setup + f"if (graph_project_silu({args}) != CNN_NORMAL) {{\n"
                "    return CNN_DATA_EXCEPTION;\n}")
    fallback = f"{kernel}_{kind}({args});"
    if index in plan.projection_panels:
        panel = graph_q28.codes(plan.projection_panels[index])
        return (setup + f"#if defined(GRAPH_SILU_PANEL)\n"
                f"graph_projection_panel({args}, {panel});\n"
                f"#else\n{fallback}\n#endif")
    if plan.arm_sites.get(index) == "panel_post":
        return setup + dispatch("panel_post", index, args, fallback)
    terms = patch_terms(spec, plan, index)
    if terms:
        # A change in traversal order requires distinct read and write regions.
        source = (offsets[node["inputs"][0]] if index in plan.encoded_inputs
                  else plan.scratch.get(plan.reused.get(index, index)))
        if source is not None and index in offsets:
            start = source * 4
            end = offsets[index] * 4
            if (start < end + 4 * math.prod(node["shape"]) and end < start + elements):
                return setup + fallback
        return (setup + f"#if defined(NN_GRAPH_PATCH_TERMS) && NN_GRAPH_PATCH_TERMS >= {terms}\n"
                f"graph_patch_reuse({args});\n#else\n{fallback}\n#endif")
    return setup + fallback


def _norm_stage(index, node, params, src, dst):
    attrs, shape = node["attrs"], node["shape"]
    count = math.prod(shape)
    if node["op"] == "groupnorm":
        width = count // (shape[0] * attrs["num_groups"])
        plane, channels = math.prod(shape[2:]), shape[1]
    else:
        width = math.prod(attrs["normalized_shape"])
        plane, channels = 0, 1
    return (
        f"static const graph_norm_t norm_{index} = {{\n"
        f"    {count // width}u, {width}u, {plane}u, {channels}u, "
        f"{float_literal(attrs['eps'])}, {params.get('weight', 'NULL')}, "
        f"{params.get('bias', 'NULL')}\n}};\n\n"
        f"if (graph_normalize(&norm_{index}, {src}, {dst}) != CNN_NORMAL) {{\n"
        "    return CNN_DATA_EXCEPTION;\n}"
    )


def _pad_stage(index: int, node: dict, shape: list[int], src: str,
               dst: str, *, encoded=False) -> str:
    """Flatten axes before the padded suffix into independent planes."""
    attrs = node["attrs"]
    pad = attrs["pad"]
    rank = len(pad) // 2
    planes = math.prod(shape[:-rank])
    height, top = (shape[-2], pad[2]) if rank == 2 else (1, 0)
    target = node["shape"]
    rows = target[-2] if rank == 2 else 1
    mode = attrs["mode"].upper()
    fill = float_literal(attrs["value"] or 0.0)
    kernel = "graph_pad_s8" if encoded else "graph_pad"
    return (
        f"static const graph_pad_t pad_{index} = {{\n"
        f"    {planes}, {height}, {shape[-1]}, {rows}, {target[-1]},\n"
        f"    {top}, {pad[0]}, GRAPH_PAD_{mode}, {fill}\n}};\n\n"
        f"{kernel}(&pad_{index}, {src}, {dst});"
    )


def _reduce_stage(node: dict, shape: list[int], src: str, dst: str) -> str:
    """Generate constant-stride loops without a transpose or scratch array."""
    dims = node["attrs"]["dim"]
    kept = [i for i in range(len(shape)) if i not in dims]
    width = math.prod(shape[i] for i in dims)
    op = node["op"]

    def loops(axes, body):
        for i in reversed(axes):
            body = (f"for (size_t d{i} = 0u; d{i} < {shape[i]}u; d{i}++) {{\n"
                    + indent(body, "    ") + "\n}")
        return body

    def offset(axes):
        return " + ".join(
            f"d{i} * {math.prod(shape[i + 1:])}u" for i in axes
        ) or "0u"

    read = f"row[{offset(dims)}]"
    if op in ("amin", "amax"):
        compare = "<" if op == "amin" else ">"
        work = (f"const float sample = {read};\n\n"
                f"if (sample {compare} value) {{\n    value = sample;\n}}")
        start = "row[0]"
    else:
        work = f"value += {read};"
        start = "0.0f"
    divide = f" / {width}.0f" if op == "mean" else ""
    block = (f"const float *row = {src} + {offset(kept)};\n"
             f"float value = {start};\n\n" + loops(dims, work)
             + f"\n\n*write++ = value{divide};")
    return ("{\n    float *write = " + dst + ";\n\n"
            + indent(loops(kept, block), "    ") + "\n}")


def _scalar_chains(nodes, output, offsets, skipped, peaks):
    """Merge private pointwise steps only when the arena already aliases their outputs."""
    uses = Counter(source for node in nodes for source in node["inputs"])
    uses[output] += 1
    chains = {}
    first = None
    for i, node in enumerate(nodes):
        op = node["op"]
        scalar = op in ("sub", "rsub") and "scalar" in node["attrs"]
        if i in skipped or (op not in ("neg", "clamp") and not scalar):
            first = None
            continue
        # Bound the generated loop body. A live branch, scale scan or a new
        # allocation makes the preceding tensor observable between operations.
        if (first is None or i - first >= 4 or node["inputs"] != [i - 1]
                or uses[i - 1] != 1 or i - 1 in peaks or offsets[i] != offsets[first]):
            first = i
            continue
        chains[first] = tuple(range(first + 1, i + 1))
    return chains


def _clamp_steps(attrs):
    """Apply the upper bound last, including when the two bounds are reversed."""
    for key, sign in (("min", "<"), ("max", ">")):
        if attrs[key] is not None:
            limit = float_literal(attrs[key])
            yield f"if (value {sign} {limit}) {{\n    value = {limit};\n}}"


def _scalar_stage(steps_in_order, src, dst):
    """Keep each intermediate in FP32 and detect overflow before a later clamp can hide it."""
    count = tensor_elements(steps_in_order[0]["shape"])
    steps = [f"float value = {src}[i];"]
    for pos, step in enumerate(steps_in_order):
        op, attrs = step["op"], step["attrs"]
        if op == "neg":
            steps.append("value = -value;")
        elif op == "clamp":
            steps.extend(_clamp_steps(attrs))
        else:
            scalar = float_literal(attrs["scalar"])
            expr = f"{scalar} - value" if op == "rsub" else f"value - {scalar}"
            steps.append(f"value = {expr};")
            if pos + 1 < len(steps_in_order):
                steps.append("if (!isfinite(value)) {\n    return CNN_DATA_EXCEPTION;\n}")
    steps.append(f"{dst}[i] = value;")
    body = indent("\n\n".join(steps), "    ")
    return f"for (size_t i = 0u; i < {count}u; i++) {{\n{body}\n}}"


def _stages(spec, index, node, offsets, names, quantized, plan, *, prefix, streaming=False):
    """Each returned block may be moved to a helper with only workspace as input."""
    op, inputs = node["op"], node["inputs"]
    sources = [_pointer(offsets[item]) for item in inputs]
    src, dst = sources[0], _pointer(offsets[index])
    params, weights = {}, weight_fields(node)
    for role, key in node["params"].items():
        if quantized and role in weights:
            params[role], params[role + "_scale"] = names[key] + "_q", names[key] + "_scale"
        else:
            params[role] = names[key]
    count = tensor_elements(node["shape"])
    if op in graph_integer.TRANSPORT:
        encoded = quantized and index in (plan.integer_units or plan.dynamic_units)
        if encoded:
            src, dst = (graph_q28.codes(offsets[i]) for i in (inputs[0], index))
        shape = tensor_shape(spec, inputs[0])
        if op == "pad":
            code = _pad_stage(index, node, shape, src, dst, encoded=encoded)
        elif op == "permute":
            code = _permute(src, dst, shape, node["attrs"]["dims"], encoded=encoded)
        else:
            # The signed activation lattice excludes -128. Negation is exact.
            cast = "(int8_t)" if encoded else ""
            code = (f"for (size_t i = 0; i < {count}u; i++) {{\n"
                    f"    {dst}[i] = {cast}(-{src}[i]);\n}}")
        steps = plan.forward_step(index) if encoded else ""
        return [code + ("\n\n" + steps if steps else "")]
    if op in PROBABILITIES:
        axis = node["attrs"]["dim"]
        shape = node["shape"]
        groups = math.prod(shape[:axis])
        stride = math.prod(shape[axis + 1:])
        logarithmic = int(op == "log_softmax")
        return [(f"static const graph_softmax_t softmax_{index} = {{\n"
                f"    {groups}u, {shape[axis]}u, {stride}u, {logarithmic}\n}};\n\n"
                f"graph_softmax(&softmax_{index}, {src}, {dst});")]
    if op in REDUCTIONS:
        return [_reduce_stage(node, tensor_shape(spec, inputs[0]), src, dst)]
    if op in ("layernorm", "groupnorm"):
        return [_norm_stage(index, node, params, src, dst)]
    if op == "resize":
        encoded = quantized and plan.resizes[index].integer
        if encoded:
            src, dst = (graph_q28.codes(offsets[i]) for i in (inputs[0], index))
        return [graph_resize.stage(index, node["shape"], src, dst, encoded, plan)]
    if quantized and plan.numeric == INT8 and op in GRAPH_INT8_POINTWISE:
        if index in plan.silu_planes and plan.stage_observer is None and not plan.trace_inputs:
            channels = node["shape"][1]
            return [f"graph_silu16_planes({src}, {dst}, {channels}u, {count // channels}u);"]
        return _pointwise_int8(op, index, src, dst, count, plan)
    if op in AFFINE:
        final = plan.fused.get(index, (index,))[-1]
        return [_affine_stage(spec, index, node, params, src, _pointer(offsets[final]),
                              quantized, plan, names, offsets, prefix)]
    if quantized and index in plan.fused_max_pools:
        # In a dual package the original FP32 input can share the future
        # pool slot. Transfer the reduced bytes only at the pool's own turn.
        source = offsets[plan.fused_max_pools[index]]
        return [(f"memcpy({graph_q28.codes(offsets[index])}, "
                f"{graph_q28.codes(source)}, {count}u);")]
    if quantized and index in plan.encoded_pools:
        # A redirected producer has already written the final codes here.
        source = index if plan.direct_pool == index else inputs[0]
        return [(f"graph_q28_pool(&graph_cfg_{index}, {graph_q28.codes(offsets[source])}, "
                f"{graph_q28.codes(offsets[index])});")]
    if quantized and index in plan.integer_units:
        addresses = {i: graph_q28.codes(offsets[i]) for i in (*inputs, index)}
        return [graph_integer.stage(spec.metadata["nodes"], index, plan.integer_units[index],
                                    addresses, gate=plan.channel_gates.get(index))]
    if quantized and index in plan.dynamic_units:
        if op == "concat":
            from .branch_fusion import encode_concat

            return [encode_concat(spec.metadata["nodes"], index, sources,
                                  graph_q28.codes(offsets[index]), plan.scale_slots[index])]
        return [graph_q28.join_stage(spec.metadata["nodes"], index, plan, offsets)]
    if op in POOL:
        return [f"graph_pool(&graph_cfg_{index}, {src}, {dst});"]
    if op in ADAPTIVE:
        planes = math.prod(node["shape"][:2])
        kernel = "graph_adaptive_max" if op in ADAPTIVE_MAX else "graph_adaptive"
        return [f"{kernel}(&graph_cfg_{index}, {planes}, {src}, {dst});"]
    if op == "concat":
        if index in plan.pool_bands:
            from .pool_bands import slices

            return [slices(spec.metadata["nodes"], index, sources, dst, plan.pool_bands[index].pool)]
        return _concat(sources, dst, [tensor_shape(spec, item) for item in inputs], node["attrs"]["dim"])
    if op in RECURRENT:
        from .recurrent_graph_c import recurrent_stages
        scratch = plan.buffer(index, "recurrent") if op in RECURRENT_CELLS else "NULL"
        external = plan.sequence_input and index == plan.input_consumer
        return recurrent_stages(node, sources, dst, params, scratch,
                                halfwords=plan.numeric == INT16, streaming=streaming,
                                external=external, state_only=plan.state_only,
                                promoted=plan.recurrent.get("int16_activations", ()))
    if op == "batchnorm":
        channel = f"(i / {math.prod(node['shape'][2:])}u) % {node['shape'][1]}u"
        expr = f"{src}[i] * {params['scale']}[{channel}] + {params['offset']}[{channel}]"
    elif op == "where":
        symbol = {"gt": ">", "ge": ">=", "lt": "<", "le": "<=", "eq": "==", "ne": "!="}
        compare = symbol[node["attrs"]["compare"]]
        threshold = float_literal(node["attrs"]["threshold"])
        expr = f"({src}[i] {compare} {threshold}) ? {sources[1]}[i] : {sources[2]}[i]"
    elif op in BINARY:
        symbol = {"add": "+", "mul": "*", "sub": "-", "rsub": "-"}[op]
        if "scalar" in node["attrs"]:
            scalar = float_literal(node["attrs"]["scalar"])
            expr = (f"{scalar} - {src}[i]" if op == "rsub" else
                    f"{src}[i] {symbol} {scalar}")
        else:
            left_shape = tensor_shape(spec, inputs[0])
            if "other" in params:
                right = params["other"]
                right_shape = list(spec.arrays[node["params"]["other"]].shape)
            else:
                right, right_shape = sources[1], tensor_shape(spec, inputs[1])
            if op == "rsub":
                src, right = right, src
                left_shape, right_shape = right_shape, left_shape
            if left_shape != right_shape:
                return [_broadcast_stage(src, right, dst, left_shape, right_shape, node["shape"], symbol)]
            expr = f"{src}[i] {symbol} {right}[i]"
    elif op == "clamp":
        return [_scalar_stage((node,), src, dst)]
    elif op == "relu":
        expr = f"{src}[i] > 0.0f ? {src}[i] : 0.0f"
    elif op == "relu6":
        expr = f"{src}[i] <= 0.0f ? 0.0f : ({src}[i] >= 6.0f ? 6.0f : {src}[i])"
    elif op == "abs":
        expr = f"fabsf({src}[i])"
    elif op == "silu":
        expr = f"nn_math_silu({src}[i])"
    elif op in ("hardsigmoid", "hardswish"):
        expr = f"nn_math_{op}({src}[i])"
    elif op == "leaky_relu":
        slope = float_literal(node["attrs"]["negative_slope"])
        expr = f"nn_math_leaky_relu({src}[i], {slope})"
    elif op == "gelu":
        kernel = "nn_math_gelu_tanh" if node["attrs"]["approximate"] == "tanh" else "nn_math_gelu"
        expr = f"{kernel}({src}[i])"
    elif op == "mish":
        expr = f"{src}[i] * nn_math_tanh(nn_math_softplus({src}[i], 1.0f, 20.0f))"
    elif op == "softsign":
        expr = f"{src}[i] / (1.0f + fabsf({src}[i]))"
    elif op == "logsigmoid":
        expr = f"-nn_math_softplus(-{src}[i], 1.0f, 20.0f)"
    elif op == "elu":
        alpha = float_literal(node["attrs"]["alpha"])
        expr = f"nn_math_elu({src}[i], {alpha})"
    elif op == "selu":
        expr = f"1.0507009873554805f * nn_math_elu({src}[i], 1.6732632423543772f)"
    elif op == "softplus":
        beta = float_literal(node["attrs"]["beta"])
        threshold = float_literal(node["attrs"]["threshold"])
        expr = f"nn_math_softplus({src}[i], {beta}, {threshold})"
    elif op == "tanh":
        expr = f"nn_math_tanh({src}[i])"
    elif op == "sigmoid":
        expr = f"nn_math_sigmoid({src}[i])"
    else:
        raise ConversionError(f"Unsupported graph operator at {node['name']}: {op}")
    return [f"for (size_t i = 0; i < {count}u; i++) {{\n    {dst}[i] = {expr};\n}}"]


def _stage_lines(stage: str) -> int:
    """Budget non-comment source lines before target-only alternatives."""
    return sum(1 for line in stage.splitlines() if line and not line.lstrip().startswith("/*"))


def _group_stages(stages: list[tuple[str, int]]) -> list[str]:
    """Budget three lines per folded loop so fusion does not crowd later kernels."""
    groups, current, used = [], [], 0
    for stage, adjustment in stages:
        lines = _stage_lines(stage) + adjustment
        if current and used + lines > 80:
            groups.append("\n\n".join(current))
            current, used = [], 0
        current.append(stage)
        used += lines
    return [*groups, "\n\n".join(current)]


def _execution_functions(prefix, mode, stages, result=None):
    """Share the arena across helpers. Only the last successful step publishes logits."""
    functions = []
    advance = result is None
    argument = ", const graph_chunk_t *chunk" if advance else ""
    values = ", chunk" if advance else ""
    label = f"advance_{mode}" if advance else mode
    groups = _group_stages(stages)
    # Very deep graphs can also need more than one group of helper calls.
    while len(groups) > 1:
        calls = []
        for group in groups:
            name = f"{prefix}_{label}_part_{len(functions)}"
            functions.append(f"static inline int32_t {name}({prefix}_workspace_t *workspace{argument})\n"
                             "{\n" + group + "\n\n    return CNN_NORMAL;\n}")
            call = (f"    if ({name}(workspace{values}) != CNN_NORMAL) {{\n"
                    "        return CNN_DATA_EXCEPTION;\n    }")
            calls.append((call, 0))
        groups = _group_stages(calls)
    body = groups[0] + "\n\n" if groups[0] else ""
    if advance:
        functions.append(
            f"static int32_t {prefix}_advance_{mode}({prefix}_workspace_t *workspace{argument})\n"
            f"{{\n{body}    return CNN_NORMAL;\n}}")
        return "\n\n".join(functions)
    functions.append(f"static int32_t {prefix}_execute_{mode}({prefix}_workspace_t *workspace, float *logits)\n"
                     f"{{\n{body}"
                     "    /* 所有计算和数值检查通过后，才将工作区结果复制到调用方。 */\n"
                     f"    memcpy(logits, {result}, {prefix.upper()}_OUTPUT_ELEMENTS * sizeof(float));\n\n"
                     "    return CNN_NORMAL;\n}")
    return "\n\n".join(functions)


def _covered_nodes(plan, offsets, quantized):
    """Identify operations already emitted by their producer, including in-place joins."""
    skipped = {index for chain in plan.fused.values() for index in chain}
    if quantized:
        skipped.update(plan.encoded_tail)
        skipped.update(pair.reader for pair in plan.channel_pairs.values())
        skipped.update(tile.reader for tile in plan.channel_tiles.values())
        skipped.update(band.pool for band in plan.pool_bands.values())
        skipped.update(i for i, src in plan.fused_max_pools.items() if offsets[i] == offsets[src])
        for i, projection in plan.merged_sums.items():
            if offsets[i] != offsets[projection]:
                raise ConversionError("Fused residual must share its projection buffer")
            skipped.add(i)
    return skipped


def emit_execution(spec, prefix, offsets, names, quantized, plan, stream=None):
    """Lower scheduled nodes, attach guards, then split the code into bounded functions."""
    mode = plan.numeric.name if quantized else "fp32"
    body = []
    recurrent = []
    nodes = graph_stream.state_nodes(spec) if plan.state_only else spec.metadata["nodes"]
    # Target-only variants must not move helper boundaries on unrelated CPUs.
    # Count their portable alternatives before adding guards or annotations.
    alternatives = set()
    common = plan
    if quantized and plan.m7_transpose:
        extended = {i for i in plan.transpose_slots if math.prod(nodes[i]["shape"][2:]) > 256}
        alternatives = extended | set(plan.m7_feeds) | {i + 1 for i in plan.m7_feeds}
        common = replace(plan, m7_feeds={}, transpose_slots={
            i: slot for i, slot in plan.transpose_slots.items() if i not in extended
        })
    skipped = _covered_nodes(plan, offsets, quantized)
    if quantized:
        skipped.update(plan.packed_silu.values())
    # A byte negation may be in-place, but cannot join a floating scalar chain.
    excluded = skipped.union(plan.integer_units or plan.dynamic_units) if quantized else skipped
    scalar_chains = _scalar_chains(nodes, spec.metadata["output"], offsets, excluded, plan.peaks)
    skipped.update(i for chain in scalar_chains.values() for i in chain)
    for index, node in enumerate(nodes):
        if node["op"] in VIEWS or index in skipped:
            continue
        advance = plan.sequence_input and index == plan.input_consumer
        if index in scalar_chains:
            chain = scalar_chains[index]
            steps = [node, *(nodes[i] for i in chain)]
            src = _pointer(offsets[node["inputs"][0]])
            stages = [_scalar_stage(steps, src, _pointer(offsets[index]))]
            checked_op = nodes[chain[-1]]["op"]
        else:
            chain = plan.fused.get(index, ())
            stages = _stages(spec, index, node, offsets, names,
                             quantized and index not in plan.floating, plan,
                             prefix=prefix, streaming=advance and stream is not None)
            checked_op = node["op"]
        adjustment = 0
        if index in alternatives and index not in scalar_chains:
            basic = _stages(spec, index, node, offsets, names,
                            quantized and index not in plan.floating, common,
                            prefix=prefix, streaming=advance and stream is not None)
            if len(basic) == len(stages) == 1:
                adjustment = _stage_lines(basic[0]) - _stage_lines(stages[0])
        final = chain[-1] if chain else index
        if quantized and index in plan.packed_silu:
            final = plan.packed_silu[index]
        count = tensor_elements(node["shape"])
        if quantized and index in plan.pool_bands:
            final = plan.pool_bands[index].pool
            checked_op = nodes[final]["op"]
            count = tensor_elements(nodes[final]["shape"])
        pointer = _pointer(offsets[final])
        encoded = quantized and (index in plan.q28 or index in plan.encoded_pools
                                 or index in plan.packed_silu
                                 or index in plan.plane_outputs
                                 or index in plan.integer_units or index in plan.dynamic_units
                                 or (index in plan.silu_planes and plan.stage_observer is None
                                     and not plan.trace_inputs))
        if index in plan.resizes and plan.resizes[index].virtual:
            if stages[0]:
                body.append((indent(stages[0], "    "), 0))
            continue
        resize = plan.resize_convs.get(index)
        if resize and resize.strategy == "pointwise_first":
            address = graph_q28.codes(offsets[index]) if encoded else pointer
            stages.append(graph_resize.expand_stage(resize, node["shape"], address, encoded))
        if chain and index in plan.deferred and not encoded:
            stages[-1] += "\n\n" + _contiguous_post(nodes, chain, pointer, names)
        # Check overflowing arithmetic before it feeds a quantizer or activation.
        # Pointwise bounded activations and pure data movement preserve finiteness.
        gap = "\n\n" if stages[-1].endswith("}") else "\n"
        if quantized and final in plan.peaks:
            stages[-1] += (gap + f"if (graph_check_scale({pointer}, {count}u, workspace->code_scale)"
                           " != CNN_NORMAL) {\n    return CNN_DATA_EXCEPTION;\n}")
        elif checked_op in CHECK_FINITE and not encoded:
            stages[-1] += (gap + f"if ({prefix}_finite({pointer}, {count}u)"
                           " != CNN_NORMAL) {\n    return CNN_DATA_EXCEPTION;\n}")
        # The comment describes storage, including byte-preserving resize operations.
        byte_resize = quantized and index in plan.resizes and plan.resizes[index].integer
        description = stage_comment(nodes, index, final, offsets, plan, quantized=quantized,
                                    encoded=encoded or byte_resize)
        destination = recurrent if advance else body
        if plan.stage_observer is not None and not (quantized and index in plan.plane_outputs):
            # A compact pair exposes only the consumer's final activation.
            probe = plan.channel_pairs[index].reader if index in plan.channel_pairs else index
            before, after = plan.stage_observer(
                nodes, plan, offsets, probe, final, quantized, encoded or byte_resize)
            stages[0] = before + stages[0]
            stages[-1] += after
        folded = len(scalar_chains.get(index, ()))
        for part, stage in enumerate(stages, 1):
            label = description if part == 1 else f"/* 节点 {index}，第 {part}/{len(stages)} 段。 */"
            destination.append((indent(label + "\n" + stage, "    "), 3 * folded + adjustment))

    result = _pointer(offsets[spec.metadata["output"]])
    first = ""
    if recurrent:
        first = _execution_functions(prefix, mode, recurrent) + "\n\n"
    if plan.direct_input:
        param = "float input_step" if quantized else "const float *input"
        if quantized and plan.input_consumer in plan.dense_rows:
            param = "const graph_s16_input_t *reader"
        success = "" if quantized and plan.plane_outputs else "\n\n    return CNN_NORMAL;"
        first = (f"/* 首层从调用方输入或已编码的字节区读取，不占用浮点输入副本。 */\n"
                 f"static int32_t {prefix}_first_{mode}({prefix}_workspace_t *workspace, {param})\n"
                 "{\n" + body.pop(0)[0] + success + "\n}\n\n")
    return first + _execution_functions(prefix, mode, body, result)


def _exact_full_range(scale, zero):
    """Check the actual binary32 decoding, including possible half-code crossings."""
    if zero != 0:
        return False
    x = np.arange(256, dtype=np.int32)
    with np.errstate(over="ignore", under="ignore"):
        values = x.astype(np.float32) * np.float32(scale)
        step = values[-1] / np.float32(32767)
    if not np.isfinite(step) or step < np.float32(1e-12):
        return False
    return np.array_equal(np.rint(values / step), 128 * x + (x >> 1))


def _s16_entry(prefix, is_byte, input_scale, zero_point, plan):
    """Validate one input and share its scale across every dense row."""
    index = plan.input_consumer
    fixed = f"activation_step_{index}[0]"
    if is_byte:
        unit = float_literal(input_scale)
        fast = not plan.scales and _exact_full_range(input_scale, zero_point)
        shift = "peak == 255" if fast else "0"
        step = fixed if plan.scales else "fmaxf(limit / GRAPH_CODE_LIMIT, 1e-12f)"
        setup = f"""const int32_t peak = graph_byte_peak(input, input_elements, {zero_point});
const float limit = (float)peak * {unit};

if (!isfinite(limit)) {{
    return CNN_DATA_EXCEPTION;
}}

const graph_s16_input_t reader = {{
    NULL, input, {step}, {unit}, {zero_point}, {shift}
}};"""
    else:
        if plan.scales:
            declare = f"const float step = {fixed};"
            check = f"{prefix}_finite(input, input_elements)"
        else:
            declare = "float step;"
            check = "graph_check_scale(input, input_elements, &step)"
        setup = f"""{declare}

if ((uintptr_t)input % MODEL_FLOAT_ALIGNMENT != 0u || {check} != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}

const graph_s16_input_t reader = {{input, NULL, step, 0.0f, 0, 0}};"""
    arg = "&reader"
    if index not in plan.dense_rows:
        setup += "\n\ngraph_encode_s16(&reader, 0u, input_elements, workspace->codes);"
        arg = "reader.step"
    return setup + (f"\n\nif ({prefix}_first_int16(workspace, {arg}) != CNN_NORMAL) {{\n"
                    "    return CNN_DATA_EXCEPTION;\n}")


def _plane_entry(plan, is_byte, input_scale, zero_point):
    """Expose the same per-plane codes and scales to both public entries."""
    codes = plan.buffer(plan.input_consumer)
    check = ""
    if is_byte:
        encode = f"""const float step = graph_encode_bytes(input + offset, plane, codes + offset,
                                      {float_literal(input_scale)}, {zero_point});

if (step == 0.0f) {{
    return CNN_DATA_EXCEPTION;
}}"""
    else:
        check = """if ((uintptr_t)input % MODEL_FLOAT_ALIGNMENT != 0u) {
    return CNN_DATA_EXCEPTION;
}

"""
        encode = """float step;

if (graph_check_scale(input + offset, plane, &step) != CNN_NORMAL) {
    return CNN_DATA_EXCEPTION;
}

graph_encode_dynamic(input + offset, plane, codes + offset, step);"""
    return f"""{check}const size_t plane = input_elements / {plan.direct_planes}u;
int8_t *const codes = {codes};

for (size_t c = 0; c < {plan.direct_planes}u; ++c) {{
    const size_t offset = c * plane;

{indent(encode, "    ")}

    workspace->channel_steps[c] = step;
}}"""


def emit_entry(prefix, suffix, mode, input_offset, input_scale, zero_point, plan, stream=None):
    is_byte = suffix == "run_int8"
    input_type = "uint8_t" if is_byte else "float"
    dst = _pointer(input_offset)
    if plan.direct_planes:
        prepare = _plane_entry(plan, is_byte, input_scale, zero_point)
    elif (plan.direct_input and mode == "int16" and
            (plan.input_consumer in plan.dense_rows or (is_byte and not plan.scales))):
        prepare = _s16_entry(prefix, is_byte, input_scale, zero_point, plan)
    elif plan.direct_input:
        codes = plan.buffer(plan.input_consumer)
        if mode != "fp32" and is_byte and plan.integer_units:
            prepare = f"""/* 入口字节直接查表。保留的 -128 表示解码超出浮点范围。 */
const float step = activation_step_{plan.input_consumer}[0];

for (size_t i = 0; i < input_elements; i++) {{
    const int8_t code = q28_input_codes[input[i]];

    if (code == INT8_MIN) {{
        return CNN_DATA_EXCEPTION;
    }}

    {codes}[i] = code;
}}"""
        elif mode != "fp32" and plan.scales:
            value = (f"((float)input[i] - {float_literal(zero_point)}) * {float_literal(input_scale)}"
                     if is_byte else "input[i]")
            prepare = ("" if is_byte else
                       "if ((uintptr_t)input % MODEL_FLOAT_ALIGNMENT != 0u) {\n"
                       "    return CNN_DATA_EXCEPTION;\n}\n\n")
            prepare += f"""/* 使用离线步长，校验和编码合并为一次遍历。 */
const float step = activation_step_{plan.input_consumer}[0];

for (size_t i = 0; i < input_elements; i++) {{
    const float value = {value};

    if (!isfinite(value)) {{
        return CNN_DATA_EXCEPTION;
    }}

    {codes}[i] = graph_symmetric_code(value, step);
}}"""
        elif is_byte:
            prepare = (f"const float step = graph_encode_bytes(input, input_elements, {codes}, "
                       f"{float_literal(input_scale)}, {zero_point});\n\n"
                       "if (step == 0.0f) {\n    return CNN_DATA_EXCEPTION;\n}")
        elif mode != "fp32":
            first = plan.channel_pairs.get(plan.input_consumer)
            encode = "graph_front_encode" if first and first.stride_two else "graph_encode"
            prepare = ("float step;\n\n"
                       "if ((uintptr_t)input % MODEL_FLOAT_ALIGNMENT != 0u\n"
                       "    || graph_check_scale(input, input_elements, &step) != CNN_NORMAL) {\n"
                       "    return CNN_DATA_EXCEPTION;\n}\n\n"
                       f"{encode}(input, input_elements, {codes}, step);")
        else:
            prepare = (f"if ({prefix}_finite(input, input_elements) != CNN_NORMAL) {{\n"
                       "    return CNN_DATA_EXCEPTION;\n}")
        source = "step" if mode != "fp32" else "input"
        prepare += (f"\n\nif ({prefix}_first_{mode}(workspace, {source}) != CNN_NORMAL) {{\n"
                    "    return CNN_DATA_EXCEPTION;\n}")
    elif plan.sequence_input:
        prepare = graph_stream.chunk_init(prefix, is_byte, input_scale, zero_point,
                                          streaming=False)
    elif is_byte:
        prepare = f"""for (size_t i = 0; i < input_elements; i++) {{
    {dst}[i] = ((float)input[i] - {float_literal(zero_point)}) * {float_literal(input_scale)};
}}

if ({prefix}_finite({dst}, input_elements) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}"""
    else:
        prepare = f"""if ({prefix}_finite(input, input_elements) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}

memcpy({dst}, input, input_elements * sizeof(float));"""
    if stream is not None:
        prepare += f"""

/* 单次推理不继承先前的循环状态。 */
graph_clear_state(workspace->arena + {stream.state_offset}u, {stream.state_elements}u);"""
    if plan.sequence_input:
        prepare += f"""

if ({prefix}_advance_{mode}(workspace, &chunk) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}"""
        ingress = "按时间顺序更新循环状态，再执行输出分支。"
    elif plan.direct_planes:
        ingress = "逐通道检查并编码输入。首层直接使用各通道的步长，无需浮点副本。"
    elif plan.direct_input:
        ingress = "首层直接读取输入或其编码，后续层复用工作区。"
    else:
        ingress = "将输入放入计划指定的工作区，再执行计算图。"
    return f"""
{entry_signature(prefix, suffix, input_type)}
{{
    if (input_elements != {prefix.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}

    const int32_t status = {prefix}_check(input, input_elements * sizeof(*input), logits, logits_capacity, workspace);

    if (status != CNN_NORMAL) {{
        return status;
    }}

    /* {ingress} */
{indent(prepare, "    ")}

    return {prefix}_execute_{mode}(workspace, logits);
}}
"""
