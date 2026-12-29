"""Assemble standalone C packages from an already resolved operator graph."""

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from library_sources import (
    ARM_TARGETS,
    RISCV_TARGETS,
    arm_preamble,
    bundled_build_notes,
    riscv_preamble,
    target_metadata,
)

from . import (
    graph_bounds,
    graph_groups,
    graph_integer,
    graph_pipeline,
    graph_q28,
    graph_resize,
    graph_stream,
)
from .c_graph import (
    _write_c_array,
    default_entry,
    emit_common,
    emit_header,
    entry_signature,
    source_intro,
)
from .c_layout import render_c
from .deployment import DeploymentPlan
from .graph_execution import emit_entry, emit_execution
from .graph_kernels import (
    config_decl,
    has_neon_pair_work,
    kernel_source,
    pointwise_work,
)
from .graph_ops import ADAPTIVE, AFFINE, POOL, needs_step
from .graph_specialization import (
    a64_input_reuse,
    arm_paths,
    m7_output_panels,
    schedule_feeds,
    schedule_pairs,
    specialize,
)
from .model_types import GRAPH_INT8_POINTWISE, ConversionError, depthwise_indices
from .quantization import quantize_rows
from .recurrent_schedule import FIXED_GATE_PREAMBLE


def _runtime_info(target):
    runtime = {"target": target, "sources": [], "hashes": {},
               "implementation": "scalar C kernels embedded in model.c",
               "required_compile_flags": ["-ffp-contract=off", "-fno-fast-math"],
               "required_fp_environment": "binary32_nearest_even_gradual_underflow"}
    runtime.update(target_metadata(target))
    if target == "auto":
        runtime["implementation"] = "C kernels with optional Arm DSP/NEON, RVV or Nuclei RV32 DSP"
    elif target in ARM_TARGETS:
        runtime["implementation"] = f"Arm C kernels, target backend {runtime['arm_backend']}"
    elif target in RISCV_TARGETS:
        runtime["implementation"] = f"RISC-V C kernels, target backend {runtime['riscv_backend']}"
    return runtime


def _example(prefix):
    return f"""/* 推理示例。请按模型清单规定的顺序连续存放输入张量，替换这里的全零输入。 */

#include "model.h"

#include <stdio.h>

static {prefix}_workspace_t workspace;
static float input[{prefix.upper()}_INPUT_ELEMENTS];
static float output[{prefix.upper()}_OUTPUT_ELEMENTS];

int main(void)
{{
    int32_t status = {prefix}_init(&workspace, sizeof(workspace));

    if (status == 0) {{
        status = {prefix}_run(input, {prefix.upper()}_INPUT_ELEMENTS, output,
                              {prefix.upper()}_OUTPUT_ELEMENTS, &workspace);
    }}

    if (status != 0) {{
        fprintf(stderr, "inference failed (%ld)\\n", (long)status);
        return 1;
    }}

    for (size_t i = 0; i < {prefix.upper()}_OUTPUT_ELEMENTS; i++) {{
        printf("%.9g%c", (double)output[i],
               i + 1u == {prefix.upper()}_OUTPUT_ELEMENTS
                   ? '\\n' : ' ');
    }}

    return 0;
}}
"""


def _execution_sections(deployment, plan, names, wide_rescale, parameters):
    """Render the calibrated plan, keeping mode-specific kernels and entries together."""
    spec, options, layout = deployment.spec, deployment.options, deployment.layout
    prefix, precision = options.prefix, options.precision
    nodes, offsets = spec.metadata["nodes"], layout.offsets
    pairs = {row["index"] for row in graph_q28.dense_layers(spec, plan) if row["m7_pair"]}
    configurations = [
        config_decl(spec, i, node, plan, i in pairs, parameters.panels)
        for i, node in enumerate(nodes)
        if node["op"] in AFFINE | POOL | ADAPTIVE
        and not (precision == "int8" and (i in plan.integer_units or i in plan.dynamic_units)
                 and (node["op"] in graph_integer.MEAN or i in plan.fused_max_pools))
    ]
    kernels = [
        "/* 图内核。生成器在 graph_kernels.py 中按执行计划选择实现。 */",
        kernel_source(spec, precision, wide_rescale, plan, options.runtime_target,
                      goal=options.optimize, dense_panels=bool(parameters.panels),
                      stack_limit=options.device.stack_bytes if options.device else None,
                      partitions=graph_groups.emit(parameters.reduction, names)),
    ]
    source = []
    if configurations:
        source.extend(["/* 算子配置。描述符下标对应图中的节点编号。 */", *configurations])
    source.extend(["/* 工作区初始化与边界检查。 */", emit_common(prefix)])
    modes = ("fp32", "int8") if precision == "both" else (precision,)
    continuation = layout.continuation
    entries = []
    for mode in modes:
        use_codes = mode != "fp32"
        source.append(f"/* {mode.upper()} 执行顺序。按节点编号查找计算与存储位置。 */")
        source.append(emit_execution(spec, prefix, offsets, names, use_codes, plan, continuation))
        for suffix in (("run_int8", "run_quantized") if use_codes else ("run_fp32",)):
            source.append(emit_entry(prefix, suffix, mode, offsets[-1], options.input_scale,
                                     options.input_zero_point, plan, continuation))
            entries.append((suffix, mode, "uint8_t" if suffix == "run_int8" else "float"))
    stream_api = ""
    if continuation is not None:
        stream_api = graph_stream.header(continuation, prefix, entries)
        source.append("/* 流式入口。跨调用保留状态，单次推理入口从零状态开始。 */")
        source.append(graph_stream.source(continuation, prefix, entries, options.input_scale,
                                          options.input_zero_point))
    delegate = default_entry(precision)
    source.append(f"""
/* 默认入口。与 model.h 中声明的推理路径一致。 */
{entry_signature(prefix, "run")}
{{
    return {prefix}_{delegate}(input, input_elements, logits, logits_capacity, workspace);
}}
""")
    return kernels, source, stream_api


def _parameter_notes(nodes):
    """Identify shared arrays by first use. Never emit checkpoint keys into C comments."""
    roles = {"weight": "权重", "bias": "偏置", "scale": "缩放系数", "offset": "平移量",
             "weight_ih": "输入权重", "weight_hh": "反馈权重",
             "bias_ih": "输入偏置", "bias_hh": "反馈偏置"}
    notes = {}
    for index, node in enumerate(nodes):
        for role, key in node.get("params", {}).items():
            label = roles.get(role.partition("_l")[0], "参数")
            notes.setdefault(key, f"节点 {index} 的{label}")
    return notes


def _write_preamble(stream, options, plan):
    """Emit target checks before the first constant or platform-specific kernel."""
    target = options.runtime_target
    stream.write(source_intro(options.prefix, options.precision, graph=True))
    stream.write('\n#include "model.h"\n\n#include <float.h>\n#include <math.h>\n#include <string.h>\n\n'
                 '/* 位级编码依赖 binary32。负数组长度使不兼容的目标在编译时失败。 */\n'
                 'typedef char graph_requires_binary32_t[\n'
                 '    sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24\n'
                 '    && FLT_MAX_EXP == 128 ? 1 : -1];\n\n'
                 'enum { CNN_NORMAL = 0, CNN_DATA_EXCEPTION = 3, CNN_POINTER_NULL = 8 };\n\n')
    if plan.gate_owner is not None:
        stream.write(FIXED_GATE_PREAMBLE)
    if target in ARM_TARGETS:
        stream.write(arm_preamble(target, graph=True) + "\n")
    if target in RISCV_TARGETS:
        stream.write(riscv_preamble(target) + "\n")
    stream.write("/* 模型常量。参数按首次引用的节点标注，形状按导出前的张量排列。 */\n\n")
    if graph_q28.gate_nodes(plan):
        _write_c_array(stream, "graph_gate_tail", graph_q28.gate_table())


@dataclass(frozen=True)
class _ParameterSummary:
    errors: dict
    row_scales: dict
    dot_limit: int
    has_affine: bool
    panels: dict
    bounds: dict
    head_offsets: np.ndarray | None
    reduction: graph_groups.Reduction | None


def _dense_candidates(nodes, options, plan):
    """Only linear consumers may share a reordered matrix. Exclude other encoding contracts."""
    arm = ARM_TARGETS.get(options.runtime_target)
    if (options.precision != "int8" or options.optimize == "flash" or not plan.scales
            or plan.recurrent or plan.unsigned_head is not None
            or (options.runtime_target != "auto"
                and not (arm and arm.architecture == "__aarch64__" and arm.backend == "neon"))):
        return set()
    eligible, excluded = set(), set()
    for node in nodes:
        for role, key in node.get("params", {}).items():
            if node["op"] == "linear" and role == "weight":
                eligible.add(key)
            else:
                excluded.add(key)
    return eligible - excluded


def _pack_dense8(codes):
    """Group eight output rows by 16 input columns. Tail rows keep their exact offsets."""
    rows, width = codes.shape
    end = rows - rows % 8
    tiles = codes[:end].reshape(-1, 8, width // 16, 16)
    packed = np.empty_like(codes, order="C")
    packed[:end].reshape(-1, width // 16, 8, 16)[:] = tiles.transpose(0, 2, 1, 3)
    packed[end:] = codes[end:]
    return packed


def _write_dense_panels(stream, panels, names):
    """Use the very same capability switch as the kernel. Only one copy reaches the ELF."""
    for key, codes in panels.items():
        name = names[key] + "_q"
        stream.write("/* 每八行按 16 列交错，余行保持原序。编译目标只保留一种布局。 */\n")
        stream.write("#if defined(GRAPH_NEON_PANEL8)\n")
        _write_c_array(stream, name, _pack_dense8(codes))
        stream.write("#else\n")
        _write_c_array(stream, name, codes)
        stream.write("#endif\n\n")


def _write_parameters(stream, deployment, plan, names, *, projection, row_methods, rounding):
    """Stream ordinary weights and defer panel candidates until backend macros are defined."""
    spec, options = deployment.spec, deployment.options
    nodes = spec.metadata["nodes"]
    floating, quantized, needed_scales = deployment.layout.kinds
    sum_limits = {}
    front = plan.channel_pairs.get(0)
    narrow_key = (nodes[front.reader]["params"]["weight"]
                  if front and front.depth_slot and front.depth_bits < 19 else None)
    peak_weights = {nodes[i]["params"]["weight"] for i in plan.peak_replay}
    for index, bound in plan.compact_sums.items():
        key = nodes[index]["params"]["weight"]
        sum_limits[key] = min(bound, sum_limits.get(key, bound))
    errors = {}
    fixed_weights = {nodes[i]["params"]["weight"] for i in plan.q28} if plan.scales else set()
    affine_weights = {
        nodes[i]["params"]["weight"] for i, edge in plan.q28.items()
        if plan.scales or edge.activation not in graph_q28.SMOOTH_GATES
    }
    dot_limit = 0
    # Prove the bound on the final codes, including any data-aware rounding.
    # A manual or future encoder that emits -128 must keep the INT32 kernel.
    has_pointwise_weights = False
    pair_safe = True
    row_scales = {}
    candidates = _dense_candidates(nodes, options, plan)
    # A constrained build keeps the original code and constant budget. Only
    # static, non-recurrent INT8 graphs have been measured on the A64 target.
    arm = ARM_TARGETS.get(options.runtime_target)
    work = {}
    if (options.precision == "int8" and plan.scales and not plan.recurrent
            and options.optimize not in ("flash", "manual") and not options.flash_budget_bytes
            and (options.runtime_target == "auto"
                 or (arm and arm.architecture == "__aarch64__" and arm.backend == "neon"))):
        work = pointwise_work(spec, plan)
    pointwise = {}
    reduction = None
    panels = {}
    bounds = {}
    offsets = None
    head_key = None
    grids: dict[str, list[int]] = {}
    for reader in plan.relu_grids:
        grids.setdefault(nodes[reader]["params"]["weight"], []).append(reader)
    if plan.unsigned_head is not None:
        head = plan.q28[plan.unsigned_head].consumer
        head_key = nodes[head]["params"]["weight"]
    affine_keys = {node["params"]["weight"] for node in nodes if node["op"] in AFFINE}
    notes = _parameter_notes(nodes)
    for key, array in spec.arrays.items():
        if not np.all(np.isfinite(array)) or array.dtype != np.float32:
            raise ConversionError(f"Expected finite FP32 parameter tensor: {key}")
        if (key in floating or key in quantized) and key in notes:
            shape = " x ".join(map(str, array.shape)) or "标量"
            stream.write(f"/* {notes[key]}，{shape}。 */\n")
        if key in floating:
            _write_c_array(stream, names[key], array)
        if key in quantized:
            fitted = projection is not None and key in projection.matrices
            method = row_methods[key] if row_methods else options.weight_scaling
            try:
                codes, scales, _, errors[key] = quantize_rows(
                    array, "maxabs" if fitted else method,
                    options.mse_min_ratio, options.mse_steps, numeric=plan.numeric)
            except ValueError as error:
                raise ConversionError(str(error)) from error
            if fitted:
                projection.apply(key, array, codes, scales, errors[key])
                errors[key]["scale_selection"] = method
            elif rounding is not None:
                rounding.apply(key, array, codes, scales, plan.scales, errors[key])
            # Always prove the final codes, after any calibration or reconstruction.
            if (key == narrow_key and front is not None
                    and graph_bounds.depth_record_bits(codes) > front.depth_bits):
                raise ConversionError(f"Depthwise weights exceed record width: {key}")
            if key in peak_weights:
                _write_c_array(stream, names[key] + "_limits", graph_bounds.depthwise_endpoints(codes))
            if key in sum_limits and graph_q28.retained_bound(codes) > sum_limits[key]:
                raise ConversionError(f"Final INT8 weights exceed retained sum proof: {key}")
            if codes.dtype == np.int8 and key in affine_keys:
                proof, correction = graph_bounds.prove(codes, unsigned=key == head_key or key in grids)
                bounds[key] = proof
                for reader in grids.get(key, ()):
                    if correction is None or correction.size != nodes[reader]["shape"][1]:
                        raise ConversionError("Invalid pointwise activation correction")
                    _write_c_array(stream, f"graph_relu_offset_{reader}", correction)
                if key == head_key and plan.head_offset_bytes:
                    offsets = correction
                if codes.ndim in (3, 4) and math.prod(codes.shape[2:]) == 1:
                    has_pointwise_weights = True
                    pair_safe &= proof.pair_safe
                    if key in work:
                        pointwise[key] = codes
                if key in affine_weights:
                    dot_limit = max(dot_limit, proof.signed_abs)
            elif key in affine_weights:
                dot_limit = max(dot_limit, graph_integer.dot_bound(codes))
            if key in plan.indexed_cols:
                from . import graph_indexed
                packed, indices = graph_indexed.encode(codes, plan.indexed_cols[key])
                _write_c_array(stream, names[key] + "_q", packed)
                _write_c_array(stream, names[key] + "_indices", indices)
            elif key in plan.sparse_fc:
                from . import graph_sparse
                stream_codes = graph_sparse.encode(codes)
                if stream_codes.size != plan.sparse_fc[key]:
                    raise ConversionError(f"Weight encoding changed after planning: {key}")
                _write_c_array(stream, names[key] + "_q", stream_codes)
            elif (key in candidates and codes.dtype == np.int8 and codes.ndim == 2
                    and codes.shape[0] >= 8 and codes.shape[1] >= 64
                    and codes.shape[1] % 16 == 0 and bounds[key].pair_safe):
                panels[key] = codes
            else:
                _write_c_array(stream, names[key] + "_q", codes)
            if key in needed_scales:
                _write_c_array(stream, names[key] + "_scale", scales)
            if key in fixed_weights:
                row_scales[key] = scales
    if has_pointwise_weights and pair_safe and has_neon_pair_work(spec, plan):
        stream.write("#define GRAPH_NEON_PAIR_SAFE 1\n")
        reduction = graph_groups.select(pointwise, work)
    if bounds and not plan.recurrent and all(item.pair_safe for item in bounds.values()):
        stream.write("#define GRAPH_DOT_PAIR_SAFE 1\n")
    if plan.head_offset_bytes:
        if offsets is None or offsets.nbytes != plan.head_offset_bytes:
            raise ConversionError("Readout correction does not match the deployment plan")
        stream.write("#define GRAPH_HEAD_PRECOMPUTED 1\n")
    return _ParameterSummary(errors, row_scales, dot_limit, bool(affine_weights), panels,
                             bounds, offsets, reduction)


def _record_activation_policy(manifest, spec, plan, calibration, bits):
    """Describe the kernels actually selected, including exceptions to the package precision."""
    nodes = spec.metadata["nodes"]
    ops = {node["op"] for node in nodes}
    precision = manifest["precision"]
    activation_policy = manifest["activation_policy"]
    promoted = plan.recurrent.get("int16_activations", ())
    if precision != "fp32" and ops & GRAPH_INT8_POINTWISE:
        manifest["activation_quantization"] = (
            "Conv/Linear inputs and recurrent products use dynamic INT8. Abs/SiLU quantize each input "
            "tensor symmetrically (zero point 0, scale=max(max(abs(x))/127,1e-12)), compute signed "
            "INT8 output codes at the same scale, then decode to the FP32 graph arena. "
            "Recurrent states use FP32.")
    if plan.per_channel:
        manifest["depthwise_per_channel_nodes"] = [nodes[i]["name"] for i in sorted(plan.per_channel)]
        manifest["activation_quantization"] += (
            " For depthwise_per_channel_nodes, each input plane has its own dynamic scale "
            "max(max(abs(x_channel))/127,1e-12), int8 [-127,127], nearest even rounding.")
    if calibration is not None:
        manifest["activation_calibration"] = calibration
        manifest["activation_quantization"] = (
            "Static signed INT8 input steps for quantized Conv, Linear, Abs and SiLU. "
            "Listed per-channel depthwise nodes use one input step per channel. "
            "Out-of-range activations saturate. Bias and inter-operator tensors remain FP32.")
    if precision == "int16":
        manifest["activation_quantization"] = (
            f"{activation_policy.capitalize()} INT16 inputs to quantized Conv/Linear. "
            "Depthwise planes use separate steps when listed. RNN/GRU/LSTM inputs and hidden "
            "projections use per-step dynamic INT16. Codes in [-32767,32767] round to nearest "
            "even and saturate. Products accumulate in int64. Bias, state and "
            "inter-operator tensors use FP32.")
    if precision != "fp32":
        manifest["quantized_projection"] = {
            "weight_bits": plan.numeric.bits, "input_bits": plan.numeric.bits,
            "accumulator_bits": plan.numeric.accumulator_bits,
            "rescale": "q28_on_selected_edges" if plan.q28 else "fp32",
        }
    if plan.floating:
        manifest["fp32_depthwise_nodes"] = [nodes[i]["name"] for i in sorted(plan.floating)]
        manifest["activation_quantization"] += (
            " Depthwise convolutions listed in fp32_depthwise_nodes use FP32 inputs and weights.")
    if plan.q28:
        manifest["activation_quantization"] = (
            f"{activation_policy.capitalize()} signed INT8. See q28.paths for integer edges, "
            "q28.lookup_storage_bytes for physical table sizes, and q28.fused_residuals "
            "for projections with one rounding after addition. Final scores and unsupported "
            "boundaries use FP32.")
        if plan.scales:
            manifest["activation_quantization"] += (
                f" Static projection and merged residual coefficients use {bits} fractional bits."
                " Other integer stages keep their own scales.")
        if not plan.scales:
            manifest["activation_quantization"] += (
                " Dynamic affine channels select a safe shift before encoding."
                " See q28.dynamic_affine and q28.dynamic_buffers.")
            if graph_q28.gate_nodes(plan):
                manifest["activation_quantization"] += (
                    " Small Tanh uses linear rescaling and small Sigmoid uses an integer"
                    " ratio relative to the peak. Scale preparation and exceptional"
                    " coefficients can still use floating point.")
    if plan.unsigned_head is not None:
        manifest["activation_quantization"] += (
            " The private ReLU feeding Linear uses 0..255 with a dynamic step "
            "max(peak/255, 1e-12), stored as signed bytes with zero at -128.")
    if precision != "fp32" and depthwise_indices(spec) and not plan.floating:
        mode = "per_channel" if plan.per_channel else "per_tensor"
        manifest["depthwise_activation"] = mode
        if plan.per_channel:
            manifest["activation_quantization"] += (
                " Depthwise inputs use independent channel scales."
                " Dynamic integer channel_links pass codes and steps directly.")
        else:
            manifest["activation_quantization"] += (
                " Depthwise inputs share one scale. Verify accuracy against per-channel"
                " and FP32 before deployment.")
    if plan.wide_activations:
        manifest["activation_quantization"] += (
            " Standalone SiLU nodes listed in graph_optimizations.int16_activation_nodes "
            "use dynamic INT16 input codes (nearest even, +/-32767, minimum step 1e-12), "
            "a shared interpolated Q15 sigmoid tail and INT16 output codes at that step. "
            "The graph interface stays FP32. Weights remain INT8.")
    if promoted:
        manifest["quantized_projection"].update(
            mixed_input_bits=16,
            int16_activations=sorted(promoted), int16_peak_code=32767)
        manifest["activation_quantization"] += (
            " Exceptions in recurrent.int16_activations use dynamic INT16 inputs, INT8 weights "
            "and INT32 dot products. Stored hidden and cell states stay FP32.")
    if plan.gate_owner is not None:
        manifest["activation_quantization"] += (
            " Quantized recurrent layers use shared integer lookup for tanh and sigmoid."
            " Projection sums are combined in FP32. Hidden and cell states stay FP32.")
    if precision == "fp32":
        for field in ("weight_quantization", "activation_quantization", "input_quantization"):
            manifest[field] = None


def _write_usage(output, manifest, plan, matching_report, projection):
    """Keep the deployment instructions next to the example that exercises the API."""
    prefix, precision = manifest["prefix"], manifest["precision"]
    nodes = manifest["nodes"]
    dimensions = manifest["dimensions"]
    (output / "example.c").write_text(render_c(_example(prefix)), encoding="utf-8")
    rnn_note = ""
    if any(node["op"] == "rnn" and node["attrs"]["nonlinearity"] == "tanh" for node in nodes):
        rnn_note = ("The tanh RNN uses the target libm by default. For cross-platform replay, compile model.c "
                    "on host and device with -DAI_MODEL_PORTABLE_RNN_TANH=1, IEEE binary32 round-to-nearest, "
                    "-fno-fast-math and -ffp-contract=off. This selects a fixed float approximation for the "
                    "RNN hidden update. Validate its scores on your own inputs.\n")
    if plan.gate_owner is not None:
        rnn_note = ("Integer gate lookup with quadratic interpolation is enabled. "
                    "Use -ffp-contract=off -fno-fast-math and validate long streams.\n"
                    + (rnn_note if precision == "both" else ""))
    if matching_report is not None:
        if matching_report.get("stream"):
            rnn_note += ("Weights were matched on ordered streams. Preserve recording "
                         "boundaries and validate on independent sequences.\n")
            if projection is not None:
                rnn_note += (f"INT8 hidden vectors use a dynamic scale with peak code {projection.limit}. "
                             "The FP32 state format is unchanged.\n")
        else:
            rnn_note += ("Weight matching used independent inputs with zero initial state. "
                         "Validate accuracy on separate data. Continuous streams require separate testing.\n")
    if plan.recurrent.get("int16_activations"):
        rnn_note += ("Selected matrices use INT16 activations with INT8 weights. "
                     "See recurrent.int16_activations in manifest.json.\n")
    port_note = ""
    if "ports" in manifest:
        port_note = ("Pack named tensors in manifest.ports order. Offsets in model.h count elements.\n"
                     "Read each output separately. Use float input if the ports need different scales.\n")
    (output / "README.txt").write_text(
        f"Input tensor {dimensions['input_shape']}; output tensor {dimensions['output_shape']}.\n"
        f"Compile model.c and include model.h. The fixed graph needs no heap or external inference library.\n"
        f"Provide one static {prefix}_workspace_t per concurrent caller and call {prefix}_init once.\n"
        f"{prefix}_run accepts contiguous finite floats. The 'both' package defaults to FP32.\n"
        "INT8 and INT16 packages accept float tensors through _run_quantized, including negative values.\n"
        "Only _run_int8 interprets input as uint8 codes using manifest input_quantization.\n"
        f"{manifest['activation_quantization'] or 'All graph stages use FP32.'}\n"
        "Output is committed only after successful inference. Single-call entry points start from zero state.\n\n"
        + port_note + rnn_note + bundled_build_notes(manifest["bundled_runtime"]) + "\n", encoding="utf-8")


def _panel_schedule(spec, plan, indices: tuple[int, ...], max_rows: int) -> dict:
    """Predict eligible group counts without iterating over individual output channels."""
    groups = {}
    for index in indices:
        if index in plan.compact_sums:
            continue
        layer = graph_q28.projection(spec, plan, index)
        retained = layer.channels - plan.recompute.get(index, 0)
        remaining = retained
        counts = {}
        for width in range(max_rows, 1, -1):
            # The last group starts with at least 4b - 3 or b retained rows left.
            minimum = 4 * width - 3 if layer.independent else width
            if remaining >= minimum:
                count = 1 + (remaining - minimum) // width
                counts[str(width)] = count
                remaining -= count * width
        if remaining:
            counts["1"] = remaining
        if counts:
            groups[spec.metadata["nodes"][index]["name"]] = counts
    return groups


def _dynamic_neon_metadata(spec, plan):
    """Distinguish temporary NEON panels from the target-independent arena plan."""
    metadata = {
        "candidates": plan.dynamic_neon,
        "control": "NN_GRAPH_SPECIALIZE",
        "scope": "AArch64 NEON, little endian, speed build, subject to runtime checks",
    }
    panels = {}
    for index in plan.dynamic_neon.get("quad", ()):
        if plan.recompute.get(index) or index in plan.compact_sums:
            continue
        layer = graph_q28.projection(spec, plan, index)
        if layer.independent:
            # Four INT32 planes temporarily share the unwritten INT8 suffix.
            # Whole-layer scaling already accounts for every plane in the plan.
            name = spec.metadata["nodes"][index]["name"]
            panels[name] = 4 * layer.plane * layer.sum_bytes
    if panels:
        metadata["quad_panel_bytes"] = panels
    if plan.dynamic_neon.get("quad"):
        metadata["input_reuse"] = a64_input_reuse(spec, plan)
    return metadata


def emit_graph(deployment: DeploymentPlan, output_dir, *, checkpoint_sha256=None,
               calibration_data=None, calibration_samples=256, row_methods=None,
               matching_report=None, projection=None) -> dict:
    """Render the selected layout without searching again or modifying the preview."""
    spec, o, layout = deployment.spec, deployment.options, deployment.layout
    prefix, precision, target = o.prefix, o.precision, o.runtime_target
    input_scale, input_zero_point = o.input_scale, o.input_zero_point
    weight_scaling, mse_min_ratio, mse_steps = o.weight_scaling, o.mse_min_ratio, o.mse_steps
    activation_policy = o.activation_policy
    plan = layout.plan
    promoted = set(plan.recurrent.get("int16_activations", ()))
    if projection is not None and plan.recurrent:
        plan = replace(plan, recurrent={**plan.recurrent, "hidden_code_limit": projection.limit})
    calibration, output_peaks, rounding = None, None, None
    if activation_policy == "static":
        from .graph_calibration import calibrate_graph
        output_peaks = graph_integer.observed_outputs(plan)
        lookup_inputs = {u.lookup: [] for u in plan.integer_units.values()
                         if u.lookup is not None}
        steps, calibration, rounding = calibrate_graph(
            spec, plan.scales, calibration_data, calibration_samples,
            np.float32(input_scale), input_zero_point, output_peaks, lookup_inputs,
            numeric=plan.numeric, reconstruct=o.calibration_method == "reconstruct",
            lp3=o.calibration_method == "lp3",
        )
        plan = replace(plan, scales=steps, peaks={})
    elif calibration_data is not None:
        raise ConversionError("Calibration data requires static activation quantization")
    _, quantized, _ = layout.kinds
    members = layout.members
    locations, memory = layout.locations, layout.memory
    if projection is not None and plan.recurrent:
        locations = {**locations, "recurrent": plan.recurrent}
    nodes = spec.metadata["nodes"]
    names = {key: f"graph_param_{i}" for i, key in enumerate(spec.arrays)}
    # A projection fit can grow a MaxAbs scale by at most 8%. The factor of
    # two below covers that and the float32 rounding boundary.
    # Ordinary models compile out the exceptional rescale path altogether.
    activation_limit = 32767 if promoted else plan.numeric.limit
    if plan.unsigned_head is not None or plan.relu_grids:
        activation_limit = max(activation_limit, 255)
    wide_rescale = any(
        max(float(a.max()), -float(a.min())) * (2 * activation_limit * math.prod(a.shape[1:])) > float(np.finfo(np.float32).max)
        for a in (spec.arrays[key] for key in quantized)
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    saved_bytes = 0
    with (output / "model.c").open("w", encoding="utf-8") as stream:
        _write_preamble(stream, o, plan)
        if plan.relu_grids:
            stream.write("#define GRAPH_RELU_GRID 1\n")
        parameters = _write_parameters(stream, deployment, plan, names, projection=projection,
                                       row_methods=row_methods, rounding=rounding)
        # Choose the fractional precision from the actual integer weights after fitting.
        preferred = graph_integer.preferred_shift(parameters.dot_limit)
        bits = o.fraction_bits if o.fraction_bits is not None else preferred
        if plan.scales and plan.q28:
            if plan.direct_input:
                step = plan.scales[plan.input_consumer][0]
                table = graph_integer.encode_bytes(input_scale, input_zero_point, step)
                _write_c_array(stream, "q28_input_codes", table)
            # Strips and channel slices take direct row pointers. Leave their layout intact.
            # The scalar reader reconstructs a wide value from two 32-bit words.
            # Leave tiny graphs and target-specific schedules on their usual layouts.
            row_count = sum(spec.arrays[nodes[i]["params"]["weight"]].shape[0] for i in plan.q28)
            min_rows = 32 if o.runtime_target == "portable" else 1024
            compact = row_count >= min_rows and not plan.channel_tiles and not plan.static_strips
            widths = {}
            for name, array in graph_integer.constants(spec, plan, parameters.row_scales, calibration,
                                                        output_peaks, lookup_inputs,
                                                        graph_q28.static_rows,
                                                        adaptive=o.adaptive_q28,
                                                        fraction_bits=o.fraction_bits,
                                                        preferred=preferred):
                if compact and name.startswith("q28_rows_"):
                    original = array.nbytes
                    index = int(name.removeprefix("q28_rows_"))
                    array, widths[index] = graph_integer.compact_coefficients(array)
                    saved_bytes += original - array.nbytes
                _write_c_array(stream, name, array)
            if saved_bytes:
                plan = replace(plan, coefficient_bits=widths)
                stream.write("#define GRAPH_COMPACT_ROWS 1\n")
                if (64, 32) in widths.values():
                    stream.write("#define GRAPH_WIDE_GAIN_ONLY 1\n")
            bounds = calibration["affine_bounds"]
            stream.write(f"#define GRAPH_GAIN_INT32 {int(bounds['gain_int32'])}\n")
            stream.write(f"#define GRAPH_ROUND_INT32 {int(bounds['rounded_int32'])}\n\n")
        if plan.q28:
            if plan.scales:
                bits = calibration.get("affine_fraction_bits", 28)
            if not plan.scales:
                stream.write(f"#define GRAPH_NORMALIZE_ROWS {int(o.adaptive_q28)}\n")
                stream.write(f"#define GRAPH_MANUAL_SHIFT {int(o.fraction_bits is not None)}\n")
            stream.write(f"enum {{ GRAPH_AFFINE_BITS = {bits} }};\n\n")
        for index, steps in plan.scales.items():
            if needs_step(plan, index):
                _write_c_array(stream, f"activation_step_{index}", steps)
        graph_resize.write_tables(stream, nodes, plan, _write_c_array)
        plan = specialize(spec, plan, o)
        if precision == "int8" and plan.stage_observer is None and not plan.trace_inputs:
            pairs = {**graph_pipeline.channel_pairs(spec, plan, layout.offsets),
                     **plan.channel_pairs}
            # A paired projection no longer calls the standalone M7 entry point.
            standalone = plan.transpose_slots.keys() - pairs.keys()
            # Do not enlarge row-pipeline tiles to enable a standalone panel.
            use_transpose = plan.m7_transpose or (plan.m7_extend and not pairs)
            plan = replace(plan, channel_pairs=pairs,
                           m7_transpose=use_transpose and bool(standalone))
        elif plan.gate_slots:
            plan = replace(plan, gate_slots={})
        # Pair only materialized tensors after mandatory channel pipelines are known.
        plan = schedule_feeds(spec, schedule_pairs(spec, plan))
        kernels, source, stream_api = _execution_sections(
            deployment, plan, names, wide_rescale, parameters)
        stream.write(render_c(*kernels) + "\n")
        if parameters.head_offsets is not None:
            # Only the selected machine code needs this table. Portable builds
            # retain the byte decoder and do not store unused constants.
            stream.write("#if defined(GRAPH_HEAD_CORRECTION)\n")
            _write_c_array(stream, "graph_head_offset_table", parameters.head_offsets)
            stream.write("/* 将 -z × Σw 加回原始有符号点积，再乘本次推理的动态步长。 */\n"
                         "static inline int32_t graph_head_correct(int32_t sum, int32_t channel)\n"
                         "{\n    return sum + graph_head_offset_table[channel];\n}\n#endif\n\n")
        _write_dense_panels(stream, parameters.panels, names)
        stream.write(render_c(*source))
    header = emit_header(spec, prefix, precision, members, stream_api=stream_api)
    (output / "model.h").write_text(header, encoding="utf-8")
    runtime = _runtime_info(target)
    manifest = {"format_version": 1, "architecture": spec.architecture, "schema": spec.schema,
                "prefix": prefix, "precision": precision, "checkpoint_sha256": checkpoint_sha256,
                "dimensions": spec.dimensions, "nodes": nodes, "output_node": spec.metadata["output"],
                "graph_optimizations": plan.describe(nodes),
                "input_layout": "contiguous PyTorch tensor in declared input_shape order",
                "activation_policy": activation_policy, "input_quantization": {
                    "scale": float(np.float32(input_scale)), "zero_point": input_zero_point,
                    "entry_point": prefix + "_run_int8"},
                "weight_quantization": {"scale_selection": weight_scaling, "scheme": "symmetric_per_output_row",
                                        "range": [-plan.numeric.limit, plan.numeric.limit],
                                        "rounding": "reconstruct" if rounding else "ties_to_even",
                                        "mse_min_ratio": mse_min_ratio if weight_scaling in ("mse", "refine") else None,
                                        "mse_steps": mse_steps if weight_scaling in ("mse", "refine") else None},
                "weight_quantization_error": parameters.errors,
                "activation_quantization": "INT8 Conv/Linear quantize the input tensor dynamically. "
                    "RNN/GRU/LSTM encode inputs and hidden state per step. Products accumulate in int32. "
                    "Bias, recurrent states and inter-operator tensors use FP32.",
                "runtime_allocation": "none", "workspace_members": memory["workspace_members"], **locations,
                "workspace_bytes_lower_bound": memory["workspace_bytes_lower_bound"],
                "workspace_size": "query <prefix>_workspace_size() on target ABI",
                "workspace_alignment": "query <prefix>_workspace_alignment() on target ABI",
                "weight_cache": memory["weight_cache"],
                "parameter_bytes": memory["parameter_array_bytes"] - saved_bytes,
                "bundled_runtime": runtime}
    if "vision_recipe" in spec.metadata:
        from .graph_recipe import identify_vision

        name = identify_vision(checkpoint_sha256) if checkpoint_sha256 else None
        if name is not None:
            manifest["input_graph"] = {"origin": "torchvision", "name": name, "match": "sha256"}
    if precision in ("int8", "both"):
        from .graph_recipe import sensitive_gates

        if sensitive_gates(nodes):
            manifest["validation_advice"] = "compare_gated_depthwise_int8"
    if plan.channel_pairs or plan.gate_slots:
        manifest["dynamic_pipeline"] = graph_pipeline.describe(plan)
    if plan.m7_five:
        manifest["dynamic_m7_five"] = {
            "candidates": list(plan.m7_five),
            "requires": "Cortex-M7 DSP, contiguous 5-tap row, 4 valid outputs, 24+ inputs",
            "fallback": "generic integer window",
        }
    if plan.m7_feeds:
        manifest["m7_direct_layout"] = {
            "control": "NN_GRAPH_USE_M7_FEED",
            "edges": [{"producer": i, "consumer": i + 1, "offset_bytes": 4 * value,
                       "panel_bytes": math.prod(nodes[i]["shape"])}
                      for i, value in plan.m7_feeds.items()],
        }
    if plan.m7_gates:
        manifest["dynamic_m7_gate"] = {
            "candidates": list(plan.m7_gates),
            "requires": "Cortex-M7 DSP, one channel gate, bounded multiplier and product",
            "fallback": "generic integer join",
        }
    if plan.dynamic_neon:
        manifest["dynamic_neon"] = _dynamic_neon_metadata(spec, plan)
    if plan.m7_transpose or plan.m7_stems:
        manifest["dynamic_m7"] = {
            "control": "NN_GRAPH_SPECIALIZE",
            "stem_candidates": list(plan.m7_stems),
            "transpose_offsets_bytes": {
                str(i): offset * 4 for i, offset in plan.transpose_slots.items()
            } if plan.m7_transpose else {},
        }
    if plan.dynamic_dsp or plan.dynamic_neon.get("quad"):
        manifest["dynamic_pointwise"] = {
            "m7_pair": list(plan.dynamic_dsp),
            "m7_output_panels": m7_output_panels(spec, plan),
            "a64_panels": plan.dynamic_neon.get("quad", []),
            "max_rows": {"m7": 2, "a64": 4},
            "planned_groups": {
                "m7": _panel_schedule(spec, plan, plan.dynamic_dsp, 2),
                "a64": _panel_schedule(spec, plan, tuple(plan.dynamic_neon.get("quad", ())), 4),
            },
            "control": "NN_GRAPH_SPECIALIZE",
            "workspace_extra_bytes": 0,
        }
    if plan.channel_gates:
        manifest["channel_gates"] = {
            "broadcast_input": {str(i): gate for i, gate in plan.channel_gates.items()},
            "control": "NN_GRAPH_SPECIALIZE",
            "scope": "Static INT8, complete planes, signed 32-bit gain, arithmetic right shift.",
        }
        # Keep the existing Arm manifest field for deployment scripts.
        if any(arm_paths(o.runtime_target)):
            manifest["arm_channel_gates"] = manifest["channel_gates"]
    if plan.arm_sites:
        manifest["arm_convolutions"] = {
            "candidates": {str(i): site for i, site in plan.arm_sites.items()},
            "input": "int8, zero point 0 after encoding",
            "control": "NN_GRAPH_SPECIALIZE",
            "scope": "Compile-time candidates. Check compiler ISA, options and measured stack.",
        }
    if saved_bytes:
        manifest["coefficient_storage"] = {
            "planned_parameter_bytes": memory["parameter_array_bytes"],
            "saved_bytes": saved_bytes,
            "columns": ["multiplier_bits", "bias_bits"],
            "layers": {str(i): list(pair) for i, pair in plan.coefficient_bits.items()},
        }
    if parameters.reduction is not None:
        manifest["neon_pointwise"] = parameters.reduction.describe()
    if parameters.bounds:
        manifest["int8_dot_bounds"] = {
            key: proof.describe() for key, proof in parameters.bounds.items()
        }
    if parameters.panels:
        manifest["dense_layout"] = {
            "condition": "GRAPH_NEON_PANEL8", "fallback": "row_major",
            "tile": [8, 16], "additional_weight_bytes": 0,
            "nodes": [i for i, node in enumerate(nodes)
                      if node.get("params", {}).get("weight") in parameters.panels],
        }
    if plan.relu_grids:
        manifest["full_range_relu"] = deployment.memory["full_range_relu"]
        manifest["q28"] = dict(manifest["q28"], range_exception=manifest["full_range_relu"])
    if plan.unsigned_head is not None:
        manifest["unsigned_relu"] = {
            "producer": plan.unsigned_head, "consumer": plan.q28[plan.unsigned_head].consumer,
            "logical_range": [0, 255], "stored_zero_point": -128, "rounding": "ties_to_even"}
        if plan.head_offset_bytes:
            manifest["unsigned_relu"].update(
                correction_bytes=plan.head_offset_bytes, condition="GRAPH_HEAD_CORRECTION")
        manifest["q28"] = dict(manifest["q28"], range_exception=manifest["unsigned_relu"])
    if row_methods:
        choices = set(row_methods.values())
        selection = manifest["weight_quantization"]
        selection["methods"] = row_methods
        selection["scale_selection"] = next(iter(choices)) if len(choices) == 1 else "mixed"
        if projection is not None:
            if "activation_projection" in choices:
                selection["rounding"] = "activation_projection"
            if "dynamic_replay" in choices:
                selection["rounding"] = "dynamic_replay"
            if ("stream_projection" in choices
                    or projection.output_method in ("trajectory", "group_codes")):
                selection["rounding"] = "stream_projection"
            if projection.output_key is not None:
                selection["output_calibration"] = projection.output_method
        clipped = bool(choices.intersection(("mse", "refine")))
        selection["mse_min_ratio"] = mse_min_ratio if clipped else None
        selection["mse_steps"] = mse_steps if clipped else None
    if matching_report is not None:
        manifest["weight_matching"] = matching_report
    if "ports" in spec.metadata:
        manifest["ports"] = spec.metadata["ports"]
    if activation_policy == "dynamic" and precision == "int8":
        manifest["peak_policy"] = o.peak_policy
        manifest["peak_search"] = {
            "scope": "current_input", "history_bytes": 0,
            "certified_layers": sorted(plan.peak_replay | {
                i for i, mode in plan.suffix_replay.items() if mode in ("positive_window", "plane_bound")}),
            "predicted_layers": sorted(i for i, mode in plan.suffix_replay.items() if mode == "predict"),
        }
    if "projection_fusion" in deployment.memory:
        manifest["projection_fusion"] = deployment.memory["projection_fusion"]
    if "optimization" in deployment.memory:
        manifest["optimization"] = deployment.memory["optimization"]
    if o.adaptive_q28:
        manifest["q28"] = {**manifest["q28"], "adaptive_affine_bits": True}
        if plan.scales:
            manifest["q28"]["affine_fraction_bits"] = calibration["affine_fraction_bits"]
    if plan.q28 and not plan.scales:
        policy = deployment.memory["q28"]["dynamic_affine"]
        manifest["q28"] = dict(manifest["q28"], dynamic_affine=policy)
    if plan.q28 and parameters.has_affine:
        # Keep the memory plan independent of post-fit numerical choices.
        # The final projection shift belongs to the exported model only.
        manifest["integer_rescale"] = {
            "selection": ("normalize" if o.adaptive_q28 else
                          "manual" if o.fraction_bits is not None else "auto"),
            "fraction_bits": None if o.adaptive_q28 and not plan.scales else bits,
            "signed_dot_bound": parameters.dot_limit,
            "reference_input_peak": 1.0,
            "dynamic_range_guard": not bool(plan.scales),
        }
    _record_activation_policy(manifest, spec, plan, calibration, bits)
    schedule = {"mode": "auto" if target == "auto" else "specified",
                "target": target, "selection": "compile_time"}
    if (precision == "int8" and target == "auto" and plan.q28 and not plan.scales
            and manifest.get("q28", {}).get("mode") == "dynamic"
            and any(n["op"] in ("conv1d", "conv2d", "linear") for n in nodes)):
        schedule["measured_arm"] = "compare-kernels"
    manifest["backend_schedule"] = schedule
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    _write_usage(output, manifest, plan, matching_report, projection)
    return manifest
