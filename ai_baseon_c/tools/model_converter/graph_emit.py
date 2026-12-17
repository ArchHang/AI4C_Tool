"""Assemble standalone C packages from an already resolved operator graph."""

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from library_sources import RISCV_TARGETS, bundled_build_notes, riscv_preamble, target_metadata
from . import graph_integer, graph_q28, graph_resize, graph_stream
from .c_graph import _write_c_array, emit_common, emit_header, entry_signature
from .c_layout import render_c
from .deployment import DeploymentPlan
from .graph_execution import emit_entry, emit_execution
from .graph_kernels import config_decl, kernel_source
from .graph_ops import ADAPTIVE, AFFINE, POOL, needs_step
from .model_types import ConversionError, GRAPH_INT8_POINTWISE, depthwise_indices
from .quantization import quantize_rows


def _runtime_info(target):
    runtime = {"target": target, "sources": [], "hashes": {},
               "implementation": "scalar C kernels embedded in model.c",
               "required_compile_flags": ["-ffp-contract=off", "-fno-fast-math"],
               "required_fp_environment": "binary32_nearest_even_gradual_underflow"}
    runtime.update(target_metadata(target))
    if target == "auto":
        runtime["implementation"] = "C kernels with optional Arm DSP/NEON, RVV or Nuclei RV32 DSP"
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


def emit_graph(deployment: DeploymentPlan, output_dir, *, checkpoint_sha256=None,
               calibration_data=None, calibration_samples=256, row_methods=None,
               matching_report=None) -> dict:
    """Render the selected layout without searching again or modifying the preview."""
    spec, o, layout = deployment.spec, deployment.options, deployment.layout
    prefix, precision, target = o.prefix, o.precision, o.runtime_target
    input_scale, input_zero_point = o.input_scale, o.input_zero_point
    weight_scaling, mse_min_ratio, mse_steps = o.weight_scaling, o.mse_min_ratio, o.mse_steps
    activation_policy = o.activation_policy
    plan = layout.plan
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
    float_nodes = plan.floating
    floating, quantized, needed_scales = layout.kinds
    offsets, members = layout.offsets, layout.members
    locations, memory = layout.locations, layout.memory
    nodes = spec.metadata["nodes"]
    ops = {node["op"] for node in nodes}
    names = {key: f"graph_param_{i}" for i, key in enumerate(spec.arrays)}
    configurations = [config_decl(spec, i, node, plan) for i, node in enumerate(nodes)
                      if node["op"] in AFFINE | POOL | ADAPTIVE
                      and not (precision == "int8" and
                               (i in plan.integer_units or i in plan.dynamic_units)
                               and (node["op"] in graph_integer.MEAN or i in plan.fused_max_pools))]
    # A MaxAbs (or clipped) row scale is at most max(|w|)/limit with a 1e-12
    # floor. The extra factor of two keeps the float32 rounding boundary clear.
    # Ordinary models compile out the exceptional rescale path altogether.
    wide_rescale = any(
        max(float(a.max()), -float(a.min())) * (2 * plan.numeric.limit * math.prod(a.shape[1:])) > float(np.finfo(np.float32).max)
        for a in (spec.arrays[key] for key in quantized)
    )
    source = [kernel_source(spec, precision, wide_rescale, plan, target),
              *configurations, emit_common(prefix)]
    modes = ("fp32", "int8") if precision == "both" else (precision,)
    continuation = layout.continuation
    entries = []
    for mode in modes:
        use_codes = mode != "fp32"
        source.append(emit_execution(spec, prefix, offsets, names, use_codes, plan, continuation))
        for suffix in (("run_int8", "run_quantized") if use_codes else ("run_fp32",)):
            source.append(emit_entry(prefix, suffix, mode, offsets[-1], input_scale, input_zero_point,
                                 plan, continuation))
            entries.append((suffix, mode, "uint8_t" if suffix == "run_int8" else "float"))
    stream_api = ""
    if continuation is not None:
        stream_api = graph_stream.header(continuation, prefix, entries)
        source.append(graph_stream.source(continuation, prefix, entries, input_scale, input_zero_point))
    delegate = "run_quantized" if precision in ("int8", "int16") else "run_fp32"
    source.append(f"""
{entry_signature(prefix, "run")}
{{
    return {prefix}_{delegate}(input, input_elements, logits, logits_capacity, workspace);
}}
""")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    header = emit_header(spec, prefix, precision, members, stream_api=stream_api)
    (output / "model.h").write_text(header, encoding="utf-8")
    errors = {}
    with (output / "model.c").open("w", encoding="utf-8") as stream:
        stream.write('/** @file model.c\n'
                     ' *  @brief 使用只读模型参数执行导出的算子图。\n */\n'
                     '\n#include "model.h"\n\n#include <float.h>\n#include <math.h>\n#include <string.h>\n\n'
                     '_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24\n'
                     '               && FLT_MAX_EXP == 128, "This model requires binary32 float");\n\n'
                     'enum { CNN_NORMAL = 0, CNN_DATA_EXCEPTION = 3, CNN_POINTER_NULL = 8 };\n\n')
        if plan.gate_owner is not None:
            stream.write('#ifndef NN_GRAPH_FIXED_GATES\n#define NN_GRAPH_FIXED_GATES 1\n'
                         '#elif NN_GRAPH_FIXED_GATES != 1\n'
                         '#error "This export requires NN_GRAPH_FIXED_GATES=1"\n#endif\n\n')
        if target in RISCV_TARGETS:
            stream.write(riscv_preamble(target) + "\n")
        if target == "stm32f407-no-dsp":
            stream.write("#if defined(__arm__) && (!defined(__ARM_ARCH_7M__) || defined(__ARM_FEATURE_DSP) \\\n"
                         "    || defined(__ARM_PCS_VFP) || (defined(__ARM_FP) && __ARM_FP != 0))\n"
                         '#error "Use the Armv7-M soft-float build flags in README.txt"\n#endif\n\n')
        if graph_q28.gate_nodes(plan):
            _write_c_array(stream, "graph_gate_tail", graph_q28.gate_table())
        fixed_weights = {nodes[i]["params"]["weight"] for i in plan.q28} if plan.scales else set()
        row_scales = {}
        for key, array in spec.arrays.items():
            if not np.all(np.isfinite(array)) or array.dtype != np.float32:
                raise ConversionError(f"Expected finite FP32 parameter tensor: {key}")
            if key in floating:
                _write_c_array(stream, names[key], array)
            if key in quantized:
                try:
                    codes, scales, _, errors[key] = quantize_rows(
                        array, row_methods[key] if row_methods else weight_scaling,
                        mse_min_ratio, mse_steps, numeric=plan.numeric)
                except ValueError as error:
                    raise ConversionError(str(error)) from error
                if rounding is not None:
                    rounding.apply(key, array, codes, scales, plan.scales, errors[key])
                _write_c_array(stream, names[key] + "_q", codes)
                if key in needed_scales:
                    _write_c_array(stream, names[key] + "_scale", scales)
                if key in fixed_weights:
                    row_scales[key] = scales
        if fixed_weights:
            if plan.direct_input:
                step = plan.scales[plan.input_consumer][0]
                table = graph_integer.encode_bytes(input_scale, input_zero_point, step)
                _write_c_array(stream, "q28_input_codes", table)
            for name, array in graph_integer.constants(spec, plan, row_scales, calibration,
                                                        output_peaks, lookup_inputs,
                                                        graph_q28.static_rows,
                                                        adaptive=o.adaptive_q28):
                _write_c_array(stream, name, array)
            bounds = calibration["affine_bounds"]
            stream.write(f"#define GRAPH_GAIN_INT32 {int(bounds['gain_int32'])}\n")
            stream.write(f"#define GRAPH_ROUND_INT32 {int(bounds['rounded_int32'])}\n\n")
        if plan.q28:
            bits = calibration["affine_fraction_bits"] if o.adaptive_q28 else 28
            stream.write(f"enum {{ GRAPH_AFFINE_BITS = {bits} }};\n\n")
        for index, steps in plan.scales.items():
            if needs_step(plan, index):
                _write_c_array(stream, f"activation_step_{index}", steps)
        graph_resize.write_tables(stream, nodes, plan, _write_c_array)
        stream.write(render_c(*source))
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
                                        "mse_min_ratio": mse_min_ratio if weight_scaling != "maxabs" else None,
                                        "mse_steps": mse_steps if weight_scaling != "maxabs" else None},
                "weight_quantization_error": errors,
                "activation_quantization": "INT8 Conv/Linear quantize the input tensor dynamically. "
                    "RNN/GRU/LSTM encode inputs and hidden state per step. Products accumulate in int32. "
                    "Bias, nonlinearities, recurrent states and inter-operator tensors use FP32.",
                "runtime_allocation": "none", "workspace_members": memory["workspace_members"], **locations,
                "workspace_bytes_lower_bound": memory["workspace_bytes_lower_bound"],
                "workspace_size": "query <prefix>_workspace_size() on target ABI",
                "workspace_alignment": "query <prefix>_workspace_alignment() on target ABI",
                "weight_cache": memory["weight_cache"], "parameter_bytes": memory["parameter_array_bytes"],
                "bundled_runtime": runtime}
    if matching_report is not None:
        choices = set(row_methods.values())
        selection = manifest["weight_quantization"]
        selection["methods"] = row_methods
        selection["scale_selection"] = next(iter(choices)) if len(choices) == 1 else "mixed"
        clipped = choices != {"maxabs"}
        selection["mse_min_ratio"] = mse_min_ratio if clipped else None
        selection["mse_steps"] = mse_steps if clipped else None
        manifest["weight_matching"] = matching_report
    if "ports" in spec.metadata:
        manifest["ports"] = spec.metadata["ports"]
    if "optimization" in deployment.memory:
        manifest["optimization"] = deployment.memory["optimization"]
    if o.adaptive_q28:
        manifest["q28"] = {**manifest["q28"], "adaptive_affine_bits": True,
                           "affine_fraction_bits": calibration["affine_fraction_bits"]}
    if precision != "fp32" and ops & GRAPH_INT8_POINTWISE:
        manifest["activation_quantization"] = (
            "Conv/Linear inputs and recurrent products use dynamic INT8. Abs/SiLU quantize each input "
            "tensor symmetrically (zero point 0, scale=max(max(abs(x))/127,1e-12)), compute signed "
            "INT8 output codes at the same scale, then decode to the FP32 graph arena. "
            "Other nonlinearities and recurrent states use FP32.")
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
            "even and saturate. Products accumulate in int64. Bias, nonlinearities, state and "
            "inter-operator tensors use FP32.")
    if precision != "fp32":
        manifest["quantized_projection"] = {
            "weight_bits": plan.numeric.bits, "input_bits": plan.numeric.bits,
            "accumulator_bits": plan.numeric.accumulator_bits,
            "rescale": "q28_on_selected_edges" if plan.q28 else "fp32",
        }
    if float_nodes:
        manifest["fp32_depthwise_nodes"] = [nodes[i]["name"] for i in sorted(float_nodes)]
        manifest["activation_quantization"] += (
            " Depthwise convolutions listed in fp32_depthwise_nodes use FP32 inputs and weights.")
    if plan.q28:
        manifest["activation_quantization"] = (
            f"{activation_policy.capitalize()} signed INT8. See q28.paths for integer edges, "
            "q28.lookup_entries for calibrated activation tables, and q28.fused_residuals "
            "for projections with one rounding after addition. Final scores and unsupported "
            "boundaries use FP32. Dynamic channels outside the safe Q28 range use FP32.")
        if o.adaptive_q28:
            manifest["activation_quantization"] += (
                f" Static projection and merged residual coefficients use {bits} fractional bits."
                " Other fixed-point stages use Q28.")
        if not plan.scales:
            manifest["activation_quantization"] += (
                " See q28.dynamic_buffers for retained and recomputed output channels.")
            if graph_q28.gate_nodes(plan):
                manifest["activation_quantization"] += (
                    " q28.dynamic_gates shares one table for peaks and outputs. Q16 peaks"
                    " below 1/32 or unsafe affine coefficients use scalar FP32 evaluation"
                    " with direct INT8 output.")
    if precision != "fp32" and depthwise_indices(spec) and not plan.floating:
        mode = "per_channel" if plan.per_channel else "per_tensor"
        manifest["depthwise_activation"] = mode
        if plan.per_channel:
            manifest["activation_quantization"] += (
                " Depthwise inputs use independent channel scales."
                " Dynamic Q28 channel_links pass codes and steps directly.")
        else:
            manifest["activation_quantization"] += (
                " Depthwise inputs share one scale. Verify accuracy against per-channel"
                " and FP32 before deployment.")
    if precision == "fp32":
        for field in ("weight_quantization", "activation_quantization", "input_quantization"):
            manifest[field] = None
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    (output / "example.c").write_text(render_c(_example(prefix)), encoding="utf-8")
    rnn_note = ""
    if any(node["op"] == "rnn" and node["attrs"]["nonlinearity"] == "tanh" for node in nodes):
        rnn_note = ("The tanh RNN uses the target libm by default. For cross-platform replay, compile model.c "
                    "on host and device with -DAI_MODEL_PORTABLE_RNN_TANH=1, IEEE binary32 round-to-nearest, "
                    "-fno-fast-math and -ffp-contract=off. This selects a fixed float approximation for the "
                    "RNN hidden update. Validate its scores on your own inputs.\n")
    if plan.gate_owner is not None:
        rnn_note = ("Q20 gate interpolation is enabled for quantized recurrent layers. "
                    "Use -ffp-contract=off -fno-fast-math and validate long streams.\n"
                    + (rnn_note if precision == "both" else ""))
    if matching_report is not None:
        rnn_note += ("Weight matching used independent inputs with zero initial state. "
                     "Validate accuracy on separate data. Continuous streams require separate testing.\n")
    port_note = ""
    if "ports" in manifest:
        port_note = ("Pack named tensors in manifest.ports order. Offsets in model.h count elements.\n"
                     "Read each output separately. Use float input if the ports need different scales.\n")
    (output / "README.txt").write_text(
        f"Input tensor {spec.dimensions['input_shape']}; output tensor {spec.dimensions['output_shape']}.\n"
        f"Compile model.c and include model.h. The fixed graph needs no heap or external inference library.\n"
        f"Provide one static {prefix}_workspace_t per concurrent caller and call {prefix}_init once.\n"
        f"{prefix}_run accepts contiguous finite floats. The 'both' package defaults to FP32.\n"
        "INT8 and INT16 packages accept float tensors through _run_quantized, including negative values.\n"
        "Only _run_int8 interprets input as uint8 codes using manifest input_quantization.\n"
        f"{manifest['activation_quantization'] or 'All graph stages use FP32.'}\n"
        "Output is committed only after successful inference. States start from zero on every call.\n\n"
        + port_note + rnn_note + bundled_build_notes(runtime) + "\n", encoding="utf-8")
    return manifest
