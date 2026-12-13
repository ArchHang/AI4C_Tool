"""Emit typed, reentrant, caller-owned C workspaces and immutable model parameters."""

import io
import json
from numbers import Real
from pathlib import Path
import re

import numpy as np

from library_sources import LIBRARY, RUNTIME_TARGETS, bundled_build_notes, export_runtime
from .c_graph import (eca_workspace_member, emit_cnn, emit_common, emit_entry_points, emit_header, emit_int8_entry,
                      emit_recurrent, float_literal, format_float_literal)
from .c_layout import render_c
from .quantization import quantize_rows
from .schema import CNN_FEATURE_SCHEMAS, CNN_REP_SCHEMAS, ConversionError, validate_portable_storage


def _write_c_array(stream, name, array):
    """Write bounded chunks so a large weight matrix never becomes a list of Python strings."""
    array = np.asarray(array)
    if array.dtype == np.int64:
        ctype = "int64_t"
    elif array.dtype == np.float32:
        ctype = "float"
    else:
        ctype = "int8_t" if array.dtype == np.int8 else "int32_t"
    stream.write(f"static const {ctype} {name}[{array.size}] = {{\n")
    # Bound the line width even for the longest signed literal of each type.
    # Keep fixed groups so export never needs a second pass over the weights.
    columns = {"float": 5, "int8_t": 16, "int32_t": 7, "int64_t": 4}[ctype]
    flat = array.reshape(-1)
    chunk_size = columns * (1024 // columns)
    for begin in range(0, flat.size, chunk_size):
        chunk = flat[begin:begin + chunk_size].tolist()
        if ctype == "float":
            values = list(map(format_float_literal, chunk))
        else:
            values = list(map(str, chunk)) if array.dtype.kind in "iu" else [str(int(v)) for v in chunk]
        lines = ["    " + ", ".join(values[i:i + columns]) + ",\n"
                 for i in range(0, len(values), columns)]
        stream.writelines(lines)
    stream.write("};\n\n")


def c_array(name, array):
    """Render one declaration for callers that need to manipulate the C text."""
    stream = io.StringIO()
    _write_c_array(stream, name, array)
    return stream.getvalue().rstrip("\n") + "\n"


def quantized_weight(name):
    """ECA's short channel kernel stays FP32 in every graph."""
    return name != "eca_weight" and (name.endswith("weight") or name in ("w_ih", "w_hh"))


def quantize_parameters(spec, weight_scaling="maxabs", mse_min_ratio=0.5, mse_steps=101):
    quantized, metrics = {}, {}
    for name, array in spec.arrays.items():
        if quantized_weight(name):
            q, scale, rowsum, error = quantize_rows(array, weight_scaling, mse_min_ratio, mse_steps)
            quantized[name + "_q"] = q
            quantized[name + "_scale"] = scale
            if name in ("w_ih", "w_hh"):
                quantized[name + "_rowsum"] = rowsum
            metrics[name] = error
    return quantized, metrics


DEFAULT_COPY_BUDGET_BYTES = 4096


def weight_cache_plan(spec, precision, cache_policy="none", cache_budget_bytes=None):
    """Select whole Conv tensors in execution order, bounded by the total payload budget."""
    if cache_policy not in ("none", "copy", "packed"):
        raise ConversionError("cache_policy must be none, copy or packed")
    if cache_budget_bytes is not None and (type(cache_budget_bytes) is not int
                                           or not 0 <= cache_budget_bytes <= 0x7fffffff):
        raise ConversionError("cache_budget_bytes must be an integer in [0, 2147483647]")
    if cache_policy == "none" or precision == "fp32" or spec.architecture != "cnn":
        return []
    remaining = cache_budget_bytes
    if remaining is None and cache_policy == "copy":
        remaining = DEFAULT_COPY_BUDGET_BYTES
    layers = []
    for index, shape in enumerate(spec.dimensions["conv_shapes"]):
        outputs, inputs = shape[:2]
        kernel = inputs * 5
        if cache_policy == "packed":
            if not (1 <= kernel <= 64 and 1 <= outputs <= 32):
                continue
            elements = ((kernel + 3) & ~3) * outputs
            size = elements * 2
        else:
            elements = size = kernel * outputs
        if remaining is not None:
            if size > remaining:
                continue
            remaining -= size
        layers.append({"layer": index, "kernel_elements": kernel, "policy": cache_policy,
                       "output_channels": outputs, "elements": elements, "bytes": size})
    return layers


def weight_cache_metadata(spec, precision, cache_policy="none", cache_budget_bytes=None):
    layers = weight_cache_plan(spec, precision, cache_policy, cache_budget_bytes)
    budget = (DEFAULT_COPY_BUDGET_BYTES if cache_policy == "copy" and cache_budget_bytes is None
              else cache_budget_bytes)
    return {"policy": cache_policy, "bytes": sum(layer["bytes"] for layer in layers),
            "budget_bytes": budget,
            "state_bytes": 4 if layers else 0, "layers": layers,
            "accelerated_backend": "arm_dsp" if cache_policy == "packed" else None,
            "other_backends": "native fallback" if cache_policy == "packed" else "native"}


def workspace_members(spec, precision, cache_policy="none", cache_budget_bytes=None,
                      activation_policy="dynamic", recurrent_block=1):
    if activation_policy not in ("dynamic", "static"):
        raise ConversionError("activation_policy must be dynamic or static")
    if activation_policy == "static" and (spec.architecture != "cnn" or precision == "fp32"):
        raise ConversionError("Static activation calibration requires a CNN with an INT8 graph")
    if type(recurrent_block) is not int or recurrent_block not in (1, 2):
        raise ConversionError("recurrent_block must be 1 or 2")
    if recurrent_block == 2 and (spec.architecture == "cnn" or precision == "fp32"):
        raise ConversionError("recurrent_block=2 requires an INT8 RNN or LSTM graph")
    d = spec.dimensions
    members = []
    if precision in ("int8", "both"):
        members.append(("uint8_t", "input_q", d["input_elements"]))
        if spec.architecture == "cnn":
            pooled = [s[0] * s[4] for s in d["conv_shapes"]]
            members.extend((("uint8_t", "q_a", max(pooled[::2])),
                            ("uint8_t", "q_b", max(pooled[1::2]))))
            if activation_policy == "dynamic":
                members.extend((("int32_t", "accumulators", max(pooled)),
                                ("float", "fc_hidden", d["hidden_size"])))
            members.append(("uint8_t", "fc_hidden_q", d["hidden_size"]))
        else:
            h, t = d["hidden_size"], d["seq_length"]
            members.extend((("uint8_t", "hidden_q", h),
                            ("float", "int8_work", h if spec.architecture == "rnn" else h * 2)))
            if recurrent_block == 2 and t >= 2:
                rows = h if spec.architecture == "rnn" else 4 * h
                members.append(("int32_t", "input_projection", 2 * rows))
    if precision in ("fp32", "both"):
        if spec.architecture == "cnn":
            sizes = [s[0] * s[4] for s in d["conv_shapes"]]
            members.extend((("float", "f_a", max(sizes[::2])),
                            ("float", "f_b", max(sizes[1::2])),
                            ("float", "float_hidden", d["hidden_size"])))
        else:
            members.append(("float", "hidden", min(d["seq_length"], 2) * d["hidden_size"]))
            if spec.architecture == "lstm":
                members.append(("float", "cell", d["hidden_size"]))
    if d.get("eca_kernel_size"):
        scratch = eca_workspace_member(precision, activation_policy == "static")
        channels = d["conv_shapes"][-1][0]
        if scratch == "eca_means":
            members.append(("float", scratch, channels))
        else:
            members = [(ctype, name, max(count, channels) if name == scratch else count)
                       for ctype, name, count in members]
    cache = weight_cache_plan(spec, precision, cache_policy, cache_budget_bytes)
    if cache:
        members.append(("int32_t", "weight_cache_ready", 1))
        ctype = "int16_t" if cache_policy == "packed" else "int8_t"
        members.extend((ctype, f"conv{layer['layer']}_{cache_policy}", layer["elements"])
                       for layer in cache)
    return members


def _write_model_source(stream, spec, prefix, precision, scale, input_zero_point, cache,
                        calibration, recurrent_block, bundled_target, arrays, tables):
    include_dir = "runtime" if bundled_target is not None else "ai_baseon_c"
    runtime_headers = sorted({"cnn", "nn_platform", spec.architecture})
    includes = f'''/** @file model.c @brief {spec.schema} 模型参数和推理流程。 */

#include "model.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

''' + "\n".join(f'#include "{include_dir}/{name}.h"' for name in runtime_headers)
    stream.write(includes + "\n\n")
    if precision in ("int8", "both"):
        # The unbundled package can link a prebuilt library without its private headers.
        stream.write((LIBRARY / "src/kernels/nn_round.h").read_text(encoding="utf-8").rstrip() + "\n\n")
    for name, array in arrays.items():
        _write_c_array(stream, prefix + "_" + name, array)
    for layer, table in tables.items():
        stream.write(f"static const cnn_requant_q28_t {prefix}_{layer}_q28[{len(table)}] = {{\n")
        for multiplier, bias in table:
            stream.write(f"    {{{int(multiplier)}LL, {int(bias)}LL}},\n")
        stream.write("};\n\n")
    graph = (emit_cnn(spec, prefix, precision, scale, input_zero_point, cache, calibration)
             if spec.architecture == "cnn"
             else emit_recurrent(spec, prefix, precision, scale, input_zero_point, recurrent_block=recurrent_block))
    int8_entry = emit_int8_entry(prefix) if precision in ("int8", "both") else ""
    stream.write(render_c(emit_common(prefix, cache), graph, int8_entry,
                          emit_entry_points(prefix, precision, scale, input_zero_point)))


def validate_graph_options(cache_policy, cache_budget_bytes, recurrent_block, activation_policy,
                           calibration_method):
    """Check which optimizations the operator-graph emitter implements."""
    if cache_policy != "none" or cache_budget_bytes is not None:
        raise ConversionError("Operator graphs read constant weights directly. Use cache_policy=none without a cache budget.")
    if type(recurrent_block) is not int or recurrent_block != 1:
        raise ConversionError("Operator graphs process one recurrent step at a time. Use recurrent_block=1.")
    if activation_policy not in ("dynamic", "static") or calibration_method != "minmax":
        raise ConversionError("Operator graphs support dynamic or static MinMax calibration only.")


def validate_depthwise_options(spec, fp32_depthwise, depthwise_per_channel):
    """Validate shared API options before dispatch to the selected model type."""
    for name, enabled in (("fp32_depthwise", fp32_depthwise),
                          ("depthwise_per_channel", depthwise_per_channel)):
        if type(enabled) is not bool:
            raise ConversionError(f"{name} must be boolean")
        if enabled and (spec is None or spec.architecture != "graph"):
            raise ConversionError(f"{name} requires a PyTorch operator graph")
    if fp32_depthwise and depthwise_per_channel:
        raise ConversionError("fp32_depthwise and depthwise_per_channel cannot be used together")


def emit_model(spec, output_dir, prefix="ai_model", precision="int8", input_scale=1 / 255,
               input_zero_point=0, checkpoint_sha256=None, weight_scaling="maxabs",
               mse_min_ratio=0.5, mse_steps=101, cache_policy="none", cache_budget_bytes=None,
               activation_policy="dynamic", calibration_data=None, calibration_samples=256,
               recurrent_block=1, calibration_method="minmax", calibration_protected_classes=None,
               bundled_target=None, static_head_profile=None, fp32_depthwise=False,
               depthwise_per_channel=False, q28=False):
    validate_depthwise_options(spec, fp32_depthwise, depthwise_per_channel)
    if type(q28) is not bool or (q28 and spec.architecture != "graph"):
        raise ConversionError("q28 is a boolean option for INT8 operator graphs")
    if static_head_profile is not None and (activation_policy != "static" or calibration_method != "balanced"
                                            or spec.architecture != "cnn" or precision == "fp32"):
        raise ConversionError("A static head profile requires a balanced static CNN export with INT8 weights")
    if bundled_target is not None and bundled_target not in RUNTIME_TARGETS:
        raise ConversionError("Unknown runtime target: " + str(bundled_target))
    if bundled_target not in (None, "auto") and cache_policy == "packed":
        raise ConversionError("DSP-packed weights require the automatic target.")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", prefix):
        raise ConversionError("prefix must be a lowercase C identifier beginning with a letter")
    if precision not in ("int8", "fp32", "both"):
        raise ConversionError("precision must be int8, fp32 or both")
    if activation_policy == "dynamic" and calibration_data is not None:
        raise ConversionError("Calibration data requires activation_policy=static")
    if calibration_method not in ("minmax", "balanced") or ((calibration_method == "balanced" or calibration_protected_classes) and activation_policy != "static"):
        raise ConversionError("Balanced calibration requires activation_policy=static")
    if spec.architecture == "graph":
        from .graph_emit import emit_graph
        validate_graph_options(cache_policy, cache_budget_bytes, recurrent_block, activation_policy, calibration_method)
        if ((activation_policy == "dynamic" and calibration_samples != 256)
                or calibration_protected_classes is not None):
            raise ConversionError("Invalid static calibration options for operator graph.")
        return emit_graph(spec, output_dir, prefix=prefix, precision=precision, input_scale=input_scale,
                          input_zero_point=input_zero_point, checkpoint_sha256=checkpoint_sha256,
                          weight_scaling=weight_scaling, mse_min_ratio=mse_min_ratio, mse_steps=mse_steps,
                          runtime_target=bundled_target or "auto", fp32_depthwise=fp32_depthwise,
                          depthwise_per_channel=depthwise_per_channel, activation_policy=activation_policy, q28=q28,
                          calibration_data=calibration_data, calibration_samples=calibration_samples)
    validate_portable_storage(spec)
    scale = np.float32(input_scale)
    if (not np.isfinite(scale) or scale <= 0 or not isinstance(input_zero_point, int)
            or isinstance(input_zero_point, bool) or not 0 <= input_zero_point <= 255):
        raise ConversionError("Input quantization requires finite positive float32 scale and zp in [0,255]")
    cache = weight_cache_plan(spec, precision, cache_policy, cache_budget_bytes)
    members = workspace_members(spec, precision, cache_policy, cache_budget_bytes=cache_budget_bytes,
                                activation_policy=activation_policy, recurrent_block=recurrent_block)
    if any(count <= 0 or count > 0x1fffffff for _, _, count in members):
        raise ConversionError("Generated buffer dimensions exceed portable 32-bit address-space bounds")
    workspace_lower_bound = sum(count * {"uint8_t": 1, "int8_t": 1, "int16_t": 2}.get(ctype, 4)
                                for ctype, _, count in members)
    if workspace_lower_bound > 0x7fffff00:
        raise ConversionError("Combined workspace exceeds portable signed 32-bit size bounds")
    # FP32 has no quantized arrays or reconstruction metrics. Validate the
    # supplied options without scanning the weight matrices for candidate scales.
    quantized, metrics = {}, {}
    if precision == "fp32":
        if weight_scaling not in ("maxabs", "mse"):
            raise ConversionError("weight_scaling must be maxabs or mse")
        if (not isinstance(mse_min_ratio, Real) or isinstance(mse_min_ratio, bool)
                or not 0 < mse_min_ratio <= 1):
            raise ConversionError("mse_min_ratio must be finite in (0,1]")
        if type(mse_steps) is not int or not 2 <= mse_steps <= 10001:
            raise ConversionError("mse_steps must be an integer in [2,10001]")
        for name, array in spec.arrays.items():
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ConversionError(f"Expected finite FP32 parameter tensor: {name}")
    else:
        try:
            quantized, metrics = quantize_parameters(spec, weight_scaling, mse_min_ratio, mse_steps)
        except ValueError as error:
            raise ConversionError(str(error)) from error
    arrays = {}
    for name, value in spec.arrays.items():
        if precision in ("fp32", "both") or not quantized_weight(name):
            arrays[name] = value
    arrays.update(quantized)
    calibration, tables = None, {}
    if activation_policy == "static":
        from .calibration import calibrate_cnn
        calibration, tables = calibrate_cnn(spec, quantized, calibration_data, calibration_samples,
                                            scale, input_zero_point, calibration_method, calibration_protected_classes)
        if "classifier_bias_adjustment" in calibration:
            adjustment = np.asarray(calibration["classifier_bias_adjustment"]["offsets"], dtype=np.float32)
            arrays["fc2_bias_static"] = spec.arrays["fc2_bias"] + adjustment
            if not np.all(np.isfinite(arrays["fc2_bias_static"])):
                raise ConversionError("Calibrated classifier bias exceeds float32 limits")
            if precision == "int8":
                del arrays["fc2_bias"]
        if static_head_profile is not None:
            from .calibration_head import resolve_static_head
            codes, scales, bias, error = resolve_static_head(static_head_profile, spec, checkpoint_sha256,
                calibration, tables, quantized, scale, input_zero_point, weight_scaling, mse_min_ratio, mse_steps)
            arrays["fc2_weight_q"], arrays["fc2_weight_scale"], arrays["fc2_bias_static"] = codes, scales, bias
            metrics["fc2_weight"] = error
        for layer in tables:
            del arrays[layer + "_weight_scale"]
            if precision == "int8":
                del arrays[layer + "_bias"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.h").write_text(emit_header(spec, prefix, precision, members), encoding="utf-8")
    with (output / "model.c").open("w", encoding="utf-8") as stream:
        _write_model_source(stream, spec, prefix, precision, scale, input_zero_point, cache,
                            calibration, recurrent_block, bundled_target, arrays, tables)
    example = f'''/** @file example.c @brief 推理示例。接入应用时请将示例输入替换为实际特征。 */

#include "model.h"

#include <stdio.h>

static {prefix}_workspace_t workspace;
static const float input[{prefix.upper()}_INPUT_ELEMENTS] = {{0.0f}};

int main(void)
{{
    float logits[{prefix.upper()}_OUTPUT_ELEMENTS];
    int32_t status = {prefix}_init(&workspace, sizeof(workspace));

    if (status == 0) {{
        status = {prefix}_run(input, {prefix.upper()}_INPUT_ELEMENTS,
                              logits, {prefix.upper()}_OUTPUT_ELEMENTS, &workspace);
    }}

    if (status != 0) {{
        fprintf(stderr, "inference error %ld\\n", (long)status);
        return 1;
    }}

    for (size_t index = 0; index < {prefix.upper()}_OUTPUT_ELEMENTS; index++) {{
        printf("%.9g%c", (double)logits[index],
               index + 1u == {prefix.upper()}_OUTPUT_ELEMENTS
                   ? '\\n' : ' ');
    }}

    return 0;
}}
'''
    (output / "example.c").write_text(render_c(example), encoding="utf-8")
    parameter_bytes = sum(value.nbytes for value in arrays.values()) + sum(t.nbytes for t in tables.values())
    manifest = {"format_version": 1, "architecture": spec.architecture, "schema": spec.schema,
                "prefix": prefix, "precision": precision, "checkpoint_sha256": checkpoint_sha256,
                "dimensions": spec.dimensions, "input_quantization": {"scale": float(scale),
                "zero_point": input_zero_point}, "parameter_bytes": parameter_bytes,
                "workspace_members": [{"type": ctype, "name": name, "elements": count}
                                      for ctype, name, count in members],
                "workspace_size": "query <prefix>_workspace_size() on target ABI",
                "workspace_alignment": "query <prefix>_workspace_alignment() on target ABI",
                "weight_cache": weight_cache_metadata(spec, precision, cache_policy, cache_budget_bytes),
                "activation_policy": activation_policy,
                "weight_quantization_error": metrics,
                "weight_quantization": {"scale_selection": weight_scaling,
                    "mse_min_ratio": mse_min_ratio if weight_scaling == "mse" else None,
                    "mse_steps": mse_steps if weight_scaling == "mse" else None,
                    "rounding": "ties_to_even", "per_row_mse_not_above_maxabs": True},
                "runtime_allocation": "none", "input_layout": "CHW, batch=1" if spec.architecture == "cnn"
                else "[time][feature], batch=1, initial hidden/cell zero",
                "activation_quantization": "CNN ReLU max/255 dynamic; FC1 affine includes zero "
                "with ties-even zp and magnitude/128 constant fallback; "
                "recurrent hidden affine per time step with runtime's truncating zp",
                "bn_eps": spec.metadata.get("bn_eps", [1e-5] * 3) if spec.architecture == "cnn" else None}
    if precision == "fp32":
        # The speaker-board transport also uses input_quantization to decode
        # its byte frames for the float entry point.
        manifest["weight_quantization"] = None
        manifest["activation_quantization"] = None
    source_schema = spec.metadata.get("source_schema")
    if not spec.metadata.get("schema"):
        manifest["graph_source"] = "legacy_template_from_state_dict"
    if source_schema in CNN_REP_SCHEMAS:
        manifest["source_schema"] = source_schema
        manifest["branch_folding"] = "Three parallel temporal Conv5/BN and centered Conv1/BN pairs merged before PTQ."
    if source_schema in CNN_FEATURE_SCHEMAS:
        manifest["source_schema"] = source_schema
        manifest["folded_residual_blocks"] = spec.metadata["folded_residual_blocks"]
    if spec.dimensions.get("eca_kernel_size"):
        manifest["channel_attention"] = {
            "type": "eca1d", "placement": "after final MaxPool and before classifier pooling/flatten",
            "kernel_size": spec.dimensions["eca_kernel_size"], "channel_padding": "zero",
            "weights_and_gate": "float32", "activation": "sigmoid"}
        if precision in ("int8", "both"):
            manifest["channel_attention"]["int8_path"] = (
                "FP32 channel means and gate; round centered gated code ties to even, then add input "
                "zero point. Output uses the input uint8 scale and zero point.")
    if calibration:
        manifest["activation_calibration"] = calibration
        manifest["activation_quantization"] = "Dataset min/max including zero; per-channel Q28 Conv and FC1."
        if calibration_method == "balanced":
            manifest["activation_quantization"] = ("Class-balanced activation reconstruction MSE; per-channel Q28 "
                                                   "Conv and FC1; calibrated FP32 classifier bias on the INT8 path.")
            if static_head_profile is not None:
                manifest["activation_quantization"] += " Static FC2 uses the bound training-fitted head profile."
    if spec.architecture in ("rnn", "lstm") and precision in ("int8", "both"):
        manifest["recurrent_block"] = recurrent_block
    if bundled_target is not None:
        manifest["bundled_runtime"] = export_runtime(
            output / "runtime", (spec.architecture,), target=bundled_target,
            recurrent_block=manifest.get("recurrent_block"))
        build_notes = bundled_build_notes(manifest["bundled_runtime"])
    else:
        build_notes = f'''Build with the portable library (replace the library path below):
  cc -std=c11 -O3 -ffp-contract=off -fno-fast-math -I/path/to/ai_baseon_c/include -I. \\
     model.c example.c /path/to/ai_baseon_c/src/cnn.c \\
     {('/path/to/ai_baseon_c/src/' + spec.architecture + '.c ') if spec.architecture != 'cnn' else ''}/path/to/ai_baseon_c/src/platform.c -lm -o model_example

Or link libai_baseon_c.a. Automatic backend selection follows compiler target macros.'''
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    readme = f'''Generated graph: {spec.schema}, precision: {precision}.

{build_notes}

Use static {prefix}_workspace_t storage (or separately aligned caller storage), initialize it,
then call {prefix}_run with exact input elements and output capacity. Separate workspaces
are reentrant. No runtime heap, OS, UART or preprocessing is required.
Weight cache policy: {cache_policy}; cached Conv weights use {sum(layer['bytes'] for layer in cache)}
bytes plus {4 if cache else 0} bytes of initialization state (workspace query includes ABI padding).
Call init once before inference, and again after modifying workspace storage. The copy policy
copies the original int8 bytes into ordinary writable workspace arrays once and computes from
those arrays on every backend. The packed cache
accelerates supported Cortex-M DSP Conv layers; other platforms keep their native backend.
The original immutable int8 weights remain in Flash. Fully connected weights are not cached.
int8 inputs represent x = (q - {input_zero_point}) * {float(scale):.9g}.
Floating-point quantized input saturates values outside that range. Use --input-scale and
--input-zero-point for a different preprocessing contract. This exporter does not calculate FFT.
Activation policy: {activation_policy}. For calibrated CNNs, manifest.json records the ranges,
selected feature digest and sample count. Out-of-range values saturate; compare with the
dynamic export on independent validation data. Recurrent graphs reset state for each sequence.
--precision both includes both paths and both sets of buffers/weights for validation;
use int8 for a compact deployment. Preserve ordinary IEEE float semantics; do not use fast-math.
Source schema validation cannot infer arbitrary Python control flow from tensor names.
See docs/guide.md#gui in the source repository for the Model Studio workflow and verification instructions.
'''
    (output / "README.txt").write_text(readme, encoding="utf-8")
    return manifest
