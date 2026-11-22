"""Emit typed, reentrant, caller-owned C workspaces and immutable model parameters."""

import json
from pathlib import Path
import re

import numpy as np

from library_sources import RUNTIME_TARGETS, bundled_build_notes, export_runtime
from .quantization import quantize_rows
from .schema import ConversionError, validate_portable_storage


def float_literal(value):
    text = format(float(np.float32(value)), ".9g")
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def c_array(name, array):
    array = np.asarray(array)
    if array.dtype == np.float32:
        ctype, values = "float", [float_literal(v) for v in array.reshape(-1)]
    else:
        ctype = "int8_t" if array.dtype == np.int8 else "int32_t"
        values = [str(int(v)) for v in array.reshape(-1)]
    lines = [f"static const {ctype} {name}[{array.size}] = {{"]
    for start in range(0, len(values), 8):
        lines.append("    " + ", ".join(values[start:start + 8]) + ",")
    return "\n".join(lines + ["};\n"])


def quantize_parameters(spec, weight_scaling="maxabs", mse_min_ratio=0.5, mse_steps=101):
    quantized, metrics = {}, {}
    for name, array in spec.arrays.items():
        if name.endswith("weight") or name in ("w_ih", "w_hh"):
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
    cache = weight_cache_plan(spec, precision, cache_policy, cache_budget_bytes)
    if cache:
        members.append(("int32_t", "weight_cache_ready", 1))
        ctype = "int16_t" if cache_policy == "packed" else "int8_t"
        members.extend((ctype, f"conv{layer['layer']}_{cache_policy}", layer["elements"])
                       for layer in cache)
    return members


def emit_header(spec, prefix, precision, members):
    upper = prefix.upper()
    declarations = []
    def entry_doc(description):
        return (f"/**\n * @brief {description}\n"
                " * @param input [in] Complete contiguous input, disjoint from workspace/logits.\n"
                f" * @param input_elements [in] Exactly {upper}_INPUT_ELEMENTS.\n"
                f" * @param logits [out] At least {upper}_OUTPUT_ELEMENTS floats.\n"
                " * @param logits_capacity [in] Actual logits capacity in float elements.\n"
                " * @param workspace [in,out] Complete aligned storage; separate for each caller.\n"
                " * @return CNN_NORMAL or a CNN pointer/data error. States reset for each call.\n */\n")
    if precision in ("fp32", "both"):
        declarations.append(entry_doc("Run the FP32 graph; finite input and output are required.") +
                            f"int32_t {prefix}_run_fp32(const float *input, size_t input_elements,\n"
                            f"                          float *logits, size_t logits_capacity,\n"
                            f"                          {prefix}_workspace_t *workspace);")
    if precision in ("int8", "both"):
        declarations.extend((entry_doc("Run prequantized uint8 input using the manifest scale/zero point.") +
                             f"int32_t {prefix}_run_int8(const uint8_t *input, size_t input_elements,\n"
                             f"                          float *logits, size_t logits_capacity,\n"
                             f"                          {prefix}_workspace_t *workspace);",
                             entry_doc("Quantize finite float input, then run the int8 graph.") +
                             f"int32_t {prefix}_run_quantized(const float *input, size_t input_elements,\n"
                             f"                               float *logits, size_t logits_capacity,\n"
                             f"                               {prefix}_workspace_t *workspace);"))
    fields = "\n".join(f"    {ctype} {name}[{count}];" for ctype, name, count in members)
    declarations_text = "\n".join(declarations)
    return f'''/**
 * @file model.h
 * @brief Generated {spec.schema} model. Parameters are immutable; each caller owns its workspace.
 */
#ifndef AI_GENERATED_{upper}_MODEL_H_
#define AI_GENERATED_{upper}_MODEL_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define {upper}_INPUT_ELEMENTS {spec.dimensions["input_elements"]}u
#define {upper}_OUTPUT_ELEMENTS {spec.dimensions["num_classes"]}u

typedef struct {prefix}_workspace {{
{fields}
}} {prefix}_workspace_t;

/** @brief Query workspace bytes including padding. @return Bytes on this target ABI. */
size_t {prefix}_workspace_size(void);
/** @brief Query workspace alignment. @return Required alignment in bytes on this target ABI. */
size_t {prefix}_workspace_alignment(void);
/**
 * @brief Validate storage, clear states and initialize optional weight caches once.
 * @param workspace [in,out] Caller storage aligned to the queried requirement.
 * @param workspace_bytes [in] Actual capacity in bytes, at least the queried size.
 * @return CNN_NORMAL or a CNN pointer/data error.
 */
int32_t {prefix}_init({prefix}_workspace_t *workspace, size_t workspace_bytes);
/**
 * @brief Infer one batch-free input. Recurrent states start at zero for each call.
 * @param input [in] Contiguous channel-major CNN or [time][feature] recurrent input.
 * @param input_elements [in] Must equal {upper}_INPUT_ELEMENTS exactly.
 * @param logits [out] Output logits; disjoint from input and workspace.
 * @param logits_capacity [in] At least {upper}_OUTPUT_ELEMENTS float elements.
 * @param workspace [in,out] Initialized, aligned caller-owned storage; no concurrent reuse.
 * @return CNN_NORMAL on success; CNN_POINTER_NULL/CNN_DATA_EXCEPTION on invalid input.
 * Float inputs and results must be finite. Separate workspaces support concurrent callers.
 */
int32_t {prefix}_run(const float *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {prefix}_workspace_t *workspace);
{declarations_text}

#ifdef __cplusplus
}}
#endif
#endif
'''


def emit_common(prefix, cache=()):
    initialization = ""
    if cache:
        calls = []
        for layer in cache:
            index = layer["layer"]
            if layer["policy"] == "copy":
                calls.append(f"    memcpy(workspace->conv{index}_copy, {prefix}_conv{index}_weight_q, "
                             f"sizeof(workspace->conv{index}_copy));")
                continue
            calls.append(f'''    {{
        const conv2d_filter_i8_t filter = {{1u, 5u, {layer['kernel_elements'] // 5}u,
            {layer['output_channels']}u, {prefix}_conv{index}_weight_q, NULL, NULL}};
        const int32_t status = conv2d_int8_pack_weights(&filter,
            workspace->conv{index}_packed, sizeof(workspace->conv{index}_packed));
        if (status != CNN_NORMAL) {{
            return status;
        }}
    }}''')
        initialization = "\n".join(calls) + "\n    workspace->weight_cache_ready[0] = 1;\n"
    return f'''
typedef struct {prefix}_aligned_probe {{
    uint8_t byte;
    {prefix}_workspace_t workspace;
}} {prefix}_aligned_probe_t;
typedef struct {prefix}_float_probe {{
    uint8_t byte;
    float value;
}} {prefix}_float_probe_t;

size_t {prefix}_workspace_size(void)
{{
    return sizeof({prefix}_workspace_t);
}}

size_t {prefix}_workspace_alignment(void)
{{
    return offsetof({prefix}_aligned_probe_t, workspace);
}}

int32_t {prefix}_init({prefix}_workspace_t *workspace, size_t workspace_bytes)
{{
    if (workspace == NULL) {{
        return CNN_POINTER_NULL;
    }}
    if (workspace_bytes < sizeof(*workspace)
        || (uintptr_t)workspace % {prefix}_workspace_alignment() != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}
    memset(workspace, 0, sizeof(*workspace));
{initialization}\
    return CNN_NORMAL;
}}

static int32_t {prefix}_overlaps(const void *first, size_t first_bytes,
                               const void *second, size_t second_bytes)
{{
    const uintptr_t first_address = (uintptr_t)first;
    const uintptr_t second_address = (uintptr_t)second;
    if (first_address > UINTPTR_MAX - first_bytes || second_address > UINTPTR_MAX - second_bytes) {{
        return 1;
    }}
    return first_address < second_address + second_bytes
        && second_address < first_address + first_bytes;
}}

static int32_t {prefix}_check(const void *input, size_t input_bytes,
                            float *logits, size_t capacity, {prefix}_workspace_t *workspace)
{{
    if (input == NULL || logits == NULL || workspace == NULL) {{
        return CNN_POINTER_NULL;
    }}
    if (capacity < {prefix.upper()}_OUTPUT_ELEMENTS
        || (uintptr_t)logits % offsetof({prefix}_float_probe_t, value) != 0u
        || (uintptr_t)workspace % {prefix}_workspace_alignment() != 0u
        || {prefix}_overlaps(input, input_bytes, workspace, sizeof(*workspace))
        || {prefix}_overlaps(logits, {prefix.upper()}_OUTPUT_ELEMENTS * sizeof(float),
                            workspace, sizeof(*workspace))
        || {prefix}_overlaps(input, input_bytes, logits,
                            {prefix.upper()}_OUTPUT_ELEMENTS * sizeof(float))) {{
        return CNN_DATA_EXCEPTION;
    }}
    return CNN_NORMAL;
}}

static int32_t {prefix}_finite(const float *values, size_t elements)
{{
    if ((uintptr_t)values % offsetof({prefix}_float_probe_t, value) != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}
    for (size_t index = 0; index < elements; index++) {{
        if (!isfinite(values[index])) {{
            return CNN_DATA_EXCEPTION;
        }}
    }}
    return CNN_NORMAL;
}}
'''


def emit_cnn(spec, prefix, precision, scale, zero_point, cache=(), calibration=None):
    d, code = spec.dimensions, []
    p = prefix
    if precision in ("int8", "both"):
        for i, shape in enumerate(d["conv_shapes"]):
            out_ch, in_ch = shape[:2]
            params = "NULL, NULL" if calibration else f"{p}_conv{i}_weight_scale, {p}_conv{i}_bias"
            code.append(f"static const conv2d_filter_i8_t {p}_conv{i} = "
                        f"{{1u, 5u, {in_ch}u, {out_ch}u, {p}_conv{i}_weight_q, "
                        f"{params}}};")
        code.append(f'''
int32_t {p}_run_int8(const uint8_t *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    int32_t status;
    quant_param_t activation = {{{float_literal(scale)}, {zero_point}}};
    conv2d_data_i8_t feature = {{1u, {d['input_length']}u, {d['input_channels']}u,
                                (uint8_t *)input}};
    conv2d_data_i8_t output = {{0u, 0u, 0u, workspace != NULL ? workspace->q_a : NULL}};
    conv2d_config_i8_t config = {{1u, 0u, &{p}_conv0, activation, {0 if calibration else 1}, &activation}};
    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
    status = {p}_check(input, input_elements, logits, logits_capacity, workspace);
    if (status != CNN_NORMAL) {{
        return status;
    }}
''')
        if cache:
            code.append('''    if (workspace->weight_cache_ready[0] != 1) {
        return CNN_DATA_EXCEPTION;
    }''')
        packed_layers = {layer["layer"] for layer in cache if layer["policy"] == "packed"}
        copy_layers = {layer["layer"] for layer in cache if layer["policy"] == "copy"}
        for i in range(3):
            target = "q_a" if i % 2 == 0 else "q_b"
            if calibration:
                out_scale = float_literal(calibration["layers"][f"conv{i}"]["scale"])
                packed = (f"NN_HAS_ARM_DSP ? workspace->conv{i}_packed : NULL, "
                          f"NN_HAS_ARM_DSP ? sizeof(workspace->conv{i}_packed) : 0u"
                          if i in packed_layers else "NULL, 0u")
                call = f'''    const cnn_static_conv_params_t params{i} =
        {{{p}_conv{i}_q28, {d['conv_shapes'][i][0]}u, {packed}}};
    activation.scale = {out_scale};
    activation.zp = 0;
    status = conv2d_int8_maxpool2_run_static(&feature, &config, &output,
                                            sizeof(workspace->{target}), &params{i});'''
            elif i in packed_layers:
                call = f'''    {{
        const conv2d_packed_context_t packed = {{workspace->conv{i}_packed,
            sizeof(workspace->conv{i}_packed), workspace->accumulators,
            sizeof(workspace->accumulators)}};
        status = conv2d_int8_maxpool2_run_packed(&feature, &config, &output, &packed);
    }}'''
            else:
                call = '''    status = conv2d_int8_maxpool2_run_with_scratch(&feature, &config, &output,
                                                 workspace->accumulators,
                                                 sizeof(workspace->accumulators));'''
            if i in copy_layers:
                filter_setup = (f"    conv2d_filter_i8_t ram_conv{i} = {p}_conv{i};\n"
                                f"    ram_conv{i}.data = workspace->conv{i}_copy;\n"
                                f"    config.filter = &ram_conv{i};")
            else:
                filter_setup = f"    config.filter = &{p}_conv{i};"
            code.append(f'''{filter_setup}
    config.in_act = activation;
    output.data = workspace->{target};
{call}
    if (status != CNN_NORMAL) {{
        return status;
    }}
    feature = output;''')
        if spec.schema == "cnn_voice_gap_v1":
            code.append('''    status = cnn_global_avgpool1d_u8(feature.data, feature.channel, feature.col,
                                     sizeof(workspace->q_a));
    if (status != CNN_NORMAL) {
        return status;
    }''')
        if calibration:
            head = calibration["layers"]["fc1"]
            code.append(f'''    status = linear_int8_q28(feature.data, {d['flatten_size']}u, {p}_fc1_weight_q,
                             {p}_fc1_q28, {d['hidden_size']}u, workspace->fc_hidden_q);
    if (status != CNN_NORMAL) {{
        return status;
    }}
    activation.scale = {float_literal(head['scale'])};
    activation.zp = {head['zero_point']};''')
        else:
            code.append(f'''    status = linear_int8(feature.data, {d['flatten_size']}u, {p}_fc1_weight_q,
                         {p}_fc1_weight_scale, {p}_fc1_bias, {d['hidden_size']}u,
                         activation.scale, activation.zp, workspace->fc_hidden);
    if (status != CNN_NORMAL) {{
        return status;
    }}
    float minimum = workspace->fc_hidden[0];
    float maximum = minimum;
    for (size_t index = 0; index < {d['hidden_size']}u; index++) {{
        const float value = workspace->fc_hidden[index];
        if (!isfinite(value)) {{
            return CNN_DATA_EXCEPTION;
        }}
        if (value < minimum) {{
            minimum = value;
        }}
        if (value > maximum) {{
            maximum = value;
        }}
    }}
    activation.scale = fmaxf((maximum - minimum) / 255.0f, 1e-9f);
    if (!isfinite(activation.scale)) {{
        return CNN_DATA_EXCEPTION;
    }}
    if (maximum - minimum < 255.0f * 1e-9f) {{
        /* Preserve a nonzero constant rather than collapsing it into the epsilon floor. */
        const float magnitude = fmaxf(fabsf(minimum), fabsf(maximum));
        activation.scale = magnitude > 1e-9f ? magnitude / 128.0f : 1e-9f;
        activation.zp = minimum < 0.0f ? 255 : 0;
    }} else {{
        /* A uint8 affine range must include real zero. Clamping zp alone would
         * clip same-sign vectors, e.g. [1,2] into the representable range [0,1]. */
        minimum = fminf(minimum, 0.0f);
        maximum = fmaxf(maximum, 0.0f);
        activation.scale = fmaxf((maximum - minimum) / 255.0f, 1e-9f);
        const float zero_point = fminf(fmaxf(-minimum / activation.scale, 0.0f), 255.0f);
        activation.zp = (int)lrintf(zero_point);
    }}
    quantize_u8(workspace->fc_hidden, {d['hidden_size']}u, activation.scale, activation.zp,
                workspace->fc_hidden_q);''')
        head_bias = "fc2_bias_static" if calibration and "classifier_bias_adjustment" in calibration else "fc2_bias"
        code.append(f'''    status = linear_int8(workspace->fc_hidden_q, {d['hidden_size']}u, {p}_fc2_weight_q,
                         {p}_fc2_weight_scale, {p}_{head_bias}, {d['num_classes']}u,
                         activation.scale, activation.zp, logits);
    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    if precision in ("fp32", "both"):
        for i, shape in enumerate(d["conv_shapes"]):
            out_ch, in_ch = shape[:2]
            code.append(f'''static const conv1d_folded_filter_t {p}_float_conv{i} =
    {{5u, {in_ch}u, {out_ch}u, {p}_conv{i}_weight, {p}_conv{i}_bias}};''')
        code.append(f'''
int32_t {p}_run_fp32(const float *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    int32_t status;
    conv2d_data_t feature = {{1u, {d['input_length']}u, {d['input_channels']}u, (float *)input}};
    conv2d_data_t output = {{0u, 0u, 0u, NULL}};
    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
    status = {p}_check(input, input_elements * sizeof(float), logits, logits_capacity, workspace);
    if (status != CNN_NORMAL || {p}_finite(input, input_elements) != CNN_NORMAL) {{
        return status != CNN_NORMAL ? status : CNN_DATA_EXCEPTION;
    }}
''')
        for i in range(3):
            target = "f_a" if i % 2 == 0 else "f_b"
            code.append(f'''    output.data = workspace->{target};
    status = conv1d_fp32_relu_maxpool2(&feature, &{p}_float_conv{i}, &output,
                                       sizeof(workspace->{target}) / sizeof(float));
    if (status != CNN_NORMAL) {{
        return status;
    }}
    feature = output;''')
        if spec.schema == "cnn_voice_gap_v1":
            code.append('''    status = cnn_global_avgpool1d_f32(feature.data, feature.channel, feature.col,
                                      sizeof(workspace->f_a) / sizeof(float));
    if (status != CNN_NORMAL) {
        return status;
    }''')
        code.append(f'''    linear_param_t head1 = {{{d['flatten_size']}u, {d['hidden_size']}u,
                             (float *){p}_fc1_weight, (float *){p}_fc1_bias}};
    linear_param_t head2 = {{{d['hidden_size']}u, {d['num_classes']}u,
                             (float *){p}_fc2_weight, (float *){p}_fc2_bias}};
    status = linear_layer(feature.data, &head1, workspace->float_hidden);
    if (status != CNN_NORMAL) {{
        return status;
    }}
    status = linear_layer(workspace->float_hidden, &head2, logits);
    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    return "\n".join(code)


def emit_recurrent(spec, prefix, precision, scale, zero_point, recurrent_block=1):
    d, p, kind = spec.dimensions, prefix, spec.architecture
    i, h, c, t = (d[key] for key in ("input_size", "hidden_size", "num_classes", "seq_length"))
    code = []
    if precision in ("fp32", "both"):
        biases = f"{p}_b_ih, {p}_w_hh, {p}_b_hh" if kind == "rnn" else f"{p}_w_hh, {p}_bias"
        code.append(f'''static const {kind}_fp32_param_t {p}_float_parameters =
    {{{i}u, {h}u, {p}_w_ih, {biases}}};
static const {kind}_out_fp32_t {p}_float_head =
    {{{h}u, {c}u, {p}_out_weight, {p}_out_bias}};

int32_t {p}_run_fp32(const float *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    int32_t status;
    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
    status = {p}_check(input, input_elements * sizeof(float), logits, logits_capacity, workspace);
    if (status != CNN_NORMAL || {p}_finite(input, input_elements) != CNN_NORMAL) {{
        return status != CNN_NORMAL ? status : CNN_DATA_EXCEPTION;
    }}
    status = {kind}_classify_fp32(&{p}_float_parameters, &{p}_float_head, input, {t}u,
                                 {f"workspace->cell, {h}u, " if kind == "lstm" else ""}workspace->hidden,
                                 {min(t, 2) * h}u, logits);
    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    if precision in ("int8", "both"):
        biases = (f"{p}_b_ih, {p}_w_hh_q, {p}_w_hh_scale, {p}_w_hh_rowsum, {p}_b_hh"
                  if kind == "rnn" else
                  f"{p}_w_hh_q, {p}_w_hh_scale, {p}_w_hh_rowsum, {p}_bias")
        projection = (f"workspace->input_projection, {h * (2 if kind == 'rnn' else 8)}u"
                      if recurrent_block == 2 and t >= 2 else "NULL, 0u")
        code.append(f'''static const {kind}_int8_param_t {p}_int8_parameters =
    {{{i}u, {h}u, {p}_w_ih_q, {p}_w_ih_scale, {p}_w_ih_rowsum, {biases}}};
static const {kind}_out_int8_t {p}_int8_head =
    {{{h}u, {c}u, {p}_out_weight_q, {p}_out_weight_scale, {p}_out_bias}};

int32_t {p}_run_int8(const uint8_t *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    int32_t status;
    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
    status = {p}_check(input, input_elements, logits, logits_capacity, workspace);
    if (status != CNN_NORMAL) {{
        return status;
    }}
    status = {kind}_classify_int8(&{p}_int8_parameters, &{p}_int8_head, input, {t}u,
                                 {float_literal(scale)}, {zero_point}, workspace->hidden_q, {h}u,
                                 workspace->int8_work, {h if kind == "rnn" else 2*h}u,
                                 {projection}, logits);
    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    return "\n".join(code)


def emit_entry_points(prefix, precision, scale, zero_point):
    p = prefix
    code = []
    if precision in ("int8", "both"):
        code.append(f'''
int32_t {p}_run_quantized(const float *input, size_t input_elements,
                         float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    int32_t status;
    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
    status = {p}_check(input, input_elements * sizeof(float), logits, logits_capacity, workspace);
    if (status != CNN_NORMAL) {{
        return status;
    }}
    if ((uintptr_t)input % offsetof({p}_float_probe_t, value) != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}
    /* Validate and quantize in one pass. Divide in float before rounding,
     * exactly as quantize_u8; reciprocal multiplication can change ties. */
    for (size_t index = 0; index < input_elements; index++) {{
        const float value = input[index];
        if (!isfinite(value)) {{
            return CNN_DATA_EXCEPTION;
        }}
        const float normalized = value / {float_literal(scale)};
        if (normalized <= {float_literal(-zero_point)}) {{
            workspace->input_q[index] = 0u;
        }} else if (normalized >= {float_literal(255 - zero_point)}) {{
            workspace->input_q[index] = 255u;
        }} else {{
            workspace->input_q[index] = (uint8_t)((int32_t)lrintf(normalized) + {zero_point});
        }}
    }}
    /* input_q is owned by this wrapper, so copy-free internal dispatch bypasses its alias check. */
    uint8_t *quantized_input = workspace->input_q;
''')
        # The public int8 entry rejects any overlap. Its input_q member is deliberate internal overlap:
        # use a dedicated internal inference helper generated by a later replacement in emit_model.
        code.append(f'''    return {p}_infer_int8(quantized_input, input_elements,
                            logits, logits_capacity, workspace);
}}
''')
    delegate = "run_quantized" if precision == "int8" else "run_fp32"
    code.append(f'''
int32_t {p}_run(const float *input, size_t input_elements,
               float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    return {p}_{delegate}(input, input_elements, logits, logits_capacity, workspace);
}}
''')
    return "\n".join(code)


def emit_model(spec, output_dir, prefix="ai_model", precision="int8", input_scale=1 / 255,
               input_zero_point=0, checkpoint_sha256=None, weight_scaling="maxabs",
               mse_min_ratio=0.5, mse_steps=101, cache_policy="none", cache_budget_bytes=None,
               activation_policy="dynamic", calibration_data=None, calibration_samples=256,
               recurrent_block=1, calibration_method="minmax", calibration_protected_classes=None,
               bundled_target=None):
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
    try:
        quantized, metrics = quantize_parameters(spec, weight_scaling, mse_min_ratio, mse_steps)
    except ValueError as error:
        raise ConversionError(str(error)) from error
    arrays = {}
    for name, value in spec.arrays.items():
        if precision in ("fp32", "both") or not (name.endswith("weight") or name in ("w_ih", "w_hh")):
            arrays[name] = value
    if precision in ("int8", "both"):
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
        for layer in tables:
            del arrays[layer + "_weight_scale"]
            if precision == "int8":
                del arrays[layer + "_bias"]
    include_dir = "runtime" if bundled_target is not None else "ai_baseon_c"
    source = [f'''/** @file model.c @brief Generated {spec.schema} parameters and graph. */
#include "model.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "{include_dir}/cnn.h"
#include "{include_dir}/nn_platform.h"
''' + (f'#include "{include_dir}/{spec.architecture}.h"\n' if spec.architecture != "cnn" else "")]
    source.extend(c_array(prefix + "_" + name, value) for name, value in arrays.items())
    for layer, table in tables.items():
        source.append(f"static const cnn_requant_q28_t {prefix}_{layer}_q28[{len(table)}] = {{")
        source.extend(f"    {{{int(a)}LL, {int(b)}LL}}," for a, b in table)
        source.append("};")
    source.append(emit_common(prefix, cache))
    graph = (emit_cnn(spec, prefix, precision, scale, input_zero_point, cache, calibration)
             if spec.architecture == "cnn"
             else emit_recurrent(spec, prefix, precision, scale, input_zero_point, recurrent_block=recurrent_block))
    if precision in ("int8", "both"):
        # Expose a strict checked public API and use an internal graph for float->q dispatch.
        graph = graph.replace(f"int32_t {prefix}_run_int8(", f"static int32_t {prefix}_infer_int8(", 1)
        start = graph.index(f"    status = {prefix}_check(input, input_elements, logits, logits_capacity, workspace);")
        end = graph.index("    }", start) + len("    }")
        graph = graph[:start] + "    (void)logits_capacity;" + graph[end:]
        public = f'''
int32_t {prefix}_run_int8(const uint8_t *input, size_t input_elements,
                         float *logits, size_t logits_capacity, {prefix}_workspace_t *workspace)
{{
    if (input_elements != {prefix.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
    const int32_t status = {prefix}_check(input, input_elements, logits, logits_capacity, workspace);
    if (status != CNN_NORMAL) {{
        return status;
    }}
    return {prefix}_infer_int8(input, input_elements, logits, logits_capacity, workspace);
}}
'''
        graph += public
    source.extend((graph, emit_entry_points(prefix, precision, scale, input_zero_point)))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.h").write_text(emit_header(spec, prefix, precision, members), encoding="utf-8")
    (output / "model.c").write_text("\n".join(source), encoding="utf-8")
    example = f'''/** @file example.c @brief Minimal hosted example; replace input with application features. */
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
               index + 1u == {prefix.upper()}_OUTPUT_ELEMENTS ? '\\n' : ' ');
    }}
    return 0;
}}
'''
    (output / "example.c").write_text(example, encoding="utf-8")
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
    if spec.metadata.get("source_schema") == "cnn_voice_rep_v1":
        manifest["source_schema"] = "cnn_voice_rep_v1"
        manifest["branch_folding"] = "Three parallel temporal Conv5/BN and centered Conv1/BN pairs merged before PTQ."
    if calibration:
        manifest["activation_calibration"] = calibration
        manifest["activation_quantization"] = "Dataset min/max including zero; per-channel Q28 Conv and FC1."
        if calibration_method == "balanced":
            manifest["activation_quantization"] = ("Class-balanced activation reconstruction MSE; per-channel Q28 "
                                                   "Conv and FC1; calibrated FP32 classifier bias on the INT8 path.")
    if spec.architecture in ("rnn", "lstm") and precision in ("int8", "both"):
        manifest["recurrent_block"] = recurrent_block
    if bundled_target is not None:
        manifest["bundled_runtime"] = export_runtime(
            output / "runtime", (spec.architecture,), target=bundled_target,
            recurrent_block=manifest.get("recurrent_block"))
        build_notes = bundled_build_notes(manifest["bundled_runtime"])
    else:
        build_notes = f'''Build with the portable library (replace the library path below):
  cc -std=c99 -O3 -ffp-contract=off -fno-fast-math -I/path/to/ai_baseon_c/include -I. \\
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
