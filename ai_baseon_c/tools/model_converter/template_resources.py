"""Storage rules for fixed CNN, RNN and LSTM weight layouts."""

from .budget import WIDTHS
from .linear_head import projected_head
from .model_types import ConversionError, validate_portable_storage


def quantized_weight(name):
    """ECA's short channel kernel stays FP32 in every graph."""
    return name != "eca_weight" and (name.endswith("weight") or name in ("w_ih", "w_hh"))


def eca_workspace_member(precision, static):
    """Select a float buffer that is dead between the final pool and the head."""
    if precision in ("fp32", "both"):
        return "f_b"
    return "eca_means" if static else "fc_hidden"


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
    cache = weight_cache_plan(spec, precision, cache_policy, cache_budget_bytes)
    return _workspace(spec, precision, cache_policy, activation_policy, recurrent_block, cache)


def _workspace(spec, precision, cache_policy, activation_policy, recurrent_block, cache):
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
    if projected_head(spec, precision, activation_policy):
        # ECA may still own the buffer as its channel-mean scratch.
        members = [field for field in members if field[1] != "fc_hidden_q"
                   and (field[1] != "fc_hidden" or (d.get("eca_kernel_size") and precision == "int8"))]
    if cache:
        members.append(("int32_t", "weight_cache_ready", 1))
        ctype = "int16_t" if cache_policy == "packed" else "int8_t"
        members.extend((ctype, f"conv{layer['layer']}_{cache_policy}", layer["elements"])
                       for layer in cache)
    return members


def template_resources(spec, precision, cache_policy, cache_budget_bytes, recurrent_block,
                       activation_policy, calibration_method):
    """Cost the live workspace and constant arrays without quantizing any values."""
    validate_portable_storage(spec)
    cache = weight_cache_metadata(spec, precision, cache_policy, cache_budget_bytes)
    members = _workspace(spec, precision, cache_policy, activation_policy, recurrent_block,
                         cache["layers"])
    by_array = {}
    for name, array in spec.arrays.items():
        size = 0
        if precision in ("fp32", "both") or not quantized_weight(name):
            size += int(array.nbytes)
        if precision in ("int8", "both") and quantized_weight(name):
            size += int(array.size) + int(array.shape[0]) * 4  # int8 weights + FP32 scales
            if name in ("w_ih", "w_hh"):
                size += int(array.shape[0]) * 4  # int32 affine correction row sums
        by_array[name] = size
    head = projected_head(spec, precision, activation_policy)
    if head:
        classes = spec.dimensions["num_classes"]
        by_array["fc1_weight"] -= (head.width - head.columns) * classes
        by_array["fc2_weight"] -= classes * (classes + 4)
        if precision == "int8":
            by_array["fc2_bias"] = 0
        if head.groups:
            by_array["fc1_groups"] = head.mask_bytes
    if activation_policy == "static":
        if calibration_method == "balanced" and precision == "both":
            # FP32 keeps its original classifier bias alongside the corrected INT8 bias.
            by_array["fc2_bias"] += spec.arrays["fc2_bias"].nbytes
        for layer in ("conv0", "conv1", "conv2", "fc1"):
            rows = int(spec.arrays[layer + "_weight"].shape[0])
            # Two Q28 int64 tables replace the FP32 weight scales and INT8-path bias.
            by_array[layer + "_requant"] = 16 * rows
            by_array[layer + "_weight"] -= 4 * rows
            if precision == "int8":
                by_array[layer + "_bias"] = 0
    if any(count <= 0 or count > 0x1fffffff for _, _, count in members):
        raise ConversionError("Generated buffer dimensions exceed portable 32-bit address-space bounds")
    workspace = sum(int(count) * WIDTHS[ctype] for ctype, _, count in members)
    if workspace > 0x7fffff00:
        raise ConversionError("Combined workspace exceeds portable signed 32-bit size bounds")
    return by_array, {"parameter_array_bytes": sum(by_array.values()),
                      "fp32_bn_helper_bytes": 0,
                      "workspace_bytes_lower_bound": workspace,
                      "cache_policy": cache_policy,
                      "weight_cache": cache,
                      "workspace_members": [{"type": ctype, "name": name, "elements": int(count)}
                                            for ctype, name, count in members]}
