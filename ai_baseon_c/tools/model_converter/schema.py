"""Dispatch validated PyTorch checkpoints to the appropriate model frontend."""

from collections.abc import Mapping

import numpy as np

from .model_types import (
    CNN_FEATURE_SCHEMAS, CNN_REP_SCHEMAS, GRAPH_INT8_POINTWISE, GRAPH_QUANTIZABLE_OPS,
    ConversionError, ModelSpec, can_keep_depthwise_fp32, depthwise_indices, fold_cnn_branch,
    positive_dimension, require_keys, store_folded_branch, tensor_array, validate_portable_storage,
    validate_precision,
)


def normalize_cnn_checkpoint(state, metadata):
    """Apply only training-time graph rewrites, shared by direct and file import."""
    schema = metadata.get("schema")
    source = metadata.get("source_schema")
    if source in CNN_FEATURE_SCHEMAS and schema not in ("cnn_voice_v1", "cnn_voice_gap_v1"):
        raise ConversionError(f"Folded {source} requires a CNN deployment schema")
    if schema not in CNN_FEATURE_SCHEMAS and source not in CNN_FEATURE_SCHEMAS and any(
            key in metadata for key in ("residual_blocks", "folded_residual_blocks", "eca_kernel_size")):
        raise ConversionError("Residual and ECA metadata require a supported CNN feature schema")
    if schema in CNN_REP_SCHEMAS:
        from .repconv import fold_rep_checkpoint
        return fold_rep_checkpoint(state, metadata)
    if schema == "cnn_voice_features_v1":
        from .cnn_features import fold_feature_checkpoint
        return fold_feature_checkpoint(state, metadata)
    return state, metadata


def _cnn_keys() -> tuple[set[str], set[str]]:
    """Share the compatibility signature between import hints and validation."""
    required = {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    optional: set[str] = set()
    for index in (0, 4, 8):
        required.add(f"model.{index}.weight")
        optional.add(f"model.{index}.bias")
        bn = index + 1
        required.update(
            f"model.{bn}.{suffix}"
            for suffix in ("weight", "bias", "running_mean", "running_var")
        )
        optional.add(f"model.{bn}.num_batches_tracked")
    return required, optional


def matches_cnn_weights(state: Mapping[str, object]) -> bool:
    """Only try a shape hint for the complete known Conv1d tensor signature."""
    required, optional = _cnn_keys()
    return (
        required <= state.keys() <= required | optional
        and all(getattr(state[f"model.{i}.weight"], "ndim", None) == 3 for i in (0, 4, 8))
        and all(getattr(state[f"fc{i}.weight"], "ndim", None) == 2 for i in (1, 2))
    )


def cnn_spec(state, metadata, input_length=None):
    schema = metadata.get("schema", "cnn_voice_v1")
    if schema not in ("cnn_voice_v1", "cnn_voice_gap_v1"):
        raise ConversionError("CNN requires schema=cnn_voice_v1 or cnn_voice_gap_v1")
    pooling = "global_avg" if schema == "cnn_voice_gap_v1" else "flatten"
    if metadata.get("head_pooling", pooling) != pooling:
        raise ConversionError(f"{schema} requires {pooling} head_pooling")
    required, optional = _cnn_keys()
    eca_kernel = 0
    if metadata.get("source_schema") in CNN_FEATURE_SCHEMAS:
        from .cnn_features import feature_options
        _, eca_kernel = feature_options(metadata, folded=True)
        if input_length is None and "input_length" not in metadata:
            raise ConversionError("Feature CNN needs input_length in its checkpoint or an explicit input length")
        if eca_kernel:
            required.add("eca.weight")
    require_keys(state, required, optional)
    length = positive_dimension(metadata.get("input_length", 2048) if input_length is None else input_length,
                                "input_length", 0x7fffffff)
    first_weight = tensor_array(state, "model.0.weight")
    if first_weight.ndim != 3:
        raise ConversionError("CNN weights must have shape [output][input][kernel]")
    input_channels = positive_dimension(first_weight.shape[1], "input_channels")
    channels = input_channels
    arrays = {}
    widths = [length]
    conv_shapes = []
    epsilons = metadata.get("bn_eps", [1e-5] * 3)
    if not isinstance(epsilons, (list, tuple)) or len(epsilons) != 3:
        raise ConversionError("bn_eps metadata must contain three finite positive values")
    for layer, index in enumerate((0, 4, 8)):
        weight = tensor_array(state, f"model.{index}.weight")
        if weight.ndim != 3 or weight.shape[1] != channels or weight.shape[2] != 5:
            raise ConversionError("cnn_voice_v1 requires three valid stride-1 Conv1d kernels of width 5")
        output_channels = positive_dimension(weight.shape[0], "conv output channels")
        if channels * 5 > 32896:
            raise ConversionError("Conv dot product exceeds int32 MAC safety limit 32896")
        arrays[f"conv{layer}_weight"], arrays[f"conv{layer}_bias"] = fold_cnn_branch(
            state, f"model.{index}", f"model.{index + 1}", weight, epsilons[layer])
        width = widths[-1] - 4
        if width < 2:
            raise ConversionError("Input length is too short for three conv5 + pool2 blocks")
        conv_shapes.append([output_channels, channels, 5, width, width // 2])
        widths.append(width // 2)
        channels = output_channels
    flat_size = channels if schema == "cnn_voice_gap_v1" else channels * widths[-1]
    hidden_weight = tensor_array(state, "fc1.weight")
    if hidden_weight.ndim != 2 or hidden_weight.shape[1] != flat_size:
        head_shape = "channels after global average pooling" if schema == "cnn_voice_gap_v1" else "channels*pooled_width"
        raise ConversionError(f"fc1 input must equal {head_shape}={flat_size}; "
                              "specify the actual schema and input length")
    hidden = positive_dimension(hidden_weight.shape[0], "FC hidden size")
    classes_weight = tensor_array(state, "fc2.weight")
    if classes_weight.ndim != 2 or classes_weight.shape[1] != hidden:
        raise ConversionError("fc2 weight must have shape [classes, fc1 outputs]")
    classes = positive_dimension(classes_weight.shape[0], "num_classes")
    if flat_size > 32896:
        raise ConversionError("FC dot product exceeds int32 MAC safety limit 32896")
    arrays.update(fc1_weight=hidden_weight, fc1_bias=tensor_array(state, "fc1.bias", (hidden,)),
                  fc2_weight=classes_weight, fc2_bias=tensor_array(state, "fc2.bias", (classes,)))
    dimensions = {"input_channels": input_channels, "input_length": length,
                  "input_elements": input_channels * length, "num_classes": classes,
                  "hidden_size": hidden, "flatten_size": flat_size, "conv_shapes": conv_shapes}
    if eca_kernel:
        dimensions["eca_kernel_size"] = eca_kernel
        arrays["eca_weight"] = tensor_array(state, "eca.weight", (1, 1, eca_kernel)).reshape(eca_kernel)
    return ModelSpec("cnn", schema, dimensions, arrays, dict(metadata))


def recurrent_spec(state, metadata, architecture, seq_length=None, explicit=False):
    supported_schema = "rnn_tanh_v1" if architecture == "rnn" else "lstm_ifgo_v1"
    if metadata.get("schema", supported_schema) != supported_schema:
        raise ConversionError(f"{architecture} requires schema={supported_schema}")
    # Plain state_dict cannot distinguish tanh from relu RNN, so auto requires schema metadata.
    if architecture == "rnn" and not explicit and metadata.get("schema") != "rnn_tanh_v1":
        raise ConversionError("RNN state_dict does not encode its activation: declare "
                              "--architecture rnn for the supported tanh graph or save schema=rnn_tanh_v1")
    if metadata.get("nonlinearity", "tanh") != "tanh":
        raise ConversionError("Only tanh RNN is supported")
    prefix = next((key[:-len("weight_ih_l0")] for key in state if key.endswith("weight_ih_l0")), None)
    if prefix is None:
        raise ConversionError("Missing recurrent weight_ih_l0")
    head_prefix = next((p for p in ("head.", "fc.", "classifier.")
                        if p + "weight" in state), None)
    if head_prefix is None:
        raise ConversionError("Supported recurrent classifiers require head.weight/head.bias (or fc/classifier)")
    recurrent = [prefix + name for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")]
    require_keys(state, recurrent + [head_prefix + "weight", head_prefix + "bias"])
    w_ih = tensor_array(state, recurrent[0])
    w_hh = tensor_array(state, recurrent[1])
    if w_ih.ndim != 2 or w_hh.ndim != 2:
        raise ConversionError("Recurrent weights must be matrices")
    hidden = positive_dimension(w_hh.shape[1], "hidden_size")
    gates = 4 if architecture == "lstm" else 1
    if w_ih.shape[0] != gates * hidden or w_hh.shape[0] != gates * hidden:
        raise ConversionError(f"{architecture} requires {gates}*hidden rows; stacked, projection "
                              "and bidirectional graphs are unsupported")
    input_size = positive_dimension(w_ih.shape[1], "input_size")
    seq = positive_dimension(metadata.get("seq_length") if seq_length is None else seq_length,
                             "seq_length", 0x7fffffff)
    out_w = tensor_array(state, head_prefix + "weight")
    if out_w.ndim != 2 or out_w.shape[1] != hidden:
        raise ConversionError("Classifier input must equal hidden_size")
    classes = positive_dimension(out_w.shape[0], "num_classes")
    arrays = {"w_ih": w_ih, "w_hh": w_hh, "out_weight": out_w,
              "out_bias": tensor_array(state, head_prefix + "bias", (classes,))}
    b_ih = tensor_array(state, recurrent[2], (gates * hidden,))
    b_hh = tensor_array(state, recurrent[3], (gates * hidden,))
    if architecture == "lstm":
        arrays["bias"] = (b_ih + b_hh).astype(np.float32)
        if not np.all(np.isfinite(arrays["bias"])):
            raise ConversionError("Merged LSTM bias overflowed float32")
    else:
        arrays.update(b_ih=b_ih, b_hh=b_hh)
    return ModelSpec(architecture, f"{architecture}_{'tanh' if gates == 1 else 'ifgo'}_v1",
                     {"input_size": input_size, "hidden_size": hidden, "seq_length": seq,
                      "input_elements": input_size * seq, "num_classes": classes}, arrays,
                     dict(metadata))


def parse_spec(state, metadata, architecture="auto", input_length=None, seq_length=None):
    if architecture not in ("auto", "graph", "cnn", "rnn", "lstm"):
        raise ConversionError(f"Unsupported architecture {architecture}")
    if metadata.get("schema") == "torch_graph_v1":
        if architecture not in ("auto", "graph"):
            raise ConversionError("This checkpoint contains a torch_graph_v1 graph. Select auto or graph.")
        if input_length is not None or seq_length is not None:
            raise ConversionError("Graph input shape is fixed in the checkpoint. To change it, "
                                  "call save_graph_checkpoint with a new example_input.")
        from .graph_ir import parse_graph
        return parse_graph(state, metadata)
    graph_hint = ("A state_dict stores tensors only. To export a custom model, restore its weights "
                  "in the training environment and call save_graph_checkpoint with the model and an example input.")
    if architecture == "graph":
        raise ConversionError("Expected a torch_graph_v1 checkpoint. " + graph_hint)
    state, metadata = normalize_cnn_checkpoint(state, metadata)
    if architecture == "auto":
        if metadata.get("schema") in ("cnn_voice_v1", "cnn_voice_gap_v1") or matches_cnn_weights(state):
            architecture = "cnn"
        else:
            hh = next((value for key, value in state.items() if key.endswith("weight_hh_l0")), None)
            if hh is None or hh.ndim != 2 or hh.shape[1] == 0:
                raise ConversionError("Cannot identify a supported CNN/RNN/LSTM state_dict. " + graph_hint)
            ratio = hh.shape[0] // hh.shape[1]
            architecture = {1: "rnn", 4: "lstm"}.get(ratio)
            if architecture is None:
                raise ConversionError("Unsupported recurrent gate dimensions")
        explicit = False
    else:
        explicit = True
    try:
        if architecture == "cnn":
            spec = cnn_spec(state, metadata, input_length)
        else:
            spec = recurrent_spec(state, metadata, architecture, seq_length, explicit)
    except ConversionError as error:
        if metadata.get("schema") is None:
            raise ConversionError(f"{error}. {graph_hint}") from error
        raise
    validate_portable_storage(spec)
    return spec
