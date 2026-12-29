"""Load tensors safely; never import user training scripts to unpickle a model."""

from collections.abc import Mapping
import hashlib
from pathlib import Path

import torch
from torch import nn

from .schema import ConversionError, normalize_cnn_checkpoint


class CNNVoiceClassifier(nn.Module):
    """Allowlisted identity for serialized CNNVoiceClassifier modules."""

    def forward(self, values):
        values = self.model(values)
        return self.fc2(self.dropout(self.fc1(values.reshape(values.shape[0], -1))))


# The serialized class name includes the module where it was defined.
CNNVoiceClassifier.__module__ = "__main__"


def validate_cnn_module(module):
    if type(module) is not CNNVoiceClassifier:
        raise ConversionError("Full-module import supports CNNVoiceClassifier. For other models, "
                              "capture the architecture and example input with save_graph_checkpoint.")
    expected = (nn.Conv1d, nn.BatchNorm1d, nn.ReLU, nn.MaxPool1d,
                nn.Conv1d, nn.BatchNorm1d, nn.ReLU, nn.MaxPool1d,
                nn.Conv1d, nn.BatchNorm1d, nn.ReLU, nn.MaxPool1d, nn.Flatten)
    if type(module.model) is not nn.Sequential or len(module.model) != len(expected):
        raise ConversionError("CNN module does not match the supported 13-stage graph")
    for index, (layer, layer_type) in enumerate(zip(module.model, expected)):
        if type(layer) is not layer_type:
            raise ConversionError(f"Unsupported CNN stage {index}: {type(layer).__name__}")
        if layer_type is nn.Conv1d:
            if (layer.kernel_size != (5,) or layer.stride != (1,) or layer.padding != (0,)
                    or layer.dilation != (1,) or layer.groups != 1
                    or layer.padding_mode != "zeros"):
                raise ConversionError("Only valid conv5 stride1 dilation1 groups1 is supported")
        elif layer_type is nn.BatchNorm1d:
            if not layer.track_running_stats or not layer.affine:
                raise ConversionError("BatchNorm requires affine parameters and running statistics")
        elif layer_type is nn.MaxPool1d:
            if (layer.kernel_size != 2 or layer.stride != 2 or layer.padding != 0
                    or layer.dilation != 1 or layer.ceil_mode or layer.return_indices):
                raise ConversionError("Only floor maxpool2 stride2 is supported")
        elif layer_type is nn.Flatten:
            if layer.start_dim != 1 or layer.end_dim != -1:
                raise ConversionError("CNN Flatten must flatten all non-batch dimensions")
    if type(module.fc1) is not nn.Linear or type(module.fc2) is not nn.Linear:
        raise ConversionError("CNN classifier requires two Linear layers")
    if type(module.dropout) is not nn.Dropout:
        raise ConversionError("CNN dropout must be nn.Dropout (removed only in eval mode)")
    if set(module._modules) != {"model", "dropout", "fc1", "fc2"}:
        raise ConversionError("CNN contains unsupported extra modules")
    return {"schema": "cnn_voice_v1", "input_length": 2048,
            "bn_eps": [module.model[index].eps for index in (1, 5, 9)]}


def tensor_state(checkpoint):
    """Extract one tensor mapping without guessing between competing snapshots."""
    if not isinstance(checkpoint, Mapping):
        raise ConversionError("Expected a state_dict or checkpoint wrapping a tensor state_dict")
    names = [name for name in ("state_dict", "model_state_dict") if name in checkpoint]
    for key in ("model", "net", "weights"):
        model = checkpoint.get(key)
        if isinstance(model, Mapping) and model and all(isinstance(v, torch.Tensor) for v in model.values()):
            names.append(key)
    if len(names) > 1:
        raise ConversionError("Ambiguous checkpoint: export only one model weight mapping")
    state = checkpoint[names[0]] if names else checkpoint
    if not isinstance(state, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ConversionError("state_dict must map string keys to tensors only")
    return state


def unwrap_state(state, expected=None):
    """Only remove complete wrapper levels. The factory's exact keys take precedence."""
    if not state:
        return state
    target = set(expected) if expected is not None else None
    for _ in range(4):
        if target is not None and set(state) == target:
            return state
        prefix = next((p for p in ("module.", "_orig_mod.")
                       if all(key.startswith(p) for key in state)), None)
        if prefix is None:
            break
        state = {key[len(prefix):]: value for key, value in state.items()}
    return state


def load_weights(path: Path):
    """Use the format's restricted loader, never retry safetensors as a pickle."""
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise ConversionError("Install safetensors to read .safetensors files") from exc
        # Studio keeps the session alive. Do not pin the user's file mapping on Windows.
        with safe_open(str(path), framework="pt", device="cpu") as data:
            return {key: data.get_tensor(key).clone() for key in data.keys()}
    return torch.load(path, map_location="cpu", weights_only=True)


def load_checkpoint(path, trusted_module=False):
    path = Path(path)
    if not path.is_file():
        raise ConversionError(f"Checkpoint not found: {path}")
    if path.suffix.lower() == ".onnx":
        from .onnx_import import load

        return load(path)
    allowed = [CNNVoiceClassifier, nn.Sequential, nn.Conv1d, nn.BatchNorm1d,
               nn.ReLU, nn.MaxPool1d, nn.Flatten, nn.Dropout, nn.Linear, set]
    try:
        if trusted_module:
            # Still use the restricted weights-only unpickler, even after explicit opt-in.
            with torch.serialization.safe_globals(allowed):
                checkpoint = load_weights(path)
        else:
            checkpoint = load_weights(path)
    except ConversionError:
        raise
    except Exception as error:
        raise ConversionError("Safe checkpoint loading failed. For a custom model, use save_graph_checkpoint "
                              "in its training environment. "
                              f"Detail: {error}") from error
    metadata = {}
    if isinstance(checkpoint, nn.Module):
        if not trusted_module:
            raise ConversionError("Full modules require --trusted-module")
        metadata = validate_cnn_module(checkpoint)
        checkpoint.eval()
        state = checkpoint.state_dict()
    elif isinstance(checkpoint, Mapping):
        state = tensor_state(checkpoint)
        if state is not checkpoint:
            metadata = checkpoint.get("metadata", checkpoint.get("model_config", {}))
            if not isinstance(metadata, Mapping):
                raise ConversionError("checkpoint metadata/model_config must be a mapping")
            metadata = dict(metadata)
        if not state and metadata.get("schema") != "torch_graph_v1":
            raise ConversionError("state_dict must be a nonempty mapping")
    else:
        raise ConversionError("Expected tensor state_dict, checkpoint mapping, or known full module")
    normalized = dict(state)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    identity = digest.hexdigest()
    if not metadata and path.suffix.lower() != ".safetensors":
        from .graph_recipe import bind_recipe, identify_vision, vision_recipe

        name = identify_vision(identity)
        if name is not None:
            weights, graph = bind_recipe(normalized, vision_recipe(name))
            graph["vision_recipe"] = name
            return weights, graph, identity
    if metadata.get("schema") != "torch_graph_v1":
        normalized, metadata = normalize_cnn_checkpoint(unwrap_state(normalized), metadata)
    return normalized, metadata, identity
