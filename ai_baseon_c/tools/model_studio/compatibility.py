"""Load tensors and the allowlisted CNNVoiceClassifier through restricted deserialization."""

import torch

from model_converter.loaders import load_checkpoint
from model_converter.schema import ConversionError

from .i18n import message as tr


_CNN_IDENTITY = "__main__.CNNVoiceClassifier"
_CNN_GLOBALS = frozenset({
    _CNN_IDENTITY,
    "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv1d",
    "torch.nn.modules.batchnorm.BatchNorm1d",
    "torch.nn.modules.activation.ReLU",
    "torch.nn.modules.pooling.MaxPool1d",
    "torch.nn.modules.flatten.Flatten",
    "torch.nn.modules.dropout.Dropout",
    "torch.nn.modules.linear.Linear",
    "builtins.set",
})


def load_studio_checkpoint(path, *, trusted_module=False, auto_legacy=True):
    """Return ``(state, metadata, sha256, notices)`` without arbitrary execution.

    By default, read tensors first. Retry with the CNN allowlist only when the
    serialized globals match, then check each layer and the network structure.
    Set auto_legacy=False to limit the default policy to plain tensor files.
    """
    if trusted_module:
        state, metadata, digest = load_checkpoint(path, trusted_module=True)
        return state, metadata, digest, []
    try:
        state, metadata, digest = load_checkpoint(path, trusted_module=False)
        return state, metadata, digest, []
    except ConversionError as initial_error:
        if not auto_legacy or str(path).lower().endswith((".onnx", ".safetensors")):
            raise
        try:
            globals_found = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
        except Exception:
            # Missing/corrupt/non-ZIP files preserve their original actionable
            # error. Static inspection is not a reason to permit extra globals.
            raise initial_error from None
        if _CNN_IDENTITY not in globals_found or not globals_found <= _CNN_GLOBALS:
            raise initial_error from None
    # Report layer validation failures separately from deserialization errors.
    state, metadata, digest = load_checkpoint(path, trusted_module=True)
    return state, metadata, digest, [
        tr("已检查 CNNVoiceClassifier 的层类型、连接布局和卷积参数。")
    ]
