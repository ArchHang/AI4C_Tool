"""Capture named FP32 tensors through the existing single-buffer graph ABI."""

from math import prod
from pathlib import Path

import torch
from torch import nn

from .graph_ir import (_check_model, _save_graph, _tensor_shape, _validate_ports,
                       capture_graph)
from .graph_ir_state import frozen_model
from .model_types import ConversionError


def _table(tensors: dict) -> tuple[list[dict], int]:
    if not isinstance(tensors, dict) or not tensors or not all(isinstance(k, str) for k in tensors):
        raise ConversionError("Expected a non-empty dictionary of named tensors")
    rows, offset = [], 0
    for name, value in tensors.items():
        shape = _tensor_shape(value, name)
        rows.append(dict(name=name, shape=shape, offset=offset))
        offset += prod(shape)
    return rows, offset


class _FlatGraph(nn.Module):
    """FX lowers slices, reshapes and concatenation using existing operators."""

    def __init__(self, module, inputs, outputs):
        super().__init__()
        self.model = module
        self.inputs = inputs
        self.outputs = outputs
        self.training = False

    def forward(self, x):
        kwargs = {}
        for row in self.inputs:
            start, shape = row["offset"], row["shape"]
            kwargs[row["name"]] = x[:, start:start + prod(shape)].reshape(*shape)
        result = self.model(**kwargs)
        return torch.cat([result[key].reshape(1, -1) for key in self.outputs], dim=1)


def save_named_graph_checkpoint(model: nn.Module, examples: dict[str, torch.Tensor],
                                path: str | Path) -> Path:
    """Save fixed keyword inputs and a dict result in their insertion order.

    The manifest and C macros specify offsets in elements. Inputs are packed
    together in the training process only. No new inference ABI is required.
    """
    _check_model(model)
    inputs, size = _table(examples)
    try:
        with torch.inference_mode(False), torch.no_grad(), frozen_model(model) as isolated:
            values = {key: value.detach().clone() for key, value in examples.items()}
            expected = isolated(**values)
            outputs, width = _table(expected)
            ports = dict(inputs=inputs, outputs=outputs)
            _validate_ports(ports, dict(input_shape=[1, size], output_shape=[1, width]))
            names = tuple(expected)
            sample = torch.cat([x.reshape(1, -1) for x in examples.values()], dim=1)
            adapter = _FlatGraph(isolated, inputs, names)
            reference = torch.cat([expected[k].reshape(1, -1) for k in names], dim=1)
            torch.testing.assert_close(adapter(sample.clone()), reference, atol=1e-6, rtol=1e-5)
    except ConversionError:
        raise
    except Exception as exc:
        raise ConversionError(f"Could not bind named tensors to the eval model: {exc}") from exc
    weights, metadata = capture_graph(_FlatGraph(model, inputs, names), sample)
    metadata["ports"] = ports
    return _save_graph(weights, metadata, path)
