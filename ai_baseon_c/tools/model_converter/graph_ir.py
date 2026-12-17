"""Capture a trusted PyTorch model into a portable, weights-only deployment graph."""

from math import prod
import operator
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.fx import GraphModule, Node, Proxy, Tracer

from .graph_ir_ops import checked_shape, infer_shape
from .model_types import ConversionError, ModelSpec, tensor_array


SCHEMA = "torch_graph_v1"


def _identifier(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value) is not None


def _input_shape(value):
    shape = checked_shape(value, "input_shape")
    if shape[0] != 1 and not (len(shape) == 3 and shape[1] == 1):
        raise ConversionError("Use one example, with batch size one (axis 0, or axis 1 for a sequence)")
    return shape


def _tensor_shape(tensor, name):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
        raise ConversionError(f"{name} must be a float32 tensor; convert the model to float32 before capture")
    if tensor.layout != torch.strided or tensor.device.type == "meta":
        raise ConversionError(f"{name} must be a dense materialized tensor")
    return checked_shape(list(tensor.shape), name)


def _reachable(nodes, output):
    live, stack = set(), [output]
    while stack:
        index = stack.pop()
        if index != -1 and index not in live:
            live.add(index)
            stack.extend(nodes[index]["inputs"])
    return live


def parse_graph(state, metadata):
    """Validate a data-only graph independently of the original Python model."""
    if not isinstance(metadata, dict) or metadata.get("schema") != SCHEMA:
        raise ConversionError(f"Expected graph schema {SCHEMA}")
    input_shape = _input_shape(metadata.get("input_shape"))
    nodes, output = metadata.get("nodes"), metadata.get("output")
    if not isinstance(nodes, list) or not nodes or type(output) is not int or not 0 <= output < len(nodes):
        raise ConversionError("Graph must declare ordered operators and a valid output index")
    if not isinstance(state, dict) or any(not _identifier(k) for k in state):
        raise ConversionError("Graph state_dict must map parameter identifiers to tensors")
    arrays = {}
    for key, value in state.items():
        _tensor_shape(value, key)
        arrays[key] = tensor_array(state, key)
    names, used = set(), set()
    shapes = {-1: input_shape}
    for index, node in enumerate(nodes):
        if (not isinstance(node, dict) or
                set(node) != {"name", "op", "inputs", "shape", "attrs", "params"}):
            raise ConversionError(f"Malformed graph node {index}")
        name, op = node["name"], node["op"]
        if not _identifier(name) or name in names or not _identifier(op):
            raise ConversionError(f"Invalid operator or duplicate node name at index {index}")
        names.add(name)
        operands, attrs, weights = node["inputs"], node["attrs"], node["params"]
        if not isinstance(operands, list) or any(type(i) is not int or i not in shapes for i in operands):
            raise ConversionError(f"{name}: an operand is missing or references a later node")
        if (not isinstance(attrs, dict) or any(not _identifier(k) for k in attrs)
                or not isinstance(weights, dict) or any(not _identifier(k) or not _identifier(v)
                or v not in arrays for k, v in weights.items())):
            raise ConversionError(f"{name}: invalid attribute or parameter table")
        try:
            inferred = infer_shape(op, [shapes[i] for i in operands], attrs,
                                   {role: arrays[key] for role, key in weights.items()})
            if inferred != checked_shape(node["shape"], name):
                raise ConversionError(f"recorded shape {node['shape']} differs from inferred {inferred}")
        except ConversionError as exc:
            raise ConversionError(f"{name} ({op}): {exc}") from exc
        shapes[index] = inferred
        used.update(weights.values())
    if used != set(arrays) or len(_reachable(nodes, output)) != len(nodes):
        raise ConversionError("Graph contains unused weights or operators outside the output dependency graph")
    output_elements = prod(shapes[output])
    dimensions = dict(input_shape=input_shape, output_shape=shapes[output], input_elements=prod(input_shape),
                      output_elements=output_elements, num_classes=output_elements)
    if "ports" in metadata:
        _validate_ports(metadata["ports"], dimensions)
    return ModelSpec("graph", SCHEMA, dimensions, arrays, metadata)


def _validate_ports(ports, dimensions):
    """Check all labels and element offsets before emitting C identifiers."""
    if not isinstance(ports, dict) or set(ports) != {"inputs", "outputs"}:
        raise ConversionError("Expected named input and output tables")
    for direction in ("input", "output"):
        rows = ports[direction + "s"]
        if not isinstance(rows, list) or not rows:
            raise ConversionError("Missing port table")
        offset, seen = 0, set()
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"name", "shape", "offset"}:
                raise ConversionError("Invalid port record")
            name = row["name"]
            if (not _identifier(name) or len(name) > 48 or name.upper() in seen
                    or type(row["offset"]) is not int or row["offset"] != offset):
                raise ConversionError("Invalid port name, duplicate name or non-contiguous offset")
            shape = checked_shape(row["shape"], name)
            if shape[0] != 1:
                raise ConversionError("Named tensors require batch axis 0 with size one")
            seen.add(name.upper())
            offset += prod(shape)
        if list(dimensions[direction + "_shape"]) != [1, offset]:
            raise ConversionError("Named ports do not cover the flat tensor")


class _CaptureContext:
    def __init__(self, input_shape):
        self.input_shape = input_shape
        self.nodes, self.refs, self.constants = [], {}, {}
        self.conditions = {}
        self.weights, self.weight_ids, self.names = {}, {}, set()

    def tensor(self, value):
        if not isinstance(value, Node) or type(self.refs.get(value)) is not int:
            raise ConversionError("Expected a tensor operand; select one tensor from tuple/state outputs")
        return self.refs[value]

    def shape(self, ref):
        return self.input_shape if ref == -1 else self.nodes[ref]["shape"]

    def add(self, node, op, inputs, attrs, params):
        shape = infer_shape(op, [self.shape(ref) for ref in inputs], attrs, params)
        name = node.name
        suffix = 1
        while name in self.names:
            name = f"{node.name}_{suffix}"
            suffix += 1
        self.names.add(name)
        keys = {}
        for role, value in params.items():
            _tensor_shape(value, role)
            # Keep original tensors alive until capture ends, including folded BN vectors.
            key = self.weight_ids.get(id(value))
            if key is None:
                key = f"p{len(self.weights)}"
                self.weight_ids[id(value)] = key
                self.weights[key] = value
            keys[role] = key
        ref = len(self.nodes)
        self.nodes.append(dict(name=name, op=op, inputs=inputs, attrs=attrs, params=keys, shape=shape))
        self.refs[node] = ref
        return ref

    def finish(self, output):
        live = _reachable(self.nodes, output)
        remap, result, used = {-1: -1}, [], set()
        for i, node in enumerate(self.nodes):
            if i in live:
                remap[i] = len(result)
                result.append(dict(node, inputs=[remap[r] for r in node["inputs"]]))
                used.update(node["params"].values())
        weights = {}
        for key, value in self.weights.items():
            if key in used:
                tensor = value.detach().to(device="cpu", copy=True).contiguous()
                if not torch.isfinite(tensor).all().item():
                    raise ConversionError(f"Parameter {key} contains NaN/Inf")
                weights[key] = tensor
        return weights, dict(schema=SCHEMA, input_shape=self.input_shape, nodes=result, output=remap[output])


class _MutationProxy(Proxy):
    def __iadd__(self, other):
        return self.tracer.create_proxy("call_function", operator.iadd, (self, other), {})

    def __isub__(self, other):
        return self.tracer.create_proxy("call_function", operator.isub, (self, other), {})

    def __imul__(self, other):
        return self.tracer.create_proxy("call_function", operator.imul, (self, other), {})


class _Tracer(Tracer):
    def proxy(self, node):
        return _MutationProxy(node, self)


class _Root(nn.Module):
    """Wrap built-in root modules so FX applies its normal leaf-module policy."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)


def _verify_example(model, traced, example, output_shape):
    """Catch specialized Python behavior or tensor-layout assumptions using the caller's example."""
    devices = {value.device for value in (*model.parameters(), *model.buffers())}
    if len(devices) > 1:
        raise ConversionError("Use a single inference device for graph capture")
    sample = example.detach().to(next(iter(devices), example.device))
    if not torch.isfinite(sample).all().item():
        raise ConversionError("The validation example must contain finite float32 values")
    expected = model(sample.clone())
    actual = traced(sample.clone())
    if (not isinstance(expected, torch.Tensor) or expected.dtype != torch.float32
            or not isinstance(actual, torch.Tensor) or actual.dtype != torch.float32
            or list(expected.shape) != output_shape or list(actual.shape) != output_shape):
        raise ConversionError(f"Expected one float32 output with inferred shape {output_shape}; "
                              "the eager model or FX trace returned a different tensor")
    if not torch.isfinite(expected).all().item() or not torch.isfinite(actual).all().item():
        raise ConversionError("The model or its FX trace produced a non-finite output on the example")
    try:
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    except AssertionError as exc:
        raise ConversionError("The FX trace differs from model.forward on the validation example; "
                              "use a deterministic, traceable inference path") from exc


def _check_model(model):
    if not isinstance(model, nn.Module) or any(m.training for m in model.modules()):
        raise ConversionError("Pass a PyTorch nn.Module in eval mode (model.eval())")
    global_hooks = nn.modules.module
    if (any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()) or
            global_hooks._global_forward_pre_hooks or global_hooks._global_forward_hooks):
        raise ConversionError("Forward hooks may change graph semantics; remove them before capturing")


def capture_graph(model, example_input):
    """Trace forward connectivity in the trusted training process, for one fixed input shape."""
    from .graph_ir_capture import capture_call
    from .graph_ir_state import frozen_model

    _check_model(model)
    shape = _input_shape(_tensor_shape(example_input, "example input"))
    ctx = _CaptureContext(shape)
    try:
        with torch.inference_mode(False), torch.no_grad(), frozen_model(model) as isolated:
            root = _Root(isolated)
            traced = GraphModule(root, _Tracer().trace(root))
            for node in traced.graph.nodes:
                if node.op == "placeholder":
                    ctx.refs[node] = -1
                elif node.op == "output":
                    output = ctx.tensor(node.args[0])
                    if output == -1:
                        output = ctx.add(node, "identity", [-1], {}, {})
                    _verify_example(isolated, traced, example_input, ctx.shape(output))
                    return ctx.finish(output)
                else:
                    try:
                        capture_call(ctx, node, traced)
                    except (ConversionError, ValueError, TypeError, IndexError, KeyError) as exc:
                        raise ConversionError(f"{node.name} ({node.target}): {exc}") from exc
    except ConversionError:
        raise
    except Exception as exc:
        raise ConversionError(f"Unable to trace this forward graph with torch.fx: {exc}") from exc
    raise ConversionError("No tensor output was captured")


def save_graph_checkpoint(model, example_input, path):
    """Save one inference graph as tensors and primitive metadata, replacing the destination atomically."""
    weights, metadata = capture_graph(model, example_input)
    return _save_graph(weights, metadata, path)


def _save_graph(weights, metadata, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            torch.save({"state_dict": weights, "metadata": metadata}, stream)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
