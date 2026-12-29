"""Operator traits and tensor rules shared by scheduling, resource costing and C codegen."""

import math
from dataclasses import replace

from .model_types import (
    GRAPH_INT8_POINTWISE,
    RECURRENT_CELLS,
    ConversionError,
    ModelSpec,
)

CONVOLUTIONS = {"conv1d", "conv2d"}
AFFINE = CONVOLUTIONS | {"linear"}
VIEWS = {"identity", "flatten", "reshape"}
FUSED_ACTIVATIONS = {"relu", "relu6", "hardswish", "hardsigmoid"}
EXTRA_ACTIVATIONS = {
    "hardswish", "hardsigmoid", "leaky_relu", "softplus", "gelu",
    "mish", "softsign", "logsigmoid", "elu", "selu",
}
# Small tensors use the scalar kernel and save the 256-byte lookup table.
SILU_TABLE_MIN_ELEMENTS = 64
RECURRENT = RECURRENT_CELLS | {"recurrent_view", "tensor_slice"}
PROBABILITIES = {"softmax", "log_softmax"}
REDUCTIONS = {"mean", "sum", "amax", "amin"}
BINARY = {"add", "sub", "rsub", "mul"}
IN_PLACE = ({"relu", "relu6", "sigmoid", "tanh", "neg", "clamp", "batchnorm",
             "layernorm", "groupnorm"}
             | BINARY | GRAPH_INT8_POINTWISE | EXTRA_ACTIVATIONS | PROBABILITIES)
POOL = {"avgpool1d", "avgpool2d", "maxpool1d", "maxpool2d"}
ADAPTIVE_AVG = {"adaptiveavgpool1d", "adaptiveavgpool2d"}
ADAPTIVE_MAX = {"adaptivemaxpool1d", "adaptivemaxpool2d"}
ADAPTIVE = ADAPTIVE_AVG | ADAPTIVE_MAX
CHECK_FINITE = (AFFINE | POOL | ADAPTIVE | PROBABILITIES | {"sum", "mean"}
                 | {"resize", "layernorm", "groupnorm"}
                 | BINARY | RECURRENT_CELLS | {"batchnorm", "leaky_relu", "softplus", "selu"})
OBJECT_LIMIT = 0x7fffffff


def tensor_elements(shape: list[int] | tuple[int, ...]) -> int:
    """Validate a contiguous allocation in the portable float arena."""
    if not shape or any(type(n) is not int or n <= 0 for n in shape):
        raise ConversionError(f"Expected positive fixed dimensions, got {shape}")
    count = math.prod(shape)
    if count > OBJECT_LIMIT // 4:
        raise ConversionError(f"Tensor {shape} exceeds the portable 32-bit float object limit")
    return count


def tensor_shape(spec: ModelSpec, index: int) -> list[int] | tuple[int, ...]:
    """Index -1 refers to the single boundary input."""
    return spec.dimensions["input_shape"] if index == -1 else spec.metadata["nodes"][index]["shape"]


def weight_fields(node: dict) -> set[str]:
    """Return parameter roles eligible for row-wise weight encoding."""
    if node["op"] in AFFINE:
        return {"weight"}
    if node["op"] in RECURRENT_CELLS:
        return {name for name in node["params"] if name.startswith("weight_")}
    return set()


def needs_step(plan, i: int) -> bool:
    """Encoded edges pass their existing activation scale to the consumer."""
    if i in plan.plane_outputs.values():
        return True
    # A fixed-point branch reusing the previous encoding never reads a float step.
    if i in plan.q28 and (i in plan.encoded_inputs or i in plan.reused):
        return False
    return i not in plan.encoded_tail


# These are *scheduling* candidates. The ordinary lowering pass still checks
# each actual fusion, including pooling geometry, encodings and tensor aliases.
_TAIL_OPS = (
    FUSED_ACTIVATIONS
    | GRAPH_INT8_POINTWISE
    | VIEWS
    | {
        "batchnorm",
        "maxpool1d",
        "maxpool2d",
        "sigmoid",
        "tanh",
    }
)


def group_private_chains(spec: ModelSpec) -> ModelSpec:
    """Make private unary consumers adjacent to their projection in a validated DAG.

    A moved operation reads only its immediately preceding producer. Every
    other node stays in relative order, including all inputs of joins. No
    model names, layer numbers or training-specific parameter keys are used.

    Returns:
        The input object if already ordered or stateful. Otherwise a new
        execution graph sharing the original read-only weights.
    """
    nodes = spec.metadata["nodes"]
    successor: dict[int, int | None] = {}
    for index, node in enumerate(nodes):
        if node["op"] in RECURRENT_CELLS:
            return spec
        for source in node["inputs"]:
            if source >= 0:
                successor[source] = index if source not in successor else None

    successor[spec.metadata["output"]] = None
    mapping = {-1: -1}
    for index, node in enumerate(nodes):
        if index in mapping:
            continue
        mapping[index] = len(mapping) - 1
        if node["op"] not in AFFINE:
            continue
        cursor = index
        while (child := successor.get(cursor)) is not None:
            tail = nodes[child]
            if tail["inputs"] != [cursor] or tail["op"] not in _TAIL_OPS:
                break
            mapping[child] = len(mapping) - 1
            cursor = child

    if all(index == slot for index, slot in mapping.items()):
        return spec

    ordered: list[dict] = []
    for index in mapping:
        if index == -1:
            continue
        node = nodes[index]
        inputs = [mapping[source] for source in node["inputs"]]
        if any(source >= len(ordered) for source in inputs):
            raise RuntimeError("Operator order violated a producer dependency")
        ordered.append(dict(node, inputs=inputs))
    metadata = dict(
        spec.metadata, nodes=ordered, output=mapping[spec.metadata["output"]]
    )
    return replace(spec, metadata=metadata)
