"""Operator traits and tensor rules shared by scheduling, resource costing and C codegen."""

import math

from .model_types import ConversionError, GRAPH_INT8_POINTWISE, ModelSpec, RECURRENT_CELLS


CONVOLUTIONS = {"conv1d", "conv2d"}
AFFINE = CONVOLUTIONS | {"linear"}
VIEWS = {"identity", "flatten", "reshape"}
FUSED_ACTIVATIONS = {"relu", "relu6", "hardswish", "hardsigmoid"}
EXTRA_ACTIVATIONS = {"hardswish", "hardsigmoid", "leaky_relu", "softplus", "gelu"}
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
                 | BINARY | RECURRENT_CELLS | {"batchnorm", "leaky_relu", "softplus"})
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
