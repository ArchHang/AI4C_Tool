"""Read the fixed, signed INT8 subset of LiteRT used by the streaming backend.

Only constants and tensor metadata cross this boundary. All address arithmetic
and accumulator bounds are checked before constructing an execution plan.
"""

from __future__ import annotations

import importlib
import math
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import ConversionError

MAX_FILE_BYTES = 32 << 20
MAX_ELEMENTS = 16 << 20
MAX_NODES = 1024
MAX_CHANNELS = 8192
MAX_SHIFT = 30
_VERSIONS = {0: 2, 1: 2, 3: 3, 4: 3, 9: 4, 17: 2, 22: 1, 34: 2}
_NAMES = {
    0: "add",
    1: "pool",
    3: "conv",
    4: "depth",
    9: "dense",
    17: "max",
    22: "reshape",
    34: "pad",
}
_OPTIONS = {
    "add": "AddOptions",
    "pool": "Pool2DOptions",
    "conv": "Conv2DOptions",
    "max": "Pool2DOptions",
    "dense": "FullyConnectedOptions",
    "depth": "DepthwiseConv2DOptions",
    "pad": "PadOptions",
    "reshape": "ReshapeOptions",
}


@dataclass(frozen=True, slots=True)
class Tensor:
    """Represent a single contiguous HWC activation including its affine scale."""

    key: int
    h: int
    w: int
    c: int
    scale: float
    zero: int
    rank: int = 4

    @property
    def size(self) -> int:
        """Number of bytes excluding any implicit padding."""
        return self.h * self.w * self.c


@dataclass(frozen=True, slots=True)
class Conv:
    """Provide a row of signed coefficients per output and exact folded biases."""

    weights: np.ndarray
    bias: np.ndarray
    multiplier: tuple[tuple[int, int], ...]
    kernel: int
    height: int
    stride: int
    top: int
    left: int
    right_only: bool


@dataclass(frozen=True, slots=True)
class Node:
    """One integer operation after removing purely representational nodes."""

    op: str
    inputs: tuple[Tensor, ...]
    output: Tensor
    low: int
    high: int
    conv: Conv | None = None
    pool: tuple[int, int] | None = None


def multiplier(value: float) -> tuple[int, int]:
    """Normalize a positive real multiplier with LiteRT's Q31 rounding."""
    _require(math.isfinite(value) and value > 0, "invalid rescale factor")
    mantissa, shift = math.frexp(value)
    coeff = math.floor(mantissa * (1 << 31) + 0.5)
    if coeff == 1 << 31:
        coeff //= 2
        shift += 1

    if shift < -31:
        return 0, 0

    _require(shift <= MAX_SHIFT, "rescale left shift exceeds 30")
    return coeff, shift


def read_graph(data: bytes) -> list[Node]:
    """Validate one acyclic, constant-weight, batch-one TFLite graph.

    Raises:
        ConversionError: The optional reader is missing or the graph is unsupported.
    """
    _require(8 <= len(data) <= MAX_FILE_BYTES and data[4:8] == b"TFL3", "expected TFL3 data")
    try:
        tf = importlib.import_module("tflite")
    except ImportError as exc:
        raise ConversionError("Install optional dependency tflite==2.18.0") from exc

    try:
        model = tf.Model.GetRootAsModel(data, 0)
        _require(model.Version() == 3 and model.SubgraphsLength() == 1, "expected one subgraph")
        return _Reader(tf, model).parse()
    except ConversionError:
        raise
    except (
        ArithmeticError,
        AttributeError,
        IndexError,
        TypeError,
        ValueError,
        struct.error,
    ) as exc:
        raise ConversionError("Malformed TFLite tensor or operator") from exc


def _require(valid: bool, message: str) -> None:
    if not valid:
        raise ConversionError("INT8 graph: " + message)


def _shape(tensor: Any) -> tuple[int, ...]:
    _require(1 <= tensor.ShapeLength() <= 4, "unsupported rank")
    shape = tuple(int(tensor.Shape(i)) for i in range(tensor.ShapeLength()))
    _require(min(shape) > 0 and math.prod(shape) <= MAX_ELEMENTS, "invalid tensor size")
    if tensor.ShapeSignatureLength():
        _require(tensor.ShapeSignatureLength() == len(shape), "invalid signature")
        for i, dim in enumerate(shape):
            _require(
                tensor.ShapeSignature(i) == dim or (i == 0 and tensor.ShapeSignature(i) == -1),
                "dynamic spatial dimensions",
            )
    return shape


def _scales(tensor: Any, axis: int, count: int) -> np.ndarray:
    params = tensor.Quantization()
    _require(
        params is not None
        and params.ScaleLength() in (1, count)
        and params.ZeroPointLength() == params.ScaleLength(),
        "missing channel scales",
    )
    _require(params.ScaleLength() == 1 or params.QuantizedDimension() == axis, "wrong channel axis")
    _require(not np.any(params.ZeroPointAsNumpy()), "nonzero weight or bias zero point")
    values = params.ScaleAsNumpy().astype(np.float64)
    _require(bool(np.all(np.isfinite(values) & (values > 0))), "invalid channel scales")
    return np.broadcast_to(values, (count,))


def _limits(options: Any, output: Tensor) -> tuple[int, int]:
    activation = options.FusedActivationFunction()
    _require(activation in (0, 1, 3), "activation must be NONE, RELU or RELU6")
    high = 127 if activation != 3 else min(127, output.zero + math.floor(6 / output.scale + 0.5))
    return (output.zero if activation else -128), high


class _Reader:
    def __init__(self, tf: Any, model: Any):
        self.tf = tf
        self.model = model
        self.graph = model.Subgraphs(0)
        self.live: dict[int, Tensor] = {}
        self.pads: dict[int, tuple[Tensor, tuple[int, ...]]] = {}
        self.constant_bytes = 0

    def _tensor(self, key: int) -> Any:
        _require(0 <= key < self.graph.TensorsLength(), "tensor index out of range")
        tensor = self.graph.Tensors(key)
        _require(not tensor.IsVariable() and tensor.Sparsity() is None, "variable or sparse tensor")
        _require(0 <= tensor.Buffer() < self.model.BuffersLength(), "bad tensor buffer")
        return tensor

    def _activation(self, key: int) -> Tensor:
        t = self._tensor(key)
        _require(
            t.Type() == self.tf.TensorType.INT8 and not self.model.Buffers(t.Buffer()).DataLength(),
            "expected signed activation without initializer",
        )
        dims = _shape(t)
        _require(
            len(dims) in (2, 4) and dims[0] == 1 and dims[-1] <= MAX_CHANNELS, "expected 1×H×W×C"
        )
        q = t.Quantization()
        _require(q is not None and q.ScaleLength() == q.ZeroPointLength() == 1, "activation scale")
        scale, zero = float(q.Scale(0)), int(q.ZeroPoint(0))
        _require(
            math.isfinite(scale) and 0 < scale < 1e35 and -128 <= zero <= 127, "invalid affine grid"
        )
        return Tensor(
            key, *(dims[1:] if len(dims) == 4 else (1, 1, dims[-1])), scale, zero, len(dims)
        )

    def _constant(self, key: int, dtype: str) -> np.ndarray:
        t = self._tensor(key)
        shape = _shape(t)
        buffer = self.model.Buffers(t.Buffer())
        length = math.prod(shape) * np.dtype(dtype).itemsize
        self.constant_bytes += length
        _require(
            t.Type() == (9 if dtype == "i1" else 2)
            and buffer.DataLength() == length
            and self.constant_bytes <= MAX_FILE_BYTES,
            "bad or oversized constant",
        )
        return buffer.DataAsNumpy().view(dtype).reshape(shape)

    def _conv(self, op: str, args: list[int], target: Tensor, opts: Any) -> Node:
        if args[0] in self.pads and op != "dense":
            source, pad = self.pads[args[0]]
        elif args[0] in self.live:
            source, pad = self.live[args[0]], (0, 0, 0, 0)
        else:
            raise ConversionError("Missing convolution input")
        w = self._constant(args[1], "i1")
        bias = self._constant(args[2], "<i4").astype(np.int64)
        original = source
        if op == "dense":
            _require(
                opts.WeightsFormat() == 0
                and not opts.AsymmetricQuantizeInputs()
                and w.shape == (target.c, source.size)
                and target.w == target.h == 1,
                "expected dense matrix and one vector",
            )
            source = Tensor(source.key, 1, 1, source.size, source.scale, source.zero, source.rank)
            w = w.reshape(target.c, 1, 1, source.size)
        else:
            _require(source.rank == target.rank == 4, "convolution requires rank-four input/output")
        _require(w.ndim == 4 and bias.shape == (target.c,), "weight or bias shape")
        height, kernel = w.shape[1:3]
        step = 1 if op == "dense" else int(opts.StrideH())
        _require(
            op == "dense"
            or (
                1 <= kernel <= 11
                and 1 <= height <= 11
                and step in (1, 2)
                and opts.StrideW() == step
                and opts.DilationHFactor() == opts.DilationWFactor() == 1
            ),
            "expected undilated convolution, stride 1 or 2",
        )
        depth = op == "depth"
        if depth:
            _require(
                height == kernel
                and opts.DepthMultiplier() == 1
                and w.shape[0] == 1
                and w.shape[3] == target.c == source.c,
                "depth multiplier must be one",
            )
            w = w.transpose(3, 1, 2, 0)
        else:
            _require(w.shape[0] == target.c and w.shape[3] == source.c, "grouped convolution")

        top, bottom, left, right = pad
        if op != "dense" and opts.Padding() == 0:
            _require(not any(pad), "nested padding")
            dh = max(0, (target.h - 1) * step + height - source.h)
            dw = max(0, (target.w - 1) * step + kernel - source.w)
            top, bottom, left, right = dh // 2, dh - dh // 2, dw // 2, dw - dw // 2
            _require(
                (target.h, target.w)
                == ((source.h + step - 1) // step, (source.w + step - 1) // step),
                "inconsistent SAME size",
            )
        else:
            _require(op == "dense" or opts.Padding() == 1, "unknown padding")
        _require(
            (source.h + top + bottom - height) // step + 1 == target.h
            and (source.w + left + right - kernel) // step + 1 == target.w,
            "output size",
        )
        _require(
            max(source.w, source.h, target.w, target.h) <= 32768
            and max(top, bottom, left, right) <= 11,
            "unsupported geometry",
        )

        scales = _scales(self._tensor(args[1]), 3 if depth else 0, target.c) * source.scale
        bscales = _scales(self._tensor(args[2]), 0, target.c)
        _require(bool(np.allclose(bscales, scales, rtol=2e-5, atol=0)), "bias scale mismatch")
        factors = tuple(multiplier(float(s) / target.scale) for s in scales)
        # Folding the source zero point is exact even at the boundary: padding
        # is still the source zero code. Bound every partial sum, not just y.
        flat = w.reshape(target.c, -1)
        folded = bias - source.zero * flat.sum(axis=1, dtype=np.int64)
        # A flushed Q31 multiplier makes every accumulator map to zero.
        # Remove its bias before accumulation, including INT32 saturation sentinels.
        folded[[coeff == 0 for coeff, _ in factors]] = 0
        magnitude = np.abs(flat.astype(np.int16)).sum(axis=1, dtype=np.int64)
        bound = np.abs(folded) + 128 * magnitude
        for limit, (_, shift) in zip(bound, factors):
            _require((int(limit) << max(shift, 0)) <= 2147483647, "unsafe INT32 reduction")
        # A positive rounding offset of up to 2^30 must also fit in INT32.
        right_only = bool(np.all(bound < (1 << 30))) and all(
            coeff == 0 or shift < 0 for coeff, shift in factors
        )
        conv = Conv(w, folded, factors, kernel, height, step, top, left, right_only)
        return Node(op, (original,), target, *_limits(opts, target), conv)

    def _operation(self, kind: str, args: list[int], target: Tensor, opts: Any) -> Node | None:
        count = {
            "pad": 2,
            "add": 2,
            "conv": 3,
            "depth": 3,
            "pool": 1,
            "reshape": 2,
            "max": 1,
            "dense": 3,
        }
        _require(len(args) == count[kind], "wrong input count")
        if kind in ("conv", "depth", "dense"):
            return self._conv(kind, args, target, opts)

        _require(args[0] in self.live, "missing input, chained PAD or unordered nodes")
        src = self.live[args[0]]
        same_grid = (src.zero, src.scale) == (target.zero, target.scale)
        if kind == "pad":
            p = self._constant(args[1], "<i4")
            _require(
                p.shape == (4, 2) and not np.any(p[[0, 3]]) and p.min() >= 0 and p.max() <= 11,
                "only nonnegative spatial padding is supported",
            )
            _require(
                same_grid
                and target.c == src.c
                and src.h + p[1].sum() == target.h
                and src.w + p[2].sum() == target.w,
                "inconsistent PAD",
            )
            self.pads[target.key] = (src, tuple(map(int, p[1:3].flat)))
            return None
        if kind == "reshape":
            shape = self._constant(args[1], "<i4")
            dims = _shape(self._tensor(target.key))
            _require(
                shape.shape == (len(dims),)
                and np.count_nonzero(shape == -1) <= 1
                and all(x == -1 or x == d for x, d in zip(shape, dims))
                and same_grid
                and src.size == target.size,
                "unsafe reshape",
            )
            return Node(kind, (src,), target, -128, 127)
        if kind == "add":
            _require(args[1] in self.live, "missing residual")
            other = self.live[args[1]]
            _require(
                (src.h, src.w, src.c)
                == (other.h, other.w, other.c)
                == (target.h, target.w, target.c),
                "broadcast ADD",
            )
            return Node(kind, (src, other), target, *_limits(opts, target))

        if kind == "max":
            h, w = int(opts.FilterHeight()), int(opts.FilterWidth())
            _require(
                same_grid
                and opts.Padding() == 1
                and 1 <= h == opts.StrideH()
                and 1 <= w == opts.StrideW()
                and (src.h // h, src.w // w, src.c) == (target.h, target.w, target.c),
                "expected non-overlapping VALID max pool",
            )
            return Node(kind, (src,), target, *_limits(opts, target), pool=(h, w))
        _require(
            opts.Padding() == 1
            and same_grid
            and opts.FilterHeight() == src.h
            and opts.FilterWidth() == src.w
            and target.h == target.w == 1
            and target.c == src.c
            and src.h * src.w <= 1 << 23,
            "expected global average pool",
        )
        return Node(kind, (src,), target, *_limits(opts, target))

    def parse(self) -> list[Node]:
        graph = self.graph
        _require(
            graph.InputsLength() == graph.OutputsLength() == 1
            and 0 < graph.OperatorsLength() <= MAX_NODES,
            "expected one input and output",
        )
        key = int(graph.Inputs(0))
        self.live[key] = self._activation(key)
        nodes: list[Node] = []
        for index in range(graph.OperatorsLength()):
            op = graph.Operators(index)
            _require(
                op.OpcodeIndex() < self.model.OperatorCodesLength()
                and op.OutputsLength() == 1
                and 1 <= op.InputsLength() <= 3
                and not op.CustomOptionsLength()
                and not op.MutatingVariableInputsLength(),
                f"invalid or mutable node {index}",
            )
            code = self.model.OperatorCodes(op.OpcodeIndex())
            kind = _NAMES.get(code.BuiltinCode(), "")
            _require(
                bool(kind) and not code.CustomCode(),
                f"unsupported op {index}: {code.BuiltinCode()}",
            )
            _require(
                1 <= code.Version() <= _VERSIONS[code.BuiltinCode()],
                f"unsupported {kind} version {code.Version()}",
            )
            option = _OPTIONS[kind]
            tab = op.BuiltinOptions()
            _require(
                op.BuiltinOptionsType() == getattr(self.tf.BuiltinOptions, option)
                and tab is not None,
                f"invalid options at node {index}",
            )
            opts = getattr(self.tf, option)()
            opts.Init(tab.Bytes, tab.Pos)
            out = int(op.Outputs(0))
            _require(out not in self.live and out not in self.pads, "tensor redefinition")
            t = self._activation(out)
            node = self._operation(
                kind, [int(op.Inputs(j)) for j in range(op.InputsLength())], t, opts
            )
            if node:
                self.live[out] = t
                nodes.append(node)
        _require(
            bool(nodes)
            and nodes[-1].output.key == graph.Outputs(0)
            and nodes[0].inputs[0].key == key,
            "unresolved input or output",
        )
        return nodes
