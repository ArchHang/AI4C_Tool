"""Shape and parameter contracts shared by FX capture and checkpoint import."""

from math import floor, prod
import struct

from .graph_ops import ADAPTIVE, BINARY, POOL, PROBABILITIES, RECURRENT, REDUCTIONS
from .model_types import ConversionError


# Exported FP32 tensors and their byte counts must fit a signed 32-bit C object.
MAX_ELEMENTS = (2**31 - 1) // 4
MAX_RANK = 4


def checked_shape(value, name):
    if (not isinstance(value, (tuple, list)) or not 1 <= len(value) <= MAX_RANK
            or any(type(n) is not int or n < 1 for n in value) or prod(value) > MAX_ELEMENTS):
        raise ConversionError(f"{name} must be a fixed positive shape of rank 1..{MAX_RANK} "
                              "that fits a 32-bit float buffer")
    return list(value)


def _fields(actual, required):
    if set(actual) != set(required):
        raise ConversionError(f"Expected fields {sorted(required)}, got {sorted(actual)}")


def _axes(attributes, name, rank, minimum=1):
    values = attributes[name]
    if (not isinstance(values, (list, tuple)) or len(values) != rank
            or any(type(v) is not int or not minimum <= v <= MAX_ELEMENTS for v in values)):
        raise ConversionError(f"{name} must contain {rank} integers >= {minimum}")
    return values


def _boolean(value, name):
    if type(value) is not bool:
        raise ConversionError(f"{name} must be boolean")
    return value


def _window_shape(spatial, kernel, stride, padding, dilation, ceil):
    result = []
    for n, k, s, p, d in zip(spatial, kernel, stride, padding, dilation):
        effective = d * (k - 1) + 1
        padded = n + 2 * p
        if max(padded + s, effective) > 2**31 - 1:
            raise ConversionError("Window arithmetic exceeds the portable index range")
        size = (padded - effective + (s - 1 if ceil else 0)) // s + 1
        if ceil and (size - 1) * s >= n + p:
            size -= 1  # PyTorch skips windows starting entirely in the right padding.
        if size < 1:
            raise ConversionError("Window produces an empty output axis")
        result.append(size)
    return result


def _convolution(op, x, attrs, params):
    rank = 1 if op == "conv1d" else 2
    _fields(attrs, ("stride", "padding", "dilation", "groups"))
    _fields(params, ("weight", "bias") if "bias" in params else ("weight",))
    w = params["weight"]
    groups = attrs["groups"]
    if (len(x) != rank + 2 or x[0] != 1 or w.ndim != rank + 2
            or type(groups) is not int or groups < 1 or w.shape[1] * groups != x[1]
            or w.shape[0] % groups):
        raise ConversionError("Convolution requires batch one and compatible kernel/channel groups")
    if "bias" in params and tuple(params["bias"].shape) != (w.shape[0],):
        raise ConversionError("Convolution bias length differs from output channels")
    spatial = _window_shape(x[2:], w.shape[2:], _axes(attrs, "stride", rank),
                            _axes(attrs, "padding", rank, 0), _axes(attrs, "dilation", rank), False)
    return [1, int(w.shape[0]), *spatial]


def _pool(op, x, attrs):
    rank = 1 if op.endswith("1d") else 2
    if len(x) != rank + 2 or x[0] != 1:
        raise ConversionError(f"{op} expects batch one and {rank} spatial axes")
    if op.startswith("adaptive"):
        _fields(attrs, ("output_size",))
        out = _axes(attrs, "output_size", rank)
        return [*x[:2], *out]
    maximum = op.startswith("max")
    extra = ("dilation",) if maximum else ("count_include_pad", "divisor_override")
    _fields(attrs, ("kernel_size", "stride", "padding", "ceil_mode", *extra))
    kernel = _axes(attrs, "kernel_size", rank)
    if prod(kernel) > 2**31 - 1:
        raise ConversionError("Pool window element count exceeds the portable 32-bit index range")
    stride = _axes(attrs, "stride", rank)
    padding = _axes(attrs, "padding", rank, 0)
    if any(p > k // 2 for p, k in zip(padding, kernel)):
        raise ConversionError("Pool padding exceeds half the corresponding kernel size")
    dilation = _axes(attrs, "dilation", rank) if maximum else [1] * rank
    if maximum and any((-p) % d >= n for n, p, d in zip(x[2:], padding, dilation)):
        # Under PyTorch's padding bound, a window with start >= 0 contains its
        # first sample. If n >= d, a left-padded window also hits the input.
        # For n < d and k >= 2, n + 2*p <= (k-1)*d + 1, hence at most one
        # window is emitted. Its first nonnegative sample is at (-p) % d.
        raise ConversionError("MaxPool has a window containing only padding, which produces -Inf; "
                              "the C graph requires finite intermediate tensors")
    if not maximum:
        _boolean(attrs["count_include_pad"], "count_include_pad")
        divisor = attrs["divisor_override"]
        if divisor is not None and (type(divisor) is not int or divisor == 0
                                    or not -(2**63) <= divisor < 2**63):
            raise ConversionError("Average-pool divisor_override must be a nonzero int64 or None")
        if rank == 1 and divisor is not None:
            raise ConversionError("PyTorch AvgPool1d does not accept divisor_override")
    out = _window_shape(x[2:], kernel, stride, padding, dilation,
                        _boolean(attrs["ceil_mode"], "ceil_mode"))
    return [*x[:2], *out]


def _float_argument(value, name):
    """Reject values which change class when written as a binary32 C literal."""
    if type(value) not in (int, float) or not -3.4028234663852886e38 <= value <= 3.4028234663852886e38:
        raise ConversionError(f"{name} must be a finite float32 number")
    rounded = struct.unpack("f", struct.pack("f", value))[0]
    if value != 0 and rounded == 0:
        raise ConversionError(f"{name} underflows float32")


def _binary_shape(op, inputs, attrs, params):
    """Right-align dimensions, including frozen channel vectors and scalar literals."""
    left = inputs[0]
    if len(inputs) == 1 and "scalar" in attrs:
        _fields(attrs, ("scalar",))
        _fields(params, ())
        _float_argument(attrs["scalar"], "scalar")
        return left
    _fields(attrs, ())
    if len(inputs) == 1:
        _fields(params, ("other",))
        right = list(params["other"].shape)
    elif len(inputs) == 2:
        _fields(params, ())
        right = inputs[1]
    else:
        raise ConversionError(f"{op} requires two operands")
    rank = max(len(left), len(right))
    left = [1] * (rank - len(left)) + left
    right = [1] * (rank - len(right)) + right
    if any(a != b and a != 1 and b != 1 for a, b in zip(left, right)):
        raise ConversionError(f"{op} cannot broadcast shapes {left} and {right}")
    return checked_shape([max(a, b) for a, b in zip(left, right)], op)


def _resize(x, attrs):
    """Validate the serialized attributes again before computing any index table."""
    _fields(attrs, ("size", "scale_factor", "mode", "align_corners",
                    "recompute_scale_factor", "antialias"))
    rank = len(x) - 2
    mode = attrs["mode"]
    if rank not in (1, 2) or mode not in ("nearest", "nearest-exact",
                                         "linear" if rank == 1 else "bilinear"):
        raise ConversionError("Resize requires NCL or NCHW and a compatible nearest/linear mode")
    if attrs["antialias"] is not False:
        raise ConversionError("Resize with antialias=True is unsupported")
    align, recompute = attrs["align_corners"], attrs["recompute_scale_factor"]
    if any(v is not None and type(v) is not bool for v in (align, recompute)):
        raise ConversionError("Resize flags must be booleans or None")
    if mode.startswith("nearest") and align is not None:
        raise ConversionError("align_corners is invalid for nearest modes")
    size, scale = attrs["size"], attrs["scale_factor"]
    if (size is None) == (scale is None):
        raise ConversionError("Resize requires exactly one of size and scale_factor")
    if size is not None:
        if recompute:
            raise ConversionError("recompute_scale_factor requires scale_factor")
        size = _axes(attrs, "size", rank)
    else:
        if (not isinstance(scale, (list, tuple)) or len(scale) != rank
                or any(type(s) not in (float, int) or not 0 < s <= MAX_ELEMENTS for s in scale)):
            raise ConversionError("Resize requires one positive finite scale per spatial axis")
        size = [floor(n * float(s)) for n, s in zip(x[2:], scale)]
    if max(*x[2:], *size) > 1048576:
        raise ConversionError("Resize axis exceeds the 1048576-element index planning limit")
    return checked_shape([*x[:2], *size], "resize")


def _normalization(op, x, attrs, params):
    """Validate the contiguous reduction groups and their affine vectors."""
    layer = op == "layernorm"
    _fields(attrs, ("eps", "normalized_shape" if layer else "num_groups"))
    _float_argument(attrs["eps"], "eps")
    if attrs["eps"] <= 0 or not set(params) <= {"weight", "bias"}:
        raise ConversionError("Normalization requires positive epsilon and optional weight/bias")
    if layer:
        expected = checked_shape(attrs["normalized_shape"], "normalized_shape")
        if x[-len(expected):] != expected:
            raise ConversionError("LayerNorm must match the trailing dimensions")
    else:
        groups = attrs["num_groups"]
        if (len(x) < 2 or type(groups) is not int or groups <= 0 or x[1] % groups
                or prod(x) // groups <= 1):
            raise ConversionError("GroupNorm requires divisible channels and a valid group size")
        expected = [x[1]]
    if any(list(v.shape) != expected for v in params.values()):
        raise ConversionError("Normalization affine parameter shape mismatch")
    return x


def _padding_shape(x: list[int], attrs: dict) -> list[int]:
    """Bound each border so a single reflection or wrap is sufficient."""
    _fields(attrs, ("pad", "mode", "value"))
    mode, pad = attrs["mode"], attrs["pad"]
    if (not isinstance(pad, (list, tuple)) or len(pad) not in (2, 4)
            or len(pad) > 2 * len(x)):
        raise ConversionError("Padding requires one or two axis pairs")
    pad = _axes(attrs, "pad", len(pad), 0)
    if mode == "constant":
        _float_argument(attrs["value"], "pad value")
    elif (mode not in ("reflect", "replicate", "circular")
          or attrs["value"] is not None or len(x) - len(pad) // 2 not in (1, 2)):
        raise ConversionError("Invalid padding mode, rank or fill value")
    shape = list(x)
    for i in range(0, len(pad), 2):
        axis = -1 - i // 2
        left, right = pad[i:i + 2]
        if mode == "reflect" and max(left, right) >= x[axis]:
            raise ConversionError("Reflection padding must be smaller than its axis")
        if mode == "circular" and max(left, right) > x[axis]:
            raise ConversionError("Circular padding cannot wrap more than once")
        shape[axis] += left + right
    return checked_shape(shape, "padded tensor")


def _reduction_shape(x: list[int], attrs: dict) -> list[int]:
    """Require canonical axes, including when loading untrusted metadata."""
    _fields(attrs, ("dim", "keepdim"))
    dims = attrs["dim"]
    keep = _boolean(attrs["keepdim"], "keepdim")
    if (not isinstance(dims, list) or not 1 <= len(dims) <= len(x)
            or any(type(i) is not int or not 0 <= i < len(x) for i in dims)
            or sorted(set(dims)) != dims):
        raise ConversionError("Reduction needs distinct sorted axes in range")
    if not keep and len(dims) == len(x):
        raise ConversionError("Scalar reduction is unsupported. Use keepdim=True")
    return [1 if i in dims else n for i, n in enumerate(x)
            if keep or i not in dims]


def infer_shape(op, inputs, attrs, params):
    """Infer dimensions from operands; never trust the recorded output dimensions."""
    if not inputs:
        raise ConversionError("An operator must read an earlier tensor")
    if op in RECURRENT:
        from .recurrent_graph import infer_recurrent
        return checked_shape(infer_recurrent(op, inputs, attrs, params), op)
    x = inputs[0]
    if op == "concat":
        _fields(params, ())
        _fields(attrs, ("dim",))
        axis = attrs["dim"]
        if type(axis) is not int or not 0 <= axis < len(x):
            raise ConversionError("Concatenation requires a valid axis")
        if any(len(shape) != len(x) or shape[:axis] != x[:axis] or shape[axis + 1:] != x[axis + 1:]
               for shape in inputs[1:]):
            raise ConversionError("Concatenated tensors must match on every other axis")
        return checked_shape([*x[:axis], sum(shape[axis] for shape in inputs), *x[axis + 1:]], op)
    if op in BINARY:
        return _binary_shape(op, inputs, attrs, params)
    if op == "where":
        _fields(params, ())
        _fields(attrs, ("compare", "threshold"))
        _float_argument(attrs["threshold"], "threshold")
        if (type(attrs["compare"]) is not str
                or attrs["compare"] not in ("gt", "ge", "lt", "le", "eq", "ne")
                or len(inputs) != 3 or any(shape != x for shape in inputs[1:])):
            raise ConversionError("where needs a scalar comparison and three equal tensor shapes")
        return x
    if len(inputs) != 1:
        raise ConversionError(f"{op} has the wrong number of input tensors")
    if op in ("layernorm", "groupnorm"):
        return _normalization(op, x, attrs, params)
    if op in ("conv1d", "conv2d"):
        return checked_shape(_convolution(op, x, attrs, params), op)
    if op == "linear":
        _fields(attrs, ())
        _fields(params, ("weight", "bias") if "bias" in params else ("weight",))
        w = params["weight"]
        if (w.ndim != 2 or w.shape[1] != x[-1] or
                ("bias" in params and tuple(params["bias"].shape) != (w.shape[0],))):
            raise ConversionError("Linear weight [out,in] or bias does not match the last input axis")
        return checked_shape([*x[:-1], int(w.shape[0])], op)
    if op == "batchnorm":
        _fields(attrs, ())
        _fields(params, ("scale", "offset"))
        if len(x) < 2 or any(tuple(v.shape) != (x[1],) for v in params.values()):
            raise ConversionError("BatchNorm affine vectors must match the channel axis")
        return x
    _fields(params, ())
    if op == "pad":
        return _padding_shape(x, attrs)
    if op == "clamp":
        _fields(attrs, ("min", "max"))
        if attrs["min"] is None and attrs["max"] is None:
            raise ConversionError("Clamp requires at least one fixed bound")
        for key, value in attrs.items():
            if value is not None:
                _float_argument(value, key)
        return x
    if op == "resize":
        return _resize(x, attrs)
    if op in PROBABILITIES:
        _fields(attrs, ("dim",))
        axis = attrs["dim"]
        if type(axis) is not int or not 0 <= axis < len(x):
            raise ConversionError("Softmax requires one valid axis")
        return x
    if op in REDUCTIONS:
        return _reduction_shape(x, attrs)
    if op in POOL or op in ADAPTIVE:
        return checked_shape(_pool(op, x, attrs), op)
    if op == "flatten":
        _fields(attrs, ("start_dim", "end_dim"))
        start, end = attrs["start_dim"], attrs["end_dim"]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end < len(x):
            raise ConversionError("Invalid Flatten axis interval")
        return [*x[:start], prod(x[start:end + 1]), *x[end + 1:]]
    if op == "reshape":
        _fields(attrs, ("shape",))
        shape = checked_shape(attrs["shape"], "reshaped tensor")
        if prod(shape) != prod(x):
            raise ConversionError("Reshape must preserve the number of tensor elements")
        return shape
    if op == "permute":
        _fields(attrs, ("dims",))
        dims = attrs["dims"]
        if (not isinstance(dims, list) or any(type(i) is not int for i in dims)
                or sorted(dims) != list(range(len(x)))):
            raise ConversionError("Permute requires one distinct axis per input dimension")
        return [x[i] for i in dims]
    if op == "gelu":
        _fields(attrs, ("approximate",))
        if type(attrs["approximate"]) is not str or attrs["approximate"] not in ("none", "tanh"):
            raise ConversionError("GELU approximate must be 'none' or 'tanh'")
        return x
    if op == "softplus":
        _fields(attrs, ("beta", "threshold"))
        _float_argument(attrs["beta"], "beta")
        _float_argument(attrs["threshold"], "threshold")
        if attrs["beta"] <= 0:
            raise ConversionError("Softplus requires beta > 0")
        return x
    if op == "elu":
        _fields(attrs, ("alpha",))
        _float_argument(attrs["alpha"], "alpha")
        return x
    if op == "leaky_relu":
        _fields(attrs, ("negative_slope",))
        _float_argument(attrs["negative_slope"], "negative_slope")
        return x
    _fields(attrs, ())
    if op in ("identity", "relu", "relu6", "sigmoid", "tanh", "abs", "neg",
              "silu", "hardswish", "hardsigmoid", "mish", "softsign", "logsigmoid", "selu"):
        return x
    raise ConversionError(f"Unsupported graph operator: {op}")
