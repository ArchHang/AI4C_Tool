"""Prove accumulator limits using the final, rounded INT8 coefficients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model_types import ConversionError


@dataclass(frozen=True)
class DotBounds:
    """Worst-case inclusive ranges across output rows, before bias and rescaling."""

    signed_abs: int
    raw: tuple[int, int]
    correction: tuple[int, int]
    centered: tuple[int, int]
    pair: tuple[int, int]

    @property
    def pair_safe(self) -> bool:
        """Return whether two raw products always fit a signed halfword."""
        return -32768 <= self.pair[0] and self.pair[1] <= 32767

    def describe(self) -> dict:
        """Return only JSON-safe integers. No weight copies enter the manifest."""
        return {
            "raw_int32": list(self.raw), "zero_adjustment": list(self.correction),
            "centered_int32": list(self.centered), "raw_pair": list(self.pair),
            "int16_pair_safe": self.pair_safe,
        }


def depthwise_endpoints(codes: np.ndarray) -> np.ndarray:
    """Return signed row sums for a nonnegative INT8 input, before scaling by 127."""
    if (codes.dtype != np.int8 or codes.ndim != 4 or codes.shape[1:] != (1, 3, 3)
            or not codes.size or codes.min() < -127):
        raise ConversionError("Expected narrow signed INT8 depthwise 3x3 weights")
    rows = codes.reshape(-1, 9)
    # Each endpoint fits in 9 * 127. Keep zero in both sets for padded borders.
    return np.stack((np.minimum(rows, 0).sum(axis=1), np.maximum(rows, 0).sum(axis=1)),
                    axis=1).astype(np.int16)


def depth_record_bits(codes: np.ndarray) -> int:
    """Bound a single signed-byte depthwise window, including the -128 code."""
    if codes.dtype != np.int8 or codes.shape[1:] != (1, 3, 3) or not codes.size:
        raise ConversionError("Expected 3x3 INT8 depthwise filters")

    # |dot| <= 128 * ||q||_1. Adding the sign bit also covers positive powers of two.
    norms = np.abs(codes.astype(np.int16)).sum(axis=(1, 2, 3), dtype=np.int32)
    return max(17, (128 * int(norms.max())).bit_length() + 1)


def prove(codes: np.ndarray, *, unsigned: bool = False) -> tuple[DotBounds, np.ndarray | None]:
    """Check every output row and any partial sum in the signed dot product.

    Args:
        codes: Final signed weights, with the output row on axis zero.
        unsigned: A ReLU reader encodes [0, 255] as [-128, 127] with zero at -128.

    Returns:
        Integer ranges and the optional per-output INT32 correction.

    Raises:
        ConversionError: Invalid coefficients or a possible INT32 overflow.
    """
    if codes.dtype != np.int8 or codes.ndim < 2 or not codes.size:
        raise ConversionError("Expected nonempty INT8 weight rows")

    rows = codes.reshape(codes.shape[0], -1)
    # Widen before abs so that -128 remains representable. P and N are the
    # positive and absolute negative row sums. All input ranges include zero,
    # so the same extrema also cover every prefix and every SIMD lane subset.
    magnitude = np.abs(rows.astype(np.int16)).sum(axis=1, dtype=np.int64)
    total = rows.sum(axis=1, dtype=np.int64)
    positive = (magnitude + total) // 2
    negative = (magnitude - total) // 2
    signed_abs = 127 * int(magnitude.max())
    raw = (-signed_abs, signed_abs)
    correction = (0, 0)
    centered = raw
    offsets = None
    if unsigned:
        raw = (-int((128 * positive + 127 * negative).max()),
               int((127 * positive + 128 * negative).max()))
        correction = (128 * int(total.min()), 128 * int(total.max()))
        centered = (-255 * int(negative.max()), 255 * int(positive.max()))

    for stage in (raw, correction, centered):
        if stage[0] < -(1 << 31) or stage[1] >= (1 << 31):
            raise ConversionError(f"INT32 dot product range exceeded before rescale: {stage}")

    # The shared NEON helper accepts all signed byte inputs, even -128.
    # Bound any two lanes regardless of row packing or reduction order.
    lo, hi = int(rows.min()), int(rows.max())
    pair = (-2 * max(128 * hi, -127 * lo), 2 * max(127 * hi, -128 * lo))
    if unsigned:
        offsets = (128 * total).astype(np.int32)
    return DotBounds(signed_abs, raw, correction, centered, pair), offsets
