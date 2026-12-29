"""Lossless, offline selection for AI4C's final signed byte arrays.

The five-byte header is included in every cost. There is no calibration,
rounding, padding per row or use of evaluation inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

HEADER = struct.Struct("<BI")


@dataclass(frozen=True)
class Choice:
    """One physical layout. The unmasked 8-bit choice is an unchanged array."""

    mask: bool
    bits: int
    size: int

    @property
    def label(self) -> str:
        if self.bits == 8:
            return "bitmap" if self.mask else "raw"
        return ("bitmap+" if self.mask else "") + f"s{self.bits}+escape"


def _flat(data: np.ndarray) -> np.ndarray:
    if data.dtype != np.int8 or not 0 < data.size <= 0x7FFFFFFF:
        raise ValueError("Expected nonempty signed bytes in INT32 range")
    return data.reshape(-1)


def layouts(data: np.ndarray) -> list[Choice]:
    """Calculate exact bytes, including final partial bytes and all exceptions."""
    x = _flat(data)
    hist = np.bincount(x.view(np.uint8), minlength=256)
    nc = int(x.size - hist[0])
    mask = (x.size + 7) // 8
    rows = [Choice(False, 8, x.size), Choice(True, 8, HEADER.size + mask + nc)]
    for b in range(7, 1, -1):
        threshold = 1 << (b - 1)
        overflow = int(hist[threshold : 257 - threshold].sum())
        for use_mask, n in ((False, x.size), (True, nc)):
            length = (
                HEADER.size + (mask if use_mask else 0) + (n * b + 7) // 8 + overflow
            )
            rows.append(Choice(use_mask, b, length))
    return rows


def pack(data: np.ndarray, choice: Choice) -> bytes:
    """Encode a fixed stream; escape the most negative short code and all outliers."""
    x = _flat(data)
    if choice not in layouts(x):
        raise ValueError("invalid layout or cost")
    b = choice.bits
    if b == 8 and not choice.mask:
        return x.tobytes()
    occupied = x != 0
    mask = np.packbits(occupied, bitorder="little").tobytes() if choice.mask else b""
    values = x[occupied] if choice.mask else x
    escapes = b""
    if b == 8:
        codes = values.tobytes()
    else:
        mid = 1 << (b - 1)
        extreme = (values >= mid) | (values <= -mid)
        escapes = values[extreme].tobytes()
        short = values.view(np.uint8).copy()
        short[extreme] = mid
        pieces = []
        shifts: np.ndarray = np.arange(b, dtype=np.uint8)
        for start in range(0, short.size, 65536):
            bits = (short[start : start + 65536, None] >> shifts) & 1
            pieces.append(np.packbits(bits, bitorder="little").tobytes())
        codes = b"".join(pieces)
    payload = HEADER.pack(b + 16 * choice.mask, len(codes)) + mask + codes + escapes
    if len(payload) != choice.size:
        raise ValueError("incorrect byte accounting")
    return payload


def unpack(stream: bytes, n: int) -> np.ndarray:
    """Independently decode a non-raw stream and reject inconsistent lengths."""
    if len(stream) < HEADER.size or not 0 < n <= 0x7FFFFFFF:
        raise ValueError("invalid extent")
    tag, span = HEADER.unpack_from(stream)
    b = tag & 15
    if not 2 <= b <= 8 or tag >= 32 or tag == 8:
        raise ValueError("invalid format")
    mask_bytes = (n + 7) // 8 if tag & 16 else 0
    start = HEADER.size + mask_bytes
    end = start + span
    if end > len(stream):
        raise ValueError("truncated")
    keep = None
    count = n
    if mask_bytes:
        flags = np.unpackbits(
            np.frombuffer(stream, np.uint8, mask_bytes, HEADER.size), bitorder="little"
        )
        if flags[n:].any():
            raise ValueError("nonzero mask padding")
        keep = flags[:n].astype(bool)
        count = int(keep.sum())
    if span != (count * b + 7) // 8:
        raise ValueError("main code length")
    src = np.frombuffer(stream, np.uint8, span, start)
    if b == 8:
        values = src.view(np.int8)
        if end != len(stream):
            raise ValueError("trailing bytes")
    else:
        mid = 1 << (b - 1)
        bits = np.unpackbits(src, bitorder="little")
        if bits[count * b :].any():
            raise ValueError("nonzero bit padding")
        raw = bits[: count * b].reshape(-1, b) @ (1 << np.arange(b, dtype=np.int16))
        missing = raw == mid
        if len(stream) - end != int(missing.sum()):
            raise ValueError("exception count")
        values = np.where(raw >= mid, raw - 2 * mid, raw).astype(np.int8)
        values[missing] = np.frombuffer(stream, np.int8, offset=end)
    if keep is None:
        return values
    if (values == 0).any():
        raise ValueError("zero in nonzero stream")
    output: np.ndarray = np.zeros(n, np.int8)
    output[keep] = values
    return output
