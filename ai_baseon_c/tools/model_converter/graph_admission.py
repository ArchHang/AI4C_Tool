"""Estimate prefix admission without using validation samples or weakening storage bounds."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .graph_replay import Projection


@dataclass(frozen=True, slots=True)
class Admission:
    """Channels retained, with the subset that actually requires decoding."""

    kept: int
    narrow: int


def simulate(layer: Projection, suffix: int, fits: Iterable[bool], *, scan: bool) -> Admission:
    """Replay the two C codecs' sequential admission rules, in bytes.

    A scanned plane needs a full INT32 write before contraction. A streamed
    pool can attempt a halfword record even if a full record no longer fits.
    """
    remaining = layer.accumulator_bytes(suffix)
    wide = (4 if scan else 3) * layer.plane
    small = 2 * layer.plane + 4
    kept = narrow = 0
    for can_shrink in fits:
        if kept == layer.channels or remaining < (wide if scan else small):
            break
        # The first wide plane opens the forward decode gap. Once all
        # remaining planes fit, the scanner stops converting them.
        shrink = can_shrink and (
            not scan or (kept > 0 and remaining < wide * (layer.channels - kept))
        )
        length = small if shrink else wide
        if remaining < length:
            break
        remaining -= length
        kept += 1
        narrow += int(shrink)
    return Admission(kept, narrow)


def estimate(layer: Projection, suffix: int, codes: np.ndarray, *, scan: bool,
             nonnegative: bool) -> dict[str, int]:
    """Return a range of replay counts and an independent-input prior.

    Args:
        layer: Projection before variable-width compression.
        suffix: Number of channels outside the fixed-width reservation.
        codes: Signed weight rows produced by the selected INT8 encoder.
        scan: True for unpooled INT32 scans, false for streamed pool records.
        nonnegative: Whether the source is a nonnegative signed ReLU code.

    The endpoints need no distribution assumption. The central estimate
    assumes a six-sigma input span and ignores spatial correlations. It must
    never authorize a narrower allocation or remove a runtime range check.
    """
    rows: np.ndarray = codes.reshape(layer.channels, -1).astype(np.float64)
    span = 127 if nonnegative else 255
    bound = np.abs(rows).sum(axis=1) * span
    # The pool selects one of several dots, so include all pre-pool samples
    # in the extreme-value prior. No amplification factor enters the L1 bound.
    points = layer.macs_per_channel // rows.shape[1]
    spread = span / 3 * math.sqrt(2 * math.log(2 * points))
    likely = np.minimum(bound, np.linalg.norm(rows, axis=1) * spread)
    low = simulate(layer, suffix, bound <= 65535, scan=scan)
    mid = simulate(layer, suffix, likely <= 65535, scan=scan)
    high = simulate(layer, suffix, [True] * layer.channels, scan=scan)
    return {
        "min_replay": layer.channels - high.kept,
        "predicted_replay": layer.channels - mid.kept,
        "max_replay": layer.channels - low.kept,
        "predicted_narrow": mid.narrow,
        "predicted_replay_macs": (layer.channels - mid.kept) * layer.macs_per_channel,
    }
