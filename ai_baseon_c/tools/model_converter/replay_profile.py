"""Identify the cost of replay in the actual memory placement, in target ticks.

The probe is an offline input. An empty or inconclusive observation never
enables extra passes. No board IDs, address tests, frequencies or user timings
are needed by the generated inference package.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
from math import log, sqrt
from pathlib import Path
from statistics import median
from struct import unpack

from .schema import ConversionError

_BACKENDS = {0: "unverified", 1: "aarch64_neon", 2: "m7_dsp"}
# Outputs and active bytes (readable codes + four bytes per accumulator).
_ANCHORS = ((2304, 11520), (13824, 69120), (6912, 55296))
_MIDDLE = (6480, 32400)
# Four mirrored arms per shape. Exclude header words 0..2 and checksum 63.
PROBE_REPEATS = (3, 5, 4, 3)
PROBE_OFFSETS = tuple(accumulate((4 * n for n in PROBE_REPEATS), initial=3))
_MARGIN = 0.07


@dataclass(frozen=True)
class Observation:
    """One ABBA sequence, normalized per output. Positive delta favors replay."""

    retain: float
    delta: float
    uncertainty: float

    @classmethod
    def measure(cls, samples: tuple[int, ...], outputs: int) -> Observation:
        """Charge both mirrored drift and the largest within-arm median deviation."""
        repeats = len(samples) // 4
        runs = [samples[i:i + repeats] for i in range(0, len(samples), repeats)]
        centers = [median(arm) for arm in runs]
        a, b, c, d = centers
        noise = max(median(abs(x - center) for x in arm) for arm, center in zip(runs, centers))
        drift = (abs(a - d) + abs(b - c)) / 2
        return cls((a + d) / (2 * outputs), (a + d - b - c) / (2 * outputs),
                   (drift + 2 * noise + 2) / outputs)


@dataclass(frozen=True)
class Profile:
    """One versioned observation per footprint and stride."""

    digest: str
    backend: str
    anchors: tuple[Observation, ...]

    @property
    def version(self) -> int:
        """Only the four-point record can opt into workspace reclamation."""
        return 2 if len(self.anchors) == 4 else 1

    def predict(self, stride: int, footprint: int, outputs: int) -> dict:
        """Interpolate the net cost, discounting extrapolation beyond the probe."""
        small, large, step = self.anchors[:3]
        low, high, step_size = (entry[1] for entry in _ANCHORS)
        if stride == 1:
            # Interpolate on just one side of the observed memory transition.
            if self.version == 2:
                if footprint < _MIDDLE[1]:
                    high, large = _MIDDLE[1], self.anchors[3]
                else:
                    low, small = _MIDDLE[1], self.anchors[3]
            mix = min(1.0, max(0.0, log(footprint / low) / log(high / low)))
            estimate = Observation(*(
                (1 - mix) * getattr(small, key) + mix * getattr(large, key)
                for key in ("retain", "delta", "uncertainty")))
        else:
            estimate = step
            high = step_size
        distance = max(1.0, footprint / high)
        saving = estimate.delta - estimate.uncertainty
        # Negative savings are never attenuated into a positive decision.
        lower = saving / sqrt(distance) if saving > 0 else saving
        gain = lower / estimate.retain
        supported = self.backend != "unverified" and (stride == 1 or footprint >= high)
        return {
            "working_set_bytes": footprint, "estimated_ticks_saved": round(estimate.delta * outputs),
            "conservative_fraction": round(gain, 6),
            "decision": "replay" if supported and gain >= _MARGIN else "retain",
        }


def decode(value: str) -> Profile:
    """Reject malformed, mixed-version, incomplete or corrupted measurements."""
    if not isinstance(value, str) or len(value) != 512:
        raise ConversionError("Expected a 256-byte replay probe record")
    try:
        data = bytes.fromhex(value)
    except ValueError as exc:
        raise ConversionError("Invalid replay profile encoding") from exc
    if len(data) != 256:
        raise ConversionError("Incomplete replay profile")
    words = unpack("<64I", data)
    checksum = 2166136261
    for byte in data[:-4]:
        checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
    if (words[0] != 0x41494352 or words[1] not in (1, 2)
            or words[2] not in _BACKENDS or checksum != words[-1]
            or not all(0 < t < 2**31 for t in words[3:-1])):
        raise ConversionError("Invalid replay probe version, counter or checksum")
    offsets = (3, 23, 43, 63) if words[1] == 1 else PROBE_OFFSETS
    anchors = tuple(
        Observation.measure(words[start:end], size)
        for start, end, (size, _) in zip(offsets, offsets[1:], (*_ANCHORS, _MIDDLE))
    )
    return Profile(sha256(data).hexdigest(), _BACKENDS[words[2]], anchors)


def load_record(path: str | Path | None) -> str | None:
    """Store only the portable measurement in deployment options and projects."""
    if path is None:
        return None
    source = Path(path).expanduser()
    if not source.is_file():
        raise ConversionError("Replay profile must be a regular binary file")
    with source.open("rb") as file:
        record = file.read(257).hex()
    decode(record)
    return record
