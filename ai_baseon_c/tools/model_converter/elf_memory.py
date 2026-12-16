"""Inspect load images and run-time address ranges in a bare-metal ELF."""

import argparse
import json
from pathlib import Path
import struct

from .model_types import ConversionError


def _segments(path: Path) -> list[dict]:
    """Bound every table read. Never load or run the executable."""
    with path.open("rb") as stream:
        length = stream.seek(0, 2)
        stream.seek(0)
        header = stream.read(64)
        if (len(header) < 52 or header[:4] != b"\x7fELF" or header[4] not in (1, 2)
                or header[5] not in (1, 2) or header[6] != 1):
            raise ConversionError("Expected ELF32/ELF64")
        wide = header[4] == 2
        order = "<" if header[5] == 1 else ">"
        layout = struct.Struct(order + ("HHIQQQIHHH" if wide else "HHIIIIIHHH"))
        entry = struct.Struct(order + ("IIQQQQQQ" if wide else "IIIIIIII"))
        if len(header) < (64 if wide else 52):
            raise ConversionError("Truncated ELF header")
        kind, _, version, _, table, _, _, size, step, count = layout.unpack_from(header, 16)
        if (kind != 2 or version != 1 or size != (64 if wide else 52)
                or step != entry.size or not 1 <= count <= 4096 or table < size
                or table + step * count > length):
            raise ConversionError("Invalid or unsupported executable program header table")
        stream.seek(table)
        segments = []
        end = 1 << (64 if wide else 32)
        for _ in range(count):
            block = stream.read(step)
            if len(block) != step:
                raise ConversionError("Truncated program header")
            values = entry.unpack(block)
            if values[0] != 1:  # PT_LOAD
                continue
            if wide:
                _, flags, offset, vma, lma, file_size, memory_size, _ = values
            else:
                _, offset, vma, lma, file_size, memory_size, flags, _ = values
            if (file_size > memory_size or (file_size and offset + file_size > length)
                    or vma + memory_size > end or lma + file_size > end):
                raise ConversionError("Invalid PT_LOAD extent")
            if memory_size:
                segments.append(dict(vma=vma, lma=lma, file_bytes=file_size,
                                     memory_bytes=memory_size, flags=flags))
    if not segments:
        raise ConversionError("No nonempty loadable segments")
    return segments


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union of half-open intervals. A data copy may have distinct LMA and VMA."""
    result = []
    for left, right in sorted(spans):
        if left >= right:
            continue
        if result and result[-1][1] >= left:
            result[-1] = (result[-1][0], max(result[-1][1], right))
        else:
            result.append((left, right))
    return result


def _length(spans: list[tuple[int, int]]) -> int:
    return sum(right - left for left, right in spans)


def inspect_elf(path: Path, regions: dict[str, tuple[int, int]], *, alignment: int = 4) -> dict:
    """Measure static placement, never infer stack high-water marks or bus access."""
    if type(alignment) is not int or alignment < 1 or alignment & (alignment - 1):
        raise ConversionError("Alignment must be a positive power of two")
    if not isinstance(regions, dict) or not 1 <= len(regions) <= 64:
        raise ConversionError("Provide 1 to 64 disjoint memory regions")
    spans = {}
    for name, pair in regions.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(pair, (list, tuple))
                or len(pair) != 2 or any(type(n) is not int for n in pair)):
            raise ConversionError("Expected region name, start address and byte count")
        base, size = pair
        end = base + size
        if (base < 0 or size <= 0 or end > 2**64
                or any(a < end and base < b for a, b in spans.values())):
            raise ConversionError("Invalid or overlapping memory regions")
        spans[name] = base, end

    segments = _segments(path)
    load = _merge([(r["lma"], r["lma"] + r["file_bytes"]) for r in segments])
    runtime = _merge([(r["vma"], r["vma"] + r["memory_bytes"]) for r in segments])
    occupied = _merge(load + runtime)
    report = {}
    for name, (start, end) in spans.items():
        def clip(ranges):
            return [(max(a, start), min(b, end)) for a, b in ranges if a < end and start < b]

        blocks = clip(occupied)
        cursor, largest = start, 0
        for left, right in [*blocks, (end, end)]:
            aligned = (cursor + alignment - 1) & -alignment
            largest = max(largest, left - aligned)
            cursor = right
        report[name] = dict(start=start, capacity_bytes=end - start,
                            load_bytes=_length(clip(load)), runtime_bytes=_length(clip(runtime)),
                            occupied_bytes=_length(blocks), largest_aligned_gap_bytes=largest)
    missing = _length(occupied) - sum(r["occupied_bytes"] for r in report.values())
    return dict(segments=segments, regions=report, unmapped_bytes=missing, alignment=alignment,
                scope="ELF PT_LOAD only. Physical address is assumed to be LMA. "
                      "Subtract external reservations, stack and heap before using gaps.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--region", nargs=3, metavar=("NAME", "START", "BYTES"),
                        action="append", required=True)
    parser.add_argument("--alignment", type=int, default=4)
    args = parser.parse_args()
    try:
        regions = {name: (int(start, 0), int(size, 0)) for name, start, size in args.region}
        if len(regions) != len(args.region):
            raise ConversionError("Duplicate region name")
        result = inspect_elf(args.image, regions, alignment=args.alignment)
    except (ConversionError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 3 if result["unmapped_bytes"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
