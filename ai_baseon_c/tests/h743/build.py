"""Build RAM-only H743 benchmarks from exported graph or boundary packages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import board_build

HERE = Path(__file__).resolve().parent
FLAGS = [
    "-mcpu=cortex-m7", "-mthumb", "-mfpu=fpv5-d16", "-mfloat-abi=hard",
    "-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off",
    "-ffunction-sections", "-fdata-sections",
]


def digest(path: Path) -> str:
    """Bind each result record to the binaries uploaded by the debugger."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(*args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr[-2500:])
    return result.stdout


def _compile(args, root, item, index):
    gcc = args.gcc
    objcopy = gcc.with_name(gcc.name.replace("gcc", "objcopy"))
    nm = gcc.with_name(gcc.name.replace("gcc", "nm"))
    case = args.exports / item["name"]
    package = case / "package"
    if digest(package / "model.c") != item.get("model_c_sha256", item.get("source_sha256")):
        raise ValueError("Stale model source")
    runtime = package / "runtime"
    obj = root / f"bundle_{index}.o"
    entry = f"edge_case_{index}"
    if args.edge:
        sources = [HERE.parent / "f446/edge_case.c"]
        sources.extend(runtime / n for n in item["runtime_files"])
    else:
        data = case / "input.bin"
        if digest(data) != item["input_sha256"]:
            raise ValueError("Stale input data")
        source = root / f"sample_{index}.S"
        source.write_text(
            '.section .rodata.sample,"a",%progbits\n.balign 32\n.global sample\n'
            f'sample:\n.incbin "{data.resolve().as_posix()}"\n'
            '.section .note.GNU-stack,"",%progbits\n', encoding="utf-8")
        sources = [HERE / "measure.c", source, f"-DBENCH_REPEATS={args.repeats}",
                   f"-DBENCH_QUANTIZED={int(item['precision'] in ('int8', 'int16'))}",
                   f"-DBENCH_BOTH={int(item['precision'] == 'both')}"]
    _run(gcc, *FLAGS, *args.define, "-nostdlib", "-r", "-I", package,
         "-I", runtime, f"-DEDGE_ENTRY={entry}", package / "model.c", *sources, "-o", obj)
    # Packages export the same API. Keep each package private to its wrapper.
    symbols = _run(nm, "-g", "--defined-only", obj)
    local = root / f"private_{index}.txt"
    local.write_text("".join(s.split()[-1] + "\n" for s in symbols.splitlines()
                             if s.split()[-1] != entry), encoding="ascii")
    final = root / f"case_{index}.o"
    _run(objcopy, f"--localize-symbols={local}", obj, final)
    return final


def _link(args, board, chunk, number):
    root = args.work / f"part_{number}"
    root.mkdir()
    out = args.out / str(number)
    out.mkdir()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(_compile, args, root, row, i) for i, row in enumerate(chunk)]
        objects = [j.result() for j in jobs]
    entries = [f"edge_case_{i}" for i in range(len(chunk))]
    hasher = hashlib.sha256()
    for obj in objects + board:
        hasher.update(obj.read_bytes())
    tag = int(hasher.hexdigest()[:8], 16)
    (root / "suite.h").write_text(
        f"#define EDGE_SUITE_ID UINT32_C(0x{tag:08x})\n"
        + "".join(f"extern int {e}(void);\n" for e in entries)
        + "static int (*const edge_cases[])(void) = {" + ", ".join(entries) + "};\n",
        encoding="ascii")
    elf = out / "models.elf"
    linker = HERE / "ram.ld"
    if args.internal_workspace:
        template = linker.read_text(encoding="utf-8")
        marker = "scratch_end = .;\n    } > EXT"
        if template.count(marker) != 1:
            raise ValueError("Missing scratch placement")
        linker = root / "internal.ld"
        linker.write_text(template.replace(marker, marker.replace("EXT", "AXI")),
                          encoding="utf-8")
    _run(args.gcc, *FLAGS, "-I", root, HERE / "start.S", HERE / "suite.c",
         *board, *objects, "-nostartfiles", "--specs=nosys.specs",
         "-T", linker, "-Wl,--gc-sections,-z,noexecstack", "-lm", "-o", elf)
    objcopy = args.gcc.with_name(args.gcc.name.replace("gcc", "objcopy"))
    _run(objcopy, "-O", "binary", "-R", ".payload", elf, root / "boot.bin")
    _run(objcopy, "-O", "binary", "-j", ".payload", elf, root / "payload.bin")
    boot = (root / "boot.bin").read_bytes()
    payload = (root / "payload.bin").stat().st_size
    if not 0 < len(boot) <= 512 * 1024 or not 0 < payload <= 64 * 1024**2:
        raise ValueError("Invalid SRAM or SDRAM image")
    words = 9 + sum(_words(args, row) for row in chunk)
    record = {
        "suite_id": tag, "elf_sha256": digest(elf), "cases": chunk,
        "clock_hz": 480000000, "defines": args.define,
        "workspace_memory": "AXI" if args.internal_workspace else "SDRAM",
        "external_workspace_sdclk_hz": None if args.internal_workspace else 32_000_000,
        "timer_check": None if args.edge else "TIM2 1 MHz, absolute difference <= 10 us",
        "compiler": _run(args.gcc, "-dumpfullversion").strip(), "cflags": FLAGS,
        "repetitions": 16 if args.edge else args.repeats,
        "rejected_calls_per_pass": 9 if args.edge else 0,
        "edge": bool(args.edge), "words": words,
        "boot_size": len(boot), "payload_size": payload,
        "boot_sha256": digest(root / "boot.bin"),
        "payload_sha256": digest(root / "payload.bin"),
    }
    (out / "models.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(number, len(chunk), len(boot), payload, words, flush=True)


def _words(args, row):
    if args.edge:
        return 6 + row["frames"] * row["classes"] * 2
    modes = 2 if row["precision"] == "both" else 1
    return 2 + modes * (args.repeats + row["size"])


def main() -> None:
    """Build bounded suites; no programmer or target access is required."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "gcc", "exports", "work", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--edge", type=Path, help="F446 build action's models.json")
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--internal-workspace", action="store_true",
                        help="Link test workspace and results into internal AXI SRAM")
    parser.add_argument("--define", action="append", default=[])
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10000:
        parser.error("Choose 1 to 10000 repetitions")
    if args.edge:
        rows = json.loads(args.edge.read_bytes())["cases"]
    else:
        rows = json.loads((args.exports / "cases.json").read_bytes())
    if args.case:
        rows = [r for r in rows if r["name"] in args.case]
        if set(args.case) != {r["name"] for r in rows}:
            parser.error("Unknown case")
    if not rows:
        parser.error("Empty test selection")
    args.out.mkdir(parents=True)
    args.work.mkdir(parents=True)
    board = board_build.build(args.gcc, args.project, args.work / "board",
                              external_workspace=not args.internal_workspace)
    chunks = [[]]
    words = 9
    for row in rows:
        size = _words(args, row)
        if size + 9 >= 24576:
            parser.error("A single case cannot fit in the DTCM mailbox")
        if (words + size >= 24576 or len(chunks[-1]) >= 18
                or (not args.edge and row["parameter_bytes"] > 1000000 and chunks[-1])):
            chunks.append([])
            words = 9
        chunks[-1].append(row)
        words += size
    for number, chunk in enumerate(chunks):
        _link(args, board, chunk, number)


if __name__ == "__main__":
    main()
