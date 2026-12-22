"""Build isolated FS01 microbenchmarks using the same toolchain as the model suite."""

import argparse
from pathlib import Path
import sys

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH.parent))
sys.path.insert(0, str(BENCH))
import arithmetic
from build import HERE, LIB, link_image


def build(work, name, flags, sources):
    link_image(work / "bin" / ("bench_" + name),
               ["-DBENCH_EVENTS", "-fno-tree-vectorize", "-I", HERE, "-I", BENCH, *flags],
               [HERE / "start.S", BENCH / "events.S", *sources])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("groups", nargs="+", choices=["clock", "arithmetic", "ocm", "dot",
                                                   "profiles", "cold", "instruction", "unroll",
                                                   "train", "ddr", "external", "route", "loops", "half"])
    cli.add_argument("--hpf", type=Path)
    cli.add_argument("--base", type=Path, help="model suite directory with packages and samples.h")
    cli.add_argument("--models", nargs="+")
    cli.add_argument("--variants", nargs="+", default=["auto"], choices=("scalar", "neon", "auto"))
    args = cli.parse_args()
    work = args.work.resolve()
    (work / "bin").mkdir(parents=True, exist_ok=True)
    if "train" in args.groups:
        from ddr_build import training

        if not args.hpf:
            cli.error("--hpf is required for the DDR training image")
        training(work, args.hpf, build)
    if "ddr" in args.groups:
        from ddr_build import memory

        memory(work, build)
    if "external" in args.groups:
        from ddr_build import DDR
        from profile_build import profiles

        if not args.base or not args.models:
            cli.error("--base and --models required for DDR tests")
        profiles(work, args.base.resolve(), args.variants, args.models, DDR, "ddr")
    if "route" in args.groups:
        from profile_build import profiles

        if not args.base or not args.models:
            cli.error("--base and --models required for weight routing")
        profiles(work, args.base.resolve(), args.variants, args.models, cold=True, route=True)
    if "loops" in args.groups:
        from profile_build import MODELS, profiles

        if not args.base:
            cli.error("--base required for loop unrolling")
        profiles(work, args.base.resolve(), ["auto"], [f"{m}_int8" for m in MODELS],
                 ["-funroll-loops"], "loop")
    if set(args.groups) & {"profiles", "cold"}:
        from profile_build import MODELS, profiles

        if not args.base:
            cli.error("--base is required for profiling")
        names = args.models or [f"{m}_{p}" for m in MODELS for p in ("fp32", "int8", "int16")]
        for group in ("profiles", "cold"):
            if group in args.groups:
                profiles(work, args.base.resolve(), args.variants, names, cold=group == "cold")
    if "dot" in args.groups:
        build(work, "dot", ["-I", LIB / "tools/model_converter"],
              [BENCH / "dot.c", BENCH / "dot16.c"])
    if "half" in args.groups:
        build(work, "half", [], [BENCH / "half.c"])
    if "unroll" in args.groups:
        build(work, "unroll", ["-I", LIB / "tools/model_converter", "-funroll-loops"],
              [BENCH / "dot.c", BENCH / "dot16.c"])
    if "instruction" in args.groups:
        build(work, "instruction", [], [BENCH / "instruction.c", BENCH / "instruction.S"])
    if "arithmetic" in args.groups:
        arithmetic.emit(work)
        build(work, "arithmetic", ["-I", work], [BENCH / "arithmetic.c", work / "loops.S"])
    if "ocm" in args.groups:
        for cache, flags in (("wb", []), ("nc", ["-DBENCH_NC"])):
            build(work, "ocm_" + cache, flags, [BENCH / "memory.c", BENCH / "stream.S"])

    if "clock" in args.groups:
        for i, period in enumerate((100, 1100, 2100, 600), 1):
            build(work, f"clock{i}", [f"-DPERIOD={period * 1_000_000}u"], [BENCH / "clock.c"])


if __name__ == "__main__":
    main()
