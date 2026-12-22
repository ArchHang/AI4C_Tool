"""Produce PC references and AArch64 images without opening the cable."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE.parents[1]
QEMU = HERE.parent / "qemu"
# A pure build can use the bare-metal tools on PATH. Vendor SDK operations
# must instead use the installation explicitly chosen by the developer.
FD = Path(os.environ["ANLOGIC_FD"]).resolve() if os.getenv("ANLOGIC_FD") else None
CROSS = (str(FD / "toolchain/gcc/aarch64/bin/aarch64-none-elf-")
         if FD else "aarch64-none-elf-")
MODELS = ("cnn11", "dw11", "rnn1803", "gru1803", "lstm1803")
PRECISIONS = ("fp32", "int8", "int16")
COMMON = ["-std=c99", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", "-O3",
          "-fno-fast-math", "-ffp-contract=off"]
BARE = [*COMMON, "-mcpu=cortex-a35", "-fno-stack-protector", "-ffunction-sections",
        "-fdata-sections", "-nostdlib", "-Wl,--build-id=none,--gc-sections"]
VARIANTS = {"scalar": ["-fno-tree-vectorize", "-DNN_FORCE_PORTABLE=1"],
            "neon": ["-fno-tree-vectorize"], "auto": [], "base": ["-DNN_GRAPH_NEON_TUNE=0"],
            "fast": ["-DNN_FAST_ACTIVATIONS=1"]}


def export(work, models):
    """Require the same labeled images in the same order for all five models."""
    sys.path[:0] = [str(LIB / "tools"), str(QEMU)]
    from check_arm_kernels import fixture
    from model_converter import convert_checkpoint, save_graph_checkpoint
    import torch

    inputs = labels = None
    for stem in MODELS:
        archive = models / f"image_{stem}_eval.npz"
        with np.load(archive, allow_pickle=False) as data:
            if inputs is None:
                inputs, labels = data["inputs"], data["labels"]
            if (inputs.shape != (360, 64) or labels.shape != (360,)
                    or not np.array_equal(inputs, data["inputs"])
                    or not np.array_equal(labels, data["labels"])
                    or not np.isfinite(data["reference"]).all()
                    or data["reference"].shape != (360, 10)):
                raise ValueError(f"invalid or different test set in {archive}")
        name = stem.rstrip("0123456789")
        for precision in PRECISIONS:
            convert_checkpoint(models / f"image_{stem}.pth", work / "packages" / f"{name}_{precision}",
                               precision=precision, input_scale=1 / 16, bundle_runtime=True)

    pixels = inputs * 16
    if pixels.min() < 0 or pixels.max() > 16 or not np.array_equal(pixels, pixels.astype(np.uint8)):
        raise ValueError("test data must be exact pixel multiples of 1/16")
    rows = ("    {" + ",".join(map(str, row)) + "},\n" for row in pixels.astype(np.uint8))
    (work / "samples.h").write_text("static const unsigned char samples[][64] = {\n"
                                    + "".join(rows) + "};\n", encoding="ascii")
    torch.manual_seed(5831)
    network, shape = fixture("signed")
    graph = save_graph_checkpoint(network.eval(), torch.rand(shape), work / "signed.pth")
    convert_checkpoint(graph, work / "signed-auto/bundle", precision="int8", q28=True)


def command(args):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE).stdout.decode("utf8", "replace")


def compile_case(job):
    work, name, variant = job
    folder = work / "packages" / name
    suffix = "_" + variant if variant else ""
    output = work / "bin" / (name + suffix)
    sources = [HERE / "start.S"]
    switches = []
    if not variant:
        sources.append(HERE / "probe.c")
        if name in ("s16", "s16size"):
            switches = ["-DTEST_EDGES", "-I", work / "packages/cnn_int16"]
            if name == "s16size":
                switches.append("-Os")
            sources.append(HERE / "int16_edges.c")
        elif name == "edges":
            switches = ["-DTEST_EDGES", "-O2", "-fno-tree-vectorize", "-Wl,--defsym=edge_case=1",
                        "-I", LIB / "src/kernels",
                        "-I", LIB / "include", "-I", work / "signed-auto/bundle"]
            sources.append(QEMU / "neon_backend.c")
    else:
        switches = ["-I", work, "-I", folder, "-DQUANTIZED=" + str(int(not name.endswith("fp32")))]
        sources.extend([HERE / "inference.c", folder / "model.c"])
        if variant in ("host", "hostfast"):
            if variant == "hostfast":
                switches.extend(VARIANTS["fast"])
            command(["gcc", *COMMON, *VARIANTS["scalar"], "-DHOST_CHECK", *switches,
                     *sources[1:], "-lm", "-o", output.with_suffix(".exe")])
            command([output.with_suffix(".exe"), output.with_suffix(".raw")])
            return
        switches.extend(VARIANTS[variant])

    link_image(output, switches, sources)


def link_image(output, switches, sources):
    """Check the boot stub, loadable image and emitted instruction families."""
    elf = output.with_suffix(".elf")
    binary = output.with_suffix(".bin")
    command([CROSS + "gcc", *BARE, *switches, "-T", HERE / "ocm.ld", *sources,
             "-Wl,--start-group", "-lm", "-lc", "-lgcc", "-lnosys", "-Wl,--end-group", "-o", elf])
    command([CROSS + "objcopy", "-O", "binary", elf, binary])
    data = binary.read_bytes()
    disassembly = command([CROSS + "objdump", "-d", elf])
    if not 4096 <= len(data) <= 131072 or data[4:8] != b"\0\0\0\x14":
        raise ValueError("unexpected image: " + output.name)
    if re.search(r" <(?:_sbrk|_write|_read|_close|_lseek|malloc|free)>:", disassembly):
        raise ValueError("unexpected system call or allocation in " + output.name)
    ops = {op: len(re.findall(r"\s" + op + r"\s+v\d+\.", disassembly))
           for op in ("smull", "smull2", "smlal", "smlal2", "sadalp", "sdot", "udot")}
    meta = dict(sha256=hashlib.sha256(data).hexdigest(), length=len(data), instructions=ops,
                size=command([CROSS + "size", elf]).splitlines()[-1].split()[:3])
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(output.name, len(data), sum(ops.values()), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--export", type=Path, metavar="MODELS", help="folder with PTH/NPZ pairs")
    cli.add_argument("--only", nargs="+", help="image names, e.g. probe edges cnn_int8_auto")
    args = cli.parse_args()
    work = args.work.resolve()
    (work / "bin").mkdir(parents=True, exist_ok=True)
    if args.export:
        export(work, args.export.resolve())

    jobs = {key: (work, key, "") for key in ("probe", "edges", "s16", "s16size")}
    for stem in MODELS:
        for precision in PRECISIONS:
            name = stem.rstrip("0123456789") + "_" + precision
            if stem.endswith("1803") and precision != "int8":
                for variant in ("fast", "hostfast"):
                    jobs[f"{name}_{variant}"] = (work, name, variant)
            for variant in ("host", "auto", "scalar", "neon", "base"):
                if variant in ("neon", "base") and precision != "int8":
                    continue
                jobs[f"{name}_{variant}"] = (work, name, variant)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compile_case, [jobs[key] for key in args.only or jobs]))


if __name__ == "__main__":
    main()
