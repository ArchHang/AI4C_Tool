"""Produce matched loops with one dependency chain or eight independent chains."""

from pathlib import Path

REPEATS = 7
LOOPS = 2048
UNROLL = 64


def operations():
    """name, useful lanes, assembler template, FP input width (0 for integers)."""
    for reg, bits in (("w", 32), ("x", 64)):
        for op in ("add", "mul", "madd"):
            d = reg + "{d}"
            args = f"{d}, {reg}1, {reg}2, {d}" if op == "madd" else f"{d}, {d}, {reg}1"
            yield f"i{bits}_{op}", 1, op + " " + args, 0
    for reg, bits in (("s", 32), ("d", 64)):
        for op in ("fadd", "fmul", "fmadd"):
            d = reg + "{v}"
            args = f"{d}, {reg}1, {reg}2, {d}" if op == "fmadd" else f"{d}, {d}, {reg}1"
            yield f"f{bits}_{op}", 1, op + " " + args, bits

    for suffix, bits in (("16b", 8), ("8h", 16), ("4s", 32), ("2d", 64)):
        d = "v{v}." + suffix
        for op in (("add", "mul", "mla") if bits < 64 else ("add",)):
            left = "v1." + suffix if op == "mla" else d
            yield f"vi{bits}_{op}", 128 // bits, f"{op} {d}, {left}, v2.{suffix}", 0
        if bits >= 32:
            for op in ("fadd", "fmul", "fmla"):
                left = "v1." + suffix if op == "fmla" else d
                yield f"vf{bits}_{op}", 128 // bits, f"{op} {d}, {left}, v2.{suffix}", bits
    for bits, out, src in ((8, "8h", "8b"), (16, "4s", "4h"), (32, "2d", "2s")):
        yield f"vi{bits}_smlal", 64 // bits, f"smlal v{{v}}.{out}, v1.{src}, v2.{src}", 0
    yield "vi16_sadalp", 4, "sadalp v{v}.4s, v1.8h", 0
    yield "vi32_sshr", 4, "sshr v{v}.4s, v{v}.4s, #7", 0
    yield "i64_asr", 1, "asr x{d}, x{d}, #7", 0
    yield "f32_div", 1, "fdiv s{v}, s{v}, s1", 32
    yield "vf32_div", 4, "fdiv v{v}.4s, v{v}.4s, v2.4s", 32


def cases():
    for name, lanes, instruction, fp in operations():
        for chains in (1, 8):
            yield name, lanes, instruction, fp, chains


def emit(folder: Path):
    """No compiler reassociation. Keep initialization outside the unrolled loop."""
    asm = [".text"]
    header = [f"enum {{ RUNS = {REPEATS}, LOOPS = {LOOPS} }};"]
    labels = []
    for name, _, template, fp, chains in cases():
        label = f"loop_{name}_{chains}"
        labels.append(label)
        header.append(f"extern void {label}(unsigned);")
        asm.extend([f".global {label}", ".balign 64", label + ":", "mov x1, #3", "mov x2, #5"])
        for i in range(4, 12):
            asm.append(f"mov x{i}, #7")
        for v in [1, 2, *range(16, 24)]:
            if fp:
                suffix = "4s" if fp == 32 else "2d"
                asm.append(f"fmov v{v}.{suffix}, #1.0")
            else:
                asm.append(f"movi v{v}.16b, #3")
        asm.append(".balign 64\n1:")
        for i in range(UNROLL):
            idx = i % chains
            asm.append(template.format(d=4 + idx, v=16 + idx))
        asm.extend(["subs w0, w0, #1", "b.ne 1b", "ret"])
    header.append("static void (*const loops[])(unsigned) = {" + ",".join(labels) + "};")
    (folder / "loops.S").write_text("\n".join(asm) + "\n", encoding="ascii")
    (folder / "loops.h").write_text("\n".join(header) + "\n", encoding="ascii")
