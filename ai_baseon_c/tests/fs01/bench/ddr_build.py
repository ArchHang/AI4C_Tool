"""Bind the DDR test to the inspected FS01 profile and FD 2026.2, without executing HPF code."""

import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from build import command, CROSS, FD

HERE = Path(__file__).resolve().parent
HASHES = {
    "soc_prj.hpf": "bbc5b55b61e77bdfa5feba8fd4871dc0b9904d3e08b4879d68cfe1880f4d5cd8",
    "libddr.a": "92ddb192bf73ab9c0e6aab03f64330ad8f987986a4eaaaed8018b7306b265622",
    "fd_ddr_init.c": "93e5883ccd5e619926a97191d8b89d7d7825ebfbd62fbaa9a44557915ebd81e5",
    "ddr_speed_bin.c": "fc43b6279e9b3617be1c091793d7dff759389345391d5bce742b87ff37dfa960",
}
DDR = ["-DBENCH_DDR=0x08000000"]


def training(work, hpf, build):
    """Use only the parameterized functions. Never link a demo board startup or PL image."""
    # The generic parameter API and speed-bin tables are provided in a board example folder.
    if FD is None:
        raise ValueError("Set ANLOGIC_FD to the verified FD installation for DDR training")
    sdk = FD / "data/embeddedsw/master_sdk"
    example = sdk / "solutions/boards/board_dr1x90_ad101_v10"
    lib = sdk / "prebuild/dr1m90/64/libddr.a"
    init = example / "src/fd_ddr_init.c"
    tables = example / "src/ddr_speed_bin.c"
    for path, key in zip((hpf, lib, init, tables), HASHES, strict=True):
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[key]:
            raise ValueError(f"unreviewed DDR inputs: {key}")
    with ZipFile(hpf) as package:
        tcl = package.read("HPFs/soc_plat.tcl").decode().replace("\r", "")
    fields = dict(re.findall(r"^set (DDRC_\w+|OSC_CLK)\s+(\S+)", tcl, re.M))
    glue = re.findall(r"mask_write (0xF842\w+) (0x\w+) (0x\w+)", tcl)
    masks = {28: 0xffffffff, 32: 0xffff, 36: 0x70000000, 44: 0xffffffff, 48: 0xffff}
    expected = {(0xf8428000 + 4096 * i + k, m, 0) for i in range(8) for k, m in masks.items()}
    if {tuple(int(v, 16) for v in row) for row in glue} != expected:
        raise ValueError("unexpected DDR glue settings")

    folder = work / "vendor"
    folder.mkdir(exist_ok=True)
    text = init.read_text(encoding="utf8")
    anchor = "int ddr_init_by_params(const ddr_params_t* parm)\n{"
    extracted = text.split("// called by socplat_init")[0] + text[text.index(anchor):]
    if "->io_vol" in extracted or "FD_PARA_" in extracted:
        raise ValueError("unexpected DDR configuration path")
    (folder / "api.c").write_text(extracted, encoding="utf8")
    header = (example / "inc/fd_ddr_init.h").read_text(encoding="utf8")
    (folder / "fd_ddr_init.h").write_text(header.replace('#include "soc_plat.h"', ""), encoding="utf8")
    (folder / "al_printf.h").write_text("int al_printf(const char *, ...);\n", encoding="ascii")
    opts = ["-I", folder, "-I", example / "inc", "-DROW_COL_BANK=0", "-DROW_BANK_COL=1",
            "-DBANK_ROW_COL=2", "-DFD_PARA_DRAM_WIDTH=16", "-DDDR_COMP_WIDTH_x8=8",
            "-DBENCH_TRAIN", "-Wl,--wrap=dr1x90_field_wait,--wrap=pll_ddr_waitLock"]
    build(work, "train", opts, [HERE / "train.c", folder / "api.c", tables, lib])
    elf = work / "bin/bench_train.elf"
    symbols = command([CROSS + "nm", elf])
    if (" __wrap_pll_ddr_waitLock" not in symbols or " __wrap_dr1x90_field_wait" not in symbols
            or " T pll_ddr_waitLock" in symbols or re.search(r" T (clk_cpu|pll_cpu|uart)", symbols)):
        raise ValueError("unsafe call graph")
    (work / "profile.json").write_text(json.dumps(dict(inputs=HASHES, parameters=fields), indent=2),
                                       encoding="utf8")


def memory(work, build):
    for clear, name in enumerate(("guard", "clear")):
        build(work, "ddr_" + name, [*DDR, "-DBENCH_NC", f"-DCLEAR_ONLY={clear}"], [HERE / "guard.c"])
    for large, suffix in enumerate(("small", "large")):
        for attr, opts in (("wb", []), ("nc", ["-DBENCH_NC"])):
            build(work, f"ddr_{suffix}_{attr}", [*DDR, f"-DLARGE={large}", *opts],
                  [HERE / "memory.c", HERE / "stream.S"])
