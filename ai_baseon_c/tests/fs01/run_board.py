"""Run local FS01 test binaries on an idle JTAG-boot target and verify the transcript."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HEADER = 256
FRAMES = 360
PROBES = ("probe", "edges", "s16", "s16size")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def check(out):
    """Independently check each challenge, CPU ID, counters and saved bytes offline."""
    jobs = json.loads((out / "jobs.json").read_text(encoding="utf8"))
    log = (out / "cpu.log").read_text(encoding="utf8", errors="replace").splitlines()
    for key in ("PL_BEFORE", "PL_AFTER"):
        require([s.split()[1].lower() for s in log if s.startswith(key)] == [jobs["pl"]], key)
    for core in (0, 1):
        parked = [s.split() for s in log if s.startswith(f"PARK {core} ")]
        require(len(parked) == 1 and int(parked[0][3], 16) == 0x6103FFE8 - 16 * core, "park")
        require(f"RESTORED {core} {parked[0][2]}" in log, "restore")
    require("OCM_RESTORED 184320" in log and "CPU_SEQUENCE_OK" in log, "restore log")
    # Archived trials can share one verified OCM backup. Live runs must
    # always retain both copies until the final byte comparison succeeds.
    saved, restored = out / "backup.bin", out / "check.bin"
    if saved.exists() or restored.exists():
        require(saved.stat().st_size == 184320 and saved.read_bytes() == restored.read_bytes(),
                "OCM recovery mismatch")
    if jobs.get("clock_mode"):
        for phase in ("START", "END"):
            require(f"CPU_CLOCK_{phase} {jobs['clock_mode']}" in log, "clock configuration")
    if jobs.get("fs01_ddr"):
        require("DDR_READY" in log and "DDR_ISOLATED" in log, "DDR status")
        original = [s.split()[2] for s in log if s.startswith("DDR_OLD 0xf8801074 ")]
        final = [s.split()[1:] for s in log if s.startswith("DDR_END ")]
        require(len(original) == len(final) == 1 and final[0] == [original[0], "0x0", "0x0"],
                "DDR bus, DFI or operating mode not restored")
    records = [s.split() for s in log if s.startswith("RESULT ")]
    require(len(records) == len(jobs["cases"]) > 0, "missing cases")
    for record, job in zip(records, jobs["cases"], strict=True):
        image, tag, idx, mode, seed, repeats, address, size = job
        raw = (out / f"{tag}.raw").read_bytes()
        w = struct.unpack_from("<64I", raw)
        require(len(raw) == size and record[1:3] == [tag, str(idx)]
                and int(record[3], 0) == 0x61010004
                and tuple(int(v, 0) for v in record[4:]) == w[:24], tag + " readback")
        require(w[:4] == (seed, 0x50415353, mode, repeats)
                and (w[4] >> 4) & 4095 == 0xD04 and w[5] & 0xFFFFFF == idx and w[6] == 12
                and not w[7] & 0x1005 and w[10] & 0x1005 == (0x1005 if mode else 1)
                and w[11] < 16384 and not any(w[12:16])
                and w[16] == seed ^ 0x39C52E7A, tag + " CPU/boot state")
        require(w[8] & 9 == 1 and 0 < w[17] < w[18] and 3 * w[18] < w[19] < 5 * w[18],
                f"{tag} PMU {w[17:20]}")
        if image in PROBES:
            require(w[20] == (seed & 1023) * 10 and w[21] == 0, tag + " SIMD")
        elif image.startswith("bench_"):
            require(w[20] == 0x41333542 and 0 < w[21] <= 4032 and w[22] == 0,
                    tag + " benchmark")
            require(not any(raw[HEADER + w[21] * 4:]), tag + " unexpected trailing data")
            if image in ("bench_ddr_guard", "bench_ddr_clear"):
                count = 8 * 1024 * 1024 // 4
                expected = (count,) * 3 if image.endswith("guard") else (0, 0, count)
                require(struct.unpack_from("<3I", raw, HEADER) == expected, tag + " DDR readback")
        elif image.startswith("case_"):
            require(w[20] == 0 and 0 < w[21] < 4096
                    and raw[HEADER:HEADER + w[21]].endswith(b"END\n")
                    and not any(raw[HEADER + w[21]:]), tag + " operator transcript")
        else:
            require(w[20:22] == (FRAMES, 10) and w[22] > 0 and w[23] == FRAMES * repeats
                    and w[24] > 0 and not any(w[25:28]), tag + " model")
    print(f"PASS {len(records)} runs, verified OCM, both CPUs, PL {jobs['pl']}")


def prepare(args):
    """Only fixed identifiers and decimal numbers enter the OpenOCD command."""
    require(re.fullmatch("[0-9a-f]{8}", args.pl), "supply the expected PL status as 8 hex digits")
    ddr = any(s == "bench_train" or s.startswith("bench_ddr") for s in args.images)
    require(ddr == args.train_fs01, "DDR requires an explicit FS01 training session")
    if ddr:
        require(args.images[:2] == ["bench_train", "bench_ddr_guard"]
                and args.images[-1] == "bench_ddr_clear" and args.modes == [1]
                and 0 in args.cores, "require training, validation and final clearing")
    args.out.mkdir(parents=True, exist_ok=False)
    cases, hashes = [], {}
    for i, image in enumerate(args.images):
        require(re.fullmatch("[a-z][a-z0-9_]{0,47}", image) and image not in hashes, image)
        binary = (args.bin_dir / f"{image}.bin").read_bytes()
        require(4096 <= len(binary) <= 131072 and binary[4:8] == b"\0\0\0\x14", image)
        build = json.loads((args.bin_dir / f"{image}.json").read_text(encoding="utf8"))
        require(build["length"] == len(binary) and build["sha256"] == hashlib.sha256(binary).hexdigest(),
                image + " differs from the checked build")
        (args.out / f"{image}.bin").write_bytes(binary)
        hashes[image] = build["sha256"]
        address = "0x61034000" if image == "edges" else "0x61030000"
        size = HEADER if image in PROBES else HEADER + FRAMES * (10 + args.repeats) * 4
        if image.startswith("case_"):
            size = HEADER + 4096
        if image.startswith("bench_"):
            size = 16384
        for mode in args.modes:
            cores = [0] if image in ("bench_train", "bench_ddr_guard", "bench_ddr_clear") else args.cores
            for core in (cores if i % 2 == 0 else reversed(cores)):
                tag = f"{image}_c{core}_m{mode}"
                seed = secrets.randbelow(0x7FFFFFFE) + 1
                cases.append([image, tag, core, mode, seed, args.repeats, address, size])
    jobs = dict(pl=args.pl, cases=cases, binaries=hashes)
    if args.clock_mode != "keep":
        jobs["clock_mode"] = args.clock_mode
    if ddr:
        jobs["fs01_ddr"] = True
    (args.out / "jobs.json").write_text(json.dumps(jobs, indent=2), encoding="utf8")
    return " ".join("{" + " ".join(map(str, row)) + "}" for row in cases)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--bin-dir", type=Path)
    cli.add_argument("--images", nargs="+")
    cli.add_argument("--modes", type=int, nargs="+", choices=(0, 1), default=[1])
    cli.add_argument("--cores", type=int, nargs="+", choices=(0, 1), default=[0, 1])
    cli.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    cli.add_argument("--pl", type=str.lower)
    cli.add_argument("--skill", type=Path, default=Path.home() / ".codex/skills/anlogic-fs01")
    cli.add_argument("--run", action="store_true", help="borrow OCM on an idle FS01 in JTAG boot")
    cli.add_argument("--train-fs01", action="store_true",
                     help="train a reset, unused FS01 DDR and overwrite 0x08000000..0x087fffff")
    cli.add_argument("--clock-mode", default="keep", choices=("keep", "boost", "require", "restore"),
                     help="FS01 -2 only. Change CPU PLL, verify 1 GHz or restore the JTAG clock")
    args = cli.parse_args()
    if args.run:
        if args.clock_mode in ("boost", "restore"):
            require(not args.train_fs01 and args.images and
                    all(re.fullmatch(r"bench_clock[1-4]", name) for name in args.images),
                    "clock changes require a dedicated frequency test")
        if not (args.bin_dir and args.images and args.pl):
            cli.error("--run needs --bin-dir, --images and --pl")
        for values in (args.cores, args.modes):
            require(len(values) == len(set(values)), "duplicate core/mode")
        if not os.getenv("ANLOGIC_FD"):
            cli.error("--run requires ANLOGIC_FD pointing to the verified FD installation")
        ocd = Path(os.environ["ANLOGIC_FD"]).resolve() / "toolchain/openocd/fpsoc"
        if not (ocd / "bin/openocd.exe").is_file() or not (ocd / "share/openocd/scripts").is_dir():
            cli.error("Cannot locate the FS01 OpenOCD tools under ANLOGIC_FD")
        scripts = args.skill.resolve() / "scripts"
        if not (scripts / "cable.py").is_file():
            cli.error("--skill requires the FS01 adapter helper scripts/cable.py")
        sys.path.insert(0, str(scripts))
        import cable

        jobs = prepare(args)
        cmd = [ocd / "bin/openocd.exe", "-s", ocd / "share/openocd/scripts",
               "-c", "set clock_mode " + args.clock_mode,
               *(["-f", HERE / "bench/clock.tcl"] if args.clock_mode != "keep" else []),
               "-c", "set train_fs01 " + str(int(args.train_fs01)),
               "-c", "set expected_pl " + args.pl, "-c", "set jobs {" + jobs + "}",
               *(["-f", HERE / "bench/ddr.tcl"] if args.train_fs01 else []),
               "-f", HERE / "board.tcl"]
        cable.unique_serial()
        with (args.out / "cpu.log").open("xb") as log:
            subprocess.run(cmd, cwd=args.out, stdout=log, stderr=subprocess.STDOUT, check=True)
    check(args.out)


if __name__ == "__main__":
    main()
