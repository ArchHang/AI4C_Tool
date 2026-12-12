"""Run one locally built H743 RAM suite through a specific STLINK-V3MINIE."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zlib


def main() -> None:
    """Require serial, target UID, RAM-only images and a fresh capture file."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("openocd", "scripts", "part", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--uid", required=True, help="Three concatenated hex words at 0x1ff1e800")
    args = parser.parse_args()
    for identity in (args.serial, args.uid):
        if not re.fullmatch("[A-Fa-f0-9]{24}", identity):
            parser.error("Expected an explicit 24-digit hexadecimal ID")
    part = args.part.resolve()
    manifest = json.loads((args.out / "models.json").read_bytes())
    output = args.out / "capture.bin"
    capture = part / "capture.bin"
    if capture.exists() or output.exists():
        parser.error("Refusing to overwrite a previous capture")
    for image, limit in (("boot", 512 * 1024), ("payload", 64 * 1024**2)):
        path = part / (image + ".bin")
        if not 0 < path.stat().st_size <= limit:
            parser.error("Image outside permitted RAM span")
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[image + "_sha256"]:
            parser.error("Image hash does not match the build record")
    entry = int.from_bytes((part / "boot.bin").read_bytes()[4:8], "little")
    words = int(manifest["words"])
    if not (0x24000000 <= entry < 0x24080000 and entry % 2 and 9 <= words < 24576):
        parser.error("Invalid SRAM entry point or capture length")
    variables = [f"set uid{i} 0x{args.uid[i * 8:i * 8 + 8]}" for i in range(3)]
    checksum = zlib.adler32((part / "payload.bin").read_bytes())
    variables.append(f"set checksum 0x{checksum:08x}")
    if args.inspect:
        variables.append("set inspect 1")
    variables.extend((f"set entry {entry}", f"set suite {int(manifest['suite_id'])}",
                      f"set words {words}"))
    config = [
        args.openocd.resolve(), "-s", args.scripts.resolve(),
        "-c", "gdb_port disabled; tcl_port disabled; telnet_port disabled",
        "-c", "adapter driver st-link; st-link vid_pid 0x0483 0x3754",
        "-c", "adapter serial " + args.serial,
        "-c", "transport select dapdirect_swd; set AP_NUM 0; set CORE_RESET 0; set CLOCK_FREQ 8000",
        "-f", "target/stm32h7x.cfg", "-c", "reset_config none; init",
        "-c", "; ".join(variables), "-f", Path(__file__).resolve().with_suffix(".tcl"),
    ]
    result = subprocess.run(config, cwd=part, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (args.out / "transfer.log").write_bytes(result.stdout)
    if args.inspect and (part / "check.bin").is_file():
        if hashlib.sha256((part / "check.bin").read_bytes()).hexdigest() != manifest["payload_sha256"]:
            raise ValueError("SDRAM readback differs from the uploaded image")
    if result.returncode or b"AI4C RAM TEST COMPLETE" not in result.stdout:
        raise RuntimeError(result.stdout.decode(errors="replace")[-1500:])
    record = capture.read_bytes()
    if len(record) != words * 4:
        raise ValueError("Incomplete SRAM capture")
    with output.open("xb") as handle:
        handle.write(record)
    print(args.out, "done", words, flush=True)


if __name__ == "__main__":
    main()
