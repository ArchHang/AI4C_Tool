"""Validate the complete FS01 study against independent archived runs, without connecting the board."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

BENCH = Path(__file__).resolve().parent
sys.path[:0] = [str(BENCH), str(BENCH.parent)]
from metrics import (arithmetic_rows, clock_rows, dot_rows, instruction_rows, memory_rows,
                     require, summary)
from profile_build import check_images
from run_board import check

SESSIONS = ("freq", "arith", "ocm", "dot", "p8", "pwide", "cold", "ddr", "routes", "loops", "half")
COLD = ("hot", "parameters", "workspace", "both", "instruction")
LOCATIONS = ("ocm_wb", "ddr_wb", "ddr_nc")
FRAMES = 360


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frequency(root, tables):
    """Derive the clock from the slope, not a nominal PLL or a single host latency."""
    points = tables["clock"]
    for session in ("freq", "ddr"):
        points.extend(clock_rows(root / session))
    estimates = []
    for session in ("freq", "ddr"):
        for core in (0, 1):
            pair = [r for r in points if r["core"] == core and r["session"] == session]
            require(len(pair) == (4 if session == "freq" else 2), "missing clock sample")
            ms = np.array([r["elapsed_ms"] for r in pair])
            cycles = np.array([r["period"] for r in pair])
            slope, intercept = np.polyfit(ms, cycles, 1)
            residual = np.max(abs(cycles - slope * ms - intercept)) / slope
            estimates.append(slope / 1000)
            tables["frequency"].append(dict(session=session, core=core, mhz=slope / 1000,
                                            offset_ms=-intercept / slope, max_error_ms=residual))
    require(max(estimates) / min(estimates) < 1.01, "clock changed")
    return float(np.median(estimates))


def model_rows(root, tag, core, raw, reference, packages=None):
    match = re.fullmatch(r"bench_(prof|ddrprof|loopprof|cold|ddrroute[012])_(\w+)_(scalar|neon|auto)", tag)
    require(match, tag)
    kind, model, variant = match.groups()
    ref = reference / f"{model}_{variant}_c{core}_m1.raw"
    scores = np.fromfile(ref, "<u4", count=3600, offset=256)
    require(len(scores) == 3600 and np.array_equal(raw[64:3664], scores)
            and np.isfinite(scores.view("<f4")).all(), f"{tag} output differs")
    data = raw[3664:64 + raw[21]]
    source = dict(model=model, variant="auto_unroll" if kind == "loopprof" else variant, core=core)
    if kind.endswith("prof"):
        folder = root / "traces" / model
        labels = json.loads((folder / "layout.json").read_text(encoding="utf8"))
        packages = packages or root / "prior" / "final" / "packages"
        require(digest(packages / model / "model.c") == labels["sha256"],
                model + " source drift")
        values = data.reshape(4, 12, 8)
        require(np.all(values[:, 10:, -1] == FRAMES), "whole model invocation count")
        whole = np.median(values[:, 10, 0])
        traced = np.median(values[:, :10, 0], axis=0).sum()
        require(whole > 0 and traced > 0, "invalid trace")
        for i, runs in enumerate(values.transpose(1, 0, 2)):
            if not runs.any():
                continue
            require(np.all(runs[:, -1] >= FRAMES), "unbalanced layer counters")
            stats = summary(runs[:, :7], FRAMES)
            yield "layers", dict(**source, workspace="ddr" if kind == "ddrprof" else "ocm",
                                 stage=labels["stages"][str(i)], calls=runs[0, 7] / FRAMES,
                                 share_pct=stats["cycles"] * FRAMES * 100 / traced if i < 10 else "",
                                 trace_delta_pct=(traced / whole - 1) * 100, **stats)
    else:
        routed = kind.startswith("ddrroute")
        if routed:
            route = int(kind[-1])
            require(raw[23] == route and 0x61010000 <= raw[24] < raw[25] <= 0x61030000
                    and not (raw[24] % 4096 or raw[25] % 4096), "invalid mapping")
            location = LOCATIONS[route]
            values = data.reshape(3, 2, 7)
        else:
            location = "ocm"
            values = data.reshape(6, 5, 7)
        for mode, runs in enumerate(values.transpose(1, 0, 2)):
            yield ("routes" if routed else "cold"), dict(**source, location=location, evicted=COLD[mode],
                                                          **summary(runs, FRAMES))


def verify_session(root, session, tables, mhz):
    folder = root / session
    check(folder)
    jobs = json.loads((folder / "jobs.json").read_text(encoding="utf8"))
    for image, expected in jobs["binaries"].items():
        require(digest(root / "bin" / (image + ".bin")) == expected, "different image " + image)
    for image, tag, core, *_ in jobs["cases"]:
        raw = np.fromfile(folder / f"{tag}.raw", "<u4")
        data = raw[64:64 + int(raw[21])]
        require(len(raw) == 4096 and (raw[8] >> 11) & 31 >= 6, "PMU record")
        record = dict(session=session, image=image, core=core, stack_B=raw[11],
                      words=raw[21], sha256=jobs["binaries"][image], output_scores=0)
        tables["runs"].append(record)
        if image == "bench_train":
            require(data[3] == 0 and data[4] & 0x4000 and data[5] & 1 and data[6] & 7 == 1
                    and data[7] & 1, "DDR training")
        elif image in ("bench_ddr_guard", "bench_ddr_clear"):
            expected = [2097152] * 3 if image.endswith("guard") else [0, 0, 2097152]
            require(data.tolist() == expected, "DDR verification")
        elif image.startswith("bench_clock"):
            continue
        elif image == "bench_arithmetic":
            tables["arithmetic"].extend(dict(core=core, **r) for r in arithmetic_rows(data, mhz))
        elif image == "bench_instruction":
            tables["instruction"].extend(dict(core=core, **r) for r in instruction_rows(data))
        elif image == "bench_half":
            require((data[0] >> 16) & 255 == 0, "unexpected FP16 arithmetic feature")
            kernels = ("scalar_fp32", "scalar_fp16", "neon_fp32", "neon_fp16")
            tables["half"].extend(dict(core=core, pfr0=hex(data[0]), **r)
                                  for r in dot_rows(data[1:], mhz, kernels))
        elif image in ("bench_dot", "bench_unroll"):
            tables["dot"].extend(dict(core=core, unroll=image == "bench_unroll", **r)
                                 for r in dot_rows(data, mhz))
        elif image.startswith(("bench_ocm_", "bench_ddr_")):
            parts = image.split("_")
            tables["memory"].extend(dict(core=core, source=parts[1], cache=parts[-1], **r)
                                    for r in memory_rows(data, mhz))
        else:
            for name, row in model_rows(root, image, core, raw, root / "prior/matrix"):
                tables[name].append(row)
            record["output_scores"] = 3600


def verify_controls(root, tables):
    for path in (root / "bin").glob("bench_ddrroute0*.bin"):
        check_images([path.with_name(path.name.replace("route0", f"route{k}")).read_bytes()
                      for k in range(3)])
    controls = defaultdict(list)
    for row in tables["routes"]:
        controls[(row["model"], row["core"], row["evicted"])].append(row["instructions"])
    require(len(controls) == 28 and all(len(inst) == 3 and np.ptp(inst) == 0
                                        for inst in controls.values()), "unmatched route workload")
    for name, count in dict(arithmetic=144, dot=280, memory=960, instruction=26, cold=70,
                            routes=84, half=40, runs=182).items():
        require(len(tables[name]) == count, name + " coverage")
    require(sum(r["stage"] == "whole" for r in tables["layers"]) == 86, "profile coverage")


def dashboard(out, tables, mhz):
    """Embed only the display columns. No remote resources or file requests."""
    fields = {
        "layers": "model variant workspace stage cycles trace_delta_pct share_pct",
        "routes": "model location evicted cycles",
        "memory": "source cache kib access cycles_per_load ns_per_load l2_refill_per_load MB_s",
        "instruction": "kib cycles_per_add refills_per_pass",
        "dot": "length kernel unroll cycles_per_term mmac_s",
        "half": "length kernel cycles_per_term mmac_s",
        "arithmetic": "operation chains instruction cycles_per_op lanes lanes_per_cycle",
    }
    if "trials" in tables:
        fields.update(trials="session stage model mean_cycles p95_cycles workspace_B stack_B text_B",
                      final_layers=fields["layers"], final_routes=fields["routes"])
    payload = {}
    for name, columns in fields.items():
        keys = ["core", *columns.split()]
        payload[name] = [{k: row[k] for k in keys} for row in tables[name]]
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"),
                      default=int).replace("<", "\\u003c")
    page = (BENCH / "dashboard.html").read_text(encoding="utf8")
    scores = sum(row["output_scores"] for row in tables["runs"])
    page = page.replace("@MHZ@", f"{mhz:.2f}").replace("@RUNS@", str(len(tables["runs"])))
    page = page.replace("@SCORES@", f"{scores:,}")
    (out / "dashboard.html").write_text(page.replace("/*PAYLOAD*/{}", data), encoding="utf8")


def publish(root, out, comparisons=None):
    """Share the same clock, counters and unit conversions across all report pages."""
    tables = defaultdict(list)
    mhz = frequency(root, tables)
    for session in SESSIONS:
        verify_session(root, session, tables, mhz)
    verify_controls(root, tables)
    if comparisons:
        tables.update(comparisons)
    out.mkdir(parents=True, exist_ok=True)
    dashboard(out, tables, mhz)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as dst:
            writer = csv.DictWriter(dst, fieldnames=rows[0])
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(float(v), 7) if isinstance(v, float) else v
                                 for k, v in row.items()})
    scores = sum(r["output_scores"] for r in tables["runs"])
    print(f"{mhz:.4f} MHz, {len(tables['runs'])} runs, {scores} matched logits")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    publish(args.root, args.out)
