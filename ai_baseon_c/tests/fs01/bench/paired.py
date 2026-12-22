"""Offline A35 AB/BA verification, including image identity, stack and explicit A53 exports."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from compare import FRAMES, SCORES, check, digest, entries, require, words
from metrics import EVENTS

MODELS = ("cnn", "dw", "rnn", "gru", "lstm", "point", "wide", "depth", "dense", "join",
          "gated", "mean", "hard", "magnitude", "mul")
LABELED = {"cnn": "cnn11", "dw": "dw11", "rnn": "rnn1803", "gru": "gru1803", "lstm": "lstm1803"}
END = 64 + SCORES


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(folder, name, rows):
    with (folder / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def verify_sessions(root):
    """Deduplicated backups retain one copy and the readback hashes for every job."""
    saved = root / "recovery/ocm.bin"
    original = digest(saved)
    require(saved.stat().st_size == 184320, "OCM backup size")
    registers = []
    for label in ("before", "after"):
        log = (root / f"{label}.log").read_text(encoding="utf8", errors="replace")
        registers.append([s.strip() for s in log.splitlines() if s.startswith(("0xf", "PL "))])
    require(len(registers[0]) == 18 and registers[0] == registers[1], "board state changed")
    for name, record in load(root / "recovery/sessions.json").items():
        folder = root / name
        if name not in ("run_ab", "run_ba", "run_prof", "run_last"):
            check(folder)
        require(record["saved"] == record["readback"] == original, name + " OCM contents")
        for file, sha in record["files"].items():
            require(digest(folder / file) == sha, f"{name} {file} checksum")
    matrix = load(root / "validation.json")
    require(not matrix["failed"] and len(matrix["results"]) == 200, "incomplete QEMU matrix")


def check_a53(root, model, expected):
    """The transcript tags distinguish float and byte inputs to one INT8 graph."""
    folder = root / "a53final/run" / model
    result = load(folder / "transcript.json")
    require(result["cpu"] == "cortex-a53" and result["elf_sha256"] == digest(folder / "guest.elf"),
            f"{model} A53 guest identity")
    lines = result["stdout"].splitlines()
    for api in ("FP32", "INT8"):
        rows = [row.split() for row in lines if row.startswith(api + " ")]
        require([row[1] for row in rows] == [f"{i:08x}" for i in range(FRAMES)],
                f"{model} {api} frame order")
        values = [int(x, 16) for row in rows for x in row[2:]]
        require(np.array_equal(values, expected), f"{model} {api} A53 score mismatch")


def measure(root):
    """Every session has two complete images per model on each core in opposite order."""
    pairs, order, samples = {}, [], []
    for session in ("ab", "ba"):
        sequence = []
        for image, core, sha, raw in entries(root / ("run_" + session)):
            stage, model = image.split("_")
            key = (stage, model, core, session)
            require(stage in ("base", "tuned") and model in MODELS and key not in pairs, image)
            folder = root / stage / "bin"
            meta = load(folder / (image + ".json"))
            require(meta["sha256"] == sha == digest(folder / (image + ".bin")), image)
            scores = raw[64:END]
            host = words(root / "tuned/bin" / (model + "_int8_host.raw"))
            require(np.isfinite(scores.view("<f4")).all()
                    and np.array_equal(scores, host[64:END]) and raw[22] == host[22], image)
            cycles = raw[END:]
            require(cycles.size == 3 * FRAMES and cycles.min() > 0, image)
            text, data, bss = map(int, meta["size"])
            samples.append(dict(session=session, model=model, core=core, stage=stage,
                                mean_cycles=cycles.mean(), median_cycles=np.median(cycles),
                                p95_cycles=np.percentile(cycles, 95), max_cycles=cycles.max(),
                                stack_bytes=raw[11], workspace_bytes=raw[22], text=text,
                                data=data, bss=bss, sha256=sha))
            pairs[key] = samples[-1]
            if core == 0:
                sequence.append(image)
        order.append(sequence)
    require(order[0] == order[1][::-1] and len(samples) == len(MODELS) * 8, "AB/BA order")
    return pairs, samples


def compare(root, pairs):
    rows = []
    for model in MODELS:
        host = words(root / "tuned/bin" / (model + "_int8_host.raw"))[64:END]
        check_a53(root, model, host)
        hits = ""
        if model in LABELED:
            archive = root / "prev/models" / ("image_" + LABELED[model] + "_eval.npz")
            with np.load(archive, allow_pickle=False) as test:
                labels = test["labels"]
            hits = int(np.count_nonzero(host.view("<f4").reshape(FRAMES, 10).argmax(1) == labels))

        row = dict(model=model, correct=hits)
        results = {}
        for stage in ("base", "tuned"):
            runs = [pairs[stage, model, c, s] for c in (0, 1) for s in ("ab", "ba")]
            results[stage] = np.array([r["mean_cycles"] for r in runs])
            row[stage + "_us"] = results[stage].mean() / 1000
            row[stage + "_stack"] = max(r["stack_bytes"] for r in runs)
            row[stage + "_text_data"] = runs[0]["text"] + runs[0]["data"]
            row["workspace_bytes"] = runs[0]["workspace_bytes"]
        gains = 100 * (1 - results["tuned"] / results["base"])
        row.update(reduction_pct=100 * (1 - row["tuned_us"] / row["base_us"]),
                   min_pct=gains.min(), max_pct=gains.max())
        rows.append(row)
    return rows


def layers(root):
    """Keep instrumented stages separate. Rebuilt CNN and DW use the later trace pair."""
    rows, seen = [], set()
    pattern = re.compile(r"bench_(old|new)prof_([a-z]+)_int8_auto")
    for session in ("prof", "last"):
        for image, core, sha, raw in entries(root / ("run_" + session)):
            match = pattern.fullmatch(image)
            if not match:
                continue
            variant, model = match.groups()
            if (model in ("cnn", "dw")) != (session == "last"):
                continue
            stage = "base" if variant == "old" else "tuned"
            key = (model, stage, core)
            require(key not in seen, image)
            seen.add(key)
            traced = "base" if stage == "base" else "after"
            folder = root / "prof" / traced
            if stage == "tuned" and session == "last":
                folder = root / "final_check"
            layout = load(folder / "traces" / (model + "_int8") / "layout.json")
            if stage == "tuned" and session == "prof":
                # This pair was already measured. Prove both firmware images are unchanged.
                prev = root / "after/bin" / ("after_" + model + ".bin")
                curr = root / "tuned/bin" / ("tuned_" + model + ".bin")
                require(digest(prev) == digest(curr), "repeat profiling for " + model)
                source = "after"
            else:
                source = stage
            bundle = root / source / "packages" / (model + "_int8")
            require(layout["sha256"] == digest(bundle / "model.c"), image + " source")
            require(sha == digest(folder / "bin" / (image + ".bin")), image + " image")
            host = words(root / "tuned/bin" / (model + "_int8_host.raw"))
            require(np.array_equal(raw[64:END], host[64:END]), image + " scores")
            runs = raw[END:64 + raw[21]].reshape(4, 12, 8)
            require(np.all(runs[:, 10:, -1] == FRAMES), "invalid PMU count")
            for i, counters in enumerate(runs.transpose(1, 0, 2)):
                if counters[:, -1].max() == 0:
                    continue
                require(len(set(counters[:, -1])) == 1, "stage call count")
                metrics = np.median(counters[:, :-1], axis=0) / FRAMES
                rows.append(dict(model=model, core=core, stage=stage, slot=i,
                                 layer=layout["stages"][str(i)], calls=counters[0, -1] / FRAMES,
                                 **dict(zip(EVENTS, metrics, strict=True))))
    require(len(seen) == 4 * len(MODELS), "incomplete PMU coverage")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted measurement archive")
    parser.add_argument("output", type=Path, help="Destination for verified CSV tables")
    args = parser.parse_args()
    verify_sessions(args.root)
    pairs, samples = measure(args.root)
    rows = compare(args.root, pairs)
    stages = layers(args.root)
    data = args.root / "run_last"
    for core in (0, 1):
        scalar = data / f"case_float_control_c{core}_m1.raw"
        vector = data / f"case_gru_float_c{core}_m1.raw"
        require(scalar.read_bytes()[256:] == vector.read_bytes()[256:], "float GRU on-board control")
    args.output.mkdir(exist_ok=True, parents=True)
    save(args.output, "comparison.csv", rows)
    save(args.output, "runs.csv", samples)
    save(args.output, "layers.csv", stages)
    print(f"Verified {len(rows)} models, {len(samples)} A35 trials and A53 transcripts")


if __name__ == "__main__":
    main()
