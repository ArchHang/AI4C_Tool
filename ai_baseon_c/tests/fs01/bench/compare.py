"""Recheck the FS01 kernel comparisons offline, including order, scores and flash deltas."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import FRAMES, check, check_images, digest, model_rows, publish, require

SCORES = FRAMES * 10
NETWORKS = ("cnn", "dw", "rnn", "gru", "lstm")


def words(path):
    return np.fromfile(path, dtype="<u4")


def entries(folder):
    """Check boot, challenge/response, CPU state, clock and loaded image identity."""
    check(folder)
    jobs = json.loads((folder / "jobs.json").read_text(encoding="utf8"))
    require(jobs["clock_mode"] == "require", "unexpected CPU clock")
    for image, tag, core, mode, _, repeats, *_ in jobs["cases"]:
        require(mode == 1 and repeats == 3, "unexpected cache mode or repeat count")
        yield image, core, jobs["binaries"][image], words(folder / (tag + ".raw"))


def inference(root, folders):
    samples = []
    order = {}
    seen = {}
    for folder in folders:
        order[folder] = []
        for image, core, sha, raw in entries(root / folder):
            if image == "edges":
                continue
            stage, model = image.split("_")
            require(model in NETWORKS and seen.setdefault(image, sha) == sha, image)
            if core == 0 and stage in ("ref", "final"):
                order[folder].append(image)
            build = "final" if stage in ("strict", "final") else stage
            if folder == "run_extra":
                build = "extra"
            binary = root / build / "bin" / image
            meta = json.loads(binary.with_suffix(".json").read_text(encoding="utf8"))
            require(meta["sha256"] == sha == digest(binary.with_suffix(".bin")), image)
            host = words(root / "final" / "bin" / (model + "_int8_host.raw"))
            ref = words(root / "ghz" / "prior" / "matrix" / f"{model}_int8_auto_c{core}_m1.raw")
            scores = raw[64:64 + SCORES]
            require(len(scores) == SCORES and np.isfinite(scores.view("<f4")).all(), image)
            for other in (host, ref):
                require(np.array_equal(scores, other[64:64 + SCORES])
                        and raw[22] == other[22], f"{image}: score or memory drift")
            times = raw[64 + SCORES:]
            require(len(times) == 3 * FRAMES and np.all(times > 0), image)
            samples.append(dict(session=folder, stage=stage, model=model, core=core,
                                mean_cycles=times.mean(), median_cycles=np.median(times),
                                p95_cycles=np.percentile(times, 95), workspace_B=raw[22],
                                stack_B=raw[11], text_B=meta["size"][0], sha256=sha))
    require(order["run_ab"] == order["run_ba"][::-1], "not reverse order")
    return samples


def comparison(samples):
    """Pair only uninstrumented controls with identical sample order, core and clock."""
    for model in NETWORKS:
        rows = [r for r in samples if r["model"] == model and r["session"] in ("run_ab", "run_ba")]
        results = {"model": model}
        for stage in ("ref", "final"):
            group = [r for r in rows if r["stage"] == stage]
            require(len(group) == len({(r["session"], r["core"]) for r in group}) == 4, model)
            values = np.array([r["mean_cycles"] for r in group])
            results[stage + "_cycles"] = values.mean()
            results[stage + "_spread_pct"] = np.ptp(values) / values.mean() * 100
            results[stage + "_stack_B"] = max(r["stack_B"] for r in group)
            results[stage + "_text_B"] = group[0]["text_B"]
        results["time_saved_pct"] = 100 * (1 - results["final_cycles"] / results["ref_cycles"])
        results["workspace_B"] = rows[0]["workspace_B"]
        yield results


def other_precisions(root):
    """Use the previous board trace for bit equality and host C for class agreement."""
    seen = set()
    for image, core, sha, raw in entries(root / "run_precision"):
        stage, name = image.split("_", 1)
        folder = root / "precision" / "bin"
        meta = json.loads((folder / (image + ".json")).read_bytes())
        require(sha == meta["sha256"] == digest(folder / (image + ".bin")), image)
        host = words(root / "final" / "bin" / (name + "_host.raw"))
        ref = words(root / "ghz" / "prior" / "matrix" / f"{name}_auto_c{core}_m1.raw")
        scores = raw[64:64 + SCORES]
        require(raw[22] == ref[22] == host[22] and np.array_equal(scores, ref[64:64 + SCORES]),
                image + " changed on the same target")
        board = scores.view("<f4").reshape(FRAMES, 10)
        pc = host[64:64 + SCORES].view("<f4").reshape(FRAMES, 10)
        require(np.isfinite(board).all() and np.isfinite(pc).all()
                and np.array_equal(board.argmax(1), pc.argmax(1)), image + " class drift")
        times = raw[64 + SCORES:]
        require(len(times) == 3 * FRAMES and np.all(times > 0), image)
        seen.add((name, stage, core))
        yield dict(model=name, stage=stage, core=core, mean_cycles=times.mean(),
                   text_B=meta["size"][0], workspace_B=raw[22], stack_B=raw[11],
                   host_max_abs=float(np.max(np.abs(board - pc))), sha256=sha)
    expected = {(net + "_" + precision, stage, core) for net in NETWORKS
                for precision in ("fp32", "int16") for stage in ("prior", "current")
                for core in (0, 1)}
    require(seen == expected, "incomplete FP32 or INT16 comparison")


def profiles(root, tables):
    base = root / "final"
    for folder in ("run_prof", "run_routes"):
        for image, core, sha, raw in entries(root / folder):
            require(digest(base / "bin" / (image + ".bin")) == sha, image)
            if image.startswith(("bench_prof_", "bench_cold_", "bench_ddrroute")):
                for name, row in model_rows(base, image, core, raw, root / "ghz/prior/matrix",
                                            base / "packages"):
                    tables["final_" + name].append(row)
    for model in NETWORKS:
        check_images([(base / "bin" / f"bench_ddrroute{i}_{model}_int8_auto.bin").read_bytes()
                      for i in range(3)])
    routes = defaultdict(list)
    for row in tables["final_routes"]:
        routes[(row["model"], row["core"], row["evicted"])].append(row["instructions"])
    require(len(routes) == 20 and all(len(v) == 3 and np.ptp(v) == 0 for v in routes.values()),
            "different routing workloads")
    require(sum(r["stage"] == "whole" for r in tables["final_layers"]) == 10
            and len(tables["final_cold"]) == 50, "missing profile")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    tables = defaultdict(list)
    folders = ("run_p1", "run_p2", "run_p2b", "run_p3", "run_p4a", "run_p4b", "run_p4c")
    samples = inference(args.root, ["run_ref", *folders, "run_extra", "run_ab", "run_ba"])
    tables["trials"] = samples
    tables["comparison"] = list(comparison(samples))
    tables["precisions"] = list(other_precisions(args.root))
    profiles(args.root, tables)
    publish(args.root / "ghz", args.out, tables)
    print(f"{len(samples)} model runs, {len(samples) * SCORES} exact scores")


if __name__ == "__main__":
    main()
