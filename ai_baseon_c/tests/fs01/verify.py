"""Audit paired FS01 runs offline and print a CSV with per-image measurements."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from build import MODELS, PRECISIONS
from run_board import FRAMES, HEADER, PROBES, check, require

COUNT = FRAMES * 10


def torch_reference(name, model, inputs):
    """Recreate these five known graphs independently of the converter and the C kernels."""
    import torch
    from torch import nn

    if name == "cnn":
        net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                            nn.Conv2d(8, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Flatten(), nn.Linear(192, 10))
    elif name == "dw":
        net = nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(),
                            nn.Conv2d(12, 12, 3, groups=12, padding=1), nn.ReLU(),
                            nn.Conv2d(12, 16, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                            nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 10))
    else:
        layer = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[name]
        net = nn.Sequential(layer(8, 16, 2, batch_first=True), nn.Linear(16, 10))

    weights = torch.load(model, weights_only=True, map_location="cpu")["state_dict"]
    net.load_state_dict({key: weights[f"p{i}"] for i, key in enumerate(net.state_dict())})
    net.eval()
    with torch.inference_mode():
        x = torch.from_numpy(inputs)
        if name in ("cnn", "dw"):
            return net(x.reshape(-1, 1, 8, 8)).numpy()
        sequence, _ = net[0](x.reshape(-1, 8, 8))
        return net[1](sequence[:, -1]).numpy()


def scores(words):
    result = words[HEADER // 4:HEADER // 4 + COUNT].view("<f4").reshape(FRAMES, 10)
    require(np.isfinite(result).all(), "nonfinite scores")
    return result


def expected_cases(cache):
    """A truncated run must not silently turn into a successful partial report."""
    for stem in MODELS:
        name = stem.rstrip("0123456789")
        if cache:
            for core in (0, 1):
                for mode in (0, 1):
                    yield f"{name}_int8_auto", core, mode
            continue
        for precision in PRECISIONS:
            variants = ["auto", "scalar"]
            if precision == "int8":
                variants.extend(["neon", "base"])
            elif name in ("gru", "lstm", "rnn"):
                variants.append("fast")
            for variant in variants:
                for core in (0, 1):
                    yield f"{name}_{precision}_{variant}", core, 1


def paired(work, data, case, tag, core, mode, raw, baseline):
    name, precision, backend = case.split("_")
    reference, labels = data[name]
    host = "hostfast" if backend == "fast" else "host"
    h = np.fromfile(work / "bin" / f"{name}_{precision}_{host}.raw", "<u4")
    words = np.fromfile(raw, "<u4")
    require(not any(h[25:28]), "invalid PC reference for " + tag)
    x, pc = scores(words), scores(h)
    y = x.argmax(1)
    require(np.array_equal(y, pc.argmax(1)), tag + " PC decisions")
    if precision == "int8" or backend == "fast" or name in ("cnn", "dw"):
        require(x.tobytes() == pc.tobytes(), tag + " PC bits")
    if precision == "fp32":
        require(np.array_equal(y, reference.argmax(1)), tag + " torch decisions")
    if backend != "fast":
        require(x.tobytes() == baseline.tobytes(), tag + " scalar/core/cache bits")
    times = words[HEADER // 4 + COUNT:].reshape(-1, FRAMES)
    require(np.all(times > words[17]) and len(times) == words[3], tag + " cycle count")
    error = x.astype(np.float64) - reference
    return dict(model=name, precision=precision, backend=backend, core=core, cache=mode,
                correct=int(np.sum(y == labels)), changed=int(np.sum(y != reference.argmax(1))),
                pc_max=float(np.max(np.abs(x - pc))), pc_diff=int(np.sum(x.view("u4") != pc.view("u4"))),
                torch_max=float(np.max(np.abs(error))), rmse=float(np.mean(error ** 2) ** 0.5),
                workspace=int(words[22]), stack=int(words[11]), calls=times.size,
                p50=np.median(times), p95=np.percentile(times, 95), minimum=times.min(),
                maximum=times.max(), overhead=words[17])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path, help="build directory")
    cli.add_argument("models", type=Path, help="original PTH/NPZ pairs")
    cli.add_argument("matrix", type=Path, help="auto, scalar, explicit NEON, base and fast builds")
    cli.add_argument("--cache", type=Path, help="independent paired cache on/off run")
    cli.add_argument("--csv", type=Path, required=True)
    args = cli.parse_args()
    data = {}
    for stem in MODELS:
        name = stem.rstrip("0123456789")
        model = args.models / f"image_{stem}.pth"
        with np.load(model.with_name(model.stem + "_eval.npz"), allow_pickle=False) as archive:
            ref = torch_reference(name, model, archive["inputs"])
            np.testing.assert_allclose(ref, archive["reference"], atol=1e-4, rtol=0)
            np.testing.assert_array_equal(ref.argmax(1), archive["reference"].argmax(1))
            data[name] = ref, archive["labels"]

    rows = []
    for run in (args.matrix, args.cache):
        if run is None:
            continue
        check(run)
        jobs = json.loads((run / "jobs.json").read_text(encoding="utf8"))
        actual = [(row[0], row[2], row[3]) for row in jobs["cases"] if row[0] not in PROBES]
        require(sorted(actual) == sorted(expected_cases(run == args.cache)), "incomplete matrix")
        expected_passes = 1 if run == args.cache else 3
        require(all(row[5] == expected_passes for row in jobs["cases"]), "unexpected repetition count")
        for case, tag, idx, mode, *_ in jobs["cases"]:
            binary = (args.work / "bin" / (case + ".bin")).read_bytes()
            require(hashlib.sha256(binary).hexdigest() == jobs["binaries"][case], "stale binary " + tag)
            if case in PROBES or case.startswith("case_"):
                continue
            canonical = case.rsplit("_", 1)[0] + "_scalar_c0_m1.raw"
            baseline = scores(np.fromfile(args.matrix / canonical, "<u4"))
            row = paired(args.work, data, case, tag, idx, mode, run / (tag + ".raw"), baseline)
            rows.append(dict(run=run.name, **row))

    with args.csv.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} configurations verified, {sum(r['calls'] for r in rows)} timed calls")


if __name__ == "__main__":
    main()
