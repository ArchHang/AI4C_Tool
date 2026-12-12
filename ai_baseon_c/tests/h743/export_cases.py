"""Prepare ordinary Model Studio exports, their raw inputs and PC oracles."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LIB = HERE.parents[1]
sys.path[:0] = [str(LIB / "tools"), str(LIB / "tests/python")]
from model_converter import convert_checkpoint, save_graph_checkpoint
from model_converter.graph_ir import capture_graph, parse_graph
from model_converter.schema import GRAPH_QUANTIZABLE_OPS
from test_model_converter import ExportedModel


def _export(folder, item, exe, fast):
    name, model, x, options = item
    folder = folder / name
    folder.mkdir()
    graph = parse_graph(*capture_graph(model, x))
    checkpoint = save_graph_checkpoint(model, x, folder / "checkpoint.pth")
    ops = [n["op"] for n in graph.metadata["nodes"]]
    precision = "both" if GRAPH_QUANTIZABLE_OPS.intersection(ops) else "fp32"
    dest = folder / "package"
    if exe:
        switches = ["--" + k.replace("_", "-") for k, v in options.items() if v]
        subprocess.run(
            [exe, "--convert", checkpoint, "--output-dir", dest, "--precision",
             precision, "--runtime-target", "auto", *switches],
            check=True, timeout=360,
        )
    else:
        convert_checkpoint(checkpoint, dest, precision=precision,
                           runtime_target="auto", **options)

    inputs = np.ascontiguousarray(x.numpy(), dtype="<f4")
    expected = {"torch": model(x).numpy().flatten()}
    inputs.tofile(folder / "input.bin")
    flags = ("-std=c11", "-fno-fast-math")
    if fast:
        flags += ("-DNN_FAST_ACTIVATIONS=1",)
    native = ExportedModel(dest, graph, precision, flags)
    try:
        expected["fp32"] = native.run(inputs, "run_fp32")
        if precision == "both":
            expected["quantized"] = native.run(inputs, "run_quantized")
    finally:
        native.close()
    np.testing.assert_allclose(expected["fp32"], expected["torch"],
                               atol=2e-4, rtol=1e-4, equal_nan=False)
    if not all(np.isfinite(v).all() for v in expected.values()):
        raise ValueError(f"Non-finite reference in {name}")
    np.savez(folder / "reference.npz", **expected)
    manifest = json.loads((dest / "manifest.json").read_bytes())
    return {
        "name": name, "shape": list(inputs.shape), "size": expected["fp32"].size,
        "ops": ops, "options": options, "precision": precision, "fast_activations": fast,
        "workspace": manifest["workspace_bytes_lower_bound"],
        "parameter_bytes": manifest["parameter_bytes"],
        "input_sha256": hashlib.sha256(inputs.tobytes()).hexdigest(),
        "source_sha256": hashlib.sha256((dest / "model.c").read_bytes()).hexdigest(),
    }


def main() -> None:
    """Use one new directory per collection, keeping the board disconnected."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("operators", "mobile", "full"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--fast-activations", action="store_true")
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.group == "operators":
        import operator_models

        models = operator_models.cases()
    else:
        if not args.weights or not args.image:
            parser.error("MobileNetV3 requires --weights and --image")
        import mobile_models

        models = mobile_models.cases(args.weights, args.image, args.group == "full")
    args.out.mkdir(parents=True)
    records = []
    with torch.no_grad():
        for item in models:
            if args.case and item[0] not in args.case:
                continue
            record = _export(args.out, item, args.exe, args.fast_activations)
            records.append(record)
            print(item[0], record["precision"], record["workspace"], flush=True)
    if not records or set(args.case or ()) - {r["name"] for r in records}:
        parser.error("Unknown or empty case selection")
    (args.out / "cases.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
