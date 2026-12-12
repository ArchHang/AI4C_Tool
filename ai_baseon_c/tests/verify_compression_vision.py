"""Measure Model Studio compression on labelled ImageNet validation photographs.

For the first run provide --archive imagenette2-160.tgz from the fastai project.
Subsequent runs reuse just the selected JPEGs in --image-dir. See --help.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import threading

import numpy as np
from PIL import Image
import torch
import torchvision

from verify_vision_compatibility import WEIGHTS, ExportedModel, file_hash, load_model
from model_converter import ConversionError, save_graph_checkpoint
from model_studio.analysis import load_session
from model_studio.compression import prune_session
from model_studio.services import export_session, state_digest


URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
ARCHIVE_MD5 = "e793b78cc4c9e9a4ccc0c1155377a412"  # torchvision Imagenette 160px.
SELECTION_SHA256 = "7c311b8213bc98d020c86d93bcc807dfbbafba424b39e54677d88a3f9ab00f23"
IMAGE_HASHES_SHA256 = "1efd1af4f09a695f0c0ad364c5ca6f6fce16b2cba76ea052cd171c7960c95186"
CLASSES = {"n01440764": "tench", "n02102040": "English springer", "n02979186": "cassette player",
           "n03000684": "chain saw", "n03028079": "church", "n03394916": "French horn",
           "n03417042": "garbage truck", "n03425413": "gas pump", "n03445777": "golf ball",
           "n03888257": "parachute"}
PER_CLASS = 10
PRUNING = ("structured", "unstructured", "fpgm", "taylor", "svd", "reconstruction", "distillation")
VISION_WEIGHTS = {
    **WEIGHTS,
    "mobilenet_v3_small": (torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
                           "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"),
}


def prepare_images(archive, directory):
    """Read only the 100 selected regular members; never extract archive paths."""
    with archive.open("rb") as source:
        digest = hashlib.md5()
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != ARCHIVE_MD5:
        raise ValueError("Unexpected Imagenette archive MD5")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix="imagenette-") as staging:
        cache = Path(staging) / "photos"
        cache.mkdir()
        candidates = {synset: [] for synset in CLASSES}
        # Two sequential passes avoid seeking backwards in a compressed tar.
        pattern = re.compile(r"imagenette2-160/val/(n[0-9]{8})/(ILSVRC2012_val_[0-9]{8}\.JPEG)")
        with tarfile.open(archive, "r|gz") as entries:
            for member in entries:
                match = pattern.fullmatch(member.name)
                if member.isfile() and match and match[1] in CLASSES:
                    candidates[match[1]].append(match[2])
        chosen = {}
        for synset, names in candidates.items():
            if len(names) < PER_CLASS or len(set(names)) != len(names):
                raise ValueError(f"Missing or duplicate validation examples for {synset}")
            for name in sorted(names)[:PER_CLASS]:
                if name in chosen:
                    raise ValueError(f"Duplicate ImageNet validation identifier {name}")
                chosen[name] = synset
        rows = []
        with tarfile.open(archive, "r|gz") as entries:
            for member in entries:
                match = pattern.fullmatch(member.name)
                if (not member.isfile() or not match or chosen.get(match[2]) != match[1]):
                    continue
                if not 0 < member.size <= 2 << 20:
                    raise ValueError("Unexpected JPEG size")
                with entries.extractfile(member) as stream:
                    data = stream.read()
                if len(data) != member.size:
                    raise ValueError("Incomplete JPEG")
                (cache / match[2]).write_bytes(data)
                rows.append(dict(file=match[2], synset=match[1], sha256=hashlib.sha256(data).hexdigest()))
        if len(rows) != len(CLASSES) * PER_CLASS:
            raise ValueError("Incomplete selection")
        rows.sort(key=lambda row: (row["synset"], row["file"]))
        (cache / "selection.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        cache.rename(directory)


def load_images(directory, archive):
    if not directory.exists():
        if archive is None:
            raise ValueError(f"Supply --archive with the official Imagenette 160px archive from {URL}")
        prepare_images(archive, directory)
    rows = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    selection = "".join(f"{row['synset']}/{row['file']}\n" for row in rows).encode("ascii")
    if hashlib.sha256(selection).hexdigest() != SELECTION_SHA256:
        raise ValueError("Unexpected validation labels, order or image IDs")
    image_hashes = "".join(row["sha256"] + "\n" for row in rows).encode("ascii")
    if hashlib.sha256(image_hashes).hexdigest() != IMAGE_HASHES_SHA256:
        raise ValueError("Unexpected validation image checksums")
    for row in rows:
        name = row["file"]
        if not re.fullmatch(r"ILSVRC2012_val_[0-9]{8}\.JPEG", name) or file_hash(directory / name) != row["sha256"]:
            raise ValueError("Unexpected validation file identity")
    return rows


def run_native(binary, inputs, entry, workers):
    local = threading.local()

    def infer(values):
        if not hasattr(local, "runner"):
            runner = copy.copy(binary)
            runner.workspace = binary.workspace_type()
            if runner.library.ai_model_init(ctypes.byref(runner.workspace), ctypes.sizeof(runner.workspace)) != 0:
                raise RuntimeError("Failed to initialize an independent C workspace")
            local.runner = runner
        return local.runner.run(values, entry)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = np.stack(list(pool.map(infer, inputs)))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite output from compiled C")
    return scores


def ranking(scores):
    return np.argsort(-scores, axis=1, kind="stable")[:, :5]


def classification(scores, baseline, labels, samples):
    predicted, original = ranking(scores), ranking(baseline)
    correct = predicted[:, 0] == labels
    was_correct = original[:, 0] == labels
    return {"classes_scored": scores.shape[1], "top1_correct": int(correct.sum()),
            "top5_correct": int((predicted == labels[:, None]).any(axis=1).sum()),
            "changed_top1": int((predicted[:, 0] != original[:, 0]).sum()),
            "lost_correct": int((was_correct & ~correct).sum()), "gained_correct": int((~was_correct & correct).sum()),
            "per_synset_correct": {s: int(correct[[r["synset"] == s for r in samples]].sum()) for s in CLASSES},
            "top5_indices_per_image": predicted.tolist()}


def errors(actual, expected):
    delta = actual.astype(np.float64) - expected
    return {"scores": int(delta.size), "max_abs": float(np.abs(delta).max()),
            "rmse": float(np.sqrt(np.mean(delta ** 2))),
            "relative_rms": float(np.linalg.norm(delta) / max(np.linalg.norm(expected.astype(np.float64)), 1e-12))}


@torch.no_grad()
def evaluate(name, args, rows):
    model, weights = load_model(name, args.weight_dir, args.download_weights, registry=VISION_WEIGHTS)
    classifier = name != "resnet50_stage1"
    category_names = weights.meta["categories"]
    labels = np.array([category_names.index(CLASSES[row["synset"]]) for row in rows])
    preprocess = weights.transforms()
    inputs, eager_rows = [], []
    for row in rows:
        with Image.open(args.image_dir / row["file"]) as image:
            tensor = preprocess(image.convert("RGB"))[None]
        if not classifier:
            tensor = tensor[:, :, :65, :73].contiguous()
        eager_rows.append(model(tensor).numpy().ravel())
        inputs.append(tensor.numpy())
    eager = np.stack(eager_rows)
    result = {"weight_enum": str(weights), "weight_sha256": VISION_WEIGHTS[name][1], "weight_url": weights.url,
              "scope": "complete 1000-class network" if classifier else "stem and complete layer1 feature extractor",
              "label_indices": {s: category_names.index(c) for s, c in CLASSES.items()},
              "input_shape": list(inputs[0].shape), "parameter_count": sum(p.numel() for p in model.parameters()),
              "compression": {}}
    with tempfile.TemporaryDirectory(prefix="vision-compression-", dir=args.work_parent) as tmp:
        work = Path(tmp)
        graph = save_graph_checkpoint(model, torch.from_numpy(inputs[0]), work / "graph.pth")
        session = load_session(graph, allow_inventory=False)
        before = state_digest(session)
        rejected = {}
        for method in PRUNING:
            try:
                prune_session(session, .25, method=method)
            except ConversionError as exc:
                rejected[method] = str(exc)
            else:
                raise AssertionError(f"{method} now produced a candidate; extend accuracy evaluation")
        if state_digest(session) != before:
            raise AssertionError("Rejected candidate changed source parameters")
        result["pruning_25_percent"] = rejected
        if classifier:
            result["torch"] = classification(eager, eager, labels, rows)
        baseline = None
        modes = ["fp32", "maxabs", "mse"]
        if name == "mobilenet_v3_small":
            modes.extend(("maxabs_depthwise", "mse_depthwise", "maxabs_channel", "mse_channel"))
        for mode in modes:
            print(f"{name} {mode}: exporting, compiling and running {len(rows)} images", flush=True)
            precision = "fp32" if mode == "fp32" else "int8"
            dest = work / mode
            protect = mode.endswith("_depthwise")
            channelwise = mode.endswith("_channel")
            scaling = "maxabs" if mode == "fp32" else mode.split("_", 1)[0]
            report = export_session(session, dest, precision=precision, weight_scaling=scaling,
                                    fp32_depthwise=protect, depthwise_per_channel=channelwise)
            native = ExportedModel(dest, session.spec, precision=precision, extra_flags=("-std=c11", "-fno-fast-math"))
            try:
                scores = run_native(native, inputs, "run_fp32" if mode == "fp32" else "run_quantized", args.jobs)
                manifest = report["manifest"]
                if (bool(manifest.get("fp32_depthwise_nodes")) != protect
                        or bool(manifest.get("depthwise_per_channel_nodes")) != channelwise):
                    raise AssertionError("Unexpected depthwise precision in exported package")
                measured = {"parameter_bytes": manifest["parameter_bytes"],
                            "workspace_bytes": native.library.ai_model_workspace_size(),
                            "macs": report["analysis"]["summary"]["macs"]}
                if protect:
                    measured["fp32_depthwise_nodes"] = manifest["fp32_depthwise_nodes"]
                if channelwise:
                    measured["depthwise_per_channel_nodes"] = manifest["depthwise_per_channel_nodes"]
                if mode != "fp32":
                    measured["weight_scaling"] = manifest["weight_quantization"]
                    measured["improved_weight_rows"] = sum(item["improved_rows"] for item in
                                                          manifest["weight_quantization_error"].values())
            finally:
                native.close()
            if mode == "fp32":
                np.testing.assert_allclose(scores, eager, rtol=5e-4, atol=2e-4, equal_nan=False)
                baseline = scores
            measured["vs_fp32_c"] = errors(scores, baseline)
            measured["vs_torch"] = errors(scores, eager)
            if classifier:
                measured.update(classification(scores, baseline, labels, rows))
            result["compression"][mode] = measured
            print(f"{name} {mode}: complete, correct={measured.get('top1_correct')}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help=f"Official 160px archive, {URL}")
    parser.add_argument("--image-dir", type=Path, required=True, help="Directory for selected images and label manifest")
    parser.add_argument("--weight-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=tuple(VISION_WEIGHTS), default=list(WEIGHTS),
                        help="Use mobilenet_v3_small to compare per-tensor INT8, per-channel INT8 and FP32 depthwise")
    parser.add_argument("--download-weights", action="store_true")
    parser.add_argument("--work-parent", type=Path, help="Existing parent for temporary C packages")
    parser.add_argument("--jobs", type=int, default=4, help="Independent native workspaces for image inference")
    parser.add_argument("--output", required=True, type=Path, help="New JSON result file")
    args = parser.parse_args()
    if args.jobs < 1 or args.output.exists():
        parser.error("Use a positive job count and an unused result path")
    torch.set_num_threads(1)
    rows = load_images(args.image_dir, args.archive)
    report = {"dataset": "Imagenette 160px v2, val split", "source_url": URL, "archive_md5": ARCHIVE_MD5,
              "selection": "Per synset: first 10 lexicographically sorted ILSVRC2012_val filenames, before inference",
              "selection_sha256": SELECTION_SHA256, "images": rows, "torch": str(torch.__version__),
              "torchvision": torchvision.__version__,
              "gcc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
              "comparison": "Every native output uses the same normalized float input as eager PyTorch; "
                            "dynamic INT8 weights are MaxAbs or MSE per row. Classification ranks all 1000 outputs.",
              "models": {name: evaluate(name, args, rows) for name in args.models}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
