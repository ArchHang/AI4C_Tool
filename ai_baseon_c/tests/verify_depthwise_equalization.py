"""Compare depthwise scaling on a fixed, labelled Imagenette subset.

Run from the repository root with the paths in the experiment report. The
equalization variants are controls for research and do not change the exporter.
Only the first two images of each class supply activation ranges. Raw predictions
are retained so changes on previously correct images can be checked separately.
"""

import argparse
import copy
import ctypes as ct
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np
from PIL import Image
import torch
from torch import nn

import verify_compression_vision as vision
from model_converter import convert_checkpoint, save_graph_checkpoint
from model_studio.analysis import load_session


def _pairs(model):
    """Match only private Conv-BN-activation-DW paths of the two MobileNets."""
    for node in torch.fx.symbolic_trace(model).graph.nodes:
        if node.op != "call_module":
            continue
        dw = model.get_submodule(node.target)
        if not isinstance(dw, nn.Conv2d) or not 1 < dw.groups == dw.in_channels:
            continue
        activation, = node.all_input_nodes
        norm, = activation.all_input_nodes
        source, = norm.all_input_nodes
        chain = (source, norm, activation)
        if any(n.op != "call_module" or len(n.users) != 1 for n in chain):
            raise ValueError(f"Cannot safely change a shared input at {node.target}")
        conv, bn, act = (model.get_submodule(n.target) for n in chain)
        if (not isinstance(conv, nn.Conv2d) or not isinstance(bn, nn.BatchNorm2d)
                or dw.in_channels != dw.out_channels):
            raise ValueError(f"Unexpected channel layout at {node.target}")
        yield node.target, conv, bn, act, dw


def _measure(model, samples):
    peaks, handles = {}, []

    def register(name, layer):
        def collect(_layer, inputs):
            peak = inputs[0].abs().amax((0, 2, 3))
            peaks[name] = torch.maximum(peaks.get(name, peak), peak)

        handles.append(layer.register_forward_pre_hook(collect))

    try:
        for name, _, _, _, dw in _pairs(model):
            register(name, dw)
        for x in samples:
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    return peaks


def _equalize(original, mode, peaks):
    """Return a new FP32 graph. Never commute a scale through a bounded gate."""
    model = copy.deepcopy(original)
    changed = []
    for name, conv, norm, act, dw in list(_pairs(model)):
        if mode == "cle":
            if not isinstance(act, nn.ReLU):
                continue
            gain = norm.weight.abs() / torch.sqrt(norm.running_var + norm.eps)
            above = conv.weight.abs().flatten(1).amax(1) * gain
            below = dw.weight.abs().flatten(1).amax(1)
            ratio = above.clamp_min(1e-12) / below.clamp_min(1e-12)
            scale = ratio.sqrt().clamp(1 / 64, 64)
            norm.weight.div_(scale)
            norm.bias.div_(scale)
        else:
            peak = peaks[name]
            power = {"identity": 0, "mild": .5, "balanced": 1}[mode]
            ratio = peak / peak.max().clamp_min(1e-12)
            scale = ratio.clamp_min(1 / 1024).pow(power)
            # A fixed affine layer after the nonlinearity makes the cost
            # visible. The identity control has exactly the same topology.
            layer = nn.BatchNorm2d(dw.in_channels).eval()
            layer.weight.copy_(scale.reciprocal() * (1 + layer.eps) ** .5)
            parent, _, key = name.rpartition(".")
            setattr(model.get_submodule(parent), key, nn.Sequential(layer, dw).eval())
        dw.weight.mul_(scale.view(-1, 1, 1, 1))
        changed.append(name)
    return model, changed


def _compare(scores, reference, labels, test):
    top = scores.argmax(1)
    ref = reference.argmax(1)
    return {
        "top1": top.tolist(),
        "correct": int(sum(top[test] == labels[test])),
        "changed": int(sum(top[test] != ref[test])),
        "lost": int(sum((ref[test] == labels[test]) & (top[test] != labels[test]))),
        "scores_sha256": hashlib.sha256(scores[test].tobytes()).hexdigest(),
    }


def _time_entry(native, inputs, scores, test, rounds):
    """Time the C entry alone, checking each repeated score outside the timer."""
    fn = native.library.ai_model_run_quantized
    workspace = ct.byref(native.workspace)
    output = np.empty_like(scores[0])
    frames = [(i, np.ascontiguousarray(inputs[i].numpy())) for i in np.flatnonzero(test)]
    medians = []
    for _ in range(rounds):
        elapsed = []
        for i, frame in frames:
            args = frame.ctypes.data, frame.size, output.ctypes.data, output.size, workspace
            start = perf_counter_ns()
            status = fn(*args)
            elapsed.append(perf_counter_ns() - start)
            if status or output.tobytes() != scores[i].tobytes():
                raise ValueError(f"Unstable C result at frame {i}, status {status}")
        medians.append(float(np.median(elapsed)) / 1e6)
    return medians


def _native(path, spec, inputs, policy, test, args):
    manifest = convert_checkpoint(path, path.parent / "c", q28=True,
                                  depthwise_per_channel=policy,
                                  ram_budget_bytes=args.ram_budget_bytes)
    native = vision.ExportedModel(path.parent / "c", spec, "int8",
                                  ("-std=c11", "-fno-fast-math"))
    try:
        scores = np.stack([native.run(x.numpy(), "run_quantized") for x in inputs])
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite C output")
        q28 = manifest["q28"]
        metrics = {
            "workspace": native.library.ai_model_workspace_size(),
            "channel_links": len(q28.get("channel_links", {})),
            "extra_macs": sum(b["extra_macs"] for b in q28["dynamic_buffers"].values()),
            "median_ms_by_round": _time_entry(native, inputs, scores, test, args.time_rounds),
        }
        return scores, metrics
    finally:
        native.close()


@torch.no_grad()
def evaluate(args):
    """Run FP32 equivalence checks, then compile each selected graph in C."""
    model, weights = vision.load_model(args.model, args.weight_dir, False,
                                       registry=vision.VISION_WEIGHTS)
    rows = vision.load_images(args.image_dir, None)
    transform = weights.transforms()
    inputs, labels = [], []
    for row in rows:
        with Image.open(args.image_dir / row["file"]) as image:
            inputs.append(transform(image.convert("RGB"))[None])
        label = vision.CLASSES[row["synset"]]
        labels.append(weights.meta["categories"].index(label))
    test = np.arange(len(rows)) % vision.PER_CLASS >= 2
    peaks = {}
    if set(args.modes) - {"default", "shared"}:
        peaks = _measure(model, (x for x, keep in zip(inputs, test) if not keep))
    reference = torch.cat([model(x) for x in inputs]).numpy()
    labels = np.asarray(labels)
    result = {"model": args.model, "labels": labels.tolist(),
              "fp32": _compare(reference, reference, labels, test)}
    for mode in args.modes:
        candidate, changed = model, []
        if mode not in ("default", "shared"):
            candidate, changed = _equalize(model, mode, peaks)
            if not changed:
                result[mode] = {"skipped": "No private ReLU path"}
                continue
        outputs = reference if candidate is model else torch.cat([candidate(x) for x in inputs]).numpy()
        np.testing.assert_allclose(outputs, reference, rtol=0, atol=1e-3)
        np.testing.assert_array_equal(outputs.argmax(1), reference.argmax(1))
        with tempfile.TemporaryDirectory(dir=args.work_parent) as folder:
            path = Path(folder) / "model.pth"
            save_graph_checkpoint(candidate, inputs[0], path)
            policy = None if mode == "default" else False
            scores, metrics = _native(path, load_session(path).spec, inputs, policy, test, args)
        report = _compare(scores, reference, labels, test)
        report.update(**metrics, transformed=changed, budget=args.ram_budget_bytes,
                      float_error=float(np.max(np.abs(outputs - reference))))
        result[mode] = report
        print(mode, report["correct"], report["changed"], metrics["workspace"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--work-parent", type=Path)
    parser.add_argument("--ram-budget-bytes", type=int, help="Limit the aligned C workspace")
    parser.add_argument("--time-rounds", type=int, default=0,
                        help="Rerun all held-out frames and check for bit-identical results")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True,
                        choices=("mobilenet_v2", "mobilenet_v3_small"))
    variants = ("default", "shared", "cle", "identity", "mild", "balanced")
    parser.add_argument("--modes", choices=variants, nargs="+", default=variants)
    args = parser.parse_args()
    if args.time_rounds < 0:
        parser.error("--time-rounds must be nonnegative")
    if args.output.exists():
        parser.error("Specify a new output file")
    torch.set_num_threads(1)
    report = evaluate(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
