"""Independent ONNX Runtime vs generated C99 checks. Never shipped in the runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper
import onnxruntime as ort


def _fixtures():
    """Exercise different shapes, branch edges and parameter orientations."""
    rng = np.random.default_rng(342)

    def rand(*shape):
        return rng.uniform(-0.65, 0.65, shape).astype(np.float32)

    op = h.make_node
    yield "cnn", [1, 2, 7, 7], [1, 3], [
        op("Conv", ["x", "kernel", "b"], ["v"], pads=[1, 1, 1, 1]),
        op("BatchNormalization", ["v", "g", "z", "mean", "var"], ["n"]),
        op("Relu", ["n"], ["r"]),
        op("MaxPool", ["r"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
        op("GlobalAveragePool", ["p"], ["avg"]),
        op("Flatten", ["avg"], ["f"]),
        op("Gemm", ["f", "w", "bias"], ["s"], transB=1, alpha=0.8, beta=0.75),
        op("Softmax", ["s"], ["y"], axis=-1)
    ], dict(kernel=rand(4, 2, 3, 3), b=rand(4), g=rand(4), z=rand(4), mean=rand(4),
            var=1 + rand(4), w=rand(3, 4), bias=rand(3))
    yield "subpixel", [1, 3, 4, 6], [1, 2, 4, 6], [
        op("SpaceToDepth", ["x"], ["t"], blocksize=2),
        op("Conv", ["t", "k"], ["v"]),
        op("DepthToSpace", ["v"], ["d"], blocksize=2, mode="DCR"),
        op("HardSigmoid", ["d"], ["y"])
    ], dict(k=rand(8, 12, 1, 1))
    yield "crd", [1, 2, 3, 4], [1, 2, 6, 8], [
        op("Conv", ["x", "k"], ["v"]),
        op("DepthToSpace", ["v"], ["d"], blocksize=2, mode="CRD"),
        op("HardSigmoid", ["d"], ["y"], alpha=0.35, beta=0.2)
    ], dict(k=rand(8, 2, 1, 1))
    yield "vector", [1, 5], [1, 2], [
        op("MatMul", ["x", "w"], ["r"]),
        op("Unsqueeze", ["r", "axes"], ["s"]),
        op("Softplus", ["s"], ["t"]),
        op("Dropout", ["t"], ["v"]),
        op("Squeeze", ["v", "axes"], ["y"])
    ], dict(w=rand(5, 2), axes=np.array([-1, 1], np.int64))
    yield "signal", [1, 3, 16], [1, 4], [
        op("Conv", ["x", "k"], ["v"], group=3, pads=[1, 1]),
        op("Add", ["x", "v"], ["r"]),
        op("HardSwish", ["r"], ["a"]),
        op("AveragePool", ["a"], ["p"], kernel_shape=[3], pads=[1, 1], strides=[2]),
        op("Transpose", ["p"], ["t"], perm=[0, 2, 1]),
        op("MatMul", ["t", "w"], ["s"]),
        op("ReduceMean", ["s"], ["y"], axes=[1], keepdims=0)
    ], dict(k=rand(3, 1, 3), w=rand(3, 4))
    yield "dense", [1, 6], [1, 4], [
        op("MatMul", ["x", "w"], ["h"]),
        op("Add", ["h", "b"], ["u"]),
        op("Sigmoid", ["u"], ["g"]),
        op("Mul", ["g", "u"], ["v"]),
        op("Sub", ["one", "v"], ["s"]),
        op("Concat", ["s", "v"], ["out"], axis=-1),
        op("Reshape", ["out", "shape"], ["y"])
    ], dict(w=rand(6, 2), b=rand(2), one=np.array(1, np.float32), shape=np.array([1, -1], np.int64))
    yield "activations", [1, 6], [1, 4], [
        op("MatMul", ["x", "w"], ["v"]),
        op("Mish", ["v"], ["m"]),
        op("Elu", ["m"], ["e"], alpha=0.3),
        op("Softsign", ["e"], ["y"])
    ], dict(w=rand(6, 4))


def build(item):
    name, shape, out, nodes, weights = item
    graph = h.make_graph(nodes, name, [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, shape)],
                         [h.make_tensor_value_info("y", onnx.TensorProto.FLOAT, out)],
                         [numpy_helper.from_array(a, k) for k, a in weights.items()])
    version = 18 if any(node.op_type == "Mish" for node in nodes) else 17
    return h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=9)


def check_rejections(root: Path) -> list[str]:
    """Reject unsupported graph semantics before exporting any files."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from model_converter.loaders import load_checkpoint
    from model_converter.model_types import ConversionError

    cases = {name: build(next(_fixtures())) for name in
             ("dynamic", "external", "unsupported", "multi_output", "asymmetric", "shape", "opset")}
    cases["dynamic"].graph.input[0].type.tensor_type.shape.dim[2].dim_param = "height"
    weight = cases["external"].graph.initializer[0]
    onnx.external_data_helper.set_external_data(weight, location="missing.bin")
    weight.ClearField("raw_data")
    cases["unsupported"].graph.node[2].op_type = "Exp"
    cases["multi_output"].graph.output.append(h.make_tensor_value_info("v", 1, [1, 4, 7, 7]))
    cases["asymmetric"].graph.node[0].attribute[0].ints[0] = 0
    cases["shape"].graph.output[0].type.tensor_type.shape.dim[1].dim_value = 4
    cases["opset"].opset_import[0].version = 12
    path = root / "invalid.onnx"
    for name, model in cases.items():
        path.write_bytes(model.SerializeToString())
        try:
            load_checkpoint(path)
        except ConversionError as exc:
            if name == "external" and "External ONNX" not in str(exc):
                raise
        else:
            raise AssertionError(f"Accepted invalid {name} model")
    return list(cases)


def _run(root: Path, exe: Path | None, destination: str, *arguments) -> Path:
    """Run the desktop binary without the Python installation used for the reference."""
    command = ([str(exe.resolve()), "--convert"] if exe else
               [sys.executable, "-B", str(Path(__file__).resolve().parents[2] / "tools/convert_model.py")])
    env = os.environ.copy()
    if exe:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        gcc = Path(shutil.which("gcc")).parent
        windows = os.environ["SystemRoot"]
        env["PATH"] = os.pathsep.join((str(gcc), str(gcc.parent / "Library/bin"),
                                       str(Path(windows) / "System32"), windows))
    dest = root / destination
    subprocess.run([*command, *map(str, arguments), "--output-dir", str(dest)],
                   timeout=180, check=True, env=env, cwd=root)
    return dest


def _json(directory: Path, name="report.json") -> dict:
    return json.loads((directory / name).read_text(encoding="utf-8"))


def verify(root: Path, exe: Path | None) -> list:
    """Fail on inaccurate FP32 conversion and report measured quantization error."""
    results = []
    for item in _fixtures():
        name, shape = item[:2]
        model = root / (name + ".onnx")
        data = root / (name + ".npz")
        onnx.save(build(item), model)
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        frames = np.random.default_rng(274).standard_normal((17, *shape[1:]), dtype=np.float32)
        expected = np.vstack([session.run(None, {"x": x[None]})[0].ravel() for x in frames])
        np.savez(data, inputs=frames, reference=expected)
        for precision, tolerance in (("fp32", 2e-5), ("int8", 0.08)):
            dest = _run(root, exe, name + "-" + precision, model, "--precision", precision,
                        "--runtime-target", "portable", "--verify-data", data,
                        "--verify-max-abs", tolerance)
            check = _json(dest, "manifest.json")["acceptance"]
            error = check["numerical"]["max_abs"]
            if check["samples"] != len(frames) or not 0 <= error <= tolerance:
                raise RuntimeError(f"{name} {precision}: {check}")
            results.append(dict(model=name, precision=precision, samples=len(frames), max_abs=error))
    return results


def verify_project(root: Path, exe: Path | None) -> dict:
    """Reopen a relocated project, compare plans and verify trace evidence."""
    common = [root / "cnn.onnx", "--runtime-target", "portable", "--verify-data", root / "cnn.npz"]
    original = _run(root, exe, "project", "--save-project", *common, "--verify-max-abs", 0.08)
    moved = root / "迁移 folder"
    shutil.copytree(original, moved)
    restored = _run(root, exe, "restored", "--project", moved / "project.ai4c")
    expected = root / "cnn-int8"
    for name in ("model.c", "model.h", "example.c"):
        content = (restored / name).read_bytes()
        if b"ai4c_probe_" in content or content != (expected / name).read_bytes():
            raise AssertionError(f"Unexpected change to deployed {name}")
    if _json(restored, "manifest.json")["acceptance"] != _json(expected, "manifest.json")["acceptance"]:
        raise AssertionError("Replayed evidence differs")
    calibration = root / "cal.npy"
    np.save(calibration, np.random.default_rng(3321).normal(size=(32, 2, 7, 7)).astype(np.float32))
    price = _json(_run(root, exe, "estimate", "--compare", common[0]))
    report = _json(_run(root, exe, "compare", "--compare", *common, "--calibration-data", calibration))
    for result, status, count in ((price, "planned", 3), (report, "measured", 4)):
        if len(result["candidates"]) != count or any(r["status"] != status for r in result["candidates"]):
            raise AssertionError(f"Incomplete comparison: {result}")
    errors = {}
    for policy, extra in (("dynamic", []), ("static", ["--calibration-data", calibration])):
        trace = _json(_run(root, exe, "trace-" + policy, "--diagnose", *common,
                           "--activation-policy", policy, *extra))
        if (not trace["layers"] or trace["samples"] != 17
                or trace["layers"][-1]["error"] != trace["output_error"]):
            raise AssertionError(f"Incomplete {policy} probe trace")
        errors[policy] = dict(segments=len(trace["layers"]), output_vs_fp32_c=trace["output_error"])
    rows = [dict(candidate=r["candidate"], known_ram_bytes=r["resources"]["known_ram_bytes"],
                 parameter_bytes=r["resources"]["parameter_bytes"],
                 max_abs_vs_ort=r["acceptance"]["numerical"]["max_abs"],
                 host_latency=r["host_latency"]) for r in report["candidates"]]
    return dict(relocated_c_byte_identical=True, comparison=rows, diagnostics=errors,
                evidence=report["candidates"][0]["evidence"], target_performance="not_measured")


def verify_torch_export(root: Path, exe: Path | None) -> dict:
    """Compare generated C to the original module before ONNX export."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(293)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU6(),
        nn.Conv2d(8, 8, 3, padding=1, groups=8), nn.SiLU(), nn.Conv2d(8, 5, 1),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(5, 3)).eval()
    x = torch.randn(29, 3, 11, 13)
    path, data = root / "torch.onnx", root / "torch.npz"
    with torch.no_grad():
        reference = model(x).numpy()
    torch.onnx.export(model, (x[:1],), str(path), dynamo=False, opset_version=17)
    np.savez(data, inputs=x.numpy(), reference=reference)
    errors = {}
    for mode, limit in (("fp32", 2e-5), ("int8", 0.03), ("int16", 0.001)):
        dest = _run(root, exe, "torch-" + mode, path, "--precision", mode,
                    "--verify-data", data, "--verify-max-abs", limit)
        check = _json(dest, "manifest.json")["acceptance"]
        if check["samples"] != len(x) or check["numerical"]["status"] != "passed":
            raise AssertionError(check)
        errors[mode] = check["numerical"]["max_abs"]
    return dict(torch=str(torch.__version__), samples=len(x), opset=17, max_abs=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="onnx-validation-") as temp:
        report = dict(onnx=onnx.__version__, onnxruntime=ort.__version__,
                      source_rejections=check_rejections(Path(temp)),
                      exe_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest() if args.exe else None,
                      results=verify(Path(temp), args.exe),
                      workflows=verify_project(Path(temp), args.exe),
                      torch_export=verify_torch_export(Path(temp), args.exe))
    print(json.dumps(report))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
