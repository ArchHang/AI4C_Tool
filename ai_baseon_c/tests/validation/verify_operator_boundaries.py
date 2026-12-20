"""Exercise compiled C graphs against eager PyTorch and an independent INT8 oracle.

Run from the checkout with PyTorch, NumPy and gcc available:
    python -B ai_baseon_c/tests/validation/verify_operator_boundaries.py --output robust.json
"""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from test_model_converter import ExportedModel
from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.graph_ir_ops import infer_shape
from model_converter.loaders import load_checkpoint
from model_converter.schema import parse_spec


class SpatialBranches(nn.Module):
    """Reuse one convolution twice and keep a residual alive across both calls."""

    def __init__(self, shape, groups, dilation, pool, seed):
        super().__init__()
        channels = shape[1]
        self.image = len(shape) == 4
        conv, bn = (nn.Conv2d, nn.BatchNorm2d) if self.image else (nn.Conv1d, nn.BatchNorm1d)
        self.stem = conv(channels, channels, 3, dilation=dilation, padding=dilation,
                         groups=groups, bias=bool(seed % 2))
        self.shared = conv(channels, channels, 3, padding=1, groups=groups, bias=True)
        self.norm = bn(channels)
        self.act = (nn.Tanh, nn.ReLU6, nn.Sigmoid, nn.ReLU)[seed % 4]()
        self.pool = pool
        self.resize = nn.AdaptiveAvgPool2d((4, 5)) if self.image else nn.AdaptiveAvgPool1d(5)
        self.head = nn.Linear(channels, 3)
        with torch.no_grad():
            self.norm.weight.uniform_(0.7, 1.3)
            self.norm.bias.uniform_(-0.2, 0.2)
            self.norm.running_var.uniform_(0.2, 1.2)
            self.norm.running_mean.uniform_(-0.25, 0.25)

    def layout(self, x):
        x = self.resize(self.pool(x))[..., ::2]
        return x.permute(0, 2, 3, 1) if self.image else x.transpose(1, 2)

    def forward(self, x):
        a = self.stem(x)
        b = self.shared(self.act(self.norm(a)))
        return self.head(self.layout(a + self.shared(self.act(b))))


def quantized_affine(layer, x, scaling):
    """Use exact-integer products in float64, followed by the documented FP32 scales."""
    w = layer.weight.detach()
    rows = w.reshape(w.shape[0], -1)
    base = (rows.abs().amax(1) / 127).clamp_min(1e-12)
    candidates = 1 - torch.arange(9) / 512 if scaling == "mse" else torch.ones(1)
    scales = (base[:, None] * candidates).clamp_min(1e-12)
    codes = (rows[:, None, :] / scales[..., None]).round().clamp(-127, 127).double()
    error = (codes * scales[..., None].double() - rows[:, None, :].double()).square().mean(2)
    channel, selected = torch.arange(len(w)), error.argmin(1)
    ws = scales[channel, selected]
    qw = codes[channel, selected].reshape(w.shape)
    xs = (x.abs().max() / 127).clamp_min(1e-12)
    qx = (x / xs).round().clamp(-127, 127).double()
    if isinstance(layer, nn.Linear):
        product = F.linear(qx, qw).float() * ws * xs
        return product if layer.bias is None else product + layer.bias
    conv = F.conv1d if isinstance(layer, nn.Conv1d) else F.conv2d
    axis = (1, len(ws), *([1] * (x.ndim - 2)))
    product = conv(qx, qw, None, layer.stride, layer.padding, layer.dilation, layer.groups)
    value = product.float() * ws.reshape(axis) * xs
    return value if layer.bias is None else value + layer.bias.reshape(axis)


def reference(model, x, scaling):
    a = quantized_affine(model.stem, x, scaling)
    b = quantized_affine(model.shared, model.act(model.norm(a)), scaling)
    c = quantized_affine(model.shared, model.act(b), scaling)
    return quantized_affine(model.head, model.layout(a + c), scaling)


def cases():
    return [
        (712, (1, 3, 13), 1, 2, nn.AvgPool1d(3, 2, 1, ceil_mode=True, count_include_pad=False)),
        (713, (1, 5, 8), 5, 3, nn.MaxPool1d(3, 2, 1, dilation=2, ceil_mode=True)),
        (714, (1, 6, 15), 3, 1, nn.AvgPool1d(2, 3, 1, ceil_mode=True)),
        (715, (1, 4, 11, 9), 2, (1, 2), nn.AvgPool2d((2, 3), (3, 2), (1, 1), True, False)),
        (716, (1, 3, 7, 8), 3, (2, 1), nn.AvgPool2d((3, 2), (2, 3), (1, 1), True, True, -3)),
        (717, (1, 5, 7, 10), 1, (1, 3), nn.MaxPool2d((2, 3), (2, 2), 1, (2, 1), ceil_mode=True)),
        (718, (1, 6, 8, 5), 3, (2, 2), nn.AvgPool2d(2, 2, 0, False, True, 7)),
        (719, (1, 2, 2, 3), 2, (1, 1), nn.MaxPool2d(2, 2, 1, ceil_mode=True)),
    ]


def inputs(shape, seed):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 256, shape, dtype=np.uint8)
    impulse = np.zeros(shape, np.float32)
    impulse.flat[-1] = -3.5
    checker = (np.indices(shape).sum(0) % 2 * 2 - 1).astype(np.float32)
    arrays = [np.zeros(shape, np.float32), np.full(shape, -2.5, np.float32), impulse, checker,
              (codes.astype(np.float32) - 111) / 64]
    arrays.extend(rng.standard_normal(shape).astype(np.float32) * np.float32(scale)
                  for scale in (1e-12, 1e-4, .1, 1, 4, 32, 128))
    return arrays, codes


def guarded_buffer(size, align):
    raw = np.full(size + 64 + align, 0x5a, np.uint8)
    start = 32 + (-(raw.ctypes.data + 32) % align)
    return raw, raw[start:start + size], start


def exercise_abi(binary, sample):
    lib = binary.library
    size, align = lib.ai_model_workspace_size(), lib.ai_model_workspace_alignment()
    output_count = binary.dimensions["num_classes"]
    raw, ws, start = guarded_buffer(size, align)
    ptr = ws.ctypes.data
    for address, length, status in ((None, size, 8), (ptr + 1, size, 3), (ptr, size - 1, 3)):
        assert lib.ai_model_init(address, length) == status
        assert (raw == 0x5a).all()
    assert lib.ai_model_init(ptr, size) == 0
    output_raw, output_bytes, _ = guarded_buffer(output_count * 4, ct.alignment(ct.c_float))
    output = output_bytes.view(np.float32)
    x, n, out = sample.ctypes.data, sample.size, output.ctypes.data
    args = [(None, n, out, output_count, ptr, 8), (x, n, None, output_count, ptr, 8),
            (x, n, out, output_count, None, 8), (x, n - 1, out, output_count, ptr, 3),
            (x, n + 1, out, output_count, ptr, 3), (x, n, out, output_count - 1, ptr, 3),
            (x + 1, n, out, output_count, ptr, 3), (x, n, out + 1, output_count, ptr, 3),
            (x, n, out, output_count, ptr + 1, 3), (x, n, x, output_count, ptr, 3),
            (ptr, n, out, output_count, ptr, 3), (x, n, ptr, output_count, ptr, 3)]
    untouched = sample.copy()
    for function in (lib.ai_model_run_fp32, lib.ai_model_run_quantized):
        for *arguments, expected in args:
            assert function(*arguments) == expected
        for invalid in (np.nan, np.inf, -np.inf):
            bad = sample.copy()
            bad.flat[-1] = invalid
            assert function(bad.ctypes.data, n, out, output_count, ptr) == 3
        assert (output_raw == 0x5a).all() and (ws == 0).all()
    np.testing.assert_array_equal(sample, untouched)

    expected = [binary.run(sample, name) for name in ("run_fp32", "run_quantized")]
    def worker(worker_id):
        local_raw, local_ws, offset = guarded_buffer(size, align)
        out_raw, out_bytes, out_start = guarded_buffer(output_count * 4, ct.alignment(ct.c_float))
        assert lib.ai_model_init(local_ws.ctypes.data, size) == 0
        for i in range(32):
            mode = (i + worker_id) % 2
            function = (lib.ai_model_run_fp32, lib.ai_model_run_quantized)[mode]
            assert function(x, n, out_bytes.ctypes.data, output_count, local_ws.ctypes.data) == 0
            np.testing.assert_array_equal(out_bytes.view(np.uint32), expected[mode].view(np.uint32))
        assert (local_raw[:offset] == 0x5a).all() and (local_raw[offset + size:] == 0x5a).all()
        assert (out_raw[:out_start] == 0x5a).all() and (out_raw[out_start + out_bytes.size:] == 0x5a).all()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, (0, 1)))
    assert (raw[:start] == 0x5a).all() and (raw[start + size:] == 0x5a).all()
    return {"invalid_calls": 3 + 2 * (len(args) + 3), "concurrent_workspace_calls": 64}


def check_pool_geometry():
    counts = {"finite": 0, "empty_output": 0, "all_padding": 0}
    for n, k, stride, dilation, ceil in itertools.product(range(1, 11), range(1, 6),
                                                           range(1, 6), range(1, 6), (False, True)):
        x = torch.arange(n, dtype=torch.float32).reshape(1, 1, n)
        for pad in range(k // 2 + 1):
            args = dict(kernel_size=[k], stride=[stride], padding=[pad], dilation=[dilation], ceil_mode=ceil)
            try:
                y = F.max_pool1d(x, k, stride, pad, dilation, ceil)
                category = "finite" if y.isfinite().all() else "all_padding"
            except RuntimeError:
                category = "empty_output"
            try:
                shape = infer_shape("maxpool1d", [list(x.shape)], args, {})
            except ConversionError:
                assert category != "finite", (n, args, category)
            else:
                assert category == "finite" and list(y.shape) == shape, (n, args, category)
            counts[category] += 1
    return counts


def rejected_checkpoints(directory):
    class Branch(nn.Module):
        def forward(self, x):
            return x if x.sum() > 0 else -x

    target = directory / "kept.pth"
    example = torch.ones(1, 2, 4, 5)
    save_graph_checkpoint(nn.Identity().eval(), example, target)
    original = target.read_bytes()
    bad_weights = nn.Linear(5, 3).eval()
    bad_weights.weight[0, 0] = torch.inf
    samples = [
        ("transposed_convolution", nn.ConvTranspose2d(2, 3, 3).eval(), example),
        ("input_dependent_branch", Branch().eval(), example),
        ("training_dropout", nn.Dropout().train(), example),
        ("nonfinite_parameter", bad_weights, example),
        ("nonfinite_input", nn.Identity().eval(), example * float("nan")),
    ]
    rejected = []
    for name, model, x in samples:
        try:
            save_graph_checkpoint(model, x, target)
        except ConversionError:
            assert target.read_bytes() == original and list(directory.iterdir()) == [target]
            rejected.append(name)
        else:
            raise AssertionError(f"Unexpectedly captured {name}")
    return rejected


def run_case(directory, seed, shape, groups, dilation, pool):
    torch.manual_seed(seed)
    model = SpatialBranches(shape, groups, dilation, pool, seed).eval()
    arrays, codes = inputs(shape, seed)
    scaling = "mse" if seed % 2 else "maxabs"
    checkpoint = save_graph_checkpoint(model, torch.from_numpy(arrays[3]), directory / "model.pth")
    package = directory / "package"
    manifest = convert_checkpoint(checkpoint, package, precision="both", input_zero_point=111,
                                  input_scale=1 / 64, weight_scaling=scaling, mse_steps=9,
                                  mse_min_ratio=1 - 8 / 512)
    state, metadata, _ = load_checkpoint(checkpoint)
    spec = parse_spec(state, metadata)
    expected = [[op(torch.from_numpy(x)).detach().numpy().ravel() for x in arrays]
                for op in (model, lambda x: reference(model, x, scaling))]
    errors = [0., 0.]
    baseline = {}
    abi = {}
    for opt in ("-O0", "-O3"):
        native = ExportedModel(package, spec, extra_flags=(opt, "-fno-fast-math"))
        try:
            for mode, name in enumerate(("run_fp32", "run_quantized")):
                for i, (x, ref) in enumerate(zip(arrays, expected[mode])):
                    out = native.run(x, name)
                    np.testing.assert_allclose(out, ref, atol=3e-5, rtol=2e-5,
                                               err_msg=f"seed={seed}, sample={i}, {name}, {opt}")
                    errors[mode] = max(errors[mode], float(abs(out - ref).max()))
                    key = (mode, i)
                    if opt == "-O0":
                        baseline[key] = out.view(np.uint32)
                    else:
                        np.testing.assert_array_equal(out.view(np.uint32), baseline[key])
            np.testing.assert_array_equal(native.run(codes, "run_int8").view(np.uint32), baseline[1, 4])
            abi[opt] = exercise_abi(native, arrays[-2])
        finally:
            native.close()
    settings = ("kernel_size", "stride", "padding", "ceil_mode", "dilation",
                "count_include_pad", "divisor_override")
    return {"seed": seed, "shape": shape, "groups": groups, "dilation": dilation,
            "pool": type(pool).__name__, "pool_settings": {k: getattr(pool, k) for k in settings if hasattr(pool, k)},
            "activation": type(model.act).__name__, "weight_scaling": scaling, "inputs": len(arrays),
            "mse_improved_rows": sum(v["improved_rows"] for v in manifest["weight_quantization_error"].values()),
            "features_per_output": expected[0][0].size, "fp32_max_abs_error": errors[0],
            "int8_oracle_max_abs_error": errors[1], "abi": abi}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New file in which to save the completed JSON report.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python's -O switch so all contract checks execute.")
    if args.output and args.output.exists():
        parser.error(f"Output already exists; choose a new report path: {args.output}")
    torch.set_num_threads(1)
    report = {"torch": str(torch.__version__), "numpy": np.__version__,
              "cc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
              "builds": ["-std=c99 -pedantic-errors -O0", "-std=c99 -pedantic-errors -O3"],
              "common_flags": ["-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-fast-math"],
              "pool_geometry": check_pool_geometry(), "cases": []}
    with torch.inference_mode():
        with tempfile.TemporaryDirectory() as tmp:
            report["rejected_preserving_checkpoint"] = rejected_checkpoints(Path(tmp))
        for case in cases():
            with tempfile.TemporaryDirectory() as tmp:
                report["cases"].append(run_case(Path(tmp), *case))
    assert sum(case["mse_improved_rows"] for case in report["cases"]) > 0
    report["status"] = "passed"
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
