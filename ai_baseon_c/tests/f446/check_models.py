"""Build fixed-seed PyTorch fixtures and audit the physical F446RE's SWD record.

From the repository root, run the build action once for each converter version.
Use separate empty build/output directories and the same checkpoint directory.
Flash models.elf, reset the board and wait for DONE (0x444f4e45) at 0x20000004.
Read 16 KiB starting at 0x20000000. The audit action checks that record against
the matching models.json and independent float/quantized references.
The optional emulate action replays generated operator graphs on Vitis QEMU
without a board. It checks scores and linked instructions, not MCU latency.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LIB = HERE.parents[1]
sys.path[:0] = [str(LIB / "tools"), str(LIB / "tests/qemu"), str(LIB / "tests/python")]
from check_operator_graph import ResidualImageFixture, _codes, _quantized_reference
from model_cases import (
    _integer_reference,
    host_reference,
    make_cnn,
    make_recurrent,
    oracle_parameters,
    write_inputs,
)
from model_converter import save_graph_checkpoint
from model_converter.schema import parse_spec
from test_model_general_graph import SequenceHead, reference

FLAGS = [
    "-mcpu=cortex-m4",
    "-mthumb",
    "-mfpu=fpv4-sp-d16",
    "-mfloat-abi=hard",
    "-O3",
    "-std=c11",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-ffunction-sections",
    "-fdata-sections",
]
GRAPH_SCALE = 1 / 64
GRAPH_ZERO_POINT = 128


def graph_options(per_channel=False):
    options = ["--input-scale", str(GRAPH_SCALE), "--input-zero-point", str(GRAPH_ZERO_POINT)]
    if per_channel:
        options.append("--depthwise-per-channel")
    return options


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(*args):
    subprocess.run([str(a) for a in args], check=True, timeout=180)


class StridedImage(nn.Module):
    """Four inputs, two groups and a dilated rectangular kernel on an odd image."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(
            4, 6, (3, 2), stride=(2, 1), padding=(2, 1), dilation=(2, 1), groups=2
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(6, 3)

    def forward(self, image):
        return self.head(self.pool(self.conv(image).relu()).flatten(1))

    def integer_reference(self, image):
        # Integer products are exact in binary64 at these small input widths.
        x, sx = _codes(image)
        w, sw = _codes(self.conv.weight, per_row=True)
        acc = F.conv2d(x, w, stride=(2, 1), padding=(2, 1), dilation=(2, 1), groups=2)
        values = acc.float() * sw.reshape(1, -1, 1, 1) * sx + self.conv.bias.reshape(1, -1, 1, 1)
        x, sx = _codes(self.pool(values.relu()).flatten(1))
        w, sw = _codes(self.head.weight, per_row=True)
        return F.linear(x, w).float() * sw.flatten() * sx + self.head.bias


class PointwiseHead(nn.Module):
    """Exercise both SiLU integer paths, a residual input and a three-score head."""

    def __init__(self):
        super().__init__()
        self.activation = nn.SiLU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(4, 3)

    def forward(self, x):
        features = self.activation(x) + x.abs()
        return F.silu(self.head(self.pool(features).flatten(1)))

    def integer_reference(self, x):
        def silu(values):
            q, scale = _codes(values)
            return (q * torch.sigmoid(q * scale.double())).round().float() * scale

        q, scale = _codes(x)
        pooled = self.pool(silu(x) + q.abs().float() * scale).flatten(1)
        q, scale = _codes(pooled)
        weights, steps = _codes(self.head.weight, per_row=True)
        affine = F.linear(q, weights).float() * steps.flatten() * scale + self.head.bias
        return silu(affine)


class ChannelGate(nn.Module):
    """A small gated classifier with channel broadcasting and both GELU formulas."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.offset = nn.Parameter(torch.tensor([-.25, .25, .5, -.5]).reshape(4, 1))
        self.head = nn.Linear(4, 3)

    def features(self, x):
        gate = F.hardsigmoid(self.pool(x) + self.offset)
        return self.pool(F.hardswish(x) * gate + F.leaky_relu(x, .125)).flatten(1)

    @staticmethod
    def activate(x):
        return F.gelu(x) + F.gelu(x, approximate="tanh") + F.softplus(x, beta=1.25)

    def forward(self, x):
        return self.activate(self.head(self.features(x)))

    def integer_reference(self, x):
        q, scale = _codes(self.features(x))
        weights, steps = _codes(self.head.weight, per_row=True)
        affine = F.linear(q, weights).float() * steps.flatten() * scale + self.head.bias
        return self.activate(affine)


class MobileBlock(nn.Module):
    """Exercise one of four small spatial graphs with one shared integer reference."""

    def __init__(self, kind, per_channel):
        super().__init__()
        self.kind = kind
        self.per_channel = per_channel
        if kind == "project_1x1":
            self.first = nn.Conv2d(12, 20, 1)
            channels = 20
        elif kind == "branch_1x1":
            self.first = nn.Conv2d(7, 11, 1)
            self.second = nn.Conv2d(7, 11, 1)
            channels = 11
        elif kind == "depthwise_x2":
            self.register_buffer("gain", torch.tensor([1., .03125, .00390625]).view(1, 3, 1, 1))
            self.depth = nn.Conv2d(3, 6, 3, padding=1, groups=3, bias=False)
            channels = 6
        elif kind == "mobile_block":
            self.first = nn.Conv2d(5, 12, 1, bias=False)
            self.depth = nn.Conv2d(12, 12, 3, padding=1, groups=12)
            self.last = nn.Conv2d(12, 5, 1)
            channels = 5
        else:
            raise ValueError(f"Unknown graph: {kind}")
        self.norm = nn.BatchNorm2d(12 if kind == "mobile_block" else channels)
        with torch.no_grad():
            self.norm.running_mean.uniform_(-.1, .1)
            self.norm.running_var.uniform_(.5, 1.5)
            self.norm.weight.uniform_(.5, 1.25)
            self.norm.bias.uniform_(-.25, .25)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(channels, 3)

    def features(self, x, conv):
        if self.kind == "project_1x1":
            return self.norm(conv(self.first, x)).relu()
        if self.kind == "branch_1x1":
            return F.hardswish(self.norm(conv(self.first, x) + conv(self.second, x)))
        if self.kind == "depthwise_x2":
            return self.norm(conv(self.depth, x * self.gain))
        expanded = F.hardswish(self.norm(conv(self.first, x)))
        return conv(self.last, conv(self.depth, expanded).relu()) + x

    def forward(self, x):
        features = self.features(x, lambda layer, values: layer(values))
        return self.head(self.pool(features).flatten(1))

    def integer_reference(self, x):
        def conv(layer, values):
            # Each output of a depthwise multiplier uses its source channel's scale.
            if self.per_channel and layer.groups == layer.in_channels:
                codes, scale = _codes(values.transpose(0, 1), per_row=True)
                codes = codes.transpose(0, 1)
                multiplier = layer.out_channels // layer.in_channels
                scale = scale.flatten().repeat_interleave(multiplier).view(1, -1, 1, 1)
            else:
                codes, scale = _codes(values)
            weights, steps = _codes(layer.weight, per_row=True)
            dots = F.conv2d(codes, weights, padding=layer.padding, groups=layer.groups)
            output = dots.float() * steps.view(1, -1, 1, 1) * scale
            if layer.bias is not None:
                output = output + layer.bias.view(1, -1, 1, 1)
            return output

        pooled = self.pool(self.features(x, conv)).flatten(1)
        codes, scale = _codes(pooled)
        weights, steps = _codes(self.head.weight, per_row=True)
        return F.linear(codes, weights).float() * steps.flatten() * scale + self.head.bias


def fixtures(depthwise_per_channel=False):
    def spatial_reference(model, values):
        return model.integer_reference(torch.from_numpy(values)[None]).numpy()[0]

    def recurrent(kind, length, width, hidden):
        state, module, head = make_recurrent(kind, width=width, hidden=hidden)
        schema = "rnn_tanh_v1" if kind == "rnn" else "lstm_ifgo_v1"
        return state, {"schema": schema, "seq_length": length}, lambda x: head(module(x)[0][:, -1])

    cnn = make_cnn(length=75, channels_per_layer=(5, 7, 5))
    for static in (False, True):
        yield (
            "cnn_static" if static else "cnn_dynamic",
            (1, 75),
            cnn.state_dict(),
            {"schema": "cnn_voice_v1", "input_length": 75},
            cnn,
            None,
            ["--activation-policy", "static"] if static else [],
        )
    for name, kind, length, width, hidden, block in [
        ("rnn_min", "rnn", 1, 1, 1, 1),
        ("rnn_odd", "rnn", 17, 7, 9, 2),
        ("lstm_min", "lstm", 1, 3, 5, 2),
        ("lstm_long", "lstm", 33, 5, 7, 2),
    ]:
        state, meta, model = recurrent(kind, length, width, hidden)
        yield name, (length, width), state, meta, model, None, ["--recurrent-block", str(block)]
    torch.manual_seed(2306)
    for name, net, shape in [
        ("image_residual", ResidualImageFixture(), (2, 5, 7)),
        ("image_stride", StridedImage(), (4, 7, 9)),
        ("rnn_bidir", SequenceHead("relu", True, bias=False), (9, 3)),
        ("lstm_bidir", SequenceHead("lstm", True), (11, 3)),
        ("abs_silu", PointwiseHead(), (4, 67)),
        ("channel_gate", ChannelGate(), (4, 67)),
    ]:
        if name == "image_residual":
            oracle = lambda model, x: _quantized_reference(
                model, torch.from_numpy(x)[None]
            ).numpy()[0]
        elif name in ("image_stride", "abs_silu", "channel_gate"):
            oracle = spatial_reference
        else:
            oracle = reference
        yield name, shape, None, None, net.eval(), oracle, graph_options()
    torch.manual_seed(20261212)
    for name, shape in [
        ("project_1x1", (12, 8, 13)),
        ("branch_1x1", (7, 5, 9)),
        ("depthwise_x2", (3, 7, 9)),
        ("mobile_block", (5, 6, 11)),
    ]:
        per_channel = depthwise_per_channel and name in ("depthwise_x2", "mobile_block")
        net = MobileBlock(name, per_channel).eval()
        yield name, shape, None, None, net, spatial_reference, graph_options(per_channel)


def inputs(shape):
    size = int(np.prod(shape))
    first = np.random.default_rng(312).integers(0, 256, size, dtype=np.uint8)
    spike = np.zeros(size, np.uint8)
    spike[-1] = 255
    return np.stack(
        [
            first,
            np.zeros(size, np.uint8),
            np.full(size, 255, np.uint8),
            np.full(size, 128, np.uint8),
            np.resize(np.uint8([0, 255]), size),
            spike,
            np.random.default_rng(1017).integers(0, 256, size, dtype=np.uint8),
            first,
        ]
    )


def make_case(work, shared, library, fixture, cc, extra_cflags=()):
    name, shape, state, meta, model, graph_oracle, opts = fixture
    case = work / name
    case.mkdir(parents=True, exist_ok=True)
    package = case / "package"
    files = shared / name
    files.mkdir(parents=True, exist_ok=True)
    checkpoint = files / "checkpoint.pth"
    graph = state is None
    frames = inputs(shape)
    decoded = (
        (frames.astype(np.float32) - GRAPH_ZERO_POINT) * np.float32(GRAPH_SCALE)
        if graph
        else frames.astype(np.float32) / np.float32(255)
    ).reshape(-1, *shape)
    if not checkpoint.exists():
        if graph:
            save_graph_checkpoint(model, torch.from_numpy(decoded[:1]), checkpoint)
        else:
            torch.save({"state_dict": state, "metadata": meta}, checkpoint)
    if name == "cnn_static":
        calibration = files / "calibration.npz"
        if not calibration.exists():
            np.savez(
                calibration,
                inputs=np.random.default_rng(707).integers(0, 256, (32, 75), dtype=np.uint8),
            )
        opts = [*opts, "--calibration-data", str(calibration)]
    run(
        sys.executable,
        "-B",
        library / "tools/convert_model.py",
        checkpoint,
        "--output-dir",
        package,
        "--bundle-runtime",
        "--precision",
        "both",
        *opts,
    )
    manifest = json.loads((package / "manifest.json").read_bytes())
    write_inputs(package, frames)
    expected = host_reference(package, cc, extra_cflags=extra_cflags)
    probed = {
        mode: np.asarray(expected[mode], dtype=np.uint32).view(np.float32)
        for mode in ("fp32", "int8")
    }
    # Use per-example evaluation to mirror the single batch supported by generated graph exports.
    fp = np.stack([model(torch.from_numpy(row)[None]).numpy()[0] for row in decoded])
    if graph:
        iq = np.stack([graph_oracle(model, row) for row in decoded])
    else:
        spec = parse_spec(state, meta)
        params = None if spec.architecture == "cnn" else oracle_parameters(spec)
        iq = np.stack([_integer_reference(spec, row, manifest, params) for row in frames])
    metrics = {}
    for mode, oracle in [("fp32", fp), ("int8", iq)]:
        if not np.isfinite(probed[mode]).all() or not np.isfinite(oracle).all():
            raise ValueError(f"{name}/{mode}: nonfinite native or oracle output")
        np.testing.assert_allclose(probed[mode], oracle, atol=2e-5, rtol=2e-5, equal_nan=False)
        np.testing.assert_array_equal(probed[mode].argmax(1), oracle.argmax(1))
        metrics[mode] = float(np.max(np.abs(probed[mode] - oracle)))
    return dict(
        name=name,
        shape=shape,
        frames=len(frames),
        classes=fp.shape[1],
        schema=manifest["schema"],
        options=opts
        if name != "cnn_static"
        else ["--activation-policy", "static", "--calibration-data", "calibration.npz"],
        runtime_files=manifest["bundled_runtime"]["sources"],
        checkpoint_sha256=digest(checkpoint),
        input_sha256=hashlib.sha256(frames.tobytes()).hexdigest(),
        model_c_sha256=digest(package / "model.c"),
        runtime_exports={
            n: v["exported_sha256"] for n, v in manifest["bundled_runtime"]["hashes"].items()
        },
        host_max_abs_oracle=metrics,
        reference_words={k: expected[k] for k in ("fp32", "int8")},
        oracle={k: v.tolist() for k, v in [("fp32", fp), ("int8", iq)]},
    )


def clock_build_flags(project):
    """Link the Cube project's HAL and device configuration for the production clock profile."""
    hal = project / "Drivers/STM32F4xx_HAL_Driver"
    cmsis = project / "Drivers/CMSIS"
    return [
        "-DEDGE_USE_RTOS_CLOCK",
        "-DUSE_HAL_DRIVER",
        "-DSTM32F446xx",
        "-I",
        project / "Core/Inc",
        "-I",
        hal / "Inc",
        "-I",
        cmsis / "Include",
        "-I",
        cmsis / "Device/ST/STM32F4xx/Include",
        HERE / "edge_clock.c",
        project / "Core/Src/system_stm32f4xx.c",
        *[
            hal / "Src" / name
            for name in ("stm32f4xx_hal.c", "stm32f4xx_hal_rcc.c", "stm32f4xx_hal_cortex.c")
        ],
    ]


def compile_image(work, out, models, gcc, clock_project=None, extra_cflags=()):
    objects = []
    nm = gcc.with_name(gcc.name.replace("gcc", "nm"))
    objcopy = gcc.with_name(gcc.name.replace("gcc", "objcopy"))
    for idx, m in enumerate(models):
        case = work / m["name"]
        pkg = case / "package"
        runtime = pkg / "runtime"
        # Keep every bundle independent, including its private compile-time backend policy.
        # Only its one test entry and references to the mailbox functions cross this boundary.
        obj = case / "combined.o"
        run(
            gcc,
            *FLAGS,
            *extra_cflags,
            "-nostdlib",
            "-r",
            "-I",
            pkg,
            "-I",
            runtime,
            f"-DEDGE_ENTRY=edge_case_{idx}",
            pkg / "model.c",
            HERE / "edge_case.c",
            *[runtime / n for n in m["runtime_files"]],
            "-o",
            obj,
        )
        defs = subprocess.check_output([nm, "-g", "--defined-only", obj], text=True).splitlines()
        names = [line.split()[-1] for line in defs if line.split()[-1] != f"edge_case_{idx}"]
        locals_file = case / "locals.txt"
        locals_file.write_text("\n".join(names) + "\n", encoding="ascii")
        final_obj = case / "case.o"
        run(objcopy, "--localize-symbols=" + str(locals_file), obj, final_obj)
        objects.append(final_obj)
    h = hashlib.sha256(
        json.dumps(
            [
                (m["name"], m["model_c_sha256"], m["input_sha256"], m["runtime_exports"])
                for m in models
            ],
            sort_keys=True,
        ).encode()
    )
    if clock_project is not None:
        h.update(b"speaker-rtos-168MHz")
    if extra_cflags:
        h.update(json.dumps(extra_cflags).encode("ascii"))
    tag = int(h.hexdigest()[:8], 16)
    entries = [f"edge_case_{i}" for i in range(len(models))]
    (work / "suite.h").write_text(
        f"#define EDGE_SUITE_ID UINT32_C(0x{tag:08x})\n"
        + "".join(f"extern int {e}(void);\n" for e in entries)
        + "static int (*const edge_cases[])(void) = {"
        + ", ".join(entries)
        + "};\n",
        encoding="ascii",
    )
    elf = out / "models.elf"
    run(
        gcc,
        *FLAGS,
        *extra_cflags,
        "-I",
        work,
        HERE / "edge_start.S",
        HERE / "edge_board.c",
        *(clock_build_flags(clock_project) if clock_project is not None else []),
        *objects,
        "-nostartfiles",
        "--specs=nosys.specs",
        "-T",
        HERE / "edge_image.ld",
        "-Wl,--gc-sections",
        "-lm",
        "-o",
        elf,
    )
    return tag, digest(elf)


def build(args):
    work, out, shared = [p.resolve() for p in (args.work, args.out, args.checkpoints)]
    locations = (work, out, shared)
    if any(
        a == b or a in b.parents
        for i, a in enumerate(locations)
        for j, b in enumerate(locations)
        if i != j
    ):
        raise ValueError("Use distinct build, results and checkpoint directories")
    for target in (work, out):
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise FileExistsError(f"Use a new or empty output directory: {target}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    flags = ("-DNN_FAST_ACTIVATIONS=1",) if getattr(args, "fast_activations", False) else ()
    with torch.inference_mode():
        per_channel = getattr(args, "depthwise_per_channel", False)
        selected = [f for f in fixtures(per_channel) if not args.case or f[0] in args.case]
        missing = set(args.case or ()) - {f[0] for f in selected}
        if missing:
            raise ValueError(f"Unknown test cases: {sorted(missing)}")
        if per_channel and not any("--depthwise-per-channel" in f[-1] for f in selected):
            raise ValueError("Select depthwise_x2 or mobile_block for per-channel tests")
        cases = [make_case(work, shared, args.library.resolve(), f, args.cc, flags) for f in selected]
    tag, elf_hash = compile_image(work, out, cases, args.gcc.resolve(), args.clock_project, flags)
    dump(
        out / "models.json",
        dict(
            suite_id=tag,
            clock_hz=168000000 if args.clock_project is not None else 16000000,
            elf_sha256=elf_hash,
            extra_cflags=flags,
            repetitions=16,
            rejected_calls_per_pass=9,
            board_compiler=subprocess.check_output([args.gcc, "--version"], text=True).splitlines()[
                0
            ],
            mailbox_address="0x20000000",
            cases=cases,
        ),
    )


def compare_scores(case, mode, words):
    """Apply the same numeric and repeated-frame checks to SWD and QEMU records."""
    native = np.asarray(case["reference_words"][mode], np.uint32)
    actual = words.view(np.float32)
    oracle = np.asarray(case["oracle"][mode], np.float32)
    for expected in (native.view(np.float32), oracle):
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"{case['name']}/{mode}: nonfinite inference or reference scores")
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5, equal_nan=False)
        np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
    np.testing.assert_array_equal(words[0], words[-1])
    return dict(
        scores=int(native.size),
        host_exact=int((native == words).sum()),
        max_abs_host=float(np.max(np.abs(actual - native.view(np.float32)))),
        max_abs_oracle=float(np.max(np.abs(actual - oracle))),
        matching_predictions=case["frames"],
    )


def audit(args):
    dump(args.out, audit_capture(args.cases, args.capture))


def audit_capture(cases: Path, capture: Path) -> dict:
    """Verify the original mailbox independently of any previous reports."""
    src = json.loads(cases.read_bytes())
    elf = cases.parent / "models.elf"
    if not elf.is_file() or digest(elf) != src["elf_sha256"]:
        raise ValueError("Keep models.json beside its matching models.elf before auditing")
    raw = capture.read_bytes()
    if len(raw) < 24 or len(raw) > 16384 or len(raw) % 4:
        raise ValueError("SWD record must contain a complete word-aligned mailbox header")
    words = np.frombuffer(raw, dtype="<u4")
    magic, done, count, tag = map(int, words[:4])
    if magic != 0x45444745 or done != 0x444F4E45 or tag != src["suite_id"] or count > len(words):
        raise ValueError(f"Incomplete or wrong physical record: {magic:x}/{done:x}/{count}/{tag:x}")
    cfgr = int(words[4])
    hz = src.get("clock_hz", 16000000)
    header = 6
    clock = dict(rcc_cfgr=cfgr, flash_acr=int(words[5]), clock_hz=hz)
    if hz == 168000000:
        if len(words) < 9:
            raise ValueError("Missing PLL clock evidence")
        pll, cr, system_hz = map(int, words[6:9])
        div = (pll & 63, (pll >> 6) & 511, (pll >> 16) & 3, (pll >> 22) & 1, (pll >> 24) & 15)
        if (
            div != (8, 336, 0, 1, 7)
            or (cr & 0x02020000) != 0x02020000
            or (cfgr & 0xFCFC) != 0x9408
            or (int(words[5]) & 0x70F) != 0x705
            or system_hz != hz
        ):
            raise ValueError(
                f"Unexpected production clock or ART configuration: {cfgr:x}/{pll:x}/{cr:x}"
            )
        clock.update(rcc_pllcfgr=pll, rcc_cr=cr, system_core_clock=system_hz)
        header = 9
    elif hz == 480000000 and src.get("edge"):
        if (len(words) < 9 or cfgr & 0x38 != 0x18 or int(words[6]) & 0x30000 != 0x30000
                or int(words[7]) & 0xffff != 0x2bf or int(words[8]) != 0x474f2121):
            raise ValueError("Expected H743 PLL1 and both caches enabled")
        clock.update(ccr=int(words[6]), pll1divr=int(words[7]))
        header = 9
    elif hz != 16000000 or ((cfgr >> 2) & 3) or ((cfgr >> 4) & 15):
        raise ValueError("Expected reset HSI and AHB divide-by-one for the physical F446 test")
    expected_words = header + sum(
        6 + int(m["frames"]) * int(m["classes"]) * 2 for m in src["cases"]
    )
    if count != expected_words:
        raise ValueError(
            f"Header specifies {count} words but model matrix requires {expected_words}"
        )
    idx = header
    results = {}
    for n, m in enumerate(src["cases"]):
        ident, workspace, alignment = map(int, words[idx : idx + 3])
        if (
            ident != n
            or not alignment
            or alignment & (alignment - 1)
            or not workspace
            or workspace % alignment
        ):
            raise ValueError(f"{m['name']}: incorrect case order, workspace size or alignment")
        sums = list(map(int, words[idx + 3 : idx + 6]))
        size = m["frames"] * m["classes"] * 2
        logits = words[idx + 6 : idx + 6 + size].reshape(m["frames"], 2, m["classes"])
        idx += 6 + size
        metrics = {mode: compare_scores(m, mode, logits[:, i])
                   for i, mode in enumerate(("fp32", "int8"))}
        repeats = src["repetitions"]
        if min(sums) == 0:
            raise ValueError(f"{m['name']}: missing DWT cycle count")
        results[m["name"]] = dict(
            workspace=workspace,
            alignment=alignment,
            metrics=metrics,
            forwards=3 * m["frames"] * repeats,
            rejection_checks=src["rejected_calls_per_pass"] * repeats,
            mean_cycles={
                key: v / (m["frames"] * repeats)
                for key, v in zip(("fp32", "int8", "quantized_float_input"), sums)
            },
        )
    if idx != count:
        raise ValueError("Unexpected trailing data within the published record")
    return dict(
        magic=hex(magic),
        suite_id=hex(tag),
        elf_sha256=src["elf_sha256"],
        swd_sha256=digest(capture),
        prescaler_cfgr=hex(int(words[4])),
        flash_acr=hex(int(words[5])),
        clock=clock,
        cases=results,
    )


GUESTS = ("m4", "m7", "f407-no-dsp", "virt-a7", "zynq-a9", "zynqmp-a53")


def graph_instructions(compiler, elf):
    """Count acceleration instructions in graph functions, not startup or libm."""
    objdump = compiler.with_name(compiler.name.replace("gcc", "objdump"))
    assembly = subprocess.check_output(
        [objdump, "-d", "--no-show-raw-insn", elf], text=True, timeout=60
    )
    symbols = re.split(r"^\s*[0-9a-f]+ <([^>]+)>:\s*$", assembly, flags=re.M)
    counts = {}
    for name, body in zip(symbols[1::2], symbols[2::2]):
        if not name.startswith(("graph_", "ai_model_")):
            continue
        # AArch64 multiply-long mnemonics also have scalar integer forms.
        for op in re.findall(
            r"^\s*[0-9a-f]+:\s+(smlad|vmlal\.s16|vmull\.s8|vpadal\.s16|"
            r"(?:smlal2?|smull2?|sadalp)(?=\s+v\d+\.))\s+",
            body,
            flags=re.M,
        ):
            counts[op] = counts.get(op, 0) + 1
    return counts


def export_guest_packages(case, checkpoints, work, targets):
    from model_converter import convert_checkpoint

    name = case["name"]
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError("Invalid case name")
    checkpoint = checkpoints / name / "checkpoint.pth"
    frames = inputs(case["shape"])
    if (digest(checkpoint) != case["checkpoint_sha256"]
            or hashlib.sha256(frames.tobytes()).hexdigest() != case["input_sha256"]):
        raise ValueError(f"{name}: checkpoints or test inputs do not match the build")

    per_channel = "--depthwise-per-channel" in case["options"]
    if case["options"] != graph_options(per_channel):
        raise ValueError(f"{name}: unsupported graph options")
    # Re-export the original first, even if only the F407 variant was requested.
    packages = {}
    policies = ["auto", "stm32f407-no-dsp"] if "f407-no-dsp" in targets else ["auto"]
    for policy in policies:
        package = work / policy
        convert_checkpoint(
            checkpoint, package, precision="both", runtime_target=policy,
            input_scale=GRAPH_SCALE, input_zero_point=GRAPH_ZERO_POINT,
            depthwise_per_channel=per_channel,
        )
        write_inputs(package, frames)
        model_hash = digest(package / "model.c")
        if policy == "auto" and model_hash != case["model_c_sha256"]:
            raise ValueError(f"{name}: generated C changed since the build")
        packages[policy] = package, model_hash
    return packages


def run_guest(args, target, work, case, packages, flags):
    from arm_targets import compiler_path, run_target as run_arm
    from m_targets import TARGETS, run_target as run_m
    from model_cases import _read_transcript

    package, model_hash = packages["stm32f407-no-dsp" if target == "f407-no-dsp" else "auto"]
    harness = LIB / "tests/qemu/guest_model.c"
    options = dict(vitis=args.vitis, extra_cflags=flags)
    if target in TARGETS:
        cc = args.gcc.resolve()
        guest = run_m(target, work, package, harness, compiler=cc, **options)
    else:
        cc = compiler_path(args.vitis, target)
        guest = run_arm(target, work, package, harness, **options)

    actual = _read_transcript(package, guest["stdout"])
    manifest = json.loads((package / "manifest.json").read_bytes())
    if actual["workspace_bytes"] < manifest["workspace_bytes_lower_bound"]:
        raise ValueError(f"{case['name']}: guest workspace smaller than declared")
    metrics = {mode: compare_scores(case, mode, np.asarray(actual[mode], np.uint32))
               for mode in ("fp32", "int8")}
    return dict(
        cpu=guest["cpu"], compiler=guest["compiler_version"], qemu=guest["qemu_version"],
        elf_sha256=guest["elf_sha256"], model_c_sha256=model_hash,
        elf_audit=guest.get("elf_audit"), workspace=actual["workspace_bytes"],
        instructions=graph_instructions(cc, work / "guest.elf"), metrics=metrics,
    )


def emulate(args):
    src = json.loads(args.cases.read_bytes())
    flags = src["extra_cflags"]
    if flags not in ([], ["-DNN_FAST_ACTIVATIONS=1"]):
        raise ValueError("Unsupported compile flags in the case file")
    cases = [c for c in src["cases"] if c["schema"] == "torch_graph_v1"]
    if not cases or args.out.exists():
        raise ValueError("Require at least one operator graph and a new output file")
    results = {target: {} for target in args.target or GUESTS}
    torch.set_num_threads(1)
    for case in cases:
        with tempfile.TemporaryDirectory(prefix="graph-guests-") as temp:
            work = Path(temp)
            name = case["name"]
            packages = export_guest_packages(case, args.checkpoints, work, results)
            for target, rows in results.items():
                rows[name] = run_guest(args, target, work / target, case, packages, flags)
                print(target, name, rows[name]["instructions"], flush=True)
    dump(args.out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    cmd = actions.add_parser("build")
    cmd.add_argument("--case", action="append", help="Only build this named fixture. Repeat to select several.")
    cmd.add_argument("--fast-activations", action="store_true",
                     help="Use NN_FAST_ACTIVATIONS=1 on the host and the F446.")
    cmd.add_argument("--depthwise-per-channel", action="store_true",
                     help="Use per-channel activation scales for depthwise_x2 and mobile_block.")
    cmd.add_argument(
        "--clock-project",
        type=Path,
        help="Optional f446_rtos Cube project with STM32 HAL for the 168 MHz, 5 wait-state ART profile. Default uses reset HSI.",
    )
    cmd.add_argument(
        "--work", type=Path, required=True, help="New or empty temporary build directory."
    )
    cmd.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New or empty directory for models.elf and models.json.",
    )
    cmd.add_argument(
        "--checkpoints",
        type=Path,
        required=True,
        help="Distinct directory for the shared test inputs and checkpoints.",
    )
    cmd.add_argument(
        "--gcc", type=Path, required=True, help="Path to Cortex-M hard-float arm-none-eabi-gcc."
    )
    cmd.add_argument("--cc", default="gcc", help="Native C compiler for the PC scalar reference.")
    cmd.add_argument(
        "--library",
        type=Path,
        default=LIB,
        help="Canonical ai_baseon_c tree for this side of the comparison.",
    )
    cmd = actions.add_parser("audit")
    cmd.add_argument(
        "--cases", type=Path, required=True, help="models.json for the exact flashed ELF."
    )
    cmd.add_argument(
        "--capture",
        type=Path,
        required=True,
        help="Raw 16 KiB SWD mailbox dump or its declared prefix.",
    )
    cmd.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New file for verified numerical results and DWT cycle counts.",
    )
    cmd = actions.add_parser("emulate", help="Replay the graph cases on Vitis QEMU without a board")
    cmd.add_argument("--cases", type=Path, required=True, help="models.json from the build action")
    cmd.add_argument("--checkpoints", type=Path, required=True, help="Matching checkpoints directory")
    cmd.add_argument("--gcc", type=Path, required=True, help="Cortex-M arm-none-eabi-gcc path")
    cmd.add_argument("--vitis", type=Path, required=True, help="Vitis installation directory")
    cmd.add_argument("--target", action="append", choices=GUESTS, help="Repeat to select guests")
    cmd.add_argument("--out", type=Path, required=True, help="New file for emulation results")
    options = parser.parse_args()
    {"build": build, "audit": audit, "emulate": emulate}[options.action](options)
