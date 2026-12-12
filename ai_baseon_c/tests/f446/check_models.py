"""Build fixed-seed PyTorch fixtures and audit the physical F446RE's SWD record.

From the repository root, run the build action once for each converter version.
Use separate empty build/output directories and the same checkpoint directory.
Flash models.elf, reset the board and wait for DONE (0x444f4e45) at 0x20000004.
Read 16 KiB starting at 0x20000000. The audit action checks that record against
the matching models.json and independent float/quantized references.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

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


def fixtures():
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
            oracle = lambda model, x: model.integer_reference(torch.from_numpy(x)[None]).numpy()[0]
        else:
            oracle = reference
        yield name, shape, None, None, net.eval(), oracle, [
            "--input-scale",
            "0.015625",
            "--input-zero-point",
            "128",
        ]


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
        (frames.astype(np.float32) - 128) * np.float32(1 / 64)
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
        selected = [f for f in fixtures() if not args.case or f[0] in args.case]
        missing = set(args.case or ()) - {f[0] for f in selected}
        if missing:
            raise ValueError(f"Unknown test cases: {sorted(missing)}")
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


def audit(args):
    src = json.loads(args.cases.read_bytes())
    elf = args.cases.parent / "models.elf"
    if not elf.is_file() or digest(elf) != src["elf_sha256"]:
        raise ValueError("Keep models.json beside its matching models.elf before auditing")
    raw = args.capture.read_bytes()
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
        metrics = {}
        for i, mode in enumerate(("fp32", "int8")):
            native = np.array(m["reference_words"][mode], np.uint32)
            actual = logits[:, i].view(np.float32)
            oracle = np.asarray(m["oracle"][mode], np.float32)
            for expected in [native.view(np.float32), oracle]:
                if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                    raise ValueError(f"{m['name']}/{mode}: nonfinite board or reference scores")
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5, equal_nan=False)
                np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
            np.testing.assert_array_equal(logits[0, i], logits[-1, i])
            metrics[mode] = dict(
                scores=int(native.size),
                host_exact=int((native == logits[:, i]).sum()),
                max_abs_host=float(np.max(np.abs(actual - native.view(np.float32)))),
                max_abs_oracle=float(np.max(np.abs(actual - oracle))),
                matching_predictions=m["frames"],
            )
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
    dump(
        args.out,
        dict(
            magic=hex(magic),
            suite_id=hex(tag),
            elf_sha256=src["elf_sha256"],
            swd_sha256=digest(args.capture),
            prescaler_cfgr=hex(int(words[4])),
            flash_acr=hex(int(words[5])),
            clock=clock,
            cases=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    cmd = actions.add_parser("build")
    cmd.add_argument("--case", action="append", help="Only build this named fixture. Repeat to select several.")
    cmd.add_argument("--fast-activations", action="store_true",
                     help="Use NN_FAST_ACTIVATIONS=1 on the host and the F446.")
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
    options = parser.parse_args()
    (build if options.action == "build" else audit)(options)
