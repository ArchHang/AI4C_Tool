"""Release acceptance for the Windows portable Model Studio package (CPU PyTorch and gcc on test host)."""

import argparse
import ctypes
from ctypes import wintypes
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

LIBRARY = Path(__file__).resolve().parents[2]
TESTS = LIBRARY / "tests"
sys.path[:0] = [str(TESTS / "fixtures"), str(TESTS / "python"), str(LIBRARY / "tools")]
from ai4c_version import VERSION


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_environment(work):
    system = Path(os.environ["SystemRoot"])
    keys = ("SystemRoot", "WINDIR", "COMSPEC", "SYSTEMDRIVE", "PROCESSOR_ARCHITECTURE",
            "NUMBER_OF_PROCESSORS", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA")
    env = {name: os.environ[name] for name in keys if name in os.environ}
    env["PATH"] = os.pathsep.join(map(str, (system / "System32", system)))
    env["USERNAME"] = "studio-test"  # Standard Windows login variable used by PyTorch's cache.
    for key in ("TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
        directory = work / ("temp" if key in ("TEMP", "TMP") else key.lower())
        directory.mkdir(exist_ok=True)
        env[key] = str(directory)
    return env


def window_for(executable, expected_title):
    """Match a visible main window to our unique copy, including a one-file bootloader child."""
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    for fn in (user32.IsWindowVisible, user32.GetWindowTextLengthW):
        fn.argtypes = (wintypes.HWND,)
    user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    matches = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        title = ctypes.create_unicode_buffer(user32.GetWindowTextLengthW(hwnd) + 1)
        if user32.IsWindowVisible(hwnd) and user32.GetWindowTextW(hwnd, title, len(title)):
            if title.value == expected_title:
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                process = kernel32.OpenProcess(0x1000, False, pid.value)
                if process:
                    try:
                        size = wintypes.DWORD(32768)
                        path = ctypes.create_unicode_buffer(size.value)
                        if (kernel32.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size))
                                and Path(path.value) == executable):
                            matches.append((hwnd, title.value))
                    finally:
                        kernel32.CloseHandle(process)
        return True

    user32.EnumWindows(visit, 0)
    return next(iter(matches), None)


def verify_window(executable, cwd, env, *, measure=False, english=False):
    if measure:
        import psutil
    started = time.perf_counter()
    command = [str(executable)]
    expected = "Model Studio · 模型分析与 C 部署"
    if english:
        expected = "Model Studio · Model analysis and C deployment"
        command.extend(("--language", "en"))
    expected += "   " + VERSION
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and process.poll() is None:
            match = window_for(executable, expected)
            if match:
                hwnd, title = match
                if measure:
                    visible_seconds = time.perf_counter() - started
                    time.sleep(2)
                    parent = psutil.Process(process.pid)
                    processes = [parent, *parent.children(recursive=True)]
                    memory = [p.memory_info() for p in processes]
                    files = [p for p in Path(env["TEMP"]).rglob("*") if p.is_file()]
                    reading = {
                        "visible_seconds": visible_seconds,
                        "working_set_bytes": sum(m.rss for m in memory),
                        "private_bytes": sum(m.private for m in memory),
                        "extracted_bytes": sum(p.stat().st_size for p in files),
                        "extracted_files": len(files),
                    }
                ctypes.windll.user32.PostMessageW(wintypes.HWND(hwnd), 0x0010, 0, 0)
                if process.wait(timeout=45) != 0:
                    raise RuntimeError("Studio returned an error while closing its window")
                return reading if measure else title
            time.sleep(.05)
        raise RuntimeError(f"Studio window did not appear (exit code {process.poll()})")
    finally:
        if process.poll() is None:
            subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"], check=False,
                           capture_output=True)
            process.wait(timeout=30)


def measure_exports(executable, checkpoint, directory, runs):
    """Time a complete one-file invocation with a fresh profile and both output precisions."""
    durations, source_hashes = [], set()
    for _ in range(runs):
        with tempfile.TemporaryDirectory(dir=directory) as name:
            work = Path(name)
            out = work / "model"
            command = [str(executable), "--convert", str(checkpoint), "--output-dir", str(out),
                       "--precision", "both", "--runtime-target", "portable"]
            env = clean_environment(work)
            started = time.perf_counter()
            subprocess.run(command, cwd=work, env=env, capture_output=True, check=True, timeout=300)
            durations.append(time.perf_counter() - started)
            source_hashes.add(file_digest(out / "model.c"))
    if len(source_hashes) != 1:
        raise AssertionError("Repeated exports of the same model produced different C source")
    return {"durations_seconds": durations, "source_sha256": source_hashes.pop(),
            "graph_sha256": file_digest(checkpoint)}


def graph_int8_reference(model, x):
    import numpy as np
    from test_model_general_graph import _affine, _q

    # 1x1 convolution shares one input scale across all pixels; weights have one scale per channel.
    weight, bias = (p.detach().numpy() for p in model[0].parameters())
    qx, sx = _q(x.ravel())
    qw, sw = _q(weight.reshape(2, 1), axis=1)
    accum = (qw * qx[None, :]).astype(np.float32)
    activations = np.maximum(accum * sw * sx + bias[:, None], 0).ravel()
    weight, bias = (p.detach().numpy() for p in model[3].parameters())
    return _affine(activations, weight, bias)


def check_bundle(directory, kind, checkpoint, graph_model):
    import numpy as np
    import torch
    from model_studio.analysis import load_session
    from model_studio.validation import build_model
    from test_model_converter import cnn_reference, oracle_parameters
    from test_model_studio_system import BundledExportedModel
    import verify_models as recurrent_oracle

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    runtime = manifest["bundled_runtime"]
    if manifest["precision"] != "both" or runtime["target"] != "portable":
        raise AssertionError("Expected a portable dual-precision export")
    for name, identities in runtime["hashes"].items():
        if file_digest(directory / "runtime" / name) != identities["exported_sha256"]:
            raise AssertionError(f"Runtime checksum mismatch for {name}")
        if file_digest(LIBRARY / identities["canonical"]) != identities["canonical_sha256"]:
            raise AssertionError(f"Packaged runtime differs from the checkout for {name}")
    expected = [kind + ".c", "platform.c"] if kind != "graph" else []
    if runtime["sources"] != expected:
        raise AssertionError(f"Runtime sources incomplete for {kind}")
    session = load_session(checkpoint, allow_inventory=False)
    model = graph_model if kind == "graph" else build_model(session)
    shape = {"cnn": (1, 64), "rnn": (7, 3), "lstm": (7, 3), "graph": (1, 4, 4)}[kind]
    rng = np.random.default_rng(418)
    vectors = [np.zeros(shape, np.uint8), np.full(shape, 255, np.uint8)]
    vectors += [rng.integers(0, 256, shape, dtype=np.uint8) for _ in range(10)]
    params = oracle_parameters(session.spec) if kind in ("rnn", "lstm") else None
    max_fp32 = max_int8 = 0.
    with closing(BundledExportedModel(directory, session.spec, manifest)) as native, torch.no_grad():
        for codes in vectors:
            x = codes.astype(np.float32) * np.float32(1 / 255)
            fp32_reference = model(torch.from_numpy(x[None])).numpy().ravel()
            if kind == "graph":
                int8_reference = graph_int8_reference(model, x)
            elif kind == "cnn":
                int8_reference = cnn_reference(session.spec, codes)
            else:
                steps, scales, zeros, _ = getattr(recurrent_oracle, kind + "_int8_ref")(codes, params)
                int8_reference = recurrent_oracle.linear_int8_ref(steps[-1], scales[-1], zeros[-1], params)
            fp32 = native.run(x, "run_fp32")
            int8 = native.run(codes, "run_int8")
            np.testing.assert_allclose(fp32, fp32_reference, atol=2e-6, rtol=2e-6, equal_nan=False)
            np.testing.assert_allclose(int8, int8_reference, atol=2e-7, rtol=2e-6, equal_nan=False)
            max_fp32 = max(max_fp32, float(np.max(np.abs(fp32 - fp32_reference))))
            max_int8 = max(max_int8, float(np.max(np.abs(int8 - int8_reference))))
    return {"frames": len(vectors), "runtime_files": len(runtime["hashes"]),
            "max_fp32_pytorch_error": max_fp32, "max_int8_numpy_error": max_int8}


def check_portable_gate(convert: list[str], project: Path, cwd: Path,
                        env: dict[str, str]) -> dict[str, int | str]:
    """Check a static INT8 export against the checkout, including the C templates."""
    import numpy as np
    import torch
    from torch import nn

    from model_converter import convert_checkpoint, save_graph_checkpoint
    from model_studio.analysis import load_session
    from test_model_converter import ExportedModel
    from test_model_studio_system import BundledExportedModel

    class ChannelGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Conv2d(3, 8, 1)
            self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(8, 8, 1), nn.Hardsigmoid())
            self.head = nn.Sequential(nn.Conv2d(8, 4, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            features = self.features(inputs)
            return self.head(features * self.gate(features))

    # Each channel has a partial final block. Keep calibration and test frames separate.
    samples = np.random.default_rng(418).random((12, 3, 7, 7), dtype=np.float32)
    checkpoint = project / "gate.pth"
    calibration = project / "gate.npy"
    np.save(calibration, samples[:4])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(797)
        save_graph_checkpoint(ChannelGate().eval(), torch.from_numpy(samples[:1]), checkpoint)

    reference = project / "gate-source"
    packaged = project / "gate-exe"
    expected = convert_checkpoint(checkpoint, reference, precision="int8", runtime_target="portable",
                                  bundle_runtime=True, activation_policy="static", q28=True,
                                  calibration_data=calibration)
    command = [*convert, str(checkpoint), "--output-dir", str(packaged), "--precision", "int8",
               "--runtime-target", "portable", "--bundle-runtime", "--activation-policy", "static",
               "--integer-rescale", "--calibration-data", str(calibration)]
    subprocess.run(command, cwd=cwd, env=env, check=True, timeout=180)
    actual = json.loads((packaged / "manifest.json").read_text(encoding="utf-8"))
    gates = actual["channel_gates"]["broadcast_input"]
    if len(gates) != 1 or gates != expected["channel_gates"]["broadcast_input"]:
        raise AssertionError("Portable channel gate selection differs from the checkout")
    for name in ("model.c", "model.h"):
        if file_digest(packaged / name) != file_digest(reference / name):
            raise AssertionError(f"Packaged static INT8 {name} differs from the checkout")

    spec = load_session(checkpoint, allow_inventory=False).spec
    with (
        closing(BundledExportedModel(packaged, spec, actual)) as native,
        closing(ExportedModel(reference, spec, "int8", ("-DNN_GRAPH_SPECIALIZE=0",))) as baseline,
    ):
        for frame in samples[4:]:
            scores = native.run(frame, "run_quantized")
            if not np.isfinite(scores).all():
                raise AssertionError("Non-finite portable INT8 output")
            np.testing.assert_array_equal(scores, baseline.run(frame, "run_quantized"))
    return {"frames": len(samples[4:]), "gates": len(gates), "model_sha256": file_digest(packaged / "model.c")}


def check_rejected_exports(convert, checkpoint, destination, cwd, env):
    """Run the packaged CLI against a known-good export and verify recovery on disk."""
    import torch

    def inventory():
        return {p.relative_to(destination): file_digest(p)
                for p in destination.rglob("*") if p.is_file()}

    def run(source, target, *options):
        return subprocess.run([*convert, source, "--output-dir", target, "--precision", "both",
                               "--runtime-target", "portable", *options], cwd=cwd, env=env,
                              capture_output=True, timeout=180)

    with tempfile.TemporaryDirectory(dir=cwd) as name:
        inputs = Path(name)
        corrupt = inputs / "truncated.pth"
        corrupt.write_bytes(checkpoint.read_bytes()[:32])
        cases = [("missing_checkpoint", inputs / "missing.pth", [], b"not found"),
                 ("truncated_checkpoint", corrupt, [], b"Safe checkpoint loading failed"),
                 ("nonfinite_input_scale", checkpoint, ["--input-scale", "nan"], b"finite")]
        for case, message in (("unsupported_operator", b"Unsupported graph operator"),
                              ("inconsistent_shape", b"differs from inferred"),
                              ("nonfinite_weight", b"NaN/Inf")):
            bad = torch.load(checkpoint, map_location="cpu", weights_only=True)
            nodes = bad["metadata"]["nodes"]
            if case == "unsupported_operator":
                next(node for node in nodes if node["op"] == "relu")["op"] = "unknown_operator"
            elif case == "inconsistent_shape":
                nodes[-1]["shape"][-1] += 1
            else:
                next(iter(bad["state_dict"].values())).view(-1)[0] = float("nan")
            source = inputs / (case + ".pth")
            torch.save(bad, source)
            cases.append((case, source, [], message))

        note = destination / "local-notes.txt"
        note.write_bytes(b"Caller-owned integration notes.\n")
        before = inventory()
        for case, source, options, message in cases:
            rejected = run(source, destination, *options)
            if rejected.returncode != 2 or message not in rejected.stderr or inventory() != before:
                raise AssertionError(f"{case}: exit={rejected.returncode}, stderr={rejected.stderr[-1500:]!r}")
        # Validation of the quantization policy happens after the staging directory is opened.
        fresh = inputs / "new-package"
        rejected = run(checkpoint, fresh, "--input-scale", "nan")
        if rejected.returncode != 2 or fresh.exists() or list(inputs.glob(".studio-export-*")):
            raise AssertionError("A failed first export left a partial package or staging directory")
        recovered = run(checkpoint, destination)
        if (recovered.returncode or inventory() != before
                or list(destination.parent.glob(".studio-export-*"))):
            raise AssertionError(f"The valid package did not recover: {recovered.stderr[-1500:]!r}")
        return {"invalid_inputs": [case[0] for case in cases],
                "fresh_export_clean": True, "retry_byte_identical": True}


def run_check(prepare, convert, directory, cwd, env, frozen=True):
    """Only the synthetic training project is visible to the child processes."""
    import numpy as np
    import torch
    from generate_example_models import generate_examples
    from studio_packaged_factory import network

    project = directory / "training project"
    project.mkdir()
    shutil.copy2(TESTS / "fixtures" / "studio_packaged_factory.py", project)
    generate_examples(project / "examples")
    torch.manual_seed(797)
    torch.set_num_threads(1)
    model = network().eval()
    weights = project / "weights.pth"
    torch.save(model.state_dict(), weights)
    np.savez(project / "calibration.npz", inputs=np.random.default_rng(419).integers(
        0, 256, size=(24, 21), dtype=np.uint8))
    staged = project / "worker.pth"
    log = project / "worker.log"
    commands = [
        [*prepare, str(weights), "--project-dir", str(project), "--factory", "studio_packaged_factory:studio_check",
         "--input-shape", "1", "1", "4", "4", "--output", str(staged)],
        [*convert, str(staged), "--output-dir", str(project / "cli"), "--precision", "both",
         "--runtime-target", "portable"],
    ]
    for cmd in commands:
        execution = subprocess.run(cmd, cwd=cwd, env={**env, "_AI4C_FACTORY_LOG": str(log)},
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   timeout=400)
        if execution.returncode:
            detail = [execution.stdout.decode("utf-8", errors="replace")[-6000:]]
            for name in (log, project / "failure.log"):
                if name.exists():
                    detail.append(name.read_text(encoding="utf-8", errors="replace")[-6000:])
            raise RuntimeError("Studio worker failed: " + "\n".join(detail))
    result = json.loads((project / "workbench.json").read_text(encoding="utf-8"))
    inspected = subprocess.run([*convert, str(staged), "--plan", "--precision", "both",
                                "--runtime-target", "portable"], cwd=cwd, env=env,
                               capture_output=True, check=True, timeout=180)
    plan = json.loads(inspected.stdout)
    exported = json.loads((project / "cli/manifest.json").read_text(encoding="utf-8"))
    if (plan["format"] != "ai4c_plan_v1" or not plan["ok"] or not plan["fits_budget"]
            or plan["checkpoint_sha256"] != exported["checkpoint_sha256"]
            or plan["budget"]["parameter_bytes"] != exported["parameter_bytes"]
            or plan["memory"]["workspace_members"] != exported["workspace_members"]):
        raise AssertionError("The packaged CLI plan differs from the deployed graph")
    result["plan_matches_export"] = True
    # Check both the exit status and the actual redirected message of a windowed executable.
    missing = project / "invalid.pth"
    failure_report = project / "compatibility.json"
    rejected = subprocess.run([*prepare, str(weights), "--project-dir", str(project),
                               "--factory", "studio_packaged_factory:missing", "--input-shape", "1", "1", "4", "4",
                               "--compatibility-report", str(failure_report),
                               "--output", str(missing)], cwd=cwd, env=env, capture_output=True, timeout=180)
    if rejected.returncode != 2 or b"Could not construct" not in rejected.stderr or missing.exists():
        raise AssertionError(f"Invalid factory was not cleanly rejected: {rejected!r}")
    result["invalid_factory_rejected"] = True
    failure = json.loads(failure_report.read_text(encoding="utf-8"))
    result["failed_import_checks"] = [row["status"] for row in failure["checks"]]
    if (result["inventory_tensors"] != 4 or result["import_checks"] != ["passed"] * 5 or
            result["failed_import_checks"] != ["passed", "passed", "failed", "not_run", "not_run"]):
        raise AssertionError("Incorrect packed inventory or import checks")
    pruning = result["distillation"]
    if (result["frozen"] != frozen or (frozen and (not result["imports_from_bundle"] or result["torch_cuda_build"]))
            or not result["torch_dynamo_loaded"] or pruning["epochs"] < 1
            or pruning["weights_after"] >= pruning["weights_before"]):
        raise AssertionError(f"Training or package isolation check failed: {result}")
    bundles = {}
    for name in ("graph", "cli", "cnn", "rnn", "lstm", "candidate"):
        kind = {"cli": "graph", "candidate": "rnn"}.get(name, name)
        if kind == "graph" or name == "candidate":
            path = staged if name == "cli" else project / (name + ".pth")
        else:
            path = project / "examples" / (name + ".pth")
        bundles[name] = check_bundle(project / name, kind, path, model)
    bundles["portable_gate"] = check_portable_gate(convert, project, cwd, env)
    recovery = check_rejected_exports(convert, staged, project / "cli", cwd, env)
    return {**result, "bundles": bundles, "conversion_recovery": recovery}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--work-parent", type=Path, help="Existing scratch directory outside the library checkout")
    parser.add_argument("--report", type=Path, help="Optional JSON result; the synthetic models are removed")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--startup-runs", type=int, metavar="N",
                        help="Measure N empty-window launches (test host needs psutil)")
    timing.add_argument("--export-runs", type=int, metavar="N",
                        help="Measure N fresh-process portable FP32 + INT8 exports of the specified checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Model input for --export-runs")
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    if any(n is not None and n < 1 for n in (args.startup_runs, args.export_runs)):
        parser.error("Run counts must be positive")
    if bool(args.export_runs) != bool(args.checkpoint):
        parser.error("--export-runs and --checkpoint must be used together")
    if os.name != "nt":
        parser.error("This executable check needs Windows")
    if not (args.startup_runs or args.export_runs or shutil.which("gcc")):
        parser.error("Model acceptance needs a host gcc on PATH")
    with tempfile.TemporaryDirectory(prefix="studio-accept-", dir=args.work_parent) as name:
        directory = Path(name).resolve()
        if directory.is_relative_to(LIBRARY):
            parser.error("Use a scratch directory outside the library checkout")
        deploy = directory / "便携 Studio"
        deploy.mkdir()
        copy = Path(shutil.copy2(executable, deploy))
        support = executable.parent / "_internal"
        if support.is_dir():
            shutil.copytree(support, deploy / "_internal")
        cwd = directory / "empty-cwd"
        cwd.mkdir()
        if args.startup_runs:
            readings = []
            for _ in range(args.startup_runs):
                with tempfile.TemporaryDirectory(dir=directory) as profile:
                    readings.append(verify_window(copy, cwd, clean_environment(Path(profile)), measure=True))
            result = {"startup": readings, "executable_bytes": copy.stat().st_size}
        elif args.export_runs:
            result = {"export": measure_exports(copy, args.checkpoint.resolve(strict=True), directory, args.export_runs)}
        else:
            env = clean_environment(directory)
            title = verify_window(copy, cwd, env)
            result = run_check([str(copy), "--prepare-graph"], [str(copy), "--convert"], directory, cwd, env)
            result["window_title"] = title
            result["english_window_title"] = verify_window(copy, cwd, env, english=True)
            for name in ("image", "sensor"):
                demo = directory / name
                subprocess.run([str(copy), "--convert", "--demo", name, "--output-dir", str(demo)],
                               cwd=cwd, env=env, timeout=180, check=True)
                info = json.loads((demo / "demo.json").read_text(encoding="utf-8"))
                if info["version"] != VERSION or info["status"] != "preview" or info["acceptance"]["host"] != "not_run":
                    raise AssertionError("Without GCC the demo must remain a preview")
                result[name + "_without_gcc"] = info["status"]
        result["executable_sha256"] = file_digest(copy)
    data = json.dumps(result, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
