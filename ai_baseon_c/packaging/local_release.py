"""Assemble a local candidate from the public source tree and a tested Studio.

There is deliberately no network, publishing or signing step here. Build the
EXE with the snapshot's spec. The packager runs the executable in a fresh
directory and checks its demo report before writing the local candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai_baseon_c" / "tools"))
from ai4c_version import VERSION


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, encoding="utf-8"
    ).strip("\n")


def snapshot() -> dict[str, str]:
    """Hash public paths, including new sources in an uncommitted checkout."""
    names = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    files = {}
    for name in sorted(set(names.rstrip("\0").split("\0"))):
        path = ROOT / name
        if not path.exists():
            continue
        if (not path.is_file() or path.is_symlink()
                or not path.resolve().is_relative_to(ROOT)
                or path.suffix.lower() in {".pt", ".pth", ".exe", ".dll", ".env", ".key",
                                           ".pem", ".bin", ".onnx", ".npy"}
                or (path.suffix == ".npz" and not name.startswith(
                    "ai_baseon_c/tests/fixtures/recurrent/"))):
            raise ValueError(f"Review unexpected source path: {name}")
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def _examples(app: Path, work: Path) -> dict:
    """Record actual host execution or an explicitly unverified preview."""
    checks = {}
    for name in ("image", "sensor"):
        destination = work / name
        subprocess.run([str(app), "--convert", "--demo", name, "--output-dir", str(destination)],
                       cwd=work, check=True, timeout=180, stdout=subprocess.DEVNULL)
        report = json.loads((destination / "demo.json").read_text(encoding="utf-8"))
        mode = "host_verified" if shutil.which("gcc") else "preview"
        if report["version"] != VERSION or report["demo"] != name or report["status"] != mode:
            raise ValueError("The EXE did not export the expected candidate")
        checks[name] = {"status": mode, "acceptance": report["acceptance"]}
    return checks


def _windows_check(report: Path, digest: str) -> dict:
    """Only copy portable metrics from a successful acceptance run for this binary."""
    result = json.loads(report.read_text(encoding="utf-8"))
    if (result["executable_sha256"] != digest or not result["frozen"]
            or not result["imports_from_bundle"] or result["torch_cuda_build"]
            or any(result[key] != "preview" for key in ("image_without_gcc", "sensor_without_gcc"))):
        raise ValueError("Windows acceptance report does not match the candidate")
    return {k: result[k] for k in ("window_title", "english_window_title", "image_without_gcc",
                                    "sensor_without_gcc", "bundles", "invalid_factory_rejected",
                                    "conversion_recovery")}


def _onnx_check(report: Path, digest: str) -> dict:
    """Bind the independent ONNX checks to this candidate."""
    data = json.loads(report.read_text(encoding="utf-8"))
    limits = {"int8": 0.08, "fp32": 2e-5}
    fixtures = ("cnn", "dense", "signal", "subpixel", "crd", "vector")
    expected = {(name, mode) for name in fixtures for mode in limits}
    results = data["results"]
    if (data["exe_sha256"] != digest or len(results) != len(expected)
            or {(row["model"], row["precision"]) for row in results} != expected
            or any(row["samples"] != 17 or not 0 <= row["max_abs"] <= limits[row["precision"]]
                   for row in results)):
        raise ValueError("ONNX tests missing or for a different executable")
    extra = data["torch_export"]
    if (not data["workflows"]["relocated_c_byte_identical"] or extra["samples"] != 29
            or len(data["workflows"]["comparison"]) != 4 or len(data["source_rejections"]) != 7
            or any(not 0 <= extra["max_abs"][mode] <= limit for mode, limit in
                   (("fp32", 2e-5), ("int8", 0.03), ("int16", 0.001)))):
        raise ValueError("Missing project or PyTorch ONNX verification")
    return data


def assemble(executable: Path, output: Path, *, windows_check: Path | None = None,
             suite_check: Path | None = None, onnx_check: Path | None = None) -> Path:
    """Check a real EXE export, then atomically publish a new local folder."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = snapshot()
    prefix = f"AI4C-Tool-{VERSION}"
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        temp = Path(work)
        stage = temp / "package"
        stage.mkdir()
        app = stage / "AI4C-Model-Studio.exe"
        shutil.copyfile(executable, app)
        digest = _digest(app)
        checks = _examples(app, temp)
        if windows_check:
            checks["windows_isolated_profile"] = _windows_check(windows_check, digest)
        if onnx_check:
            checks["onnx_runtime"] = _onnx_check(onnx_check, digest)
        if suite_check:
            suite = json.loads(suite_check.read_text(encoding="utf-8"))
            suite = suite.get("python_tests", suite)
            if (not suite["passed"] or not suite["tests"] or suite["failures"]
                    or suite["errors"] or suite["skipped"]):
                raise ValueError("Unsuccessful regression suite")
            checks["source_suite"] = {k: suite[k] for k in (
                "tests", "failures", "errors", "skipped", "gui_controller_tests_requested")}
        archive = stage / f"{prefix}-source.zip"
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as bundle:
            for name, expected in files.items():
                data = (ROOT / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Source changed during assembly: {name}")
                bundle.writestr(zipfile.ZipInfo(prefix + "/" + name), data,
                                compress_type=zipfile.ZIP_DEFLATED)
        for name in ("LICENSE", "NOTICE.md", "CHANGELOG.md"):
            shutil.copyfile(ROOT / name, stage / name)
        shutil.copyfile(Path(__file__).with_name("start.html"), stage / "START_HERE.html")
        record = {
            "version": VERSION, "channel": "local-candidate",
            "public_release": False, "license_review": "pending",
            "base_commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
            "source_sha256": _digest(archive),
            "exe_sha256": digest, "files": files, "checks": checks,
            "exe_bytes": app.stat().st_size, "source_zip_bytes": archive.stat().st_size,
        }
        (stage / "RELEASE.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        checksums = "".join(f"{_digest(p)}  {p.name}\n" for p in sorted(stage.iterdir()))
        (stage / "SHA256SUMS.txt").write_text(checksums, encoding="ascii")
        stage.rename(output)
    return output


def main() -> int:
    """Create a never-overwritten, untagged local release candidate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--windows-check", type=Path, help="JSON from verify_windows_exe.py --report")
    parser.add_argument("--suite-check", type=Path, help="JSON from the portable Python test suite")
    parser.add_argument("--onnx-check", type=Path, help="JSON from verify_onnx.py --exe --report")
    args = parser.parse_args()
    print(assemble(args.exe, args.output, windows_check=args.windows_check,
                   suite_check=args.suite_check, onnx_check=args.onnx_check))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
