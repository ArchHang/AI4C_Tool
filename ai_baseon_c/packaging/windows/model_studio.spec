# -*- mode: python ; coding: utf-8 -*-
"""Build from an isolated Win64 environment with the official CPU-only torch wheel."""
import importlib.metadata as metadata
import hashlib
import os
import platform
from pathlib import Path
import runpy
import sys
import zipfile
import zstandard

if sys.platform != "win32" or platform.machine().upper() not in {"AMD64", "X86_64"} or sys.maxsize <= 2**32:
    raise SystemExit("Build the Windows x64 executable with a native 64-bit Windows Python.")
windows = Path(os.environ["SystemRoot"]).resolve(strict=True)
system32 = windows / "System32"
python = Path(sys.base_prefix).resolve(strict=True)
environment = Path(sys.prefix).resolve(strict=True)
extra_paths = []
if os.environ.get("AI4C_ONNX_PACKAGES"):
    optional = Path(os.environ["AI4C_ONNX_PACKAGES"]).resolve(strict=True)
    extra_paths.append(optional)
    sys.path.append(str(optional))
# Windows hooks and dependency scanners consult PATH. IDEs and other installed
# programs often prepend unrelated copies of Microsoft's CRT and UCRT there.
os.environ["PATH"] = os.pathsep.join(map(str, (environment / "Scripts", python, python / "DLLs", system32, windows)))
import torch
torch_startup_modules = frozenset(sys.modules)

if torch.version.cuda is not None:
    raise SystemExit("Install the CPU-only PyTorch wheel in a separate packaging environment.")

spec_dir = Path(SPECPATH)
library = spec_dir.parents[1]
tools_dir = library / "tools"
source_tree = Path("source/ai_baseon_c")
datas = []


def add_file(path, destination):
    if not path.is_file():
        raise FileNotFoundError(path)
    datas.append((str(path), str(destination)))


# A second interpreter chosen by the user must see the project, but must load
# its own torch, numpy and extension modules. Keep its script tree isolated.
for name in ("model_studio_gui.py", "prepare_graph.py", "library_sources.py", "arm_profiles.py",
             "ai4c_version.py"):
    add_file(tools_dir / name, source_tree / "tools")
studio_modules = (
    "__init__", "advanced_pruning", "analysis", "bindings", "calibration_data", "check_view", "compatibility",
    "compression", "distillation", "english", "factories", "gui", "head_projection", "help_ui", "i18n", "inspection", "joint",
    "preparation", "presentation", "review", "workflow",
    "reconstruction_pruning", "scheduling", "services", "tables", "validation",
)
for name in studio_modules:
    add_file(tools_dir / "model_studio" / (name + ".py"), source_tree / "tools/model_studio")
for path in sorted((tools_dir / "model_converter").glob("*.py")):
    add_file(path, source_tree / "tools/model_converter")
# C templates are runtime data for both the frozen and external-interpreter paths.
for path in sorted((tools_dir / "model_converter").iterdir()):
    if not path.is_file() or not (path.suffix == ".h" or path.name.endswith(".c.in")
                                  or path.name == "vision_recipes.json"):
        continue
    add_file(path, "model_converter")
    add_file(path, source_tree / "tools/model_converter")
for directory in ("include", "src"):
    for path in sorted((library / directory).rglob("*")):
        if path.suffix in (".c", ".h"):
            add_file(path, source_tree / path.relative_to(library).parent)

for name in ("LICENSE", "NOTICE.md"):
    add_file(library.parent / name, "licenses/AI4C")
# Both the packaged converter and an external interpreter use this source tree.
add_file(library.parent / "LICENSE", source_tree.parent)
# The official Windows Python license also contains the Tcl and Tk notices.
add_file(Path(sys.base_prefix) / "LICENSE.txt", "licenses/Python")
for name in ("tcl8.6", "tk8.6"):
    terms = Path(sys.base_prefix) / "tcl" / name / "license.terms"
    if terms.is_file():
        add_file(terms, "licenses/" + name)

# Include the license texts from wheels (including bundled native components)
# under stable paths. PyInstaller supplies the native bootloader.
for name in ("torch", "numpy", "sympy", "mpmath", "networkx", "jinja2", "markupsafe",
             "filelock", "typing_extensions", "fsspec", "setuptools", "pyinstaller", "zstandard",
             "onnx", "protobuf", "ml_dtypes", "safetensors"):
    distribution = metadata.distribution(name)
    for entry in distribution.files or ():
        if any(component.lower().startswith(("license", "licence", "copying", "notice"))
               for component in entry.parts):
            add_file(Path(distribution.locate_file(entry)), Path("licenses") / name / entry.parent)

crt_names = ("msvcp140.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll")
crt = [(str((system32 / name).resolve(strict=True)), ".") for name in crt_names]
a = Analysis(
    [str(tools_dir / "model_studio_gui.py")],
    pathex=[str(tools_dir), *map(str, extra_paths)], binaries=crt, datas=datas,
    hiddenimports=["safetensors.torch", "onnx", "google._upb._message", "ml_dtypes._ml_dtypes_ext",
                   "onnx.onnx_cpp2py_export"], hookspath=[],
    runtime_hooks=[str(spec_dir / "windowed_streams.py"), str(spec_dir / "cpu_kernel.py")],
    excludes=["IPython", "matplotlib", "pytest", "scipy", "torchaudio", "torchvision", "zstandard.backend_cffi",
              "onnxruntime", "onnx.backend", "onnx.reference", "onnx.test"],
    noarchive=False,
)
# Deployment targets Windows 10/11, both of which supply the UCRT and API sets.
# Fail early if a hook found another application's DLL outside the build inputs.
checked_binaries = []
for name, location, kind in a.binaries:
    leaf = Path(name).name.lower()
    if Path(name).as_posix().lower() == "torch/bin/protoc.exe":
        continue  # The protobuf compiler belongs to the PyTorch build toolchain.
    if leaf in ("ucrtbase.dll", "ucrtbased.dll") or leaf.startswith(("api-ms-win-", "ext-ms-win-")):
        continue
    source = Path(location).resolve(strict=True)
    # Wheel-private renamed libraries (e.g. numpy.libs/msvcp140-<hash>.dll)
    # must stay paired with the wheel that imports them by that exact name.
    if (Path(name).parent == Path(".") and leaf.startswith(("msvcp14", "vcruntime14", "concrt14", "vcomp14"))
            and leaf.endswith(".dll")):
        source = (system32 / leaf).resolve(strict=True)
    if not any(source.is_relative_to(root) for root in (environment, python, system32, *extra_paths)):
        raise ValueError(f"Unexpected native dependency outside Python/Windows: {name} -> {source}")
    if Path(name).as_posix().lower() == "torch/lib/torch_cpu.dll":
        # Analysis has already collected this DLL's own native dependencies.
        # Defer its 300 MB expansion until first use and verify the wheel bytes.
        packed = Path(workpath) / "torch_cpu.dll.zst"
        signature = packed.with_suffix(".sha256")
        digest = hashlib.sha256()
        with source.open("rb") as raw, packed.open("wb") as output:
            # Spend extra time once at build time. Runtime still verifies the
            # original wheel bytes and decodes in bounded streaming chunks.
            encoder = zstandard.ZstdCompressor(level=21, write_checksum=True)
            with encoder.stream_writer(output, size=source.stat().st_size) as writer:
                while block := raw.read(1024 * 1024):
                    writer.write(block)
                    digest.update(block)
        signature.write_text(digest.hexdigest(), encoding="ascii")
        for item in (packed, signature):
            a.datas.append((str(Path(name).parent / item.name), str(item), "DATA"))
        continue
    checked_binaries.append((name, str(source), kind))
a.binaries = checked_binaries
# TorchScript/FX inspect .py files supplied by the torch hook. Keep precompiled
# bytecode for the normal import path so opening the first model stays fast.
# Less frequent torch features import their bundled sources on demand.
a.pure = [(name, location, kind) for name, location, kind in a.pure
          if not name.startswith("torch.") or name in torch_startup_modules]
# Keep sources for FX / TorchScript. Group infrequently used modules into one
# file so the Windows bootloader need not create thousands of files at launch.
archive = Path(workpath) / "torch_modules.zip"
regular_data = []
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
    for name, location, kind in a.datas:
        path = Path(name)
        if path.parts[0] == "torch" and path.suffix == ".py":
            parts = path.with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            if module not in torch_startup_modules and all(part.isidentifier() for part in parts):
                # Use stable timestamps so rebuilding from the same wheel does
                # not depend on when it was installed.
                entry = zipfile.ZipInfo(path.as_posix())
                bundle.writestr(entry, Path(location).read_bytes(), zipfile.ZIP_DEFLATED, compresslevel=9)
                continue
        regular_data.append((name, location, kind))
regular_data.append((archive.name, str(archive), "DATA"))
a.datas = regular_data
pyz = PYZ(a.pure)

# Keep Windows Explorer's Details tab consistent with the command-line tool.
from PyInstaller.utils.win32 import versioninfo as vi

product = runpy.run_path(str(tools_dir / "ai4c_version.py"))
version = product["VERSION"]
numbers = tuple(map(int, version.partition("-")[0].split("."))) + (0,)
fields = {
    "CompanyName": product["COPYRIGHT_HOLDER"],
    "FileDescription": "AI4C Model Studio",
    "LegalCopyright": product["COPYRIGHT"],
    "OriginalFilename": "AI4C-Model-Studio.exe",
    "ProductName": "AI4C Tool",
    "ProductVersion": version,
    "FileVersion": version,
}
resource = vi.VSVersionInfo(
    ffi=vi.FixedFileInfo(filevers=numbers, prodvers=numbers),
    kids=[
        vi.StringFileInfo([vi.StringTable("040904B0", [
            vi.StringStruct(key, value) for key, value in fields.items()
        ])]),
        vi.VarFileInfo([vi.VarStruct("Translation", [0x0409, 1200])]),
    ],
)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name="AI4C-Model-Studio",
    version=resource,
    console=False, debug=False, strip=False, upx=False,
)
