"""One argument contract for CLI help, MCP discovery and request validation."""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys

import library_sources
from ai4c_version import VERSION


MAX_FILE = 64 * 1024**2
MAX_PACKET = 64 * 1024
MAX_ENTRIES = 8192
MAX_UNPACKED = 2 * MAX_FILE
_DEVICE = re.compile(r"(?:CON(?:IN\$|OUT\$)?|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³])", re.IGNORECASE)
DEFAULT_MEMORY = 3072 if os.name == "nt" else 6144
TOOLS = {
    "info": "Show the allowed root, runtime targets, Python dependencies and limits. No model load.",
    "plan": ("Inspect a local PyTorch checkpoint. Estimate RAM and parameter bytes "
             "without writing a package. Check fits_budget before export."),
    "export": ("Generate a new C99 package using the same options and expected_sha256 "
               "from ai4c_plan. Static INT8 needs calibration data. Optional host replay "
               "runs GCC. Never overwrites a directory."),
}


def _choice(values: tuple, description: str) -> dict:
    return {"type": "string", "enum": list(values), "description": description}


def _path(description: str) -> dict:
    return {"type": "string", "minLength": 1, "maxLength": 512, "description": description}


def _integer(low: int, high: int, description: str) -> dict:
    return {"type": "integer", "minimum": low, "maximum": high, "description": description}


# Defaults live in DeploymentOptions. Forward only explicitly supplied values.
COMMON = {
    "checkpoint": _path("Trusted .pth, .pt, .bin, .ckpt, .safetensors or .onnx under the configured root. Use a relative path."),
    "precision": _choice(("int8", "int16", "fp32", "both"), "Default int8. both emits FP32 and INT8."),
    "activation_policy": _choice(("dynamic", "static"), "Default dynamic. Plan static without data."),
    "peak_policy": _choice(("full", "certified", "predict"),
                           "Dynamic INT8 only. Full by default. Predict verifies the current input."),
    "optimize": _choice(("balanced", "speed", "ram", "flash"), "Planning objective. Default balanced."),
    "runtime_target": _path("Default auto. Use portable or a target listed by ai4c_info."),
    "usage": _choice(("once", "stream"), "Single calls or persistent state for a streamable graph."),
    "instances": _integer(1, 2**31 - 1, "Concurrent contexts. Weights are shared."),
    "ram_budget_bytes": _integer(0, 2**53 - 1, "Bytes available for model workspace, excluding I/O and stack."),
    "flash_budget_bytes": _integer(0, 2**53 - 1, "Constant array budget in bytes, excluding executable code."),
    "device_ram_bytes": _integer(0, 2**53 - 1, "Total RAM including FP32 I/O, application and stack."),
    "device_flash_bytes": _integer(0, 2**53 - 1, "Total Flash. Final firmware size still requires linking."),
    "reserved_ram_bytes": _integer(0, 2**53 - 1, "Application RAM including reused I/O, excluding stack."),
    "reserved_flash_bytes": _integer(0, 2**53 - 1, "Flash reserved by the application."),
    "stack_bytes": _integer(0, 2**53 - 1, "Additional total stack allowance, not a measurement."),
    "reuse_input": {"type": "boolean", "description": "Input already in reserved RAM."},
    "reuse_output": {"type": "boolean", "description": "Output already in reserved RAM."},
    "weight_scaling": _choice(("maxabs", "mse", "refine", "dc"), "Weight scaling. Default maxabs."),
    "integer_rescale": {"type": "boolean", "description": "Require compatible INT8 edges. Omit for automatic planning."},
    "mixed_activations": {"type": "boolean", "description": "Protect eligible spatial SiLU activations with INT16 "
                          "in dynamic INT8 graphs without calibration. Incompatible with projection fusion."},
    "projection_fusion": {"type": "boolean", "description": "Opt in to merging adjacent projections in a dynamic "
                          "INT8 graph without calibration. Decisions may change. Verify with separate inputs."},
    "input_length": _integer(1, 2**31 - 1, "CNN input width if missing from the checkpoint."),
    "seq_length": _integer(1, 2**31 - 1, "Fixed recurrent sequence length if missing."),
}
EXPORT = {
    "io_contract": _path("Relative path to caller I/O conventions (.json, up to 64 KiB)."),
    "output_dir": _path("New directory name directly below the root, e.g. motor_int8. No separators."),
    "expected_sha256": _path("Checkpoint digest from ai4c_plan. Reject changes before publishing."),
    "calibration_data": _path("Training samples in .npy or .npz for static export only."),
    "verify_data": _path("Independent .npy or .npz (inputs, optional labels and reference). "
                         "Compile and replay generated C using host GCC."),
    "verify_max_abs": {"type": "number", "minimum": 0, "description": "Reject larger absolute error during replay."},
    "verify_min_accuracy": {"type": "number", "minimum": 0, "maximum": 1,
                            "description": "Minimum accuracy on labelled replay data, from 0 to 1."},
}


class RequestError(ValueError):
    """The caller can correct an invalid operation or argument."""


def schema(action: str) -> dict:
    """Describe the exact fields accepted by one operation."""
    required = [] if action == "info" else ["checkpoint"]
    fields = {} if action == "info" else dict(COMMON)
    if action == "export":
        fields.update(EXPORT)
        required.append("output_dir")
    return {"type": "object", "properties": fields, "required": required,
            "additionalProperties": False}


def _validate_field(key: str, value: object, spec: dict) -> None:
    types = {"string": (str,), "boolean": (bool,), "integer": (int,), "number": (int, float)}
    if type(value) not in types[spec["type"]]:
        raise RequestError(f"{key} requires {spec['type']}")
    if isinstance(value, str):
        if not 0 < len(value) <= spec.get("maxLength", 512) or not value.isprintable():
            raise RequestError(f"Invalid text in {key}")
        if "enum" in spec and value not in spec["enum"]:
            raise RequestError(f"Invalid {key}. Expected one of {spec['enum']}")
    if spec["type"] == "number" and abs(value) > sys.float_info.max:
        raise RequestError(f"{key} is too large")
    if isinstance(value, float) and not math.isfinite(value):
        raise RequestError(f"{key} must be finite")
    if ("minimum" in spec and value < spec["minimum"]) or (
            "maximum" in spec and value > spec["maximum"]):
        raise RequestError(f"{key} is outside the permitted range")


def _components(name: str) -> list[str]:
    # Check the spelling before pathlib can collapse '.' or interpret a drive.
    parts = name.replace("\\", "/").split("/")
    for part in parts:
        if (not part or part in (".", "..") or part.endswith((" ", "."))
                or any(ch in part for ch in ':*?"<>|')
                or _DEVICE.fullmatch(part.split(".", 1)[0].rstrip(" "))):
            raise RequestError("Use a relative path under the root with no special components")
    return parts


def _input(root: Path, name: str, suffixes: tuple[str, ...]) -> str:
    path = root
    for part in _components(name):
        path /= part
        info = path.lstat()
        if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise RequestError("Links and junctions are not accepted")
    if not path.resolve(strict=True).is_relative_to(root) or not stat.S_ISREG(info.st_mode):
        raise RequestError("Expected a regular input file inside the configured root")
    if path.suffix.lower() not in suffixes or not 0 < info.st_size <= MAX_FILE:
        raise RequestError(f"Expected a nonempty {suffixes} file up to {MAX_FILE} bytes")
    return str(path)


def validate(action: str, args: dict, root: Path) -> dict:
    """Resolve file inputs once and reject unknown arguments before starting Torch."""
    if action not in TOOLS or not isinstance(args, dict):
        raise RequestError("Unknown operation or invalid arguments")
    spec = schema(action)
    fields = spec["properties"]
    if set(args) - fields.keys() or set(spec["required"]) - args.keys():
        raise RequestError(f"Unexpected or missing arguments. Required: {spec['required']}. "
                           f"Allowed: {list(fields)}")
    for key, value in args.items():
        _validate_field(key, value, fields[key])
    if action == "info":
        return {}
    if args.get("runtime_target", "auto") not in library_sources.RUNTIME_TARGETS:
        raise RequestError("Unsupported runtime_target. See ai4c_info.")
    values = dict(args)
    if action == "export":
        name = args["output_dir"]
        if len(_components(name)) != 1 or name.startswith(".") or len(name) > 96:
            raise RequestError("output_dir must be a new, visible folder name under the root")
        if os.path.lexists(root / name):
            raise RequestError("Output already exists. Choose a new output_dir.")
        if "expected_sha256" in args and not re.fullmatch("[0-9a-fA-F]{64}", args["expected_sha256"]):
            raise RequestError("expected_sha256 requires 64 hexadecimal digits")
        if ("calibration_data" in args) != (args.get("activation_policy") == "static"):
            raise RequestError("Provide calibration_data exactly for static export")
        if "verify_data" not in args and {"verify_max_abs", "verify_min_accuracy"} & args.keys():
            raise RequestError("Verification thresholds require verify_data")
        if "io_contract" in args:
            values["io_contract"] = _input(root, args["io_contract"], (".json",))
        for key in ("calibration_data", "verify_data"):
            if key in args:
                values[key] = _input(root, args[key], (".npy", ".npz"))
    values["checkpoint"] = _input(root, args["checkpoint"], (".pth", ".pt", ".ckpt", ".bin", ".safetensors", ".onnx"))
    if "integer_rescale" in values:
        values["q28"] = values.pop("integer_rescale")
    return values


def capabilities(root: Path, timeout: int, memory_mib: int) -> dict:
    """Inspect installed distributions without importing Torch or a GUI."""
    versions = {}
    for name in ("torch", "numpy", "onnx"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    memory_scope = None
    if os.name == "nt":
        memory_scope = "job commit"
    elif sys.platform.startswith("linux"):
        memory_scope = "process virtual address space"
    return {
        "root": str(root), "version": VERSION, "python": sys.version.split()[0],
        "packages": versions, "gcc_found": bool(shutil.which("gcc")),
        "targets": list(library_sources.RUNTIME_TARGETS),
        "max_file_bytes": MAX_FILE, "timeout_seconds": timeout,
        "max_expanded_bytes": MAX_UNPACKED, "max_archive_entries": MAX_ENTRIES,
        "memory_limit_mib": memory_mib if memory_scope else None, "parallel_workers": 1,
        "memory_scope": memory_scope,
        "scope": "Local weights-only loading. No custom Python, device access or overwrite.",
    }


def encode(value: dict) -> bytes:
    """Use UTF-8 JSON with no extensions or nonfinite numbers."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def failure(code: str, message: str) -> dict:
    """Keep diagnostics bounded. No tracebacks or arbitrary objects on the wire."""
    return {"ok": False, "code": code, "message": message[:800]}
