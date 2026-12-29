"""Portable deployment snapshots. Only fixed, sibling data files are resolved."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
import stat
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from ai4c_version import VERSION

from .acceptance import contract
from .deployment import DeploymentOptions, plan_deployment
from .device import DeviceBudget
from .emitter import emit_deployment
from .loaders import load_checkpoint
from .model_types import ConversionError, ModelSpec
from .planning import MATCHING_METHODS
from .publication import staged_export
from .schema import parse_spec

FORMAT = "ai4c_project_v1"
FILENAME = "project.ai4c"
_ASSETS = {"calibration_data": "calibration", "verify_data": "verification"}
_EXTRA = {"calibration_samples", "calibration_protected_classes", "protect_decisions",
          "verify_max_abs", "verify_min_accuracy", "verify_protect"}
_POLICY = {field.name for field in fields(DeploymentOptions)}
_METADATA = {"schema", "input_shape", "nodes", "output", "ports", "bn_eps",
             "source_schema", "folded_residual_blocks", "eca_kernel_size",
             "head_pooling", "nonlinearity"}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def _regular(path: Path) -> None:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ConversionError(f"Expected a regular project file: {path.name}")


@dataclass(frozen=True)
class Project:
    """A checked configuration. It never contains a cached acceptance verdict."""

    root: Path
    fingerprint: str
    model_digest: str
    policy: DeploymentOptions
    extras: dict
    assets: dict
    environment: dict

    @property
    def model(self) -> Path:
        return self.root / "model.pth"

    def settings(self) -> dict:
        """Return converter arguments with verified local paths restored."""
        result = {key: getattr(self.policy, key) for key in _POLICY}
        result.update(self.extras)
        for key, asset in self.assets.items():
            result[key] = self.root / asset["name"]
        return result

    def load(self) -> tuple[dict, dict, ModelSpec]:
        """Recheck the model itself before handing it to a consumer."""
        state, meta, digest = load_checkpoint(self.model)
        if digest != self.model_digest:
            raise ConversionError("Project model changed. Reopen the project.")
        return state, meta, parse_spec(state, meta)


def _validate(policy: DeploymentOptions, extras: dict, assets: dict) -> None:
    if not isinstance(extras, dict) or extras.keys() - (_EXTRA | {"io_contract"}):
        raise ConversionError("Unknown project option")
    if not isinstance(extras.get("io_contract", {}), dict):
        raise ConversionError("I/O declarations must be embedded JSON")
    if policy.device is not None and not isinstance(policy.device, DeviceBudget):
        raise ConversionError("Invalid device limits")
    for name in ("verify_max_abs", "verify_min_accuracy"):
        value = extras.get(name)
        if value is not None and ("verify_data" not in assets or type(value) not in (float, int)
                                  or not math.isfinite(value) or value < 0
                                  or (name == "verify_min_accuracy" and value > 1)):
            raise ConversionError(f"Invalid {name} or missing verification data")
    count = extras.get("calibration_samples", 256)
    if type(count) is not int or count < 1:
        raise ConversionError("Expected a positive calibration sample count")
    for key in ("calibration_protected_classes", "verify_protect"):
        indices = extras.get(key, ())
        if (not isinstance(indices, (list, tuple))
                or any(type(i) is not int or i < 0 for i in indices)):
            raise ConversionError(f"Invalid {key}")
    if extras.get("verify_protect") and "verify_data" not in assets:
        raise ConversionError("Protected classes need verification data")
    if type(extras.get("protect_decisions", False)) is not bool:
        raise ConversionError("Invalid decision protection setting")
    needs_data = policy.activation_policy == "static" or policy.calibration_method in MATCHING_METHODS
    if needs_data != ("calibration_data" in assets):
        raise ConversionError("Only calibrated policies require calibration_data")
    if extras.get("protect_decisions") and policy.calibration_method not in MATCHING_METHODS:
        raise ConversionError("Decision protection requires output matching")
    if extras.get("calibration_protected_classes") and policy.calibration_method != "balanced":
        raise ConversionError("Protected calibration classes require balanced calibration")
    if len(assets) == 2 and assets["verify_data"]["sha256"] == assets["calibration_data"]["sha256"]:
        raise ConversionError("Use independent calibration and verification samples")


def read(path: str | Path) -> Project:
    """Reject modified, incomplete or incompatible projects before any replay."""
    source = Path(path).expanduser()
    if source.is_dir():
        source /= FILENAME
    _regular(source)
    root = source.parent.resolve(strict=True)
    try:
        with source.open("rb") as stream:
            raw = stream.read(262145)
        if len(raw) > 262144:
            raise ValueError("Project metadata exceeds 256 KiB")
        record = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(record, dict) or record.get("format") != FORMAT:
            raise ValueError("Unknown project format")
        if record.get("tool_version") != VERSION:
            raise ValueError(f"Requires AI4C Tool {record.get('tool_version')}, installed {VERSION}")
        fingerprint = record.pop("sha256")
        if hashlib.sha256(_canonical(record)).hexdigest() != fingerprint:
            raise ValueError("Project configuration changed")
        if set(record) != {"format", "tool_version", "model_sha256", "assets",
                           "deployment", "options", "environment"}:
            raise ValueError("Unexpected project fields")
        if not isinstance(record["environment"], dict):
            raise TypeError("Invalid project environment")
        assets = record["assets"]
        if not isinstance(assets, dict) or assets.keys() - _ASSETS.keys():
            raise ValueError("Unsupported project assets")
        paths = {"model.pth": record["model_sha256"]}
        for key, asset in assets.items():
            if not isinstance(asset, dict) or set(asset) != {"name", "sha256"}:
                raise ValueError("Malformed project asset")
            if asset["name"] not in (_ASSETS[key] + ".npy", _ASSETS[key] + ".npz"):
                raise ValueError("Project data must use fixed sibling names")
            paths[asset["name"]] = asset["sha256"]
        for name, digest in paths.items():
            _regular(root / name)
            if _digest(root / name) != digest:
                raise ValueError(f"{name} changed. Rebuild the project from trusted inputs.")
        values = record["deployment"]
        if isinstance(values, dict):
            values.setdefault("full_range_relu", False)
            values.setdefault("mixed_activations", False)
        if isinstance(values, dict) and "replay_profile" not in values:
            values["replay_profile"] = None
        if isinstance(values, dict) and "peak_policy" not in values:
            # Explicit device records used the certified path before this field existed.
            values["peak_policy"] = "certified" if values.get("replay_profile") else "full"
        if isinstance(values, dict) and values.keys() == _POLICY - {"projection_fusion"}:
            # Projects without the opt-in must reproduce the original graph.
            values["projection_fusion"] = False
        if not isinstance(values, dict) or values.keys() != _POLICY:
            raise ValueError("Incomplete deployment policy")
        if values["device"] is not None:
            values["device"] = DeviceBudget(**values["device"])
        if not isinstance(values["ram_regions"], list):
            raise TypeError("Invalid project RAM configuration")
        values["ram_regions"] = tuple(values["ram_regions"])
        policy = DeploymentOptions(**values)
        extras = record["options"]
        _validate(policy, extras, assets)
        if "verify_protect" in extras:
            extras["verify_protect"] = tuple(extras["verify_protect"])
        return Project(root, fingerprint, paths["model.pth"], policy, extras, assets,
                       record["environment"])
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise ConversionError(f"Invalid deployment project: {exc}") from exc


def create(destination: Path, state: dict, spec: ModelSpec, settings: dict) -> Project:
    """Freeze the active candidate and only explicitly selected sample files."""
    options = dict(settings)
    policy = DeploymentOptions(**{k: options.pop(k) for k in _POLICY if k in options})
    plan_deployment(spec, policy)
    io = contract(spec, policy.usage, options.pop("io_contract", None))
    attachments = {k: Path(options[k]).expanduser() for k in _ASSETS if options.get(k)}
    extras = {k: v for k, v in options.items() if k in _EXTRA and v is not None}
    extras["io_contract"] = {k: io[k] for k in io["user_fields"]}
    unknown = [k for k, v in options.items() if k not in _EXTRA and k not in _ASSETS
               and v is not None and v is not False]
    if unknown:
        raise ConversionError("Project cannot replay options: " + ", ".join(sorted(unknown)))
    # Keep inference metadata only. Training paths, history and prior results are not inputs.
    meta = {k: v for k, v in spec.metadata.items() if k in _METADATA}
    meta["schema"] = spec.schema
    for name in ("input_length", "seq_length"):
        if name in spec.dimensions and spec.architecture != "graph":
            meta[name] = spec.dimensions[name]
    with staged_export(destination) as stage:
        model = stage / "model.pth"
        tensors = {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}
        with model.open("wb") as stream:
            torch.save({"state_dict": tensors, "metadata": meta}, stream)
        assets = {}
        for key, original in attachments.items():
            suffix = original.suffix.lower()
            if suffix not in (".npy", ".npz"):
                raise ConversionError("Portable projects accept self-contained .npy or .npz data")
            target = stage / (_ASSETS[key] + suffix)
            shutil.copyfile(original, target)
            assets[key] = {"name": target.name, "sha256": _digest(target)}
        _validate(policy, extras, assets)
        record = {"format": FORMAT, "tool_version": VERSION, "model_sha256": _digest(model),
                      "deployment": asdict(policy), "assets": assets, "options": extras,
                      "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                       "numpy": np.__version__}}
        record["sha256"] = hashlib.sha256(_canonical(record)).hexdigest()
        (stage / FILENAME).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
        _, _, restored = read(stage).load()
        if (restored.dimensions != spec.dimensions or restored.arrays.keys() != spec.arrays.keys()
                or any(not np.array_equal(restored.arrays[k], v) for k, v in spec.arrays.items())):
            raise ConversionError("The saved snapshot did not reconstruct the current model")
    return read(destination)


def replay(path: str | Path, destination: Path) -> dict:
    """Plan again, rerun requested gates and publish only a fresh, complete package."""
    project = read(path)
    _, _, spec = project.load()
    plan = plan_deployment(spec, project.policy)
    options = {k: v for k, v in project.settings().items() if k not in _POLICY}
    with staged_export(destination) as stage:
        manifest = emit_deployment(plan, stage, checkpoint_sha256=project.model_digest, **options)
        if read(path).fingerprint != project.fingerprint:
            raise ConversionError("Project changed during replay")
        manifest["project_sha256"] = project.fingerprint
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest
