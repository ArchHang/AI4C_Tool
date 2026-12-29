"""Private worker entry. Only the supervisor publishes the generated package."""

from __future__ import annotations

import errno
import hashlib
import json
from pathlib import Path
import sys
import zipfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai4c_agent import interface, limits


def _check_archive(path: str) -> None:
    """Cap expansion as well as on-disk size before torch.load or np.load."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if (len(entries) > interface.MAX_ENTRIES
                    or sum(e.file_size for e in entries) > interface.MAX_UNPACKED):
                raise interface.RequestError("Input archive exceeds the expanded file or entry limit")


def _verification(check: dict) -> dict:
    if not check:
        return {"status": "not_run"}
    result = {key: check[key] for key in ("status", "samples", "target_performance")}
    for metric in ("correct", "accuracy", "macro_recall"):
        if metric in check["candidate"]:
            result[metric] = check["candidate"][metric]
    for key in ("vs_reference", "vs_fp32_c"):
        if key in check:
            result[key] = {"max_abs": check[key]["max_abs"]}
    return result


def _snapshot(source: Path, work: Path) -> tuple[Path, str]:
    """Freeze the checked bytes in case training replaces the file during export."""
    digest = hashlib.sha256()
    snapshot = work / ("checked" + source.suffix)
    with source.open("rb") as reader, snapshot.open("xb") as writer:
        for chunk in iter(lambda: reader.read(1024**2), b""):
            if writer.tell() + len(chunk) > interface.MAX_FILE:
                raise interface.RequestError("Checkpoint grew beyond the input limit")
            digest.update(chunk)
            writer.write(chunk)
    return snapshot, digest.hexdigest()


def _execute(action: str, args: dict, destination: Path) -> dict:
    expected = args.pop("expected_sha256", "").lower()
    if expected:
        snapshot, digest = _snapshot(Path(args["checkpoint"]), destination.parent)
        if expected != digest:
            return interface.failure("model_changed", "Checkpoint differs from the plan. Re-plan first.")
        args["checkpoint"] = str(snapshot)

    for key in ("checkpoint", "calibration_data", "verify_data"):
        if key in args:
            _check_archive(args[key])

    from model_converter import DeploymentOptions, convert_checkpoint, plan_checkpoint
    from model_converter.device import take_device

    args["device"] = take_device(args)
    checkpoint = args.pop("checkpoint")
    options = {"input_length": args.pop("input_length", None),
               "seq_length": args.pop("seq_length", None)}
    args["bundle_runtime"] = True
    if action == "plan":
        report = plan_checkpoint(checkpoint, **options, options=DeploymentOptions(**args))
        budget = report["budget"]
        memory = report["memory"]
    elif action == "export":
        report = convert_checkpoint(checkpoint, destination, **options, **args)
        budget = report["model_budget"]
        memory = report
    else:
        raise interface.RequestError("Unsupported action")
    if expected and expected != report["checkpoint_sha256"].lower():
        return interface.failure("model_changed", "Checkpoint differs from the plan. Re-plan first.")

    result = {k: report[k] for k in ("architecture", "schema", "dimensions", "checkpoint_sha256")}
    result.update(
        ok=True, operation=action, precision=args.get("precision", "int8"),
        activation_policy=args.get("activation_policy", "dynamic"),
        runtime_target=args.get("runtime_target", "auto"),
        fits_budget=report.get("fits_budget", True),
        resources=report["resources"], tool_version=report["tool_version"],
        budget=budget, schedule=memory.get("optimization", {}).get("decision"),
        verification=_verification(report.get("host_check", {})),
    )
    if args.get("mixed_activations"):
        graph = report["graph_optimizations"]
        result["int16_activation_count"] = len(graph["int16_activation_nodes"])
        result["silu_plane_count"] = len(graph.get("silu_plane_readers", {}))
    if "projection_fusion" in memory:
        # Return bounded summaries even for a graph with many skipped chains.
        details = memory["projection_fusion"]
        result["projection_fusion"] = {
            key: details[key] for key in ("selected", "reason", "accuracy", "original", "candidate", "evidence")
            if key in details
        }
    # Only general graphs report this set. A zero on a template would imply
    # incorrectly that its native quantized kernels did no integer work.
    integer = memory.get("q28", {})
    if (result["architecture"] == "graph" and result["precision"] == "int8"
            and result["activation_policy"] == "dynamic"):
        # Report the request separately from the layers actually selected.
        # These are static plan counts, not prediction hits during inference.
        buffers = integer.get("dynamic_buffers", {}).values()
        result["peak_search"] = {
            "policy": args.get("peak_policy", "full"),
            "predicted_layers": sum(row.get("suffix_schedule", {}).get("method") == "predict"
                                    for row in buffers),
            "certified_layers": sum("peak_search" in row or row.get("suffix_schedule", {}).get(
                "method") in ("plane_bound", "positive_window") for row in buffers),
        }
    operators = integer.get("integer_operators")
    if operators is not None:
        result["integer_nodes"] = len(operators)
    # Keep CLI/MCP responses bounded. Only the full plan and manifest name readers.
    segments = integer.get("segments")
    if segments:
        result["integer_segments"] = {
            "count": len(segments),
            "transfers": sum(len(s["transfers"]) for s in segments),
            "logical_bytes": sum(s["logical_bytes"] for s in segments),
        }

    if action == "plan":
        result["calibration_required"] = report["calibration_required"]
        result["inferred_from_weights"] = report["inferred_from_weights"]
    else:
        result["files"] = sorted(p.name for p in destination.iterdir())
        result["acceptance"] = report["acceptance"]
    return result


def main() -> int:
    """Read one private request and write only a bounded summary, never weights."""
    raw = sys.stdin.buffer.read(interface.MAX_PACKET + 1)
    if not raw or len(raw) > interface.MAX_PACKET:
        return 2
    request = json.loads(raw)
    limits.limit_address_space(request["memory_mib"])
    work = Path(request["work"])
    try:
        result = _execute(request["action"], request["args"], work / "package")
        packet = interface.encode(result)
        if len(packet) > interface.MAX_PACKET // 2:
            raise ValueError("Conversion summary exceeds size limit")
    except MemoryError:
        packet = interface.encode(interface.failure("memory_limit", "Worker ran out of memory"))
    except ImportError as error:
        packet = interface.encode(interface.failure("dependency_error", str(error)))
    except OSError as error:
        if getattr(error, "winerror", 0) in (8, 14, 1455) or error.errno == errno.ENOMEM:
            packet = interface.encode(interface.failure(
                "memory_limit", "Allocation failed. Check the worker limit and free memory. "
                "A CPU-only Torch environment may use less memory."))
        else:
            packet = interface.encode(interface.failure("conversion_failed", str(error)))
    except (ValueError, RuntimeError, zipfile.BadZipFile, OverflowError) as error:
        failure = interface.failure("conversion_failed", str(error))
        if hasattr(error, "acceptance"):
            failure["acceptance"] = error.acceptance
        packet = interface.encode(failure)
    (work / "result.json").write_bytes(packet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
