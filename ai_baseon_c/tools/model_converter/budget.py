"""Check optional deployment limits before publishing a model directory."""

import json
from pathlib import Path

from .model_types import ConversionError


WIDTHS = {"float": 4, "int32_t": 4, "int16_t": 2, "int8_t": 1, "uint8_t": 1}


def aligned_workspace(members: list[dict]) -> int:
    """Predict sizeof for the generated array-only struct on standard Arm ABIs."""
    total, alignment = 0, 1
    for member in members:
        width = WIDTHS[member["type"]]
        alignment = max(width, alignment)
        total += (-total) % width + width * member["elements"]
    return total + (-total) % alignment


def context_limit(ram: int | None, instances: int, regions: tuple[int, ...]) -> int | None:
    """Find the largest equal, contiguous context that fits all constraints."""
    if type(instances) is not int or not 1 <= instances <= 2**31 - 1:
        raise ConversionError("instances must be a positive 31-bit integer")
    if ram is not None and (type(ram) is not int or not 0 <= ram < 2**63):
        raise ConversionError("RAM budget must be a non-negative byte count below 2^63")
    limit = None if ram is None else ram // instances
    if not isinstance(regions, tuple) or len(regions) > 64 or any(
            type(n) is not int or not 0 < n < 2**63 for n in regions):
        raise ConversionError("Expected up to 64 positive RAM region capacities")
    if not regions:
        return limit
    lo, hi = 0, max(regions)
    if limit is not None:
        hi = min(hi, limit)
    while lo < hi:
        size = (lo + hi + 1) // 2
        if sum(region // size for region in regions) >= instances:
            lo = size
        else:
            hi = size - 1
    return lo


def assess_budget(constants: int, members: list[dict], flash: int | None, ram: int | None,
                  *, usage: str = "once", instances: int = 1, streaming: dict | None = None,
                  regions: tuple[int, ...] = ()) -> dict:
    """Price shared constants once and a complete context for each caller."""
    for name, value in (("Flash", flash), ("RAM", ram)):
        if value is not None and (type(value) is not int or not 0 <= value < 2**63):
            raise ConversionError(f"{name} budget must be a non-negative byte count below 2^63")
    workspace = aligned_workspace(members)
    limit = context_limit(ram, instances, regions)
    if usage not in ("once", "stream") or (usage == "stream" and not streaming):
        raise ConversionError("usage=stream requires an available stream API")
    context = streaming["total_bytes"] if usage == "stream" else workspace
    total = context * instances
    missing = max(0, total - ram) if ram is not None else 0
    if regions:
        # The exact additional bytes required to place equal objects. Use
        # existing tails first, then charge one context for each remaining gap.
        deficit = instances - sum(n // context for n in regions)
        if deficit > 0:
            tails = sorted((n % context for n in regions), reverse=True)
            missing = max(missing, deficit * context - sum(tails[:deficit]))
    return {
        "usage": usage, "instances": instances, "ram_regions": list(regions),
        "context_bytes": context, "context_limit_bytes": limit,
        "ram_required_bytes": total,
        "flash_budget_bytes": flash,
        "ram_budget_bytes": ram,
        "parameter_bytes": constants,
        "workspace_bytes_aligned": workspace,
        "flash_shortfall_bytes": max(0, constants - flash) if flash is not None else 0,
        "ram_shortfall_bytes": missing,
        "scope": "Shared parameters and caller contexts. Verify firmware, I/O and stack separately.",
    }


def require_budget(budget: dict) -> None:
    """Reject known size overruns before running calibration or generating C."""
    flash, ram = budget["flash_budget_bytes"], budget["ram_budget_bytes"]
    problems = []
    for name, available, required in (
        ("Flash", flash, budget["parameter_bytes"]), ("RAM", ram, budget["ram_required_bytes"])
    ):
        shortfall = budget[name.lower() + "_shortfall_bytes"]
        if shortfall:
            if name == "RAM" and budget["ram_regions"]:
                problems.append(f"RAM 每实例需 {budget['context_bytes']} B，"
                                f"可连续分配 {budget['context_limit_bytes']} B，缺 {shortfall} B")
                continue
            problems.append(f"{name} 需 {required} B，可用 {available} B，超出 {shortfall} B")
    if problems:
        raise ConversionError("部署预算超限。" + "。".join(problems))


def record_budget(directory: Path, manifest: dict, budget: dict) -> None:
    """Add a target-ABI size check to a package accepted by the host planner."""
    ram = budget["ram_budget_bytes"]
    if (budget["flash_budget_bytes"] is None and ram is None and not budget["ram_regions"]
            and budget["usage"] == "once" and budget["instances"] == 1):
        return
    manifest["deployment_budget"] = {k: v for k, v in budget.items() if not k.endswith("_shortfall_bytes")}
    if "coefficient_storage" in manifest:
        manifest["deployment_budget"]["parameter_bytes"] = manifest["parameter_bytes"]
    limit = budget["context_limit_bytes"]
    if limit is not None:
        kind = "stream" if budget["usage"] == "stream" else "workspace"
        # Also check the real compiler ABI. A custom ABI can add more padding.
        with (directory / "model.c").open("a", encoding="utf-8") as stream:
            from .c_layout import render_c
            stream.write("\n" + render_c(
                '/* 以目标编译器的结构体对齐结果再次核对工作区上限。 */\n'
                'typedef char model_workspace_exceeds_ram_budget_t[\n'
                f'    sizeof({manifest["prefix"]}_{kind}_t) <= {limit}ULL ? 1 : -1];\n'
            ))
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
