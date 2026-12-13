"""Check optional deployment limits before publishing a model directory."""

import json
from pathlib import Path

from .schema import ConversionError


WIDTHS = {"float": 4, "int32_t": 4, "int16_t": 2, "int8_t": 1, "uint8_t": 1}


def aligned_workspace(members: list[dict]) -> int:
    """Predict sizeof for the generated array-only struct on standard Arm ABIs."""
    total, alignment = 0, 1
    for member in members:
        width = WIDTHS[member["type"]]
        alignment = max(width, alignment)
        total += (-total) % width + width * member["elements"]
    return total + (-total) % alignment


def enforce_budget(directory: Path, manifest: dict, flash: int | None,
                   ram: int | None) -> None:
    """Check available bytes after application reservations, never whole-device fit."""
    if flash is None and ram is None:
        return
    workspace = aligned_workspace(manifest["workspace_members"])
    constants = manifest["parameter_bytes"]
    problems = []
    for name, available, required in (
        ("Flash", flash, constants), ("RAM", ram, workspace)
    ):
        if available is None:
            continue
        if type(available) is not int or not 0 <= available < 2**63:
            raise ConversionError(f"{name} budget must be a non-negative byte count below 2^63")
        if required > available:
            problems.append(f"{name} 需 {required} B，可用 {available} B，超出 {required - available} B")
    if problems:
        raise ConversionError("部署预算超限。" + "。".join(problems))
    manifest["deployment_budget"] = {
        "flash_budget_bytes": flash,
        "ram_budget_bytes": ram,
        "parameter_bytes": constants,
        "workspace_bytes_aligned": workspace,
        "scope": "Parameter arrays and one workspace only. Verify final link map and stack.",
    }
    if ram is not None:
        # Also check the real compiler ABI. A custom ABI can add more padding.
        with (directory / "model.c").open("a", encoding="utf-8") as stream:
            from .c_layout import render_c
            stream.write("\n" + render_c(
                '/* 以目标编译器的结构体对齐结果再次核对工作区上限。 */\n'
                f'_Static_assert(sizeof({manifest["prefix"]}_workspace_t) <= {ram}ull,\n'
                '               "AI4C workspace exceeds RAM budget");\n'
            ))
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
