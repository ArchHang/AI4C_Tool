"""Account for application memory separately from the converter's model limits."""

from __future__ import annotations

from dataclasses import dataclass

from .model_types import ConversionError, ModelSpec


@dataclass(frozen=True, kw_only=True)
class DeviceBudget:
    """Physical capacities. Reserved RAM includes any reused application buffers."""

    device_ram_bytes: int | None = None
    device_flash_bytes: int | None = None
    reserved_ram_bytes: int = 0
    reserved_flash_bytes: int = 0
    stack_bytes: int | None = None
    reuse_input: bool = False
    reuse_output: bool = False

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name in ("device_ram_bytes", "device_flash_bytes", "stack_bytes") and value is None:
                continue
            if name.startswith("reuse_"):
                if type(value) is not bool:
                    raise ConversionError(f"{name} must be boolean")
            elif type(value) is not int or not 0 <= value < 2**63:
                raise ConversionError(f"{name} requires a nonnegative byte count")
        if self.device_ram_bytes is None and (
                self.stack_bytes is not None or self.reserved_ram_bytes
                or self.reuse_input or self.reuse_output):
            raise ConversionError("RAM reservations and buffer reuse require device_ram_bytes")
        if self.device_flash_bytes is None and self.reserved_flash_bytes:
            raise ConversionError("Flash reservation requires device_flash_bytes")


DEVICE_FIELDS = tuple(DeviceBudget.__dataclass_fields__)


def take_device(values: dict) -> DeviceBudget | None:
    """Consume only physical-budget fields from an adapter's private options."""
    fields = {key: values.pop(key) for key in DEVICE_FIELDS if key in values}
    return DeviceBudget(**fields) if fields else None


def _buffers(spec: ModelSpec, instances: int, device: DeviceBudget) -> tuple[int, int, int]:
    # The generated example passes FP32 arrays even if weights are quantized.
    dims = spec.dimensions
    inputs = 4 * dims["input_elements"] * instances
    outputs = 4 * dims.get("output_elements", dims["num_classes"]) * instances
    reused = (inputs if device.reuse_input else 0) + (outputs if device.reuse_output else 0)
    if device.reserved_ram_bytes < reused:
        raise ConversionError(f"Reused I/O needs at least {reused} B in reserved_ram_bytes")
    return inputs, outputs, reused


def _limit(explicit: int | None, capacity: int | None, other: int) -> int | None:
    if capacity is None:
        return explicit
    if explicit is not None and (type(explicit) is not int or not 0 <= explicit < 2**63):
        raise ConversionError("Invalid model budget")
    remaining = max(0, capacity - other)
    return remaining if explicit is None else min(explicit, remaining)


def constrain(spec: ModelSpec, device: DeviceBudget, instances: int, *,
              ram: int | None, flash: int | None) -> dict:
    """Feed the remaining bytes into the normal planner before candidate selection."""
    if not isinstance(device, DeviceBudget):
        raise ConversionError("Expected DeviceBudget for device")
    if type(instances) is not int or not 1 <= instances < 2**31:
        raise ConversionError("Invalid number of concurrent instances")
    inputs, outputs, reused = _buffers(spec, instances, device)
    other = inputs + outputs - reused + device.reserved_ram_bytes + (device.stack_bytes or 0)
    return {
        "ram_budget_bytes": _limit(ram, device.device_ram_bytes, other),
        "flash_budget_bytes": _limit(flash, device.device_flash_bytes, device.reserved_flash_bytes),
    }


def resources(spec: ModelSpec, budget: dict, device: DeviceBudget | None) -> dict:
    """Expose lower bounds for this selected plan, never assert firmware fit."""
    n = budget["instances"]
    device = device or DeviceBudget()
    inputs, outputs, reused = _buffers(spec, n, device)
    contexts = budget["ram_required_bytes"]
    work = n * budget["workspace_bytes_aligned"]
    known = contexts + inputs + outputs - reused
    ram = known + device.reserved_ram_bytes + (device.stack_bytes or 0)
    flash = budget["parameter_bytes"] + device.reserved_flash_bytes
    missing_ram = max(0, ram - device.device_ram_bytes) if device.device_ram_bytes is not None else 0
    missing_flash = (max(0, flash - device.device_flash_bytes)
                     if device.device_flash_bytes is not None else 0)
    limited = device.device_ram_bytes is not None or device.device_flash_bytes is not None
    return {
        **vars(device), "usage": budget["usage"], "instances": n,
        "workspace_bytes": work, "stream_state_bytes": contexts - work,
        "input_bytes": inputs, "output_bytes": outputs, "io_dtype": "float32",
        "reused_bytes": reused, "incremental_ram_bytes": known,
        "known_ram_bytes": ram, "known_flash_bytes": flash,
        "parameter_bytes": budget["parameter_bytes"],
        "ram_shortfall_bytes": missing_ram, "flash_shortfall_bytes": missing_flash,
        "status": "exceeded" if missing_ram or missing_flash else (
            "within_known_limits" if limited else "not_checked"),
        "firmware": "not_linked", "stack_peak": "not_measured",
    }
