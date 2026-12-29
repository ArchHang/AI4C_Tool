"""Shortlist bounded layer routes, then measure whole binaries with unchanged arenas."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .model_types import ConversionError

# Read only the emitted descriptors. A manifest can never supply compiler switches.
_DESCRIPTOR = re.compile(
    rb"graph_conv_t graph_cfg_(\d{1,5}) = \{\s*\{([0-9, ]{20,180})\}, "
    rb"(\d{1,10}), (\d{1,10}), (\d{1,10}), (\d{1,10}),\s*GRAPH_LAYER_INIT\((\d{1,10}),"
)
_MAX_LOCAL_FLAGS = 24
_MAX_TRIALS = 6
_SMALL_FOOTPRINT = 16 * 1024  # Trial priority, independent of the physical cache capacity.


@dataclass(frozen=True)
class Projection:
    """Spatial extent and traffic for one contiguous single-batch INT8 projection."""

    index: int
    area: int
    inputs: int
    outputs: int

    @property
    def macs(self) -> int:
        return self.area * self.inputs * self.outputs

    @property
    def input_bytes(self) -> int:
        return self.area * self.inputs


def _sites(meta: dict, source: bytes) -> dict[int, Projection]:
    """Ignore strided, padded, grouped and non-projecting convolutions."""
    sites = {}
    nodes = meta["nodes"]
    for match in _DESCRIPTOR.finditer(source):
        index, dims, batch, inputs, outputs, groups, init = match.groups()
        try:
            spatial = [int(token) for token in dims.split(b",")]
        except ValueError as exc:
            raise ConversionError("Invalid convolution dimensions in model.c") from exc
        if (len(spatial) != 12 or batch != b"1" or groups != b"1"
                or spatial[4:10] != [1, 1, 1, 1, 0, 0] or spatial[:2] != spatial[2:4]):
            continue
        i = int(index)
        shape = nodes[i].get("shape") if i < len(nodes) else None
        if (index != init or i in sites or not isinstance(shape, list)
                or len(shape) not in (3, 4) or not all(type(x) is int and 0 < x <= 0x7fffffff for x in shape)
                or not 0 < int(inputs) <= 0x7fffffff
                or nodes[i]["op"] not in {"conv1d", "conv2d"}
                or shape[:2] != [1, int(outputs)]
                or ([1] if len(shape) == 3 else []) + shape[2:] != spatial[:2]):
            raise ConversionError("Projection geometry disagrees with model.c")
        sites[i] = Projection(i, spatial[0] * spatial[1], int(inputs), int(outputs))
    return sites


def _patch_trials(meta: dict, source: bytes) -> dict:
    """Try cache-resident windows separately from filters with longer weight streams."""
    markers = re.findall(
        rb"NN_GRAPH_PATCH_TERMS >= (\d{1,3})\s*graph_patch_reuse\(&graph_cfg_(\d{1,5}),",
        source,
    )
    if not markers:
        return {}
    sites = []
    seen = set()
    for count, index in markers:
        terms, i = int(count), int(index)
        if (i in seen or terms not in range(36, 577, 9) or i >= len(meta["nodes"])
                or meta["nodes"][i]["op"] != "conv2d"):
            raise ConversionError("Invalid packed window descriptor")
        seen.add(i)
        sites.append({"index": i, "kernel": "packed_window", "patch_bytes": terms})
    peak = max(layer["patch_bytes"] for layer in sites)
    result = {}
    # Keep one bounded alternative with lower scratch pressure for long filters.
    for name, capacity in (("patch", peak), ("patchlite", min(peak, 288))):
        active = [layer for layer in sites if layer["patch_bytes"] <= capacity]
        if active and (name == "patch" or len(active) < len(sites)):
            result[name] = {"switches": [f"-DNN_GRAPH_PATCH_TERMS={capacity}"],
                            "layer_overrides": active}
    if b"NN_GRAPH_PATCH_SHARED" in source:
        common = [f"-DNN_GRAPH_PATCH_TERMS={peak}", "-DNN_GRAPH_PATCH_SHARED=1"]
        result["shared"] = {"switches": common, "layer_overrides": sites}
        result["localc"] = {
            "switches": [*common, "-DNN_GRAPH_PATCH_C=1"],
            "layer_overrides": [dict(site, kernel="packed_window_c") for site in sites],
        }
    return result


def _add(choices: dict, name: str, flags: list[str], layers: list[Projection], kernel: str) -> None:
    if flags and layers:
        choices[name] = {
            "switches": flags,
            "layer_overrides": [
                {"index": p.index, "kernel": kernel, "area": p.area, "inputs": p.inputs,
                 "outputs": p.outputs, "macs": p.macs, "input_bytes": p.input_bytes}
                for p in layers
            ],
        }



def _pipeline_trials(choices: dict, sites: dict[int, Projection], pairs: set[int], m7: bool) -> None:
    """Only split pairs with a full-size fallback. Keep at least one pair fused."""
    # Approximate four simultaneous INT32 planes in addition to the input.
    optional = [p for i, p in sites.items() if i in pairs]
    if len(optional) > 1:
        row_bytes = 8 if m7 else 16
        ranked = sorted(optional, key=lambda p: (p.area * (p.inputs + 16) > _SMALL_FOOTPRINT,
                                                -(p.area % row_bytes != 0), p.macs))
        split = [p for p in ranked if (p.area * (p.inputs + 16) <= _SMALL_FOOTPRINT
                                       or p.area % row_bytes)][:min(len(ranked) - 1, 12)]
        _add(choices, "partial", [f"-DNN_GRAPH_SPLIT_{p.index}=1" for p in split], split, "separate")


def variants(meta: dict, source: bytes, core: str) -> dict:
    """Propose single-factor and joint plans, never a Cartesian search over the graph."""
    if core not in {"m4", "m7", "a35", "a53"}:
        return {}
    choices = _patch_trials(meta, source)
    if core == "m4" or b"NN_GRAPH_SHORT_DOT" not in source:
        return choices
    sites = _sites(meta, source)
    if not sites:
        return choices
    m7 = core == "m7"
    calls = {int(i) for i in re.findall(rb"graph_q28_conv\(&graph_cfg_(\d{1,10}),", source)}
    transpose = {int(i) for i in re.findall(rb"!defined\(NN_GRAPH_PLANAR_(\d{1,10})\)", source)}
    pairs = {int(i) for i in re.findall(rb"!defined\(NN_GRAPH_SPLIT_(\d{1,10})\)", source)}
    active = [p for i, p in sites.items() if i in calls and i not in pairs]

    # A short plane leaves no complete 16-position vector. Try a fixed C loop
    # and a deinterleaving NEON dot. M7 must first release the transpose site.
    short = [p for p in active if p.area in (4, 9) and p.inputs >= 16]
    if short:
        flags = []
        if m7:
            releases = sorted((p for p in short if p.index in transpose),
                              key=lambda p: -p.macs)[:_MAX_LOCAL_FLAGS]
            if len(releases) == len(transpose):
                releases = releases[:-1]
            flags = [f"-DNN_GRAPH_PLANAR_{p.index}=1" for p in releases]
            short = [p for p in short if p.index not in transpose or p in releases]
        _add(choices, "shortc", flags + ["-DNN_GRAPH_SHORT_DOT=1"], short, "fixed_c")
        if not m7 and b"#define GRAPH_NEON_CANDIDATE 1" in source:
            _add(choices, "shortvec", ["-DNN_GRAPH_SHORT_DOT=2"], short, "short_neon")

    if m7:
        moved = [p for p in active if p.index in transpose and p.area >= 4]
        _add(choices, "block", ["-DNN_GRAPH_BLOCK_TRANSPOSE=1"], moved, "transpose4_dsp")
        # Two bytes of traffic per input for a transpose. Rank by the extra
        # traffic per output, then prefer changing high-traffic sites.
        cold = sorted((p for p in moved if p.area >= 16 and p.outputs <= 64),
                      key=lambda p: (p.outputs, -p.input_bytes))[:_MAX_LOCAL_FLAGS]
        if len(cold) == len(transpose):
            cold = cold[:-1]
        _add(choices, "direct", [f"-DNN_GRAPH_PLANAR_{p.index}=1" for p in cold], cold, "planar_dsp")
    elif b"#define GRAPH_INPUT_REUSE" in source and b"NN_GRAPH_COST_PANEL" in source:
        panel = [p for p in sites.values() if p.area >= 16 and p.inputs % 4 == 0]
        _add(choices, "reuse", ["-DNN_GRAPH_USE_INPUT_PANEL=1", "-DNN_GRAPH_COST_PANEL=1"],
            panel, "reuse_if_amortized")

    _pipeline_trials(choices, sites, pairs, m7)

    # Test interactions with the layout. Each constituent remains measurable.
    parts = [choices[k] for k in ("shortc" if m7 else "shortvec", "block" if m7 else "reuse",
                                  "partial") if k in choices]
    if len(parts) > 1:
        choices["joint"] = {
            "switches": [flag for part in parts for flag in part["switches"]],
            "layer_overrides": [row for part in parts for row in part["layer_overrides"]],
        }
    return dict(list(choices.items())[:_MAX_TRIALS])
