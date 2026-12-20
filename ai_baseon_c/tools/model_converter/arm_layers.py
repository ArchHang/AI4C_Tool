"""Bounded, compile-time choices for the Q28 Arm convolution scheduler."""

from dataclasses import dataclass
from .model_types import ConversionError


@dataclass(frozen=True)
class _Window:
    """Layer index is the original graph index, even when neighbors are fused."""

    index: int
    name: str
    macs: int
    packed: bool
    pool3: bool


def _windows(meta: dict, source: bytes) -> list[_Window]:
    """Accept only existing nodes. Never use names or compiler flags from the manifest."""
    raw = meta["q28"]["kernel_candidates"].get("layer_windows")
    nodes = meta["nodes"]
    if (not isinstance(raw, list) or not raw or len(raw) > len(nodes)
            or b"#define GRAPH_LAYER_SCHEDULE 1" not in source):
        raise ConversionError("Re-export an integer-rescaled INT8 graph with convolution windows")
    seen = set()
    windows = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ConversionError("Invalid layer candidate")
        index = entry.get("index")
        macs = entry.get("macs")
        if (type(index) is not int or not 0 <= index < len(nodes) or index in seen
                or nodes[index]["op"] not in ("conv1d", "conv2d")
                or not isinstance(entry.get("name"), str) or entry["name"] != nodes[index].get("name")
                or type(macs) is not int or macs <= 0
                or type(entry.get("packed")) is not bool or type(entry.get("pool3")) is not bool
                or type(entry.get("width")) is not int or entry["width"] not in (3, 5, 7)):
            raise ConversionError("Inconsistent layer candidate in manifest")
        if entry["pool3"] and (entry["packed"] or meta["q28"]["mode"] != "dynamic"
                               or nodes[index]["op"] != "conv2d" or entry["width"] != 3):
            raise ConversionError("Invalid fused convolution candidate")
        windows.append(_Window(index, entry["name"], macs, entry["packed"], entry["pool3"]))
        seen.add(index)
    return sorted(windows, key=lambda w: w.index)


def variants(meta: dict, source: bytes, core: str, level: str) -> dict:
    """Return fixed macro choices. MAC counts prioritize trials, never predict latency.

    At most six extra objects are compiled. Other layers keep their original
    eligibility checks, including depthwise, resizing and accumulator replay.
    """
    if level == "Os":
        raise ConversionError("Layer scheduling requires -O2 or -O3")
    windows = _windows(meta, source)
    fused = [w for w in windows if w.pool3]
    packed = [w for w in windows if w.packed]
    result = {}
    # Preserve the original search for exports without the strip switches.
    # Whole-graph controls compete with, and are not credited to, layer overrides.
    tune_strip = bool(packed) and b"#ifndef NN_GRAPH_STRIP_COLUMNS" in source
    if tune_strip:
        short = ["-DNN_GRAPH_STRIP_COLUMNS=4"]
        result["strip4"] = {"switches": short}
        if fused:
            result["pool3_all_strip4"] = {"switches": short + ["-DNN_GRAPH_POOL3_LAYER=-1"]}
        if meta["q28"]["mode"] == "dynamic":
            result["strip4x8"] = {"switches": short + ["-DNN_GRAPH_PACK_CHANNELS=8"]}
        if len(windows) > len(packed) and not fused:
            result["strip4_plain"] = {"switches": short + ["-DNN_GRAPH_USE_WINDOW=0"]}

    def add(plain=None, dsp=None, pool=None, *, ordinary=False):
        if len(result) >= 6:
            return
        flags, changes, names = [], [], []
        for layer, kernel in ((plain, "plain"), (dsp, "dsp"), (pool, "pool3")):
            if layer is None:
                continue
            names.append(f"{kernel}{layer.index}")
            flags.append(f"-DNN_GRAPH_{kernel.upper()}_LAYER={layer.index}")
            changes.append({"index": layer.index, "node": layer.name, "kernel": kernel})
        if ordinary:
            flags.append("-DNN_GRAPH_USE_WINDOW=0")
            names.append("plain")
        result["_".join(names)] = {"switches": flags, "layer_overrides": changes}

    if fused:
        # Include a uniform control so the gain from a new kernel is not
        # attributed to choosing an individual layer.
        result["pool3_all"] = {"switches": ["-DNN_GRAPH_POOL3_LAYER=-1"]}
        if len(fused) > 1 and not tune_strip:
            heavy = max(fused, key=lambda w: w.macs)
            for layer in (fused[0], heavy, fused[-1], fused[len(fused) // 2]):
                add(pool=layer)
            add(pool=heavy, ordinary=True)
    if packed:
        light = min(packed, key=lambda w: w.macs)
        heavy = max(packed, key=lambda w: w.macs)
        # M7 leaves static strips off by default. Enable the already
        # allocated strips on the other layers while isolating the exception.
        add(dsp=light)
        add(dsp=heavy)
        if tune_strip and len(fused) > 1:
            add(pool=max(fused, key=lambda w: w.macs))
        free = next((w for w in windows if not w.packed), None)
        if free is not None:
            add(plain=free, dsp=light)
        if len(packed) > 1:
            other = next(w for w in packed if w != light)
            add(plain=light, dsp=other)
        add(plain=light)
        add(plain=heavy)
        if core == "m7" and meta["q28"]["mode"] == "static":
            for candidate in result.values():
                candidate["switches"].append("-DNN_GRAPH_STATIC_PACK=1")
    if not fused and not packed:
        if len(windows) < 2:
            raise ConversionError("At least two switchable windows are needed for a mixed schedule")
        for layer in sorted(windows, key=lambda w: -w.macs)[:3]:
            add(plain=layer)
            add(dsp=layer)
    return result


def joint_variants(meta: dict, source: bytes, core: str, level: str) -> dict:
    """Cross the packing geometry with every applicable all-pool policy.

    A replay layout can lose its last eligible window. It still deserves
    testing with the ordinary global kernels, even without layer overrides.
    """
    raw = meta["q28"]["kernel_candidates"].get("layer_windows")
    if not raw:
        return {}
    windows = _windows(meta, source)
    packed = any(w.packed for w in windows)
    fused = any(w.pool3 for w in windows)
    if not packed and not fused and len(windows) < 2:
        return {}
    choices = variants(meta, source, core, level)
    if packed and meta["q28"]["mode"] == "dynamic":
        choices["strip8x8"] = {"switches": ["-DNN_GRAPH_PACK_CHANNELS=8"]}
        if fused:
            for name in ("strip8x8", "strip4x8"):
                flags = choices[name]["switches"] + ["-DNN_GRAPH_POOL3_LAYER=-1"]
                choices["pool3_all_" + name] = {"switches": flags}
    return choices
