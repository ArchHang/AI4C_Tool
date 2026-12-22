"""Rank compiled dense kernels by relative warm latency on calibrated Arm targets.

Only the offline converter uses this module. The runtime, generated model and
measurement identity are independent of the ranking. See docs/algorithms.md
for the fit, validation split and the domain where this forecast is useful.
"""

from __future__ import annotations

from math import exp


# Paired log-cycle differences. The first eight terms describe projection
# shapes and loop coverage. Only the A35 fit uses four object-code counters.
_PROFILES = {
    "m7": ("Arm GCC 14.3.1", (
        -0.058399, 0.0, 0.0, -0.006370, 0.015239, 0.045526, 0.050164, 0.020802,
    )),
    "a35": ("Arm GCC 11.2.0", (
        -0.053143, -0.180572, 0.019104, -0.013116, -0.006525, 0.069453,
        -0.057960, 0.207360, 0.055800, 0.005836, -0.026607, -0.033588,
    )),
}
_MIN_LOG_GAIN = 0.01
_LARGE_MATRIX = 16 * 1024


def _supported(layers: list[dict], nodes: list[dict]) -> bool:
    """Accept only a single chain of projections with a float output head."""
    if not 2 <= len(layers) <= 4 or len(nodes) != 2 * len(layers) - 1:
        return False
    for index, node in enumerate(nodes):
        layer = layers[index // 2]
        if (node.get("op") != ("relu" if index % 2 else "linear")
                or node.get("inputs") != [index - 1]
                or node.get("shape") != [1, layer["outputs"]]):
            return False
        if index % 2:
            continue
        if (layer["index"] != index or layer["replay"]
                or layer["rescaled"] != (index < len(nodes) - 1)
                or not 1 <= layer["width"] <= 1024 or not 4 <= layer["outputs"] <= 512
                or (index and layer["width"] != layers[index // 2 - 1]["outputs"])):
            return False
    return (layers[0]["width"] >= 32 and layers[-1]["outputs"] == 5
            and sum(item["width"] * item["outputs"] for item in layers) <= 65536)


def _features(core: str, layers: list[dict], row: dict) -> tuple[float, ...]:
    """Count fractions of the projection work covered by each reuse path."""
    kernel = row.get("kernel", row["id"])
    overrides = {item["index"]: item["rows"]
                 for item in row.get("layer_overrides", ())}
    total = sum(item["width"] * item["outputs"] for item in layers)
    features = [0.0] * 8
    for item in layers:
        width, outputs = item["width"], item["outputs"]
        if not item["can_pair"] or kernel == "single":
            continue
        rows = overrides.get(item["index"], item["default_rows"])
        if kernel in ("pair", "pair8"):
            rows = 2
        if rows == 1:
            continue
        # Only complete pairs share an input. A group of four may also have
        # a pair and an odd scalar tail. Never credit either to the quad loop.
        fraction = width * (outputs // 2 * 2) / total
        quad = width * (outputs // 4 * 4) / total if rows == 4 else 0
        features[0] += fraction
        features[1] += quad
        features[2] += fraction * (kernel == "pair8")
        if core == "m7":
            features[3] += fraction * (width % 4 != 0)
            features[4] += fraction * (width < 64)
            features[5] += fraction * (width * outputs > _LARGE_MATRIX)
            features[6] += fraction * (width > 512 and width * outputs > _LARGE_MATRIX)
            features[7] += fraction * (len(layers) > 2)
        else:
            features[3] += fraction * (width % 16 != 0)
            features[4] += fraction * (width % 16 >= 8 and kernel == "pair8")
            features[5] += quad * (outputs < 16)
            features[6] += quad * (width * outputs > _LARGE_MATRIX)
    if core == "a35" and features[1]:
        # Coexistence of the quad loop and non-aligned two-row work.
        features[7] = features[3]
    if core == "a35":
        features.extend((
            row["code_bytes"] / 8192,
            row["sp_relative_instructions"] / 128,
            (row["dual_mac_instructions"] + row["neon_widen_or_dot_instructions"]) / 100,
            row["max_frame_bytes"] / 128,
        ))
    return tuple(features)


def _admissible(core: str, kernel: str, base: tuple, trial: tuple) -> bool:
    """Restrict changes to contrasts supported by grouped validation."""
    if core == "m7":
        # Expand reuse on small matrices only. Do not disable an existing
        # paired layer or introduce a second large weight stream.
        return kernel == "pair" and trial[5] == base[5]
    # NEON tail costs were repeatable when mixed with a four-row loop.
    return base[7] > 0 and kernel in ("pair", "pair8", "single")


def choose(study: dict, allowed: list[dict], baseline: dict, nodes: list[dict]) -> dict:
    """Rank eligible objects in the original layout without changing their IDs."""
    report = {"model": "arm_dense_v1", "baseline": baseline["id"], "status": "fallback"}
    study["prediction"] = report
    core = study["core"]
    profile = _PROFILES.get(core)
    if (profile is None or study["compiler"] != profile[0] or "-O3" not in study["flags"]
            or study.get("policy") != "dynamic" or study.get("precision") != "int8"):
        report["reason"] = "uncalibrated_target"
        return baseline

    key = baseline.get("layout")
    layout = study["layouts"][key] if key is not None else study
    layers = layout.get("hardware", {}).get("dense_layers", [])
    if (baseline.get("kernel", baseline["id"]) != "default"
            or layout.get("extra_macs", 0) or not _supported(layers, nodes)):
        report["reason"] = "outside_calibration"
        return baseline

    reference = _features(core, layers, baseline)
    scores = []
    options = []
    for row in allowed:
        if row.get("layout") != key:
            continue
        kernel = row.get("kernel", row["id"])
        if kernel not in ("default", "single", "pair", "pair8") and not kernel.startswith("narrow"):
            continue
        vector = _features(core, layers, row)
        delta = sum(w * (x - r) for w, x, r in zip(profile[1], vector, reference))
        eligible = row is baseline or _admissible(core, kernel, reference, vector)
        scores.append({"id": row["id"], "relative_cycles": round(exp(delta), 6),
                       "eligible_for_prediction": eligible})
        if eligible and delta < -_MIN_LOG_GAIN:
            options.append((delta, row))
    report.update(candidates=scores, min_log_gain=_MIN_LOG_GAIN)
    if options:
        report.update(status="predicted", reason="relative_gain")
        return min(options, key=lambda item: (item[0], item[1]["id"]))[1]
    report.update(status="retained", reason="insufficient_evidence")
    return baseline
