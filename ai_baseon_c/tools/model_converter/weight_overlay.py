"""Experimental lossless overlays for a fresh, trusted AI4C portable C export.

Use only generated packages. This tool never executes input source and never
changes the original package. Link and validate before accepting an overlay.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

if __package__:
    from .weight_stream import Choice, layouts, pack, unpack
else:
    from weight_stream import Choice, layouts, pack, unpack  # type: ignore[no-redef]

ARRAY = re.compile(
    r"^static const int8_t (?P<name>graph_param_\d+_q|ai_model_(?:conv\d+_weight|fc\d+_weight|w_ih|w_hh|out_weight)_q)"
    r"\[(?P<count>\d+)\] = \{\n(?P<body>[\d,\s-]+)\};",
    re.M,
)
DENSE = re.compile(
    r"(static const graph_dense_t graph_cfg_(\d+) = \{\d+, (\d+), (\d+)[^;{}]*)(\};)"
)
DESC = re.compile(r"(?m)^(?P<indent>[ \t]*)static const \w+_t \w+\s*=\s*\{[^;]*?\};")
USES = re.compile(r"\b(graph_param_\d+_q|ai_model_\w+_q)\b")
Json = dict[str, Any]


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Array:
    """One final emitted array, including its consumer identities."""

    name: str
    data: np.ndarray
    choices: list[Choice]
    nodes: tuple[int, ...]

    @property
    def best(self) -> Choice:
        return min(self.choices, key=lambda c: c.size)

    @property
    def ram(self) -> int:
        return (self.data.size + 7) // 8 * 8

    def describe(self) -> Json:
        return dict(
            name=self.name,
            bytes=self.data.size,
            zeros=int(self.data.size - np.count_nonzero(self.data)),
            sha256=_hash(self.data.tobytes()),
            eligible_linear_nodes=self.nodes,
            best=self.best.label,
            costs={c.label: c.size for c in self.choices},
        )


def _eligible(source: str, meta: Json) -> dict[str, tuple[int, ...]]:
    """Allow only verified row-major uses with signed inputs and no recompute."""
    if any(
        key in source
        for key in (
            "#define GRAPH_U8_HEAD",
            "#define GRAPH_SPARSE_FC",
            "#define GRAPH_NEON_PANEL8",
            "GRAPH_MATRIX_TAGGED",
        )
    ):
        return {}
    tail = source[source.index("int32_t ai_model_init(") :]
    dims = {i: int(d) * int(o) for _, i, d, o, _ in DENSE.findall(tail)}
    if not dims:
        dims = {i: int(d) * int(o) for _, i, d, o, _ in DENSE.findall(source)}
    uses: dict[str, list[int]] = {}
    pattern = r"static const graph_(filter_int8|q28_filter)_t (filter|fixed)_(\d+) = \{\s*(graph_param_\d+_q),([^;]+)\};"
    for kind, prefix, i, sym, rest in re.findall(pattern, tail):
        if i not in dims or meta["nodes"][int(i)]["op"] != "linear":
            continue
        if kind == "q28_filter":
            if "graph_sparse_begin(filter->weights, cfg)" not in source:
                continue
            if not re.search(r",\s*NULL,\s*NULL,\s*0,\s*0,\s*GRAPH_DYN_", rest):
                continue
            callee = "graph_q28_linear"
        else:
            if "graph_sparse_begin(params->weights, cfg)" not in source:
                continue
            callee = "graph_linear_int8"
        if not re.search(rf"{callee}\(&graph_cfg_{i},[^;]+&{prefix}_{i},", tail):
            continue
        if len(re.findall(rf"&{prefix}_{i}\b", tail)) != 1:
            continue
        if f"{sym}[{dims[i]}] =" not in source:
            continue
        uses.setdefault(sym, []).append(int(i))
    return {
        s: tuple(ids)
        for s, ids in uses.items()
        if len(ids) == len(re.findall(rf"\b{s}\b", tail))
    }


def inspect(source: str, meta: Json) -> list[Array]:
    """Read the final physical INT8 codes. Non-applicable packages stay dense."""
    if meta.get("precision") != "int8" or meta.get("activation_policy") != "dynamic":
        return []
    if (
        meta["prefix"] != "ai_model"
        or "AI4C_STARTUP_CACHE" in source
        or "AI4C_EXACT_DOT" in source
    ):
        raise ValueError("requires a fresh default-prefix export")
    if meta.get("weight_cache", {}).get("policy", "none") != "none":
        raise ValueError("disable any previous weight cache")
    budget = meta.get("model_budget", {})
    if (
        meta.get("bundled_runtime", {}).get("target") != "portable"
        or meta.get("optimization", {}).get("goal") != "balanced"
        or budget.get("usage") != "once"
        or budget.get("instances") != 1
        or budget.get("ram_regions")
        or "#define GRAPH_SPARSE_FC" in source
    ):
        raise ValueError("unsupported package layout, target or lifetime")
    permitted = _eligible(source, meta) if meta["architecture"] == "graph" else {}
    seen = set()
    arrays = []
    for m in ARRAY.finditer(source):
        key = m["name"]
        if key in seen:
            raise ValueError("conditional panel or duplicate array")
        seen.add(key)
        body = m["body"].rstrip().removesuffix(",")
        values = np.fromstring(body, dtype=np.int32, sep=",")
        if (
            values.size != int(m["count"])
            or not values.size
            or values.min() < -128
            or values.max() > 127
        ):
            raise ValueError("unrecognized signed initializer")
        x = values.astype(np.int8)
        arrays.append(Array(key, x, layouts(x), permitted.get(key, ())))
    return arrays


def _selected(arrays: list[Array], limit: int, direct: bool) -> dict[str, Array]:
    if not 0 <= limit <= 0x7FFFFFFF or (direct and limit):
        raise ValueError("direct mode requires zero cache")
    out = {}
    for item in sorted(arrays, key=lambda a: (a.best.size / a.data.size, a.name)):
        if item.data.size - item.best.size < 32:
            continue
        if direct:
            if not item.nodes or item.data.size < 1024:
                continue
        elif limit >= item.ram:
            limit -= item.ram
        else:
            continue
        out[item.name] = item
    return out


def _declare(name: str, stream: bytes) -> str:
    lines = [f"static const int8_t {name}[{len(stream)}] = {{"]
    data = np.frombuffer(stream, np.int8)
    for i in range(0, len(stream), 1024):
        values = data[i : i + 1024].tolist()
        lines.extend(
            "    " + ", ".join(map(str, values[j : j + 16])) + ","
            for j in range(0, len(values), 16)
        )
    return "\n".join([*lines, "};"])


def _once(code: str, mark: str, replacement: str) -> str:
    if code.count(mark) != 1:
        raise ValueError("unexpected generated layout at " + mark[:40])
    return code.replace(mark, replacement, 1)


def _direct(code: str, picks: dict[str, Array], reader: str) -> str:
    tags = {str(i): a.best.size for a in picks.values() for i in a.nodes}
    marker = "#if defined(GRAPH_SPARSE_FC)"
    if marker not in code:
        raise ValueError("missing graph hook")
    code = code.replace(marker, "#define GRAPH_SPARSE_FC 1\n" + marker, 1)
    end = "} graph_dense_t;"
    code = _once(code, end, end + "\n#define AI4C_EXACT_DOT 1\n" + reader)

    def field(m: re.Match[str]) -> str:
        return m[1] + ", .sparse_bytes = " + str(tags.get(m[2], 0)) + m[5]

    return DENSE.sub(field, code)


def _cache(
    code: str, header: str, picks: dict[str, Array], reader: str
) -> tuple[str, str]:
    """Keep restored data inside the instance, with no global mutable pointer."""
    fields = []
    calls = []
    for key, item in picks.items():
        fields.append(f"    int8_t saved_{key}[{item.ram}];")
        calls.append(
            f"    ai4c_restore(workspace->saved_{key}, stream_{key}, {item.data.size}u);"
        )
    end = "} ai_model_workspace_t;"
    header = _once(header, end, "\n".join([*fields, end]))
    init = "int32_t ai_model_init("
    head, tail = code.split(init)
    if any(f"stream_{k}[" not in head for k in picks):
        raise ValueError("late declaration")
    moved = []

    def local(m: re.Match[str]) -> str:
        if not (set(USES.findall(m[0])) & picks.keys()):
            return m[0]
        s = m[0].replace("static const ", "const ", 1)
        if m["indent"]:
            return s
        if not re.match(
            r"const (conv2d_filter_i8|(?:rnn|lstm)_(?:int8_param|out_int8))_t ", s
        ):
            raise ValueError("unsupported global descriptor")
        moved.append("    " + s)
        return ""

    tail = DESC.sub(local, tail)
    if moved:
        signature = re.search(r"static int32_t ai_model_infer_int8\([^;]+?\n\{", tail)
        if not signature:
            raise ValueError("no private entry")
        tail = _once(tail, signature[0], signature[0] + "\n" + "\n".join(moved))
    used = set()

    def use(m: re.Match[str]) -> str:
        if m[0] not in picks:
            return m[0]
        used.add(m[0])
        return "workspace->saved_" + m[0]

    tail = USES.sub(use, tail)
    if used != picks.keys():
        raise ValueError("missing reference")
    clear = "memset(workspace, 0, sizeof(*workspace));"
    tail = _once(tail, clear, clear + "\n" + "\n".join(calls))
    # An exported single-call graph can also expose a streaming API. Its reset
    # clears the embedded workspace, including the newly appended weight cache.
    reset = "int32_t ai_model_stream_reset("
    if reset in tail:
        start = tail.index(reset)
        stop = tail.index("\n}", start)
        block = tail[start:stop]
        if "memset(stream, 0, sizeof(*stream));" not in block or (
            "ai_model_workspace_t workspace;" not in header
        ):
            raise ValueError("unsupported stream workspace layout")
        block = _once(
            block,
            "return CNN_NORMAL;",
            "return ai_model_init(&stream->workspace, sizeof(stream->workspace));",
        )
        tail = tail[:start] + block + tail[stop:]
    return head + "#define AI4C_STARTUP_CACHE 1\n" + reader + "\n" + init + tail, header


@dataclass(frozen=True)
class Package:
    """Read-only source snapshot. Reuse it for all budget arms."""

    source: str
    header: str
    meta: Json
    arrays: list[Array]

    @classmethod
    def load(cls, directory: Path) -> Package:
        source = (directory / "model.c").read_text("utf-8")
        header = (directory / "model.h").read_text("utf-8")
        meta = json.loads((directory / "manifest.json").read_bytes())
        return cls(source, header, meta, inspect(source, meta))

    def generate(self, limit: int, *, direct: bool = False) -> tuple[str, str, Json]:
        """Prepare a two-file overlay. The original manifest is not a new budget."""
        budget = self.meta.get("model_budget", {})
        ceiling = budget.get("context_limit_bytes")
        if ceiling is not None and limit > max(0, ceiling - budget["context_bytes"]):
            raise ValueError("requested cache exceeds the declared context limit")
        maximum = budget.get("ram_budget_bytes")
        if maximum is not None and limit > max(
            0, maximum - budget["ram_required_bytes"]
        ):
            raise ValueError("requested cache exceeds the declared RAM budget")
        picks = _selected(self.arrays, limit, direct)
        payload = {}
        for k, a in picks.items():
            buf = pack(a.data, a.best)
            if not np.array_equal(unpack(buf, a.data.size), a.data):
                raise ValueError("round trip failed")
            payload[k] = buf
        code = self.source
        header = self.header
        if picks:
            reader = Path(__file__).with_name("weight_stream.h").read_text("utf-8")

            def rewrite(m: re.Match[str]) -> str:
                name = m["name"]
                if name not in payload:
                    return m[0]
                return _declare(name if direct else "stream_" + name, payload[name])

            code = ARRAY.sub(rewrite, code)
            if direct:
                code = _direct(code, picks, reader)
            else:
                code, header = _cache(code, header, picks, reader)
        saved = sum(a.data.size - a.best.size for a in picks.values())
        info = dict(
            checkpoint=self.meta["checkpoint_sha256"],
            original_c_lf=_hash(self.source.encode()),
            source_c_lf=_hash(code.encode()),
            source_h_lf=_hash(header.encode()),
            mode="direct" if direct else "startup",
            budget=limit,
            workspace_added=0 if direct else sum(i.ram for i in picks.values()),
            bytes_saved=saved,
            parameter_bytes=self.meta["parameter_bytes"] - saved,
            selected={
                k: dict(
                    layout=a.best.label, bytes=a.best.size, sha256=_hash(payload[k])
                )
                for k, a in picks.items()
            },
        )
        return code, header, info


def main() -> None:
    """Write an opt-in trial, never overwrite a package or claim board acceptance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cache-bytes", type=int)
    group.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    pkg = Package.load(args.export)
    code, header, status = pkg.generate(args.cache_bytes or 0, direct=args.direct)
    args.output.mkdir(exist_ok=False)
    if status["selected"]:
        for name, content in (("model.c", code), ("model.h", header)):
            (args.output / name).write_text(content, encoding="utf-8", newline="\n")
    status["arrays"] = [a.describe() for a in pkg.arrays]
    required = pkg.meta.get("model_budget", {}).get("ram_required_bytes")
    if required is not None:
        status["ram_before_stack_and_io"] = required + status["workspace_added"]
    status["status"] = (
        "trial_relink_and_validate" if status["selected"] else "unchanged_use_original"
    )
    (args.output / "overlay.json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8"
    )
    print(status["status"])


if __name__ == "__main__":
    main()
