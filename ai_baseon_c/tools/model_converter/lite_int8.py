"""Export fixed INT8 LiteRT graphs to a self-contained C99 inference package."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import lite_channels, lite_graph, lite_plan
from .errors import ConversionError

_ROOT = pathlib.Path(__file__).parent
_HEADER = """/**
 * @file model.h
 * @brief 已量化图的单帧接口。工作区由调用者独占，输入为原图 HWC 有符号字节的位模式。
 */
#ifndef AI4C_LITE_MODEL_H_
#define AI4C_LITE_MODEL_H_

#include <stddef.h>
#include <stdint.h>

#define AI_MODEL_INPUT_ELEMENTS @INPUT@u
#define AI_MODEL_OUTPUT_ELEMENTS @OUTPUT@u
#define AI_MODEL_WORKSPACE_BYTES @SPACE@u

typedef struct ai_model_workspace {
    int8_t buffer[AI_MODEL_WORKSPACE_BYTES];
} ai_model_workspace_t;

#ifdef __cplusplus
extern "C" {
#endif

/** @brief 返回每个并发实例需要的字节数。 */
size_t ai_model_workspace_size(void);

/** @brief 检查工作区地址与容量，成功返回零。 */
int32_t ai_model_init(ai_model_workspace_t *workspace, size_t bytes);

/** @brief 输入元素个数必须精确匹配。浮点分数、输入和工作区均不得重叠。 */
int32_t ai_model_run_int8(const uint8_t *input, size_t count, float *scores, size_t capacity,
                          ai_model_workspace_t *workspace);

#ifdef __cplusplus
}
#endif

#endif
"""

_ENTRY = """size_t ai_model_workspace_size(void)
{
    return AI_MODEL_WORKSPACE_BYTES;
}

int32_t ai_model_init(ai_model_workspace_t *workspace, size_t bytes)
{
    if (workspace == NULL || bytes < sizeof(*workspace)) {
        return -1;
    }

    return 0;
}

/** @brief 按距离检查活跃区间，避免构造超出地址空间的末尾指针。 */
static int32_t lite_overlap(const void *a, size_t a_size, const void *b, size_t b_size)
{
    const uintptr_t x = (uintptr_t)a;
    const uintptr_t y = (uintptr_t)b;

    return x <= y ? y - x < a_size : x - y < b_size;
}

int32_t ai_model_run_int8(const uint8_t *input, size_t count, float *scores, size_t capacity,
                          ai_model_workspace_t *workspace)
{
    const size_t score_size = AI_MODEL_OUTPUT_ELEMENTS * sizeof(float);

    if (input == NULL || scores == NULL || workspace == NULL ||
        count != AI_MODEL_INPUT_ELEMENTS || capacity < AI_MODEL_OUTPUT_ELEMENTS) {
        return -1;
    }

    if (lite_overlap(input, count, workspace, sizeof(*workspace)) ||
        lite_overlap(scores, score_size, workspace, sizeof(*workspace)) ||
        lite_overlap(input, count, scores, score_size)) {
        return -1;
    }

    int8_t *arena = workspace->buffer;
    const int8_t *source = (const int8_t *)input;

@BODY@
    /* 最终接口才将带零点的原始编码转换为浮点分数。 */
    for (size_t i = 0u; i < AI_MODEL_OUTPUT_ELEMENTS; i++) {
        scores[i] = (float)((int32_t)arena[@FINAL@u + i] - (@ZERO@)) * @SCALE@f;
    }

    return 0;
}
"""


def export_lite_int8(
    checkpoint: pathlib.Path,
    output: pathlib.Path | None,
    *,
    workspace_bytes: int | None = None,
    stream: bool = True,
    compact_zero_channels: bool = False,
) -> dict[str, Any]:
    """Create a new, self-contained C99 package from an already quantized graph.

    Args:
        checkpoint: Trusted, signed INT8 TFLite model with constant weights.
        output: New directory with an existing parent, or None for planning only.
        workspace_bytes: Optional upper bound excluding stack, caller input and output.
        stream: Limit the number of simultaneously live expansion channels.
        compact_zero_channels: Remove private depthwise outputs proven to encode real zero.

    Returns:
        Identity, I/O encoding, storage and per-step allocation manifest.

    Raises:
        ConversionError: Unsupported graph, precision or workspace constraint.
        OSError: Reading or publishing the package failed.
    """
    if output is not None and (output.exists() or output.is_symlink()):
        raise FileExistsError(output)
    if workspace_bytes is not None and (type(workspace_bytes) is not int or workspace_bytes <= 0):
        raise ConversionError("workspace_bytes must be a positive integer")
    with checkpoint.open("rb") as file:
        data = file.read(lite_graph.MAX_FILE_BYTES + 1)

    nodes = lite_graph.read_graph(data)
    if compact_zero_channels:
        nodes, removed = lite_channels.compact(nodes)
    plan = lite_plan.schedule(nodes, stream, workspace_bytes)
    if workspace_bytes is not None and plan.peak > workspace_bytes:
        raise ConversionError(f"INT8 plan needs {plan.peak} bytes (limit {workspace_bytes})")
    # Planning and publication must reject the same unsupported scale ratios.
    additions = {node.output.key: _addition(node) for node in nodes if node.op == "add"}
    record = _manifest(data, plan, stream)
    if compact_zero_channels:
        record["zero_channels"] = removed
    if output is None:
        return record
    first, last = nodes[0].inputs[0], nodes[-1].output
    header = (
        _HEADER.replace("@INPUT@", str(first.size))
        .replace("@OUTPUT@", str(last.size))
        .replace("@SPACE@", str(plan.peak))
    )
    source = _emit(plan, additions)
    record["sha256"] = {
        k: hashlib.sha256(v.encode()).hexdigest()
        for k, v in (("model.h", header), ("model.c", source))
    }

    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        package = pathlib.Path(folder) / "package"
        package.mkdir()
        for name, content in (
            ("model.h", header),
            ("model.c", source),
            ("manifest.json", json.dumps(record, indent=2) + "\n"),
        ):
            (package / name).write_bytes(content.encode())
        package.rename(output)
    return record


def _manifest(data: bytes, plan: lite_plan.Schedule, stream: bool) -> dict[str, Any]:
    def tensor(t: lite_graph.Tensor) -> dict[str, Any]:
        shape = [1, t.h, t.w, t.c] if t.rank == 4 else [1, t.c]
        return {"shape": shape, "scale": t.scale, "zero_point": t.zero}

    steps = []
    for i, step in enumerate(plan.steps):
        steps.append(
            {
                "op": step.node.op,
                "inputs": [x.key for x in step.node.inputs],
                "output": step.output.key,
                "offset": plan.offsets[step.output.key],
                "output_bytes": step.output.size,
                "scratch": plan.scratch[i],
                "producer": step.node.output.key,
                "paired_depthwise": step.depth is not None,
                "channel_group": plan.groups[i],
            }
        )
    return {
        "format": "ai4c_lite_int8_v1",
        "checkpoint_sha256": hashlib.sha256(data).hexdigest(),
        "input": tensor(plan.steps[0].node.inputs[0]),
        "output": tensor(plan.steps[-1].output),
        "encoding": "int8 NHWC bytes, float32 dequantized output",
        "stream": stream,
        "workspace_bytes": plan.peak,
        "steps": steps,
        "rounding": {"conv": "double", "depth": "double", "dense": "single"},
    }


def _range(node: lite_graph.Node) -> str:
    return f"{{{node.output.zero}, {node.low}, {node.high}}}"


def _scale(pair: tuple[int, int]) -> str:
    return f"{{{pair[0]}, {pair[1]}}}"


def _filter(node: lite_graph.Node) -> str:
    src, dst = node.inputs[0], node.output
    h, w, c = (1, 1, src.size) if node.op == "dense" else (src.h, src.w, src.c)
    conv = node.conv
    assert conv is not None
    plane = pitch = 0
    kernel = conv.kernel
    if node.op == "depth":
        rows, pitch = lite_plan.plane_shape(node)
        plane = rows * pitch
        raw = conv.weights.reshape(dst.c * kernel, kernel)
    else:
        raw = conv.weights.reshape(dst.c, -1)

    width = lite_plan.stride(raw.shape[1])
    weights = np.pad(raw, ((0, 0), (0, width - raw.shape[1]))).ravel()
    key = dst.key
    lines = [f"static const int8_t lite_weights_{key}[] = {{"]
    for pos in range(0, weights.size, 16):
        lines.append("    " + ", ".join(map(str, weights[pos : pos + 16].tolist())) + ",")
    lines.extend(["};", "", f"static const int8_t lite_shifts_{key}[] = {{"])
    shifts = [str(shift if multiplier else -1) for multiplier, shift in conv.multiplier]
    for pos in range(0, len(shifts), 16):
        lines.append("    " + ", ".join(shifts[pos : pos + 16]) + ",")
    lines.extend(["};", "", f"static const lite_factors_t lite_channels_{key}[] = {{"])
    for bias, (multiplier, _) in zip(conv.bias, conv.multiplier):
        lines.append(f"    {{{bias}, {multiplier}}},")
    lines.extend(
        [
            "};",
            "",
            f"static const lite_filter_t lite_filter_{key} = {{",
            f"    lite_weights_{key}, lite_channels_{key}, lite_shifts_{key},",
            f"    {h}, {w}, {c}, {src.zero}, {dst.h}, {dst.w}, {dst.c},",
            f"    {kernel}, {conv.height}, {conv.stride}, {conv.top}, {conv.left}, {width}, {pitch}, {plane},",
            f"    {_range(node)}",
            "};",
            "",
        ]
    )
    return "\n".join(lines)


def _addition(node: lite_graph.Node) -> str:
    a, b = node.inputs
    twice = 2.0 * max(a.scale, b.scale)
    factors = [
        lite_graph.multiplier(x)
        for x in (a.scale / twice, b.scale / twice, twice / (1048576 * node.output.scale))
    ]
    if any(shift > 0 for _, shift in factors):
        raise ConversionError("Residual rescale exceeds supported range")
    return (
        f"static const lite_add_t lite_add_{node.output.key} = {{\n"
        f"    {', '.join(_scale(pair) for pair in factors)},\n"
        f"    {a.zero}, {b.zero}, {_range(node)}\n}};\n"
    )


def _emit(plan: lite_plan.Schedule, additions: dict[int, str]) -> str:
    external = plan.steps[0].node.inputs[0].key
    final = plan.steps[-1].output
    filters = [n for s in plan.steps for n in (s.node, s.depth) if n and n.conv]
    right_only = all(n.conv and n.conv.right_only for n in filters)
    full_range = all(n.low == -128 and n.high == 127 for n in filters)
    pair_safe = all(
        n.conv and np.min(n.conv.weights) >= -127 for n in filters if n.op == "conv"
    )
    has_add = bool(additions)
    declarations = [
        "/** @file model.c\n * @brief 离线规划的 INT8 图，生成时已验证累加上界。\n */",
        '#include "model.h"\n\n#define GRAPH_ALLOW_SIMD 1',
        f"#define LITE_RIGHT_ONLY {int(right_only)}\n#define LITE_FULL_RANGE {int(full_range)}",
        f"#define LITE_HAS_ADD {int(has_add)}",
        f"#define LITE_PAIR_SAFE {int(pair_safe)}",
        f"#define LITE_SHARE_CONV {int(sum(s.node.op == 'conv' for s in plan.steps) > 1)}",
        (_ROOT / "graph_arm.h").read_text(encoding="utf8").rstrip(),
        (_ROOT / "lite_kernels.h").read_text(encoding="utf8").rstrip(),
    ]
    body = []
    for i, step in enumerate(plan.steps):
        node, dst = step.node, step.output
        src = [
            "source" if t.key == external else f"arena + {plan.offsets[t.key]}" for t in node.inputs
        ]
        out = f"arena + {plan.offsets[dst.key]}"
        tmp = f"arena + {plan.scratch[i]}"
        key = node.output.key
        body.append(f"    /* {i + 1}. {node.op} → {dst.h} × {dst.w} × {dst.c} */")
        if node.op == "conv":
            declarations.append(_filter(node))
            partner = "NULL"
            if step.depth:
                declarations.append(_filter(step.depth))
                partner = f"&lite_filter_{dst.key}"
            args = f"&lite_filter_{key}, {partner}, {plan.groups[i]}"
            # Avoid one stack-resident compound literal per graph node.
            declarations.append(f"static const lite_block_t lite_block_{key} = {{{args}}};")
            body.append(
                f"    lite_convolve(&lite_block_{key}, {src[0]}, {out}, {tmp});"
            )
        elif node.op == "dense":
            declarations.append(_filter(node))
            body.append(f"    lite_dense(&lite_filter_{key}, {src[0]}, {out});")
        elif node.op == "depth":
            declarations.append(_filter(node))
            body.append(f"    lite_separate(&lite_filter_{key}, {src[0]}, {out}, {tmp});")
        elif node.op == "add":
            declarations.append(additions[key])
            body.append(
                f"    lite_residual(&lite_add_{key}, {src[0]}, {src[1]}, {out}, {dst.size});"
            )
        elif node.op == "max":
            assert node.pool is not None
            h, width = node.pool
            body.append(
                f"    lite_maximum({src[0]}, {out}, {node.inputs[0].w}, {dst.c},\n"
                f"                 {dst.h}, {h}, {width}, (lite_range_t){_range(node)});"
            )
        elif node.op == "pool":
            area = node.inputs[0].size // dst.c
            body.append(
                f"    lite_average({src[0]}, {out}, {area}, {dst.c}, (lite_range_t){_range(node)});"
            )
        elif node.op == "reshape":
            body.append(f"    (void)memcpy({out}, {src[0]}, {dst.size}u);")
        else:
            raise ConversionError(f"Unexpected op {node.op}")
        body.append("")
    entry = (
        _ENTRY.replace("@BODY@", "\n".join(body))
        .replace("@ZERO@", str(final.zero))
        .replace("@FINAL@", str(plan.offsets[final.key]))
        .replace("@SCALE@", repr(final.scale))
    )
    return "\n\n".join(line.rstrip() for line in declarations) + "\n\n" + entry


def main(argv: Sequence[str] | None = None) -> int:
    """Run the optional signed INT8 export without loading any model code."""
    parser = argparse.ArgumentParser(
        prog="convert_model.py --lite-int8", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path, nargs="?", help="New output directory")
    parser.add_argument(
        "--plan", action="store_true", help="Validate and plan without writing files"
    )
    parser.add_argument("--workspace-bytes", type=int)
    parser.add_argument(
        "--compact-zero-channels", action="store_true", help="Eliminate proven real-zero channels"
    )
    parser.add_argument(
        "--full-planes", action="store_true", help="Retain all intermediate channels"
    )
    args = parser.parse_intermixed_args(argv)
    if args.plan == (args.output is not None):
        parser.error("choose either --plan or a new output directory")
    try:
        result = export_lite_int8(
            args.checkpoint,
            args.output,
            workspace_bytes=args.workspace_bytes,
            stream=not args.full_planes,
            compact_zero_channels=args.compact_zero_channels,
        )
    except (OSError, ConversionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
