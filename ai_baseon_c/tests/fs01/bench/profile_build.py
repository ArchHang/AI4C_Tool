"""Instrument only temporary copies, with strict source anchors and unmodified controls."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

from build import HERE, VARIANTS, link_image

BENCH = Path(__file__).resolve().parent
MODELS = ("cnn", "dw", "rnn", "gru", "lstm")
NODES = re.compile(r"^    /\* 节点 (\d+)(?: 至 \d+)?，([a-z0-9_ +]+)。", re.M)


def instrument(package, folder):
    text = (package / "model.c").read_text(encoding="utf8")
    header = (package / "model.h").read_text(encoding="utf8")
    exports = re.findall(r"^(?:size_t|int32_t) (ai_model_\w+)\(", header, re.M)
    if "ai_model_run" not in exports:
        raise ValueError("expected the ai_model_run ABI")
    prefix = "".join(f"#define {fn} traced_{fn}\n" for fn in exports)
    labels = {0: "input", 10: "whole", 11: "empty"}
    recurrent = "graph_update_state(cfg, state);" in text

    def mark(match):
        node, title = match.groups()
        slot = len(labels) - 2
        labels[slot] = f"{node} {title}"
        return f"    bench_mark({slot});\n" + match.group()

    text = NODES.sub(mark, text)
    if 1 not in labels or 8 in labels:
        raise ValueError("unexpected layer layout")
    if recurrent:
        labels[1] += " projection / input encoding"
        labels[8] = "state update / copy"
        for token, slot in (("const size_t t = cfg->reverse ?", 1),
                            ("graph_update_state(cfg, state);", 8)):
            if text.count(token) != 1:
                raise ValueError(token)
            text = text.replace(token, f"bench_mark({slot});\n        " + token)
    elif package.name.endswith("int8"):
        labels[8] = "shared requantization"
        for token in ("graph_q28_pack(filter, &scale, output, layout, peak);",
                      "cursor = graph_q28_finish_channel("):
            suffix = "" if token.endswith(";") else r"[^;]*?;"
            pattern = r"(?m)^([ ]*)(" + re.escape(token) + suffix + r")"
            text, count = re.subn(pattern, r"\1{\n\1    const unsigned prev = bench_mark(8);\n"
                                  r"\1    \2\n\1    bench_mark(prev);\n\1}", text)
            if not count:
                raise ValueError("missing model trace marker: " + token)

    folder.mkdir(parents=True, exist_ok=True)
    trace = folder / "trace.c"
    trace.write_text(prefix + "extern unsigned bench_mark(unsigned);\n" + text, encoding="utf8")
    info = dict(stages=labels, sha256=hashlib.sha256((package / "model.c").read_bytes()).hexdigest())
    (folder / "layout.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return trace


def cold_source(package, folder, route=False):
    """Reference the generated parameter arrays using their actual C object sizes."""
    text = (package / "model.c").read_text(encoding="utf8")
    arrays = re.findall(r"^static const \w+ (graph_param_\w+)\[", text, re.M)
    if not arrays or len(set(arrays)) != len(arrays):
        raise ValueError(f"cannot identify parameter arrays in {package.name}")
    folder.mkdir(parents=True, exist_ok=True)
    wrapper = folder / ("relocate.c" if route else "weights.c")
    if route:
        content, matches = re.subn(r"^(static const \w+ graph_param_\w+\[\d+\]) =",
                                   r'\1 __attribute__((section(".bench_weights"))) =', text, flags=re.M)
        if matches != len(arrays):
            raise ValueError("could not isolate every weight array")
    else:
        content = '#include "model.c"'
    calls = "".join(f"    cool_region({name}, sizeof({name}));\n" for name in arrays)
    wrapper.write_text(content + '\nextern void cool_region(const void *, size_t);\n'
                       "void cool_weights(void)\n{\n" + calls + "}\n", encoding="utf8")
    return wrapper


def profiles(work, base, variants, models, flags=(), tag="", cold=False, route=False):
    jobs = []
    for model in models:
        package = base / "packages" / model
        folder = work / "traces" / model
        trace = cold_source(package, folder, route) if cold else instrument(package, folder)
        for variant in variants:
            kind = "cold" if cold else "prof"
            name = f"bench_{tag}{kind}_{model}_{variant}"
            opts = ["-DBENCH_EVENTS", "-I", HERE, "-I", BENCH, "-I", package, "-I", base,
                    *VARIANTS[variant], *flags]
            runner = [BENCH / "cold.c"] if cold else [BENCH / "profile.c", package / "model.c"]
            sources = [HERE / "start.S", BENCH / "events.S", *runner, trace]
            if route:
                for i in range(3):
                    path = work / "bin" / f"bench_ddrroute{i}_{model}_{variant}"
                    jobs.append((path, opts + [f"-DBENCH_WEIGHT_MODE={i}"], sources))
            else:
                jobs.append((work / "bin" / name, opts, sources))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda job: link_image(*job), jobs))
    if route:
        for i in range(0, len(jobs), 3):
            check_images([job[0].with_suffix(".bin").read_bytes() for job in jobs[i:i+3]])


def check_images(images):
    """Only the mapping selector in the boot stub can differ between the three images."""
    differences = [i for i, group in enumerate(zip(*images, strict=True)) if len(set(group)) > 1]
    if len(differences) != 1 or differences[0] >= 2048:
        raise ValueError("uncontrolled weight routing build")
    offset = differences[0] & ~3
    words = [int.from_bytes(img[offset:offset + 4], "little") for img in images]
    if words != [0x5280000b | (i << 5) for i in range(3)]:
        raise ValueError("expected MOV W11, #0/1/2")
