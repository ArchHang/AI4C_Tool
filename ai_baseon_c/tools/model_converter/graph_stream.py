"""Emit checked continuation calls for causal, input-facing recurrent layers."""

from dataclasses import dataclass
from textwrap import indent

from .model_types import ModelSpec, RECURRENT_CELLS


@dataclass(frozen=True)
class Stream:
    """A fixed block, with shorter chunks allowed only for last-state heads."""

    width: int
    steps: int
    hidden: int
    state_elements: int
    variable: bool
    output_offset: int

    @property
    def state_offset(self) -> int:
        return self.output_offset + (0 if self.variable else self.steps * self.hidden)

    def describe(self) -> dict:
        """Report extra persistent storage separately from one-shot RAM."""
        return {
            "features": self.width,
            "max_steps": self.steps,
            "min_steps": 1 if self.variable else self.steps,
            "state_elements": self.state_elements,
            "materialized_output_steps": 0 if self.variable else self.steps,
            "state_order": "all hidden layers, then all LSTM cell layers",
            "state_banks": 2,
            "additional_bytes": self.state_elements * 8 + 8,
        }


def _last_only(nodes, output, attrs):
    """Reject any path that can observe an earlier row of the sequence."""
    axis = 1 if attrs["batch_first"] else 0
    for i, node in enumerate(nodes):
        if 0 not in node["inputs"]:
            continue
        if node["op"] != "recurrent_view":
            return False
        if node["attrs"]["start"] >= attrs["steps"] * attrs["hidden_size"]:
            continue
        if i == output or node["attrs"]["start"] != 0:
            return False
        expected = [attrs["steps"], 1, attrs["hidden_size"]]
        if axis == 1:
            expected[:2] = [1, attrs["steps"]]
        if node["shape"] != expected:
            return False
        for reader in nodes[i + 1:]:
            if i not in reader["inputs"]:
                continue
            a = reader["attrs"]
            if (reader["op"] != "tensor_slice" or a["sizes"][axis] != 1
                    or a["starts"][axis] != attrs["steps"] - 1):
                return False
    return output != 0


def _eligible(spec: ModelSpec) -> bool:
    """Only continue one unidirectional cell that owns the input."""
    nodes = spec.metadata["nodes"]
    if not nodes or nodes[0]["op"] not in RECURRENT_CELLS:
        return False
    return not nodes[0]["attrs"]["bidirectional"] and not any(
        -1 in n["inputs"] or n["op"] in RECURRENT_CELLS for n in nodes[1:]
    )


def state_only(spec: ModelSpec) -> bool:
    """Only the final hidden or cell states are observable from the graph."""
    nodes = spec.metadata["nodes"]
    return _eligible(spec) and _last_only(
        nodes, spec.metadata["output"], nodes[0]["attrs"]
    )


def state_nodes(spec: ModelSpec) -> list:
    """Lower last-step readers onto the state vector without mutating the IR.

    The last emitted row is exactly the last layer's hidden state. Earlier
    layers still need an intermediate sequence to feed the following layer.
    The allocator and C emitter must use these same local shapes and offsets.
    """
    nodes = list(spec.metadata["nodes"])
    attrs = nodes[0]["attrs"]
    axis = 1 if attrs["batch_first"] else 0
    hidden = attrs["hidden_size"]
    length = attrs["steps"] * hidden
    states = hidden * attrs["num_layers"]
    count = states * (2 if nodes[0]["op"] == "lstm" else 1)
    nodes[0] = dict(nodes[0], shape=[1, count])
    last_views = set()
    for i, node in enumerate(nodes[1:], 1):
        source = node["inputs"][0]
        a = node["attrs"]
        if source == 0:
            start = a["start"]
            if start >= length:
                nodes[i] = dict(node, attrs=dict(a, start=start - length))
                continue
            last_views.add(i)
            shape = list(node["shape"])
            shape[axis] = 1
            view = dict(a, start=states - hidden, shape=shape)
            nodes[i] = dict(node, shape=shape, attrs=view)
        elif source in last_views:
            starts = list(a["starts"])
            starts[axis] = 0
            selection = dict(a, starts=starts, input_shape=nodes[source]["shape"])
            nodes[i] = dict(node, attrs=selection)
    return nodes


def select(spec: ModelSpec, offsets: dict | None = None) -> Stream | None:
    """Describe persistent state. Before layout only the state size is used."""
    if not _eligible(spec):
        return None
    nodes = spec.metadata["nodes"]
    attrs = nodes[0]["attrs"]
    size = attrs["hidden_size"] * attrs["num_layers"]
    if nodes[0]["op"] == "lstm":
        size *= 2
    return Stream(
        attrs["input_size"], attrs["steps"], attrs["hidden_size"], size,
        state_only(spec),
        offsets[0] if offsets is not None else 0,
    )


def _signature(prefix, suffix, kind):
    return (
        f"int32_t {prefix}_stream_{suffix}(const {kind} *input, size_t elements, "
        f"float *logits, size_t capacity, {prefix}_stream_t *stream)"
    )


def header(stream: Stream, prefix: str, entries: list) -> str:
    """Declare a caller-owned context with independent, transactional state."""
    upper = prefix.upper()
    minimum = 1 if stream.variable else stream.steps
    api = [f"""#define {upper}_STREAM_FEATURES {stream.width}u
#define {upper}_STREAM_MIN_STEPS {minimum}u
#define {upper}_STREAM_MAX_STEPS {stream.steps}u

/** @brief 每条流独立持有一个工作区和两组状态。只在计算成功后切换状态。 */
typedef struct {prefix}_stream {{
    {prefix}_workspace_t workspace;
    float state[2][{stream.state_elements}];
    uint32_t bank;
    uint32_t mode;
}} {prefix}_stream_t;

/** @brief 查询单流总内存，已包含工作区和两组状态。
 *  @return 目标平台上的字节数，含对齐填充。
 */
size_t {prefix}_stream_size(void);

/** @brief 首次使用、开始新序列或切换精度时清零上下文。
 *  @param[out] stream 独立且对齐的流上下文。
 *  @param[in] bytes 调用方分配的字节数。
 *  @return 成功返回 0，空指针返回 8，长度或对齐错误返回 3。
 */
int32_t {prefix}_stream_reset({prefix}_stream_t *stream, size_t bytes);"""]
    for suffix, _, kind in entries:
        api.append(f"""/**
 * @brief 延续上个分块的状态。失败时保留上次成功的状态。
 * @param[in] input 仅含新增时间步的连续特征，各缓冲区不得重叠。
 * @param[in] elements 输入元素总数，每个时间步含 {stream.width} 个元素。
 * @param[out] logits 当前分块的模型输出。传 NULL 且容量为零时仅更新状态。
 * @param[in] capacity 输出容量，以 float 元素计。
 * @param[in,out] stream 已重置的独立上下文。
 * @return 成功返回 0，空指针返回 8，其他错误返回 3。
 */
{_signature(prefix, suffix, kind)};""")
    return "\n\n".join(api)


def chunk_init(prefix: str, is_byte: bool, scale: float, zero_point: int,
               *, streaming: bool) -> str:
    """Borrow caller storage for a single invocation, never for saved state."""
    from .c_graph import float_literal

    first = "first" if streaming else "0u"
    fresh = "stream->mode == 3u" if streaming else "1"
    elements = "elements" if streaming else "input_elements"
    if is_byte:
        fields = f"NULL, input, {first}, {float_literal(scale)}, {zero_point}, {fresh}"
        return f"const graph_chunk_t chunk = {{{fields}}};"
    return f"""if ({prefix}_finite(input, {elements}) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}

const graph_chunk_t chunk = {{input, NULL, {first}, 1.0f, 0, {fresh}}};"""


def _entry(stream, prefix, entry, input_scale, zero_point):
    suffix, mode, kind = entry
    upper = prefix.upper()
    tag = 1 if mode == "fp32" else 2
    load = chunk_init(prefix, kind == "uint8_t", input_scale, zero_point,
                      streaming=True)
    return f"""{_signature(prefix, suffix, kind)}
{{
    if (stream == NULL || input == NULL || (logits == NULL && capacity != 0u)) {{
        return CNN_POINTER_NULL;
    }}

    if ((uintptr_t)stream % MODEL_STREAM_ALIGNMENT != 0u
        || elements > {upper}_INPUT_ELEMENTS
        || elements < {upper}_STREAM_MIN_STEPS * {upper}_STREAM_FEATURES
        || elements % {upper}_STREAM_FEATURES != 0u
        || {prefix}_overlaps(input, elements * sizeof(*input), stream, sizeof(*stream))
        || stream->bank > 1u || (stream->mode != 3u && stream->mode != {tag}u)) {{
        return CNN_DATA_EXCEPTION;
    }}

    {prefix}_workspace_t *workspace = &stream->workspace;

    if (logits != NULL
        && ({prefix}_check(input, elements * sizeof(*input), logits, capacity, workspace) != CNN_NORMAL
            || {prefix}_overlaps(logits, {upper}_OUTPUT_ELEMENTS * sizeof(float), stream, sizeof(*stream)))) {{
        return CNN_DATA_EXCEPTION;
    }}

    /* 直接引用当前分块。内部序列的最后一行仍在导出图约定的位置。 */
    const size_t first = {stream.steps}u - elements / {stream.width}u;

{indent(load, "    ")}

    float *state = workspace->arena + {stream.state_offset}u;
    const uint32_t next = stream->bank ^ 1u;

    if ({prefix}_finite(stream->state[stream->bank], {stream.state_elements}u) != CNN_NORMAL) {{
        return CNN_DATA_EXCEPTION;
    }}

    memcpy(state, stream->state[stream->bank], sizeof(stream->state[0]));
    if ({prefix}_advance_{mode}(workspace, &chunk) != CNN_NORMAL) {{
        return CNN_DATA_EXCEPTION;
    }}

    /* 分类头可能复用循环层的输出区。先暂存候选状态，成功后再提交。 */
    memcpy(stream->state[next], state, sizeof(stream->state[0]));
    if (logits != NULL && {prefix}_execute_{mode}(workspace, logits) != CNN_NORMAL) {{
        return CNN_DATA_EXCEPTION;
    }}

    stream->mode = {tag}u;
    stream->bank = next;

    return CNN_NORMAL;
}}"""


def source(stream: Stream, prefix: str, entries: list,
           input_scale: float, zero_point: int) -> str:
    """Render checked entry points, sharing both kernels and classification head."""
    api = [f"""/* 流上下文包含额外状态，按其自身类型核对对齐。 */
struct model_stream_probe {{
    unsigned char prefix;
    {prefix}_stream_t value;
}};

#define MODEL_STREAM_ALIGNMENT offsetof(struct model_stream_probe, value)

size_t {prefix}_stream_size(void)
{{
    return sizeof({prefix}_stream_t);
}}

int32_t {prefix}_stream_reset({prefix}_stream_t *stream, size_t bytes)
{{
    if (stream == NULL) {{
        return CNN_POINTER_NULL;
    }}

    if (bytes < sizeof(*stream) || (uintptr_t)stream % MODEL_STREAM_ALIGNMENT != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}

    memset(stream, 0, sizeof(*stream));
    stream->mode = 3u;  /* 尚未绑定 FP32 或量化路径。 */

    return CNN_NORMAL;
}}"""]
    for entry in entries:
        api.append(_entry(stream, prefix, entry, input_scale, zero_point))
    return "\n\n".join(api)
