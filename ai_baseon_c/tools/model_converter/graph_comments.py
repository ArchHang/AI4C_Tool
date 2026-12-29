"""Describe the resolved C schedule without making scheduling decisions.

Only validated operators, indices and dimensions belong in generated comments.
Checkpoint names and diagnostic strings are untrusted and stay in the manifest.
"""

from .c_layout import COLUMN_LIMIT
from .graph_integer import TRANSPORT
from .graph_ops import VIEWS


def _fits_comment(text):
    """Reserve four spaces and the delimiters. Notes contain ASCII and full-width CJK."""
    return 10 + sum(1 if char.isascii() else 2 for char in text) <= COLUMN_LIMIT


def _last_node(plan, index, tail):
    """Include the consumer when a single kernel also produces its result."""
    if index in plan.channel_pairs:
        return plan.dynamic_units[plan.channel_pairs[index].reader].end
    if index in plan.dynamic_units:
        return plan.dynamic_units[index].end
    if index not in plan.integer_units:
        return tail
    unit = plan.integer_units[index]
    if index in plan.channel_tiles:
        return plan.integer_units[plan.channel_tiles[index].reader].end
    if unit.skip is not None:
        return plan.integer_units[unit.readers[0]].end
    edge = plan.q28.get(index)
    return edge.pool if edge and edge.pool is not None else unit.end


def _inputs(nodes, indices):
    """Keep external branches, including the second operand of a folded add."""
    covered = set(indices)
    sources = dict.fromkeys(i for j in indices for i in nodes[j]["inputs"] if i not in covered)
    labels = []
    for index in sources:
        origin = index
        while origin >= 0 and nodes[origin]["op"] in VIEWS:
            origin = nodes[origin]["inputs"][0]
        label = "模型输入" if origin == -1 else f"节点 {origin}"
        labels.append(label if origin == index else f"{label} 的视图 {index}")
    if len(labels) > 3 or not _fits_comment(f"读取{'、'.join(labels)}。"):
        return f"{labels[0]} 等 {len(labels)} 路"
    return "、".join(labels)


def _strategy(nodes, plan, index, encoded):
    """Explain only decisions that affect interpretation of intermediate data."""
    if encoded and index in plan.packed_silu:
        if plan.silu_replay_max_macs:
            return "短点积暂存两字节，越界位置原样重算，再按通道向深度卷积直传。"
        return "逐点卷积无损暂存三字节累加值，按整层步长计算 SiLU，再按通道向深度卷积直传。"
    if encoded and index in plan.silu_planes:
        return "整层确定 SiLU 步长，逐平面保留 INT16 中间码，再向深度卷积传递 INT8 和步长。"
    if index in plan.resize_convs:
        if plan.resize_convs[index].strategy == "pointwise_first":
            return "先在小图上完成逐点卷积，再展开输出，减少重复点积。"
        return "卷积直接读取原分辨率的窗口，省去完整的上采样张量。"
    if index in plan.pool_bands:
        band = plan.pool_bands[index]
        if band.width:
            return f"每次计算 {band.width} 个输出通道，池化后只保留缩小的结果。"
        return "按分支直接池化到目标通道，省去完整拼接张量。"
    if encoded and nodes[index]["op"] == "concat":
        return "所有浮点分支共用一个实测步长，直接编码到连续的目标区间。"
    if not encoded:
        if index in plan.deferred:
            return "先连续计算点积，再单独遍历输出执行后处理。"
        return ""
    if index in plan.channel_pairs:
        return "逐通道激活后按块传给深度卷积，归约全部块后统一定标。"
    if index in plan.gate_slots:
        return "同一次扫描求通道和与绝对峰值，门控乘法复用峰值。"
    if index in plan.channel_tiles:
        return "按通道分块生成中间特征，由深度卷积直接消费。"
    if index in plan.fused_max_pools or (index in plan.encoded_pools and not plan.scales):
        return "上游已在累加域完成最大池化，此处只处理结果的存放位置。"
    if index == plan.unsigned_head:
        return "ReLU 使用全部 256 个编码。以有符号字节存储，实数零对应 -128。"
    if plan.recompute.get(index):
        return f"确定步长后最多重算末尾 {plan.recompute[index]} 个输出通道，节省点积缓存。"
    if index in plan.channel_links:
        return "保留每个通道的步长，供下游深度卷积使用。"
    if index in plan.channel_readers:
        return "深度卷积按输入通道读取独立步长。"
    if index in plan.dynamic_units:
        return f"输出码和步长分开保存。步长写入 q28_step[{plan.scale_slots[index]}]。"
    if index in plan.q28 and plan.scales:
        return "使用导出时确定的逐通道系数，省去运行时峰值扫描。"
    return ""


def stage_comment(nodes, index, tail, offsets, plan, *, quantized, encoded):
    """Describe logical outputs and their actual locations, excluding scratch."""
    last = _last_node(plan, index, tail) if quantized else tail
    indices = range(index, last + 1)
    operators = " + ".join(nodes[i]["op"] for i in indices)
    span = str(index) if index == last else f"{index} 至 {last}"
    if not _fits_comment(f"节点 {span}，{operators}。"):
        operators = f"{nodes[index]['op']} 等 {len(indices)} 个算子"
    shape = " x ".join(map(str, nodes[last]["shape"])) or "标量"
    storage = tail
    dtype = "FP32"
    if encoded:
        pair = plan.channel_pairs.get(index)
        storage = pair.reader if pair else index
        if index in plan.channel_tiles:
            storage = plan.channel_tiles[index].reader
        elif (plan.direct_pool is not None and index in plan.q28
              and plan.q28[index].pool == plan.direct_pool):
            storage = plan.direct_pool
        dtype = "INT8"
    # All arena offsets in the planner count binary32 words, even for packed codes.
    offset = offsets[storage] * 4
    inputs = f"读取{_inputs(nodes, indices)}。"
    output = f"输出 {dtype} [{shape}]，arena 字节偏移 {offset}。"
    # Each line stays a self-contained comment so helper grouping counts code only.
    lines = [f"/* 节点 {span}，{operators}。 */"]
    if _fits_comment(inputs + output):
        lines.append(f"/* {inputs}{output} */")
    else:
        lines.extend((f"/* {inputs} */", f"/* {output} */"))
    if encoded and nodes[index]["op"] in TRANSPORT:
        strategy = "保持输入的对称 INT8 步长，直接处理编码，无需反量化或重新扫描峰值。"
    else:
        strategy = _strategy(nodes, plan, index, encoded)
    if strategy:
        lines.append(f"/* {strategy} */")
    return "\n".join(lines)
