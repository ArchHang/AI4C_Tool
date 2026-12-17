"""Small, testable summaries for people; raw evidence stays in diagnostics."""

import decimal
import re

METHODS = {
    "线性头 SVD（CNN）": "svd",
    "剪枝后蒸馏（需训练数据）": "distillation",
    "重建引导通道剪枝（CNN，需校准）": "reconstruction",
    "Taylor + 重建（需校准）": "taylor",
    "FPGM 冗余通道": "fpgm",
    "L1 结构化（基线）": "structured",
    "非结构化置零（实验）": "unstructured",
}

PRECISIONS = {"INT8 · 量化推理": "int8", "INT16 · 高精度量化": "int16",
              "FP32 · 浮点参考": "fp32", "INT8 + FP32 · 双版本": "both"}
DEPLOYMENT_GOALS = {
    "自动均衡（推荐）": "balanced",
    "推理速度优先": "speed",
    "RAM 占用优先": "ram",
    "Flash 参数空间优先": "flash",
}
SCALINGS = {"最大绝对值 · MaxAbs": "maxabs", "最小重建误差 · MSE": "mse",
            "最小二乘细化 · Refine": "refine"}
DEPTHWISE_MODES = {"整张量定标": "tensor", "逐通道定标": "channel", "保留 FP32": "fp32"}
CACHE_POLICIES = {"常量直读": "none", "复制到工作区 RAM · 跨平台": "copy", "SRAM 预打包 · Cortex-M DSP": "packed"}
GRAPH_CANDIDATE_HINT = ("此算子图可直接量化并导出 C。要剪枝，请在训练环境缩减网络后重新保存计算图，"
                        "并用相同输入比较原模型和压缩模型的输出。")
METHOD_HINTS = {
    "distillation": "先裁去通道，再让小模型学习原模型的输出。至少需要 8 个代表性训练样本。",
    "svd": "压缩 CNN 分类头；完整有效秩通常更稳妥。",
    "reconstruction": "用校准激活选择通道并补偿权重；仅支持当前 CNN。",
    "taylor": "根据校准输入评估单元敏感性，再重建分类头。",
    "fpgm": "根据权重相似性删除冗余单元，无需校准数据。",
    "structured": "按权重 L1 大小删除通道，用于建立对照。",
    "unstructured": "仅置零，不缩小稠密数组，也不会自动加速。",
}

HELP = {
    "goal": "先满足已应用的预算，再比较同一精度的执行方案。\n"
            "均衡模式尽量避免重算，在整数方案中优先节省 RAM。速度优先更看重"
            "可直接传递整数的输出规模。两者均按计算图估算，不代表实测耗时。\n"
            "RAM 优先允许重算部分点积。Flash 优先比较常量数组，不含程序代码。"
            "导出后请用目标设备和独立数据验证。",
    "adaptive": "仅用于静态 INT8。启用后要求图中存在可用的定点连接，"
                "根据溢出边界为卷积、全连接选择 28 至 48 位小数。"
                "请检查导出后的分数变化。",
    "static_head_profile": "选择训练时保存的静态输出层 JSON，并沿用拟合时的权重定标方式。导出时核对模型、激活量程、校准样本及分类头量化。留空使用普通均衡校准。",
    "target": "自动模式按目标编译选项选择可用内核。需要跨平台标量实现时请选择通用 C。"
              "F407 严格模式给出 Armv7-M 软浮点编译参数。\n"
              "RISC-V 请按芯片指令集和 ABI 选择。IMC、IMAC 使用软浮点，IMAFC 使用单精度。"
              "Xxldsp 只适用于支持该扩展的芯来 RV32。Zve32x 和 RV64GCV 需要启用向量状态。"
              "使用导出包 README.txt 中的参数编译和链接整个固件。",
    "depthwise": "仅影响量化路径中的深度卷积。\n"
                 "默认逐通道定标。每个输入通道有独立步长，适合幅度相差大的特征。\n"
                 "整张量定标共用一个步长，较弱通道可能全部变为零。仅在验证集确认无损后选用。\n"
                 "保留 FP32 可避免该层量化误差，通常会增加参数占用。需要至少一个其他可量化算子。\n"
                 "建议用同一批验证输入比较精度和目标设备耗时。",
    "calibration_method": "MinMax 按观测范围定标。LP3 用无标签校准数据搜索静态 INT8 激活范围，"
                          "平衡舍入与截断误差，可能损失极端值。请用独立数据验证。"
                          "输出重建用至少 16 个训练样本调整权重舍入，"
                          "无需标签，不增加板端参数。导出耗时较长，请用独立数据核对任务精度。"
                          "均衡校准使用带标签的训练数据拟合分类偏置，保护类别可能增加误报。",
    "precision": "INT8 对矩阵权重逐输出通道量化。通用图的绝对值和 SiLU 直接处理有符号整数码，也可独立导出。\n"
                 "INT16 用 16 位权重与输入编码做乘法，64 位累加。激活函数保留浮点。适合对误差敏感的通用图，可能更慢。\n"
                 "FP32 保留原始参数。双版本同时导出 INT8 与 FP32，便于对拍。\n"
                 "改变精度不会改变稠密图的理论 MAC。",
    "maxabs": "maxabs · 最大绝对值\n每行 s=max(max(|w|)/L, 1e−12)，q=clip(round(w/s),−L,L)。INT8 的 L=127，INT16 的 L=32767。\n"
              "优点：计算快，覆盖该通道的权重范围。\n缺点：少数异常大值可能使大多数小权重的量化步长过粗。",
    "refine": "最小二乘细化 · Refine\n在 MSE 网格搜索后，逐行调整量化步长并重新编码。"
              "只保留能降低该行权重误差的更新，最多迭代 8 次。\n"
              "增加转换时间，不增加模型数组和推理计算。任务精度仍需验证。",
    "mse": "mse · 最小重建均方误差\n逐通道搜索 maxabs 范围的 50%～100%（101 个候选，含基线），"
           "选使 mean((w-q×s)²) 更小的尺度。\n优点：可降低权重重建误差。\n"
           "缺点：转换较慢，可能裁剪大权重；权重误差变小不保证分类准确率提高。",
    "pruning": "蒸馏：先做结构化剪枝，再使用原模型的软输出拟合小模型。部署形状和同配置 FPGM 相同。\n"
               "SVD：只压缩当前 CNN 无非线性的两层线性头；保留完整秩可近似保持浮点映射。\n"
               "重建引导：用下一层激活协方差评估删除代价，贪心删卷积通道并做岭回归补偿，再压缩分类头。仅当前 CNN。\n"
               "Taylor：利用独立校准输入估计敏感性，联动删除通道/隐藏单元，再重建分类头。\n"
               "FPGM：根据权重向量之间的距离删除冗余单元，无需数据。\n"
               "L1：优先移除权重绝对值之和较小的通道或隐藏单元。\n"
               "置零：不改变尺寸，本库稠密 C 内核不因此减少 MAC 或数组。",
    "amount": "结构化方法：每个可剪层请求删除此比例，至少保留 1 个单元；不是全网参数减少比例。\n"
              "SVD：只改变 CNN 线性头的秩，保留数受输出类别数限制；不剪卷积。\n"
              "重复执行会继续压缩当前候选。精度需用独立验证数据确认。",
    "calibration": "校准输入用于选择要保留的单元和重建权重，不是最终验收数据。\n"
                   "Taylor 与重建引导方法使用原模型输出，不使用文件中的类别标签；最多 128 个样本。\n"
                   "请从训练数据中准备具有代表性的 .npy/.npz 或 manifest.csv，"
                   "与验证集分开。输入格式、scale/zp 与验证数据相同。",
    "metrics": "MAC：batch=1 的稠密乘加次数，无法直接换算 MCU 耗时。\n"
               "常量负载：导出数组的字节数，不含代码、链接器布局，不等于 Flash。\n"
               "工作区下界：缓冲区成员之和，不含 ABI 对齐、栈和调用方 I/O。",
    "input": "uint8 输入按 x=(q-zero_point)×scale 还原。浮点数据应已完成训练所用预处理。\n"
             "scale 必须为有限正数，zero point 为 0～255 的整数；请勿凭默认值猜测训练预处理。",
    "cache": "常量直读：权重留在只读常量区，不增加卷积权重缓存。\n"
             "RAM 原样复制：初始化时把预算内的 INT8 卷积核复制到可写工作区，推理复用。默认预算 4096 字节。\n"
             "SRAM 预打包：为合适的卷积预先扩展和排列权重，减少 Cortex-M4/M7 DSP 内核的重复读取与转换。\n"
             "代价：增加工作区 RAM，并有首次初始化成本；其他后端自动回退。\n"
             "速度取决于目标芯片与内存配置，必须分别实测；该选项不是所有平台的加速保证。",
    "activations": "动态模式按当前输入定标，不需要数据集。静态模式使用训练样本预先固定步长，"
                   "超出范围会饱和。INT8 可另选 Q28 减少层间浮点转换。循环图使用动态定标。",
    "recurrent_block": "1 步需要较少的工作区。2 步让相邻输入共享权重，"
                       "增加投影暂存。隐藏状态始终按时间顺序更新。"
                       "自动模式按形状、优化目标与预算选择，速度请在目标设备复核。",
    "recurrent_policy": "建议使用逐步动态定标。实验选项适合比较独立短序列。\n"
                        "固定步长按 1/127 编码隐藏状态，仅限 Tanh RNN 或标准 LSTM。"
                        "Q28 合并两路点积，部分处理器会变慢。\n"
                        "两种选项都可能改变预测，长时间连续输入请保留默认值。",
    "structure": "结构图展示逻辑节点。融合层或 Flatten 可以复用缓冲区。\n"
                 "理论 MAC 只统计乘加，不含偏置、激活、池化及量化开销。\n"
                 "未知 state_dict 不能仅凭权重形状可靠还原连接关系。",
    "reconstruction": "重建引导通道剪枝（仅本工程 CNN）\n"
                      "根据下一层校准激活的协方差，以组 OBS 方式贪心删除卷积通道，并用岭回归补偿中间层；"
                      "末端拟合原模型 logits，再用 SVD 合并连续线性分类头。\n"
                      "优点：真正缩小稠密形状，同时考虑通道相关性与输出重建。\n"
                      "限制：只拟合校准分布，免训练不代表无精度损失；必须使用独立验证集。",
}


def _kib_bytes(text: str, label: str) -> int:
    """Accept plain decimal KiB amounts that represent exact, nonnegative byte counts."""
    value = text.strip()
    if len(value) > 24 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError(f"{label}请填写非负数，单位 KiB。")
    amount = decimal.Decimal(value) * 1024
    if amount != int(amount):
        raise ValueError(f"{label}换算后需为整数个字节。")
    return int(amount)


def _available(name: str, capacity: str, reserve: str) -> int:
    total = _kib_bytes(capacity, name + " 总容量")
    reserved = _kib_bytes(reserve, name + " 预留")
    if total == 0 or reserved > total:
        raise ValueError(f"{name} 总容量须大于零，预留不能超过总容量。")
    return total - reserved


def export_limits(flash: str, ram: str, flash_reserve: str, ram_reserve: str) -> dict:
    """Convert the checked KiB dialog configuration to exporter byte limits."""
    return {"flash_budget_bytes": _available("Flash", flash, flash_reserve),
            "ram_budget_bytes": _available("SRAM", ram, ram_reserve)}


def _budget_line(name: str, capacity: str, reserve: str, required: int) -> tuple[str, bool]:
    available = _available(name, capacity, reserve)
    difference = available - required
    status = "至少超出" if difference < 0 else "最多余下"
    return (f"{name}    可分配 {available:,} B    下界 {required:,} B    "
            f"{status} {abs(difference):,} B", difference < 0)


def selection_summary(search: dict) -> str:
    """Describe the resolved schedule without implying measured speed."""
    decision = search["decision"]
    row = search["candidates"][search["selected"]]
    if decision == "native":
        return ""
    if decision == "budget_exceeded":
        return "当前预算不足"
    if decision == "projection_grouping":
        return f"循环层使用 {row['recurrent_block']} 步输入投影"
    if decision == "no_integer_path":
        return "没有可直连的整数层，保留浮点后处理"
    if decision == "integer_over_budget":
        return "定点方案超出预算，使用浮点重定标"
    if decision == "floating_ranked_first":
        return "按当前目标选用浮点重定标"
    outputs = search["projection_outputs"]
    count = sum(value == "q28" for value in outputs.values())
    text = f"{count} 个卷积或全连接输出直接传递整数"
    if decision in ("without_tables", "fewer_tables"):
        text += "，部分激活使用浮点以节省查表空间"
    if decision == "without_replay_layers":
        text += "，部分输出使用浮点以减少重算"
    return text


def deployment_budget(report: dict, flash: str, sram: str, flash_reserve: str,
                      sram_reserve: str) -> tuple[str, bool]:
    """Compare a refreshed report against KiB limits. Raise ValueError for invalid inputs."""
    summary = report["summary"]
    parameters = summary.get("deployed_parameter_bytes")
    workspace = summary.get("workspace_bytes_lower_bound")
    if parameters is None or workspace is None:
        raise ValueError("缺少部署估算，请导入支持导出的模型并更新估算。")
    from model_converter.budget import aligned_workspace
    info = report["deployment"]
    if info.get("workspace_members"):
        workspace = max(workspace, aligned_workspace(info["workspace_members"]))
    constants, flash_exceeded = _budget_line("Flash", flash, flash_reserve, parameters)
    budget = info.get("context_budget", {})
    required = budget.get("ram_required_bytes", workspace)
    memory, sram_exceeded = _budget_line("SRAM", sram, sram_reserve, required)
    lines = [constants, memory, ""]
    if budget:
        mode = "连续流" if budget["usage"] == "stream" else "单次推理"
        lines.append(f"{mode}    {budget['instances']} 份 × {budget['context_bytes']:,} B")
    if info.get("streaming"):
        stream = info["streaming"]
        lines.append(f"可选流式上下文    {stream['total_bytes']:,} B（已含单次工作区，"
                     f"另需预留状态 {stream['additional_bytes']:,} B）")
    buffers = info.get("q28", {}).get("dynamic_buffers", {})
    if buffers:
        replay = sum(item["dot_passes"] == 2 for item in buffers.values())
        lines.append(f"动态 Q28    保留累加值 {len(buffers) - replay} 层，重算点积 {replay} 层")
        if replay:
            partial = [item for item in buffers.values() if item.get("mode") == "partial"]
            if partial:
                saved = sum(item["retained_channels"] for item in partial)
                lines.append(f"部分重算    其中 {len(partial)} 层合计可复用 {saved:,} 个通道的结果")
            extra = sum(item["extra_macs"] for item in buffers.values())
            lines.append(f"重算开销    约增加 {extra:,} 次乘加（按稠密卷积或全连接估算）")
    arena = info.get("arena", {})
    largest = arena.get("largest_peak_buffers", [])
    if largest:
        items = "、".join(f"{v['owner']} 占 {v['bytes']:,} B" for v in largest[:2])
        lines.append(f"峰值节点 {arena['peak_live_index']}    {items}")
    tiles = info.get("q28", {}).get("channel_tiles")
    if tiles:
        lines.append(f"静态分块    {len(tiles)} 组卷积按通道分块，点积次数不变")
    if info.get("scratch_reuse_bytes"):
        lines.append(f"临时缓冲复用    已节省 {info['scratch_reuse_bytes']:,} B")
    arrays = info.get("array_payload_by_parameter", {})
    if arrays:
        largest = max(arrays, key=arrays.get)
        lines.append(f"最大参数    {largest}    {arrays[largest]:,} B")
    widths = {"float": 4, "int32_t": 4, "int": 4, "int16_t": 2, "int8_t": 1, "uint8_t": 1}
    buffers = {m["name"]: widths[m["type"]] * m["elements"] for m in info.get("workspace_members", [])}
    if buffers:
        largest = max(buffers, key=buffers.get)
        lines.append(f"最大工作区成员    {largest}    {buffers[largest]:,} B")
    if info.get("workspace_peak_node"):
        lines.append(f"浮点区峰值节点    {info['workspace_peak_node']}")
    if info.get("quant_scratch_node"):
        size = f"    {buffers['codes']:,} B" if "codes" in buffers else ""
        lines.append(f"编码区峰值节点    {info['quant_scratch_node']}{size}")
    return "\n".join(lines), flash_exceeded or sram_exceeded


def percent(value):
    return "未提供标签" if value is None else f"{100 * value:.2f}%"


def reduction(before, after):
    if before is None or after is None:
        return "未知"
    if before == 0:
        return "无变化" if after == 0 else "新增"
    ratio = 100 * (before - after) / before
    return f"减少 {ratio:.2f}%" if ratio >= 0 else f"增加 {-ratio:.2f}%"


def validation_view(result):
    if not result:
        return {"headline": "尚未验证当前候选", "tone": "pending", "reference": "—", "candidate": "—",
                "delta": "—", "agreement": "—", "scope": "选择独立验证数据后点击“比较原始与候选”。",
                "errors": ""}
    old, new = result.get("reference_accuracy"), result.get("candidate_accuracy")
    if old is None or new is None:
        headline, tone, delta = "已比较输出 · 任务准确率未知", "pending", "无标签"
    else:
        difference = (new - old) * 100
        delta = f"{difference:+.2f} 个百分点"
        headline = "此批样本准确率下降 · 请降低压缩强度或恢复模型" if difference < 0 else "此批样本准确率未下降 · 仍需独立验收"
        tone = "warning" if difference < 0 else "good"
    agreement = result.get("prediction_agreement")
    elapsed = result.get("elapsed_seconds")
    scope = f"{result.get('samples', 0):,} 个样本 · CPU / PyTorch FP32"
    if elapsed is not None:
        scope += f" · 比较用时 {elapsed:.2f} s（含准备，不是设备推理耗时）"
    context = result.get("evaluation_context", {})
    if context.get("calibration_overlap"):
        headline, tone = "验证数据与校准数据相同 · 仅供诊断", "warning"
    return {"headline": headline, "tone": tone, "reference": percent(old), "candidate": percent(new),
            "delta": delta, "agreement": "—" if agreement is None else percent(agreement), "scope": scope,
            "errors": f"输出误差：RMSE {result.get('rmse', 0):.4g} · 最大绝对误差 {result.get('max_abs_error', 0):.4g}"}


def change_description(change):
    method = change.get("method", "unknown")
    names = {value: key for key, value in METHODS.items()}
    title = names.get(method, method)
    old, new = change.get("weights_before"), change.get("weights_after")
    detail = f" · 矩阵权重 {old:,} → {new:,}" if old is not None and new is not None else ""
    if method == "svd" and "rank" in change:
        detail += f" · 保留秩 {change['rank']}"
        if change.get("exact_linear_rank_retained"):
            detail += "（完整有效秩，FP32 仅有舍入差异）"
        else:
            detail += "（截断秩，可能损失精度）"
    return title + detail
