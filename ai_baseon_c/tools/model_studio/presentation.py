"""Small, testable summaries for people; raw evidence stays in diagnostics."""

import decimal
import re

from .i18n import labels, tr

METHODS = labels({
    "分类头低秩分解 · SVD": "svd",
    "合并分类头 · 可选分组剪枝": "head8",
    "结构化剪枝与知识蒸馏": "distillation",
    "基于重建的通道剪枝": "reconstruction",
    "Taylor 剪枝与重建": "taylor",
    "几何中位数剪枝 · FPGM": "fpgm",
    "L1 范数结构化剪枝": "structured",
    "非结构化剪枝": "unstructured",
})

PRECISIONS = labels({"INT8 · 量化推理": "int8", "INT16 · 整数量化": "int16",
              "FP32 · 浮点参考": "fp32", "INT8 + FP32 · 同时导出": "both"})
DEPLOYMENT_GOALS = labels({
    "均衡（推荐）": "balanced",
    "推理速度优先": "speed",
    "RAM 占用优先": "ram",
    "最小化常量存储": "flash",
})
SCALINGS = labels({"最大绝对值 · MaxAbs": "maxabs", "最小均方误差 · MSE": "mse",
            "最小二乘优化": "refine", "直流响应保护 · DC": "dc"})
DEPTHWISE_MODES = labels({"逐张量量化": "tensor", "逐通道量化": "channel", "保留 FP32": "fp32"})
CACHE_POLICIES = labels({"直接读取常量": "none", "复制到工作区": "copy", "DSP 权重预打包": "packed"})
GRAPH_CANDIDATE_HINT = ("此算子图可直接量化并导出 C。要剪枝，请在训练环境缩减网络后重新保存计算图，"
                        "并用相同输入比较原模型和压缩模型的输出。")
METHOD_HINTS = labels({
    "head8": "填 0 只合并两层。再省空间可填 12.5，需校准。请用独立数据验证。",
    "distillation": "先裁去通道，再让小模型学习原模型的输出。至少需要 8 个代表性训练样本。",
    "svd": "压缩 CNN 分类头；完整有效秩通常更稳妥。",
    "reconstruction": "用校准激活选择通道并补偿权重；仅支持当前 CNN。",
    "taylor": "根据校准输入评估单元敏感性，再重建分类头。",
    "fpgm": "根据权重相似性删除冗余单元，无需校准数据。",
    "structured": "按权重 L1 大小删除通道，用于建立对照。",
    "unstructured": "仅置零，不缩小稠密数组，也不会自动加速。",
})

# Each base key explains the usual choice. Suffixes are stable option IDs,
# independent of the language used to display the drop-down list.
HELP = labels({
    "goal": (
        "均衡适合第一次导出。工具先检查预算，再尽量少重复计算、少用 RAM。\n"
        "速度和存储难以兼顾时，再选择最紧张的那一项。"
    ),
    "goal.speed": (
        "速度优先会尽量让更多中间结果直接用整数传给下一层，可能多用 RAM。\n"
        "这是根据计算图做的估算。请在目标设备上计时确认。"
    ),
    "goal.ram": (
        "RAM 不够时选这项。工具可以重新计算部分结果，少留一份临时数据。\n"
        "这样可能省内存，也可能让每次推理变慢。"
    ),
    "goal.flash": (
        "Flash 紧张时选这项。符合条件的 INT8 全连接层只保存非零权重和位置，已有的零值不会改变。\n"
        "读取位置需要时间。请比较板上速度，并核对最终链接大小。"
    ),
    "adaptive": (
        "自动模式按权重选择小数位数，用来把乘加结果换算到下一层的范围。\n"
        "通常保留自动即可。改小数位数不会把 INT8 权重变成更宽的整数。"
    ),
    "adaptive.manual": (
        "手动指定 16 到 48 位小数。位数太少会增加舍入误差，太多会缩小可表示的范围。\n"
        "适合复现实验。动态推理仍会在可能溢出或倍率接近零时调整。"
    ),
    "adaptive.adaptive": (
        "各通道的换算倍率差距很大时可试倍率归一化。动态模式分通道选位，静态模式共用安全位数。\n"
        "小倍率可能更准确。请用同一批样本核对误差和耗时。"
    ),
    "static_head_profile": (
        "一般留空。只有为这份模型和校准数据拟合过分类头时，才选择对应的 JSON。\n"
        "它会改变分类分数。权重定标等配置不匹配时导出会停止。"
    ),
    "target": (
        "自动适配：导出一份源码，编译时按指令集和算子形状启用加速。无法确认时保留通用路径。\n"
        "指定处理器：按实际核心和浮点配置导出。通用 C 关闭专用内核，仍可使用硬件浮点。\n"
        "实测优化：先导出自动适配的动态 INT8 图，再比较 Arm 设备上的实测结果。"
    ),
    "arm_integer": (
        "芯片支持 DSP 或 NEON 时，开启后可一次处理多个数据。选错可能导致程序无法运行。\n"
        "关闭 DSP 仍可使用浮点单元。A7、A9 使用 NEON 需要启用硬件浮点。"
    ),
    "arm_float": (
        "已有工程时优先沿用其设置。没有浮点单元或未启用时选 soft。\n"
        "hard 和 softfp 都能使用硬件浮点，但传参规则不同。模型和固件必须使用兼容的规则，否则可能链接失败。"
    ),
    "depthwise": (
        "逐张量让所有通道共用一个量化步长，所需的步长数据较少。\n"
        "如果强信号掩盖了弱信号，改用逐通道，再比较同一批输入的结果。"
    ),
    "depthwise.channel": (
        "逐通道为每个通道单独选择量化步长。信号强弱差别大时，能更好地保留弱信号。\n"
        "需要额外保存步长，计算开销也可能增加。"
    ),
    "depthwise.fp32": (
        "只有深度卷积保留浮点，便于排查这一层的量化误差。参数通常更大。\n"
        "图中还需要其他可量化的算子。"
    ),
    "calibration_method": (
        "MinMax 用校准样本里看到的最小值和最大值确定范围，适合快速试跑。\n"
        "少量极端值可能拉宽范围，使普通输入的细节变少。"
    ),
    "calibration_method.lp3": (
        "L3 会尝试多个范围，优先减小较大的误差。无需标签，校准更久。\n"
        "少数极端值可能被截断，验证时请包含这些情况。"
    ),
    "calibration_method.reconstruct": (
        "输出重建用至少 16 个无标签训练样本调整权重的取整方向，使输出更接近浮点模型。\n"
        "导出更慢，设备端无需额外参数。"
    ),
    "calibration_method.balanced": (
        "类别均衡校准需要带标签的样本。它会调整分类偏置，可用于减少指定类别的漏检。\n"
        "漏检减少时，误报也可能增多。请同时检查两项。"
    ),
    "precision": (
        "INT8 适合先试。每个量化权重占 1 字节，通常比 FP32 省空间。\n"
        "取整会改变输出。请用独立样本验证，实际速度取决于芯片和算子。"
    ),
    "precision.int16": (
        "INT8 误差偏大时可试 INT16。每个量化权重占 2 字节，能保留更多细节。\n"
        "使用 64 位累加，部分计算仍用浮点，可能比 INT8 慢。"
    ),
    "precision.fp32": (
        "FP32 保留原始浮点权重，适合作为精度对照。每个权重占 4 字节。\n"
        "如果设备放不下，可换 INT8 或 INT16，再比较输出。"
    ),
    "precision.both": (
        "同时导出 INT8 和 FP32，便于用相同输入检查量化前后的输出。\n"
        "保留两套参数会增加存储占用。正式部署时可只导出验证过的一种。"
    ),
    "maxabs": (
        "MaxAbs 按每个通道最大的权重绝对值确定步长。转换快，适合第一次尝试。\n"
        "若少数特别大的权重让小权重都变成零，可改试 MSE。"
    ),
    "dc": (
        "逐通道微调权重步长，同时检查权重误差和输入为常数时的响应误差。两项都不变差才接受。\n"
        "无需校准数据，设备不增加参数。仍需用独立样本核对分类结果。"
    ),
    "peak": "按当前输入计算真实峰值，不使用历史帧。仅部分需要重算的卷积支持加速。",
    "peak.full": "先统计本帧全部通道的峰值再编码。无需校准，不依赖输入顺序，适合首次部署。",
    "peak.certified": "只有证明剩余通道无法改变峰值时才省略重复计算。证明本身也需要时间。",
    "peak.predict": (
        "用已算出的通道预测本帧步长，并检查所有剩余通道。预测失准时按真实峰值重算整层。\n"
        "最终结果与全动态一致，耗时可能增加。仅适用于部分需要重算的 1×1 卷积。"
    ),
    "refine": (
        "最小二乘会在 MSE 的基础上继续微调步长，只有权重误差变小时才保留调整。\n"
        "转换更慢，设备上的数组和计算量不增加。"
    ),
    "mse": (
        "MSE 会尝试多个步长，选择能让还原后的权重整体更接近原值的一个。\n"
        "转换更慢，少数大权重可能被截断。权重误差变小不保证分类准确率提高。"
    ),
    "pruning": (
        "压缩会生成一个候选模型，原文件保留。先尝试较小比例，再用独立数据检查输出。\n"
        "如果效果变差，可以恢复原模型。"
    ),
    "pruning.head8": (
        "适合末尾有两个连续线性层的 CNN。填 0 也会合并两层，可能改变输出。\n"
        "填 12.5 表示再剪掉约八分之一的输入组，每组 8 个特征。请选 16～128 个代表性训练样本。\n"
        "动态 INT8 可省存储，收集特征也要时间。请检查每类召回和设备耗时。"
    ),
    "pruning.svd": (
        "SVD 只压缩兼容 CNN 末尾连续的线性层，不改卷积层。\n"
        "保留的维度越少，分类头通常越小，也越可能丢失区分类别的信息。"
    ),
    "pruning.distillation": (
        "蒸馏先删通道，再让小模型模仿原模型的输出。至少准备 8 个有代表性的训练样本。\n"
        "比直接剪枝耗时，可能找回部分精度。"
    ),
    "pruning.reconstruction": (
        "通道重建会尝试删除影响较小的卷积通道，再用校准数据调整剩余权重。\n"
        "只适用于兼容的 CNN。校准数据要覆盖实际场景，否则新输入可能误差很大。"
    ),
    "pruning.taylor": (
        "Taylor 用校准样本估计删掉哪些通道或隐藏单元影响最小，再调整分类头。\n"
        "需要额外计算。样本与实际输入差异大时可能选错。"
    ),
    "pruning.fpgm": (
        "FPGM 优先删掉功能可能重复的通道或隐藏单元，依据是权重相似程度。\n"
        "无需样本即可剪枝。相似的权重仍可能各有用途，导出前请验证。"
    ),
    "pruning.structured": (
        "L1 优先删除权重绝对值总和较小的通道或隐藏单元。无需样本，适合快速试验。\n"
        "小权重也可能很关键，先用较小比例。"
    ),
    "pruning.unstructured": (
        "非结构化剪枝把部分权重改成零，数组尺寸保持不变。\n"
        "当前稠密内核仍会做这些乘加。若想减小部署文件，请选能删除整个通道的方法。"
    ),
    "amount": (
        "例如填 20，结构化剪枝会尝试从每个可剪层删去约 20% 的单元。全网参数量的降幅会不同。SVD 只调整分类头。\n"
        "再次压缩会继续处理当前候选。"
    ),
    "calibration": (
        "从训练集挑选典型输入，用于决定保留哪些通道或调整权重。可选 .npy、.npz 或 manifest.csv。\n"
        "预处理要与实际使用时一致。另留一批样本做最终验证。"
    ),
    "metrics": (
        "MAC 是一次输入的乘加次数，不能直接换算成毫秒。参数存储量只算导出数组，程序代码也要占 Flash。\n"
        "工作区下限不含对齐、栈和输入输出缓冲。给设备分配 RAM 时要留余量。"
    ),
    "inventory": (
        "这里统计文件里的权重、偏置和运行统计等所有张量，共享数据可能重复计数。\n"
        "补充模型结构后，才能估算计算量和部署时需要的内存。"
    ),
    "input": (
        "每增加 1 个 uint8 编码，实际输入增加一个步长。例如零点为 0、步长为 1/255 时，255 还原为 1。\n"
        "请填写对应的小数并沿用训练时的预处理。步长必须大于 0。"
    ),
    "zero_point": (
        "输入零点是表示实际数值 0 的 uint8 编码，范围为 0 到 255。\n"
        "例如零点填 128，编码 128 就代表 0。填错会让整批输入一起偏移。"
    ),
    "cache": (
        "直接从常量区读取权重，不额外占用缓存 RAM。内存紧张时先用这项。\n"
        "如果常量区读取慢且有空闲 RAM，可试复制到工作区。"
    ),
    "cache.copy": (
        "初始化时把预算内的 INT8 卷积权重复制到 RAM，后续推理可以重复读取。\n"
        "常量区较慢时可能加速。需要更多 RAM，首次初始化也会更久。"
    ),
    "cache.packed": (
        "提前按 DSP 计算顺序整理适用的卷积权重，减少运行时的重复转换。\n"
        "需要更多 RAM 和初始化时间。不支持的内核仍使用常规路径，请实测速度。"
    ),
    "cache_budget": (
        "填写愿意分给卷积权重缓存的 RAM 字节数，留空使用默认预算。它只限制这部分缓存。\n"
        "数值增大可能容纳更多层，也会挤占其他功能可用的内存。"
    ),
    "activations": (
        "动态模式每次根据当前输入确定范围，无需校准数据。输入变化大时先选它。\n"
        "每次推理需要额外计算范围。"
    ),
    "activations.static": (
        "静态模式用代表性训练样本提前确定范围，可减少推理时的计算。\n"
        "超出范围的值会被截断。请用独立数据检查少见和极端输入。"
    ),
    "recurrent_block": (
        "自动模式按网络形状、优化目标和预算选择一次处理几个时间步。\n"
        "无论选哪项，隐藏状态仍按原来的时间顺序更新。"
    ),
    "recurrent_block.1": (
        "单步投影一次只处理一个时间步，需要的临时空间较小。\n"
        "适合 RAM 紧张的设备，但可能多次读取相同权重。"
    ),
    "recurrent_block.2": (
        "双步投影让相邻两个时间步共用一次权重读取，可能加快推理。\n"
        "需要额外暂存结果，隐藏状态仍按顺序更新。"
    ),
    "gates": (
        "自动模式按资源预算在整数查表与浮点计算之间选择。优先省 Flash 时可能改用浮点。\n"
        "两种方法的输出会有细微差异，请用完整序列验证。"
    ),
    "gates.q20": (
        "整数查表用预先算好的数值近似门函数。多层共用 516 字节的表，可能减少重复计算。\n"
        "表格有精度限制，请检查长序列的输出。"
    ),
    "gates.float": (
        "直接用浮点计算门函数，省去整数查找表。适合 Flash 紧张或需要排查查表误差时使用。\n"
        "没有硬件浮点的设备可能更慢。"
    ),
    "recurrent_policy": (
        "逐时间步调整隐藏状态的量化范围，适合幅度随时间变化的序列。\n"
        "每步都要计算范围。如果误差随时间累积，可试混合精度。"
    ),
    "recurrent_policy.mixed": (
        "用 INT16 临时保存反馈给下一步的隐藏状态，权重仍为 INT8，有助于减少长序列误差。\n"
        "每个隐藏单元约多用 1 字节，支持的隐藏宽度不超过 512。"
    ),
    "recurrent_policy.bounded": (
        "隐藏状态有明确上下限时可固定范围，省去每步寻找峰值的工作。\n"
        "较小的状态值可能被舍成零，请先检查长序列结果。"
    ),
    "match": (
        "用 GCC 比较多种量化设置，耗时更长。只有输入时比较与浮点输出的差距，有标签时还会检查分类结果。\n"
        "至少 16 个样本。连续流需至少 4 条序列、共 16 块，并在 .npz 中提供 stream_start，样本上限要覆盖整份文件。"
    ),
    "device": (
        "没有实测数据可以留空。要按设备耗时选择方案，先导出性能测试包，逐个测量并填写 profile.json。\n"
        "再取消勾选并选取该文件。两次的模型、训练数据和设置要一致。工具不会连接设备。"
    ),
    "verify": (
        "选择未参与校准的样本，检查导出的 C 模型。带标签时还能统计准确率。\n"
        "连续流请用 .npz。stream_start 中 1 表示新序列，0 表示延续。短块用 stream_steps 标明实际步数。"
    ),
    "max_error": (
        "填入允许的最大输出差值，例如 0.05。任何一个输出超过上限，验证就会失败。\n"
        "留空表示不设这项门槛。差值按模型输出的单位计算。"
    ),
    "min_accuracy": (
        "有分类标签时可设最低准确率，例如 0.95 表示至少 95% 的样本要判对。\n"
        "低于门槛会验证失败。没有标签时请留空。"
    ),
})


def _kib_bytes(text: str, label: str) -> int:
    """Accept plain decimal KiB amounts that represent exact, nonnegative byte counts."""
    value = text.strip()
    if len(value) > 24 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError(tr("{0}请填写非负数，单位 KiB。", label))
    amount = decimal.Decimal(value) * 1024
    if amount != int(amount):
        raise ValueError(tr("{0}换算后需为整数个字节。", label))
    return int(amount)


def _available(name: str, capacity: str, reserve: str) -> int:
    total = _kib_bytes(capacity, name + tr(" 总容量"))
    reserved = _kib_bytes(reserve, name + tr(" 预留"))
    if total == 0 or reserved > total:
        raise ValueError(tr("{0} 总容量须大于零，预留不能超过总容量。", name))
    return total - reserved


def export_limits(flash: str, ram: str, flash_reserve: str, ram_reserve: str) -> dict:
    """Convert the checked KiB dialog configuration to exporter byte limits."""
    return {"flash_budget_bytes": _available("Flash", flash, flash_reserve),
            "ram_budget_bytes": _available("SRAM", ram, ram_reserve)}


def _budget_line(name: str, capacity: str, reserve: str, required: int) -> tuple[str, bool]:
    available = _available(name, capacity, reserve)
    difference = available - required
    status = tr("至少超出") if difference < 0 else tr("最多余下")
    return (tr(
        "{0}    可分配 {1:,} B    下界 {2:,} B    {3} {4:,} B",
        name, available, required, status, abs(difference)), difference < 0)


def selection_summary(search: dict) -> str:
    """Describe the resolved schedule without implying measured speed."""
    decision = search["decision"]
    row = search["candidates"][search["selected"]]
    if decision == "native":
        return ""
    if decision == "budget_exceeded":
        return tr("当前预算不足")
    if decision == "projection_grouping":
        return tr("循环层使用 {0} 步输入投影", row['recurrent_block'])
    if decision == "no_integer_path":
        return tr("没有可直连的整数层，保留浮点后处理")
    if decision == "integer_over_budget":
        return tr("定点方案超出预算，使用浮点重定标")
    if decision == "floating_ranked_first":
        return tr("按当前目标选用浮点重定标")
    outputs = search["projection_outputs"]
    count = sum(value == "q28" for value in outputs.values())
    text = tr("{0} 个卷积或全连接输出直接传递整数", count)
    if decision in ("without_tables", "fewer_tables"):
        text += tr("，部分激活使用浮点以节省查表空间")
    if decision == "without_replay_layers":
        text += tr("，部分输出使用浮点以减少重算")
    if decision == "without_transport":
        text += tr("，部分数据变换保留浮点以满足存储预算")
    return text


def deployment_budget(report: dict, flash: str, sram: str, flash_reserve: str,
                      sram_reserve: str) -> tuple[str, bool]:
    """Compare a refreshed report against KiB limits. Raise ValueError for invalid inputs."""
    summary = report["summary"]
    parameters = summary.get("deployed_parameter_bytes")
    workspace = summary.get("workspace_bytes_lower_bound")
    if parameters is None or workspace is None:
        raise ValueError(tr("缺少部署估算，请导入支持导出的模型并更新估算。"))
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
        mode = tr("连续流") if budget["usage"] == "stream" else tr("单次推理")
        lines.append(tr("{0}    {1} 份 × {2:,} B", mode, budget['instances'], budget['context_bytes']))
    if info.get("streaming"):
        stream = info["streaming"]
        lines.append(tr(
            "可选流式上下文    {0:,} B（已含单次工作区，另需预留状态 {1:,} B）",
            stream['total_bytes'], stream['additional_bytes']))
    buffers = info.get("q28", {}).get("dynamic_buffers", {})
    if buffers:
        replay = sum(item["dot_passes"] == 2 for item in buffers.values())
        lines.append(tr("动态整数重定标    全量保留 {0} 层，可能重算点积 {1} 层", len(buffers) - replay, replay))
        if replay:
            partial = [item for item in buffers.values() if item.get("mode") == "partial"]
            if partial:
                saved = sum(item["retained_channels"] for item in partial)
                lines.append(tr("部分重算    其中 {0} 层合计至少可复用 {1:,} 个通道的结果", len(partial), saved))
            extra = sum(item["extra_macs"] for item in buffers.values())
            lines.append(tr("重算开销    最多增加 {0:,} 次乘加（按稠密卷积或全连接估算）", extra))
    arena = info.get("arena", {})
    largest = arena.get("largest_peak_buffers", [])
    if largest:
        items = "、".join(tr("{0} 占 {1:,} B", v['owner'], v['bytes']) for v in largest[:2])
        lines.append(tr("峰值节点 {0}    {1}", arena['peak_live_index'], items))
    tiles = info.get("q28", {}).get("channel_tiles")
    if tiles:
        lines.append(tr("静态分块    {0} 组卷积按通道分块，点积次数不变", len(tiles)))
    if info.get("scratch_reuse_bytes"):
        lines.append(tr("临时缓冲复用    已节省 {0:,} B", info['scratch_reuse_bytes']))
    arrays = info.get("array_payload_by_parameter", {})
    if arrays:
        largest = max(arrays, key=arrays.get)
        lines.append(tr("最大参数    {0}    {1:,} B", largest, arrays[largest]))
    widths = {"float": 4, "int32_t": 4, "int": 4, "int16_t": 2, "int8_t": 1, "uint8_t": 1}
    buffers = {m["name"]: widths[m["type"]] * m["elements"] for m in info.get("workspace_members", [])}
    if buffers:
        largest = max(buffers, key=buffers.get)
        lines.append(tr("最大工作区成员    {0}    {1:,} B", largest, buffers[largest]))
    if info.get("workspace_peak_node"):
        lines.append(tr("浮点区峰值节点    {0}", info['workspace_peak_node']))
    if info.get("quant_scratch_node"):
        size = f"    {buffers['codes']:,} B" if "codes" in buffers else ""
        lines.append(tr("编码区峰值节点    {0}{1}", info['quant_scratch_node'], size))
    return "\n".join(lines), flash_exceeded or sram_exceeded


def percent(value):
    return tr("未提供标签") if value is None else f"{100 * value:.2f}%"


def reduction(before, after):
    if before is None or after is None:
        return tr("未知")
    if before == 0:
        return tr("无变化") if after == 0 else tr("新增")
    ratio = 100 * (before - after) / before
    return tr("减少 {0:.2f}%", ratio) if ratio >= 0 else tr("增加 {0:.2f}%", -ratio)


def validation_view(result):
    if not result:
        return {"headline": tr("尚未验证当前候选"), "tone": "pending", "reference": "—", "candidate": "—",
                "delta": "—", "agreement": "—", "scope": tr("选择独立验证数据后点击“运行 FP32 对比”。"),
                "errors": ""}
    old, new = result.get("reference_accuracy"), result.get("candidate_accuracy")
    if old is None or new is None:
        headline, tone, delta = tr("已比较输出 · 任务准确率未知"), "pending", tr("无标签")
    else:
        difference = (new - old) * 100
        delta = tr("{0:+.2f} 个百分点", difference)
        headline = tr("此批样本准确率下降 · 请降低压缩强度或恢复模型") if difference < 0 else tr("此批样本准确率未下降 · 仍需独立验收")
        tone = "warning" if difference < 0 else "good"
    agreement = result.get("prediction_agreement")
    elapsed = result.get("elapsed_seconds")
    scope = tr("{0:,} 个样本 · CPU / PyTorch FP32", result.get('samples', 0))
    if elapsed is not None:
        scope += tr(" · 比较用时 {0:.2f} s（含准备，不是设备推理耗时）", elapsed)
    context = result.get("evaluation_context", {})
    if context.get("calibration_overlap"):
        headline, tone = tr("验证数据与校准数据相同 · 仅供诊断"), "warning"
    return {"headline": headline, "tone": tone, "reference": percent(old), "candidate": percent(new),
            "delta": delta, "agreement": "—" if agreement is None else percent(agreement), "scope": scope,
            "errors": tr(
                "输出误差：RMSE {0:.4g} · 最大绝对误差 {1:.4g}",
                result.get('rmse', 0), result.get('max_abs_error', 0))}


def change_description(change):
    method = change.get("method", "unknown")
    names = {value: key for key, value in METHODS.items()}
    title = names.get(method, method)
    old, new = change.get("weights_before"), change.get("weights_after")
    detail = tr(" · 矩阵权重 {0:,} → {1:,}", old, new) if old is not None and new is not None else ""
    if method == "head8":
        detail += tr(" · 合并后保留 {0} 个分类特征", change.get("kept", 0))
    if method == "svd" and "rank" in change:
        detail += tr(" · 保留秩 {0}", change['rank'])
        if change.get("exact_linear_rank_retained"):
            detail += tr("（完整有效秩，FP32 仅有舍入差异）")
        else:
            detail += tr("（截断秩，可能损失精度）")
    return title + detail
