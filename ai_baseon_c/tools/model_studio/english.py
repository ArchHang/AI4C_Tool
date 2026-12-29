"""English catalog for Model Studio. Placeholders follow the Chinese source."""

MESSAGES = {
    "仅存非零权重和位置。权重从 {0:,} B 减至 {1:,} B，编码不改变数值。":
        "Nonzero weights and positions use {1:,} B instead of {0:,} B. The weight codes are unchanged.",
    " {0} 个全连接层省下 {1:,} B，读取位置会增加计算。":
        " Saved {1:,} B across {0} linear layers. Decoding positions adds work.",
    "允许融合线性子图（无需样本）": "Fuse affine regions without samples",
    "提高 SiLU 精度（INT16）": "Higher precision SiLU (INT16)",
    " · SiLU 混合精度": " · Mixed precision SiLU",
    "无需训练样本。对部分 SiLU 激活临时使用 16 位，权重仍用 INT8。"
    "可减少小信号误差，也可能增加耗时。导出后请比较原模型和 C 的输出。":
        "Use 16-bit values for selected SiLU activations without training samples. Weights stay INT8. "
        "This can reduce small-signal errors and may take longer. Compare C outputs with the source model.",
    "已提高 {0} 处 SiLU 的精度，其中 {1} 处直接传递编码。":
        "Raised precision at {0} SiLU nodes. {1} pass codes directly to the next layer.",
    "未找到适合提高精度的 SiLU，已保留原有精度。":
        "No eligible SiLU nodes. Kept the original precision.",
    " · 允许融合线性子图": " · Affine fusion allowed",
    "尝试合并连续线性层、同源卷积分支，或将全局平均提前。"
    "只接受能节省计算或存储且不增加工作区的方案。INT8 预测可能改变，请用独立样本验证。":
        "Merge consecutive linear maps, combine parallel convolutions or move global averaging earlier. "
        "Requires compute or storage savings without workspace growth. INT8 decisions can change. "
        "Use independent inputs to verify the export.",
    "已融合线性子图，INT8 结果可能变化。请用独立样本与原图比较。":
        "Affine regions fused. INT8 outputs may change. Compare with the original graph on independent inputs.",
    "未找到符合资源和计算量要求的合并方案，保留原图。":
        "Kept the original graph. No merge met the resource and compute limits.",
    "合并分类头 · 可选分组剪枝": "Merge classifier · optional group pruning",
    "填 0 只合并两层。再省空间可填 12.5，需校准。请用独立数据验证。": "0 merges only. Try 12.5 with calibration to save more storage. Validate on separate data.",
    " · 合并后保留 {0} 个分类特征": " · {0} classifier features retained",
    "适合末尾有两个连续线性层的 CNN。填 0 也会合并两层，可能改变输出。\n填 12.5 表示再剪掉约八分之一的输入组，每组 8 个特征。请选 16～128 个代表性训练样本。\n动态 INT8 可省存储，收集特征也要时间。请检查每类召回和设备耗时。": "For CNNs ending in two consecutive linear layers. Even 0 merges the layers and may change scores.\n12.5 removes about one in eight groups of eight features. Supply 16 to 128 representative training samples.\nDynamic INT8 can save storage. Gathering features takes time. Check per-class recall and device latency.",
    "分类头合并需要先恢复原模型。": "Restore the original model before merging the classifier.",
    "分类头已合并。请用独立数据验证导出的动态 INT8 结果。": "Classifier merged. Validate the exported dynamic INT8 model on held-out data.",
    "分类头合并适合动态 INT8。当前配置不会使用分组压紧。": "Classifier merging targets dynamic INT8. The selected configuration does not pack groups.",
    "剪枝后至少保留一组。若只需合并两层，请填 0。": "Retain at least one group. Use 0 to merge only.",
    "分类特征数须为 8 的倍数且至少有两组。可填 0 仅合并分类头。": "Use a multiple of 8 with at least two groups. Use 0 to merge only.",
    (
        "均衡适合第一次导出。工具先检查预算，再尽量少重复计算、少用 RAM。\n"
        "速度和存储难以兼顾时，再选择最紧张的那一项。"
    ): (
        "Start with Balanced. It checks your budget, then tries to avoid repeated work and keep RAM "
        "low.\n"
        "If resources are tight, give priority to the one you lack."
    ),
    (
        "速度优先会尽量让更多中间结果直接用整数传给下一层，可能多用 RAM。\n"
        "这是根据计算图做的估算。请在目标设备上计时确认。"
    ): (
        "Speed favors passing more results directly between layers as integers. It may need more RAM.\n"
        "This is an estimate. Measure latency on your target."
    ),
    (
        "RAM 不够时选这项。工具可以重新计算部分结果，少留一份临时数据。\n"
        "这样可能省内存，也可能让每次推理变慢。"
    ): (
        "Use this when RAM is tight. The tool may recompute some results to avoid storing them.\n"
        "This can reduce peak memory but increase inference time."
    ),
    (
        "Flash 紧张时选这项。符合条件的 INT8 全连接层只保存非零权重和位置，已有的零值不会改变。\n"
        "读取位置需要时间。请比较板上速度，并核对最终链接大小。"
    ): (
        "When Flash is tight, eligible INT8 linear layers can store nonzero weights and their "
        "positions without changing the weight codes.\n"
        "Decoding takes time. Check target latency and the final linker map."
    ),
    (
        "自动模式按权重选择小数位数，用来把乘加结果换算到下一层的范围。\n"
        "通常保留自动即可。改小数位数不会把 INT8 权重变成更宽的整数。"
    ): (
        "Fractional bits control how the accumulated result is scaled for the next layer. Auto picks a "
        "starting value from the weights.\n"
        "Leave Auto on for most models. Weight width stays the same."
    ),
    (
        "手动指定 16 到 48 位小数。位数太少会增加舍入误差，太多会缩小可表示的范围。\n"
        "适合复现实验。动态推理仍会在可能溢出或倍率接近零时调整。"
    ): (
        "Choose 16 to 48 fractional bits to reproduce an experiment. Fewer bits increase rounding "
        "error. More bits reduce range.\n"
        "Dynamic inference can still adjust to avoid overflow or a multiplier rounding to zero."
    ),
    (
        "各通道的换算倍率差距很大时可试倍率归一化。动态模式分通道选位，静态模式共用安全位数。\n"
        "小倍率可能更准确。请用同一批样本核对误差和耗时。"
    ): (
        "Try normalized multipliers if channels have very different scales. Dynamic mode chooses bits "
        "per channel. Static mode uses one safe setting.\n"
        "Small multipliers may be more accurate. Compare error and time on the same samples."
    ),
    (
        "一般留空。只有为这份模型和校准数据拟合过分类头时，才选择对应的 JSON。\n"
        "它会改变分类分数。权重定标等配置不匹配时导出会停止。"
    ): (
        "Usually leave this blank. Choose a fitted head JSON only for the matching model and "
        "calibration data.\n"
        "It changes class scores. Export stops if settings such as weight scaling do not match."
    ),
    (
        "自动适配：导出一份源码，编译时按指令集和算子形状启用加速。无法确认时保留通用路径。\n"
        "指定处理器：按实际核心和浮点配置导出。通用 C 关闭专用内核，仍可使用硬件浮点。\n"
        "实测优化：先导出自动适配的动态 INT8 图，再比较 Arm 设备上的实测结果。"
    ): (
        "Auto uses one source package. Compiler features and shapes select kernels with a generic fallback.\n"
        "Choose a specific CPU and floating-point configuration, or Portable C for scalar kernels with optional hardware FP.\n"
        "For measured tuning, export a dynamic INT8 graph with Auto, then compare timings on Arm."
    ),
    (
        "芯片支持 DSP 或 NEON 时，开启后可一次处理多个数据。选错可能导致程序无法运行。\n"
        "关闭 DSP 仍可使用浮点单元。A7、A9 使用 NEON 需要启用硬件浮点。"
    ): (
        "DSP or NEON can process several values at once. Enable only instructions supported by your "
        "chip.\n"
        "Disabling DSP still allows the FPU. NEON on A7 and A9 requires hardware floating point."
    ),
    (
        "已有工程时优先沿用其设置。没有浮点单元或未启用时选 soft。\n"
        "hard 和 softfp 都能使用硬件浮点，但传参规则不同。模型和固件必须使用兼容的规则，否则可能链接失败。"
    ): (
        "Follow the firmware settings. Select soft if the FPU is absent or disabled.\n"
        "Both hard and softfp can use the FPU, but pass arguments differently. A mismatch can prevent "
        "linking."
    ),
    (
        "逐张量让所有通道共用一个量化步长，所需的步长数据较少。\n"
        "如果强信号掩盖了弱信号，改用逐通道，再比较同一批输入的结果。"
    ): (
        "Per-tensor scaling shares one step across all channels and stores fewer scales.\n"
        "If strong signals drown out weak ones, try per-channel scaling on the same inputs."
    ),
    (
        "逐通道为每个通道单独选择量化步长。信号强弱差别大时，能更好地保留弱信号。\n"
        "需要额外保存步长，计算开销也可能增加。"
    ): (
        "Per-channel scaling gives each channel its own step. It can preserve weak signals next to much "
        "stronger ones.\n"
        "Extra scales cost memory and may take more time."
    ),
    (
        "只有深度卷积保留浮点，便于排查这一层的量化误差。参数通常更大。\n"
        "图中还需要其他可量化的算子。"
    ): (
        "Keep depthwise convolution in floating point to isolate its quantization error. Parameters "
        "usually take more space.\n"
        "The graph needs another quantizable operator."
    ),
    (
        "MinMax 用校准样本里看到的最小值和最大值确定范围，适合快速试跑。\n"
        "少量极端值可能拉宽范围，使普通输入的细节变少。"
    ): (
        "MinMax uses the smallest and largest values in the calibration samples. Try it for a quick "
        "baseline.\n"
        "Outliers can widen the range and reduce detail in typical inputs."
    ),
    (
        "L3 会尝试多个范围，优先减小较大的误差。无需标签，校准更久。\n"
        "少数极端值可能被截断，验证时请包含这些情况。"
    ): (
        "L3 tries several ranges and gives larger errors more weight. It needs no labels but takes "
        "longer.\n"
        "Extreme values may be clipped. Include them in verification."
    ),
    (
        "输出重建用至少 16 个无标签训练样本调整权重的取整方向，使输出更接近浮点模型。\n"
        "导出更慢，设备端无需额外参数。"
    ): (
        "Reconstruction uses at least 16 unlabeled training examples to adjust weight rounding toward "
        "the floating-point output.\n"
        "Export takes longer without adding parameters on the device."
    ),
    (
        "类别均衡校准需要带标签的样本。它会调整分类偏置，可用于减少指定类别的漏检。\n"
        "漏检减少时，误报也可能增多。请同时检查两项。"
    ): (
        "Class balancing uses labeled examples to adjust class biases and may reduce missed detections "
        "for selected classes.\n"
        "Check false alarms too. They may increase."
    ),
    (
        "INT8 适合先试。每个量化权重占 1 字节，通常比 FP32 省空间。\n"
        "取整会改变输出。请用独立样本验证，实际速度取决于芯片和算子。"
    ): (
        "Start with INT8. Each quantized weight takes one byte, usually saving space over FP32.\n"
        "Rounding changes outputs. Verify on held-out inputs. Speed depends on the chip and operators."
    ),
    (
        "INT8 误差偏大时可试 INT16。每个量化权重占 2 字节，能保留更多细节。\n"
        "使用 64 位累加，部分计算仍用浮点，可能比 INT8 慢。"
    ): (
        "Try INT16 if INT8 error is too high. Each quantized weight takes two bytes and preserves more "
        "detail.\n"
        "64-bit accumulation and floating-point operations may make it slower."
    ),
    (
        "FP32 保留原始浮点权重，适合作为精度对照。每个权重占 4 字节。\n"
        "如果设备放不下，可换 INT8 或 INT16，再比较输出。"
    ): (
        "FP32 preserves the floating-point weights for a reference. Each weight takes four bytes.\n"
        "If it does not fit, compare the outputs of INT8 or INT16."
    ),
    (
        "同时导出 INT8 和 FP32，便于用相同输入检查量化前后的输出。\n"
        "保留两套参数会增加存储占用。正式部署时可只导出验证过的一种。"
    ): (
        "Export INT8 and FP32 together to compare outputs on identical inputs.\n"
        "Keeping both parameter sets costs space. For deployment, export just the version you verified."
    ),
    (
        "MaxAbs 按每个通道最大的权重绝对值确定步长。转换快，适合第一次尝试。\n"
        "若少数特别大的权重让小权重都变成零，可改试 MSE。"
    ): (
        "MaxAbs uses the largest absolute weight in each channel. It is fast to convert and a good "
        "first choice.\n"
        "If outliers cause small weights to round to zero, try MSE."
    ),
    (
        "最小二乘会在 MSE 的基础上继续微调步长，只有权重误差变小时才保留调整。\n"
        "转换更慢，设备上的数组和计算量不增加。"
    ): (
        "Least squares refines MSE scales and keeps only changes that lower weight error.\n"
        "Conversion takes longer. Device storage and computation stay the same."
    ),
    (
        "MSE 会尝试多个步长，选择能让还原后的权重整体更接近原值的一个。\n"
        "转换更慢，少数大权重可能被截断。权重误差变小不保证分类准确率提高。"
    ): (
        "MSE tries several scales to make the reconstructed weights closer to the originals overall.\n"
        "Conversion takes longer and may clip outliers. Lower weight error does not guarantee better "
        "accuracy."
    ),
    (
        "压缩会生成一个候选模型，原文件保留。先尝试较小比例，再用独立数据检查输出。\n"
        "如果效果变差，可以恢复原模型。"
    ): (
        "Compression creates a candidate while keeping the original file. Start with a small reduction "
        "and check held-out data.\n"
        "Restore the original model if quality drops."
    ),
    (
        "SVD 只压缩兼容 CNN 末尾连续的线性层，不改卷积层。\n"
        "保留的维度越少，分类头通常越小，也越可能丢失区分类别的信息。"
    ): (
        "SVD compresses consecutive linear layers at the end of supported CNNs. Convolutions stay "
        "unchanged.\n"
        "Keeping fewer dimensions can shrink the head but lose information needed to distinguish "
        "classes."
    ),
    (
        "蒸馏先删通道，再让小模型模仿原模型的输出。至少准备 8 个有代表性的训练样本。\n"
        "比直接剪枝耗时，可能找回部分精度。"
    ): (
        "Distillation removes channels, then teaches the smaller model to match the original. Provide "
        "at least 8 representative training samples.\n"
        "It takes longer than pruning alone and may recover some accuracy."
    ),
    (
        "通道重建会尝试删除影响较小的卷积通道，再用校准数据调整剩余权重。\n"
        "只适用于兼容的 CNN。校准数据要覆盖实际场景，否则新输入可能误差很大。"
    ): (
        "Reconstruction removes less influential convolution channels and adjusts the remaining weights "
        "using calibration data.\n"
        "Supported CNNs only. Unrepresentative samples may lead to large errors on new inputs."
    ),
    (
        "Taylor 用校准样本估计删掉哪些通道或隐藏单元影响最小，再调整分类头。\n"
        "需要额外计算。样本与实际输入差异大时可能选错。"
    ): (
        "Taylor uses calibration samples to estimate which channels or hidden units matter least, then "
        "adjusts the classifier.\n"
        "It takes extra work and can choose poorly if the samples do not match real inputs."
    ),
    (
        "FPGM 优先删掉功能可能重复的通道或隐藏单元，依据是权重相似程度。\n"
        "无需样本即可剪枝。相似的权重仍可能各有用途，导出前请验证。"
    ): (
        "FPGM removes channels or hidden units with similar weights. It needs no samples for pruning.\n"
        "Similar units can still serve different purposes, so verify before export."
    ),
    (
        "L1 优先删除权重绝对值总和较小的通道或隐藏单元。无需样本，适合快速试验。\n"
        "小权重也可能很关键，先用较小比例。"
    ): (
        "L1 removes channels or hidden units with a small sum of absolute weights. It is quick and "
        "needs no samples.\n"
        "Small weights may still matter. Start with a low percentage."
    ),
    (
        "非结构化剪枝把部分权重改成零，数组尺寸保持不变。\n"
        "当前稠密内核仍会做这些乘加。若想减小部署文件，请选能删除整个通道的方法。"
    ): (
        "Unstructured pruning sets selected weights to zero without shrinking the arrays.\n"
        "Dense kernels still process them. To shrink the export, choose a method that removes whole "
        "channels."
    ),
    (
        "例如填 20，结构化剪枝会尝试从每个可剪层删去约 20% 的单元。全网参数量的降幅会不同。SVD 只调整分类头。\n"
        "再次压缩会继续处理当前候选。"
    ): (
        "At 20%, structured pruning tries to remove about one in five units from each eligible layer. "
        "Total parameter savings will differ. SVD only changes the head.\n"
        "Repeating the operation compresses the current candidate again."
    ),
    (
        "从训练集挑选典型输入，用于决定保留哪些通道或调整权重。可选 .npy、.npz 或 manifest.csv。\n"
        "预处理要与实际使用时一致。另留一批样本做最终验证。"
    ): (
        "Choose typical training inputs to select channels or adjust weights. Use .npy, .npz or "
        "manifest.csv.\n"
        "Match real preprocessing and keep separate samples for final verification."
    ),
    (
        "MAC 是一次输入的乘加次数，不能直接换算成毫秒。参数存储量只算导出数组，程序代码也要占 Flash。\n"
        "工作区下限不含对齐、栈和输入输出缓冲。给设备分配 RAM 时要留余量。"
    ): (
        "MAC counts multiply-accumulates per input. It cannot predict milliseconds. Parameter storage "
        "covers arrays. Program code also uses Flash.\n"
        "The workspace lower bound excludes alignment, stack and I/O buffers. Leave RAM for these too."
    ),
    (
        "这里统计文件里的权重、偏置和运行统计等所有张量，共享数据可能重复计数。\n"
        "补充模型结构后，才能估算计算量和部署时需要的内存。"
    ): (
        "This counts all stored tensors, including weights, biases and running statistics. Shared data "
        "can be counted more than once.\n"
        "Add the model structure to estimate computation and deployment memory."
    ),
    (
        "每增加 1 个 uint8 编码，实际输入增加一个步长。例如零点为 0、步长为 1/255 时，255 还原为 1。\n"
        "请填写对应的小数并沿用训练时的预处理。步长必须大于 0。"
    ): (
        "One step is the change in real input for one uint8 code. With zero point 0 and scale 1/255, "
        "code 255 means 1.\n"
        "Enter the positive decimal scale used in preprocessing."
    ),
    (
        "输入零点是表示实际数值 0 的 uint8 编码，范围为 0 到 255。\n"
        "例如零点填 128，编码 128 就代表 0。填错会让整批输入一起偏移。"
    ): (
        "The zero point is the uint8 code for the real value zero, from 0 to 255.\n"
        "With a zero point of 128, code 128 means zero. A wrong value shifts all inputs."
    ),
    (
        "直接从常量区读取权重，不额外占用缓存 RAM。内存紧张时先用这项。\n"
        "如果常量区读取慢且有空闲 RAM，可试复制到工作区。"
    ): (
        "Read weights directly from constants with no extra cache RAM. Use this when memory is tight.\n"
        "If constants are slow to read and RAM is available, try copying to the workspace."
    ),
    (
        "初始化时把预算内的 INT8 卷积权重复制到 RAM，后续推理可以重复读取。\n"
        "常量区较慢时可能加速。需要更多 RAM，首次初始化也会更久。"
    ): (
        "Copy eligible INT8 convolution weights into RAM once at initialization.\n"
        "Repeated inference may be faster when constants are slow to read. This costs RAM and startup "
        "time."
    ),
    (
        "提前按 DSP 计算顺序整理适用的卷积权重，减少运行时的重复转换。\n"
        "需要更多 RAM 和初始化时间。不支持的内核仍使用常规路径，请实测速度。"
    ): (
        "Prepare eligible weights in DSP order to reduce repeated conversion.\n"
        "This costs RAM and initialization time. Unsupported kernels keep the regular path. Measure "
        "speed on the device."
    ),
    (
        "填写愿意分给卷积权重缓存的 RAM 字节数，留空使用默认预算。它只限制这部分缓存。\n"
        "数值增大可能容纳更多层，也会挤占其他功能可用的内存。"
    ): (
        "Enter a RAM budget in bytes for the convolution weight cache only. Leave blank for the "
        "default.\n"
        "A larger budget may fit more layers, leaving less RAM for other tasks."
    ),
    (
        "动态模式每次根据当前输入确定范围，无需校准数据。输入变化大时先选它。\n"
        "每次推理需要额外计算范围。"
    ): (
        "Dynamic mode chooses a range for each input without calibration data. Start here if inputs "
        "vary widely.\n"
        "It spends extra work finding the range during inference."
    ),
    (
        "静态模式用代表性训练样本提前确定范围，可减少推理时的计算。\n"
        "超出范围的值会被截断。请用独立数据检查少见和极端输入。"
    ): (
        "Static mode sets ranges in advance from representative training samples. This can reduce "
        "inference work.\n"
        "Values outside the range are clipped. Check rare and extreme inputs on held-out data."
    ),
    (
        "自动模式按网络形状、优化目标和预算选择一次处理几个时间步。\n"
        "无论选哪项，隐藏状态仍按原来的时间顺序更新。"
    ): (
        "Auto selects how many time steps to project together using shape, objective and budget.\n"
        "All options update the hidden state in time order."
    ),
    (
        "单步投影一次只处理一个时间步，需要的临时空间较小。\n"
        "适合 RAM 紧张的设备，但可能多次读取相同权重。"
    ): (
        "Project one time step at a time to keep temporary storage small.\n"
        "Good for limited RAM, though weights may be read more often."
    ),
    (
        "双步投影让相邻两个时间步共用一次权重读取，可能加快推理。\n"
        "需要额外暂存结果，隐藏状态仍按顺序更新。"
    ): (
        "Project two neighboring steps together to reuse weights and potentially speed up inference.\n"
        "This needs extra temporary storage. Hidden states still update in order."
    ),
    (
        "自动模式按资源预算在整数查表与浮点计算之间选择。优先省 Flash 时可能改用浮点。\n"
        "两种方法的输出会有细微差异，请用完整序列验证。"
    ): (
        "Auto chooses a lookup table or floating point according to budget. Saving Flash may favor "
        "floating point.\n"
        "The results can differ slightly. Verify complete sequences."
    ),
    (
        "整数查表用预先算好的数值近似门函数。多层共用 516 字节的表，可能减少重复计算。\n"
        "表格有精度限制，请检查长序列的输出。"
    ): (
        "Integer lookup approximates gate functions using a shared 516-byte table. It can save repeated "
        "computation.\n"
        "The table has limited precision. Check long sequences."
    ),
    (
        "直接用浮点计算门函数，省去整数查找表。适合 Flash 紧张或需要排查查表误差时使用。\n"
        "没有硬件浮点的设备可能更慢。"
    ): (
        "Compute gates in floating point to avoid the integer table. Use this to save table space or "
        "investigate lookup error.\n"
        "It may be slower without an FPU."
    ),
    (
        "逐时间步调整隐藏状态的量化范围，适合幅度随时间变化的序列。\n"
        "每步都要计算范围。如果误差随时间累积，可试混合精度。"
    ): (
        "Adjust the hidden-state range at each step for signals that change in scale.\n"
        "Finding the range takes work. If errors grow over time, try mixed precision."
    ),
    (
        "用 INT16 临时保存反馈给下一步的隐藏状态，权重仍为 INT8，有助于减少长序列误差。\n"
        "每个隐藏单元约多用 1 字节，支持的隐藏宽度不超过 512。"
    ): (
        "Use INT16 for temporary hidden feedback while keeping INT8 weights. This can reduce "
        "long-sequence error.\n"
        "Allow about one extra byte per hidden unit. Maximum supported width is 512."
    ),
    (
        "隐藏状态有明确上下限时可固定范围，省去每步寻找峰值的工作。\n"
        "较小的状态值可能被舍成零，请先检查长序列结果。"
    ): (
        "Use a fixed range for bounded states to skip the peak search at every step.\n"
        "Small states may round to zero. Test long sequences first."
    ),
    (
        "用 GCC 比较多种量化设置，耗时更长。只有输入时比较与浮点输出的差距，有标签时还会检查分类结果。\n"
        "至少 16 个样本。连续流需至少 4 条序列、共 16 块，并在 .npz 中提供 stream_start，样本上限要覆盖整份文件。"
    ): (
        "GCC tests several quantization settings. This takes longer. Inputs alone show differences from "
        "floating point. Labels also allow classification checks.\n"
        "Use at least 16 samples. For streams, include stream_start in the .npz, at least 4 sequences "
        "and 16 blocks total. Set the sample limit to cover the whole file."
    ),
    (
        "没有实测数据可以留空。要按设备耗时选择方案，先导出性能测试包，逐个测量并填写 profile.json。\n"
        "再取消勾选并选取该文件。两次的模型、训练数据和设置要一致。工具不会连接设备。"
    ): (
        "Leave blank without device timings. To use them, export the test package, measure each "
        "candidate and fill in profile.json.\n"
        "Clear the checkbox, then select that file with the same model, training data and settings. The "
        "tool does not connect to the device."
    ),
    (
        "选择未参与校准的样本，检查导出的 C 模型。带标签时还能统计准确率。\n"
        "连续流请用 .npz。stream_start 中 1 表示新序列，0 表示延续。短块用 stream_steps 标明实际步数。"
    ): (
        "Choose samples held out from calibration to check the exported C model. Labels also allow "
        "accuracy checks.\n"
        "For streams use .npz with stream_start set to 1 for a new sequence or 0 to continue. Give "
        "actual lengths in stream_steps for short blocks."
    ),
    (
        "填入允许的最大输出差值，例如 0.05。任何一个输出超过上限，验证就会失败。\n"
        "留空表示不设这项门槛。差值按模型输出的单位计算。"
    ): (
        "Enter the largest allowed output difference, for example 0.05. Any output above that error "
        "fails verification.\n"
        "Leave blank for no limit. The difference uses the model output units."
    ),
    (
        "有分类标签时可设最低准确率，例如 0.95 表示至少 95% 的样本要判对。\n"
        "低于门槛会验证失败。没有标签时请留空。"
    ): (
        "With class labels, set the minimum fraction correct. For example, 0.95 requires at least 95% "
        "correct.\n"
        "Lower accuracy fails verification. Leave blank without labels."
    ),
    "打开部署项目…": "Open deployment project…",
    "另存为部署项目…": "Save deployment project as…",
    "比较部署方案…": "Compare deployment options…",
    "逐层误差与耗时…": "Layer error and timing…",
    "项目已变更，请重新打开。": "Project changed. Please reopen it.",
    "选择保存项目的父目录": "Choose a parent folder for the project",
    "确认复制数据": "Confirm data copy",
    "项目会包含模型和下列数据文件的完整副本。分享前请检查隐私。": "The project will include the model and full copies of these data files. Check privacy before sharing.",
    "项目已保存。换电脑时请复制整个目录。": "Project saved. Copy the entire folder to another computer.",
    "保存部署项目": "Save deployment project",
    "该项目包含命令行专用设置。请使用 --project 复现。": "This project has CLI-only settings. Replay it with --project.",
    "项目已加载并校验文件。导出时会重新执行所选验证。": "Files checked. Selected verification will run again at export.",
    "检查部署项目": "Check deployment project",
    "比较部署方案": "Compare deployment options",
    "选择验证样本并运行主机 C 测试？选择“否”仅比较预计资源，无需数据。": "Select validation samples and run C on the host? Choose No for resource estimates without data.",
    "选择独立验证样本": "Select independent validation samples",
    "分析执行段": "Profile execution segments",
    "逐层误差与耗时": "Layer error and timing",
    "部署方案": "Candidate",
    "评估状态": "Evaluation",
    "已知 RAM (B)": "Known RAM (B)",
    "参数 (B)": "Params (B)",
    "主机 µs": "Host µs",
    "最大绝对差": "Max abs diff",
    "分类正确率": "Accuracy",
    "回归 RMSE": "Task RMSE",
    "★ 表示没有其他方案在全部可比指标上都不差且至少一项更好。采用各精度默认策略，资源为估算，主机耗时仅供参考。选中行查看说明。": "★ No other option matches or improves all comparable metrics and improves at least one. Default policies, estimated resources and host times only. Select a row for details.",
    "执行段": "Segment",
    "末端节点": "Last node",
    "最差样本索引": "Worst sample index",
    "{0} 个输入 · 相对 FP32 C 的输出最大绝对差 {1} · 整网主机耗时 {2} µs。融合段仅比较可读取的边界，计时含探针开销。": "{0} inputs · max output difference vs FP32 C {1} · host {2} µs. Only readable segment boundaries are compared. Segment times include probe overhead.",
    "保存报告副本…": "Save report copy…",
    "— 表示没有可比数据。主机时间为七轮每样本均值的中位数。": "— means no comparable data. Host time is the median of seven per-sample batch means.",
    "当前模型只能比较整网输出。": "Only final scores can be compared for this model.",
    "仅估算": "Estimate only",
    "主机已测": "Host tested",
    "超过预算": "Over budget",
    "未通过验收": "Rejected",
    "不可用": "Unavailable",
    "候选方案 {0} / {1}   {2}": "Candidate {0} of {1}   {2}",
    "，上限 {0:.5g}": ", limit {0:.5g}",
    "，下限 {0:.2%}": ", minimum {0:.2%}",
    "图像分类": "Image classification",
    "传感器趋势": "Sensor trend",
    "最大绝对误差上限（可选）": "Max absolute error (optional)",
    "最低准确率（0 到 1，可选）": "Min. accuracy (0–1, optional)",
    "模型可用空间": "Model limits",
    "从设备总量估算": "From device capacity",
    "栈预留 (KiB)": "Stack (KiB)",
    "复用输入缓冲区": "Reuse input",
    "复用输出缓冲区": "Reuse output",
    "输入输出按每实例独立的浮点缓冲区计算。已复用的缓冲区必须计入应用预留，栈单独填写。空白容量不检查。": "Count float I/O per instance. Include reused buffers in application reserves. Enter stack separately. Blank capacities are unchecked.",
    "误差需为非负数，准确率填 0 到 1 的小数。留空只测量。": "Use a nonnegative error and accuracy from 0 to 1. Leave blank to measure only.",
    "至少填写一项设备容量。": "Enter at least one device capacity.",
    "{0} 个实例合计，单位 B": "Totals for {0} instance(s), in bytes",
    "工作区 {0:,}  ·  流状态 {1:,}  ·  输入 {2:,}  ·  输出 {3:,}": "Workspace {0:,}  ·  State {1:,}  ·  Input {2:,}  ·  Output {3:,}",
    "应用预留 {0:,}，其中已含 I/O {1:,}  ·  栈预留 {2}": "Application {0:,}, including {1:,} for I/O  ·  Stack allowance {2}",
    "未指定": "Unspecified",
    "共享参数 {0:,}  ·  Flash 预留 {1:,}": "Shared parameters {0:,}  ·  Reserved Flash {1:,}",
    "{0} 已知用量 {1:,}，未设上限": "{0} known use {1:,}, no limit",
    "{0} 已知用量 {1:,} / {2:,}，缺口 {3:,}": "{0} known use {1:,} / {2:,}, shortfall {3:,}",
    "整机尚未链接，栈峰值未测。请核对链接映射和栈水位。": "Firmware not linked. Check the linker map and measure peak stack use.",
    "未测": "Not measured",
    "达标": "Passed",
    "未达标": "Failed",
    "缺少依据": "Missing evidence",
    "仅测量": "Measured",
    "数值误差 · {0}": "Numerical error · {0}",
    "独立参考": "Independent reference",
    "  对照 {0}，最大绝对差 {1:.5g}": "  vs {0}, max absolute error {1:.5g}",
    "任务表现 · {0}": "Task quality · {0}",
    "错例（最多 20 条）    编号从 0 开始    真值 → 预测": "Errors (first 20)    Zero-based index    Label → Prediction",
    "验收详情与错例": "Checks and errors",
    "输入输出约定": "Input and output contract",
    "填写 JSON 或打开 io.json。仅记录调用方约定，不会转换输入。留空项请删除。": "Enter JSON or open io.json. Caller metadata only. Remove unknown fields. No transformation is applied.",
    "请输入 JSON 对象。": "Enter a JSON object.",
    "已记录调用约定，导出时将再次检查。": "Contract saved for this model. It will be checked again on export.",
    "打开 JSON…": "Open JSON…",
    "应用约定": "Apply contract",
    "4×4 灰度图，像素除以 255。第二行全亮，其余为零。横条得分 1，竖条 0.25。交换高宽会把横条变成竖条。": "4×4 grayscale, pixels divided by 255. Only row two is lit. Scores are 1 for horizontal and 0.25 for vertical. Transposing swaps the bars.",
    "8 次采样，前四次 0%，后四次 100%，输入除以 100。上升得分 1，下降 0。反转时间顺序会颠倒结果。": "Eight readings, four at 0% then four at 100%. Divide by 100. Scores are 1 for rising and 0 for falling. Reversing time flips the result.",
    "检测到 GCC。将用 4 条样本分别运行 FP32 和 INT8，最大绝对误差限值 0.01，要求全部分类正确。": "GCC found. Test FP32 and INT8 on four samples, requiring all labels correct and max absolute error ≤ 0.01.",
    "未检测到 GCC。仅导出并预览预期结果。将本机 GCC 的 bin 目录加入 PATH，重启后再验证。": "GCC not found. Export and preview expected results only. Add the GCC bin folder to PATH and restart to verify.",
    "离线示例": "Offline examples",
    "继续选择保存位置。": "Continue to choose a folder.",
    "FP32 和 INT8 均已在本机验证。": "FP32 and INT8 verified on this host.",
    "仅预览预期结果。本机尚未执行 C。": "Expected results only. C not run on this host.",
    "现在打开示例模型？": "Open the example model now?",
    "保留深度卷积后没有可量化算子，请选择 FP32 或关闭深度卷积保护。": (
        "Keeping depthwise convolutions in FP32 leaves no quantizable operators. "
        "Choose FP32 for the model or enable depthwise quantization."
    ),
    "没有可用的 INT8 整数重定标连接。请检查分支、激活与池化条件。": (
        "No connection supports INT8 integer requantization. Check branches, activations and pooling."
    ),
    "部署预算超限。": "Deployment budget exceeded.",
    "{0} 需 {1} B，可用 {2} B，超出 {3} B": "{0} requires {1} B, with {2} B available. Short by {3} B.",
    "RAM 每实例需 {0} B，可连续分配 {1} B，缺 {2} B": (
        "Each instance requires {0} B of RAM, with {1} contiguous bytes available. Short by {2} B."
    ),
    "语言 / Language": "Language",
    "语言已切换": "Language changed",
    "请先关闭子窗口，再切换语言。": "Close the open dialog before switching languages.",
    "语言已切换，但未能保存偏好设置。": "Language changed. Could not save preferences.",
    "自动选择后端 · 编译时适配": "Auto · select at compile time",
    "自动适配或指定处理器": "Auto or select a processor",
    "实测优化 · Arm…": "Tune on Arm measurements…",
    "实测优化 · Arm": "Measured tuning for Arm",
    "目标编译器决定可用指令，按算子选择内核。动态 INT8 包导出后可用“实测优化”比较 Arm 方案。": (
        "The compiler selects available kernels per operator. Compare Arm timings after exporting a dynamic INT8 graph."
    ),
    "1 · 生成待测内核和计时模板": "1 · Build trials and timing template",
    "2 · 读取实测结果并选出内核": "2 · Select from measured timings",
    "选择以自动适配导出的动态 INT8 图和目标 GCC。此处不会连接或烧录设备。": (
        "Select a dynamic INT8 graph exported with Auto and the target GCC. No devices will be accessed."
    ),
    "逐个链接 trials 中的目标文件，保持同一输入、时钟和存储位置。按正序和逆序各装载一次，每帧计时三次。": (
        "Link trial objects individually. Keep inputs, clock and memory placement fixed. "
        "Load in forward and reverse order and time each frame three times."
    ),
    "请选择实际用于测试的处理器。": "Select the processor used for the measurements.",
    "编译后端 {0}。各算子的可用路径见 schedule.json。": (
        "Compiled backend {0}. See schedule.json for available kernel paths."
    ),
    "两次装载，共 {0} 组帧内中位数，平均 {1:.4f} ms。实际栈水位 {2:,} B。": (
        "Two loads, {0} frame medians, mean {1:.4f} ms. Observed stack high-water mark {2:,} B."
    ),
    "默认内核不满足预算，已选择符合限制的最快候选。": (
        "The default exceeds the budget. Selected the fastest eligible candidate."
    ),
    "相对默认内核，平均耗时减少 {0:.2f}%。请换一批输入复核。": (
        "Mean latency fell by {0:.2f}% versus the default. Verify on separate inputs."
    ),
    "没有其他合格候选能稳定胜出，保留参照方案。": (
        "Kept the reference. No other eligible candidate consistently improved latency."
    ),
    "此时尚未按速度选型。完成设备测试后，请用第二步读取计时文件。": (
        "No speed ranking yet. Use step 2 with the completed timing file after testing on your device."
    ),
    "通用 C · 标量内核": "Portable C · Scalar",
    "标量": "Scalar",
    "沿用工程的 FPU 和 ABI": "Use project FPU and ABI",
    "软浮点 · soft": "Software floating point · soft",
    "单精度": "Single",
    "单 / 双精度": "Single / double",
    "标量 · 禁用 {0}": "Scalar · Disable {0}",
    " 加速": " acceleration",
    "未知": "Unknown",
    "逐时间步动态量化": "Dynamic per step",
    "混合精度反馈": "Mixed-precision feedback",
    "固定量程 · 有界状态": "Fixed scale · Bounded states",
    "查看操作记录": "Activity log",
    "分类头低秩分解 · SVD": "CNN classifier SVD",
    "就绪 · 导入模型开始分析": "Ready · Open a model to start",
    "质量尚未评估": "Not evaluated",
    "Model Studio · 模型分析与 C 部署": "Model Studio · Model analysis and C deployment",
    "打开模型…": "Open model…",
    "导出 C 模型…": "Export C model…",
    "文件": "File",
    "从训练权重准备计算图…": "Build graph from training code…",
    "查找算子": "Find operator",
    "检查部署预算…": "Check memory budget…",
    "RAM 与 Flash 联合规划…": "Plan RAM and Flash…",
    "Arm 编译与调度…": "Compile and schedule for Arm…",
    "操作记录与诊断…": "Activity and diagnostics…",
    "工具": "Tools",
    "模型工作台": "Model workspace",
    "导入模型，查看结构和资源，再比较优化候选。": "Inspect the graph and memory requirements, then compare candidates.",
    "模型参数": "Parameters",
    "乘加运算量 (MAC)": "MACs",
    "参数存储量": "Parameter size",
    "工作区下限": "Min. workspace",
    "模型结构": "Model graph",
    "逐层分析": "Layers",
    "张量参数": "Tensors",
    "优化对比": "Comparison",
    "验证结果": "Validation",
    "部署预览": "Deployment",
    "兼容性报告": "Compatibility",
    "模型概览": "Overview",
    "返回概览": "Back to overview",
    "层": "Layer",
    "算子": "Operator",
    "输入": "Input",
    "输出": "Output",
    "参数": "Params",
    "MAC 占比": "MAC %",
    "常量大小": "Constants",
    "张量": "Tensor",
    "维度": "Shape",
    "类型": "Type",
    "元素": "Elements",
    "字节": "Bytes",
    "零值比例": "Zeros",
    "最小": "Min",
    "最大": "Max",
    "尚未生成优化候选": "No candidate yet",
    "验证当前候选 →": "Validate candidate →",
    "常量大小变化": "Constant size change",
    "乘加运算量变化": "MAC change",
    "工作区下限变化": "Workspace change",
    "质量尚未验证": "Not validated",
    "资源指标": "Metric",
    "导入基线": "Baseline",
    "当前候选": "Candidate",
    "变化": "Change",
    "以上为资源估算。请在目标设备上核对实际耗时、Flash 和 RAM 占用。": "Estimates only. Compile and measure latency, Flash and total RAM on the target.",
    "独立数据验证": "Independent validation",
    "验证数据 (.npy / .npz / manifest.csv)": "Data (.npy, .npz, manifest.csv)",
    "选择…": "Browse…",
    "最多样本": "Max. samples",
    "运行 FP32 对比": "Compare FP32 outputs",
    "导出前用本机 GCC 验证生成的 C，使用上方文件的全部样本（可选）": "Check generated C with GCC on all samples before export",
    "原始准确率": "Baseline accuracy",
    "候选准确率": "Candidate accuracy",
    "准确率变化": "Accuracy change",
    "预测一致率": "Prediction agreement",
    "展开技术诊断": "Show diagnostics",
    "导入由 save_graph_checkpoint 保存的模型，查看每个算子的输入、输出、权重和计算量。": (
        "Open a graph saved with save_graph_checkpoint to inspect operator inputs, "
        "outputs, weights and MACs."
    ),
    "导入模型开始分析": "Open a model to begin",
    "将 PyTorch 模型导出为 C": "Export a PyTorch model to C",
    "打开模型，查看内存用量，再导出可编译的 C 代码。": "Inspect the model and its memory requirements, then generate C code.",
    "相邻投影已合并，INT8 结果可能变化。请用独立样本与原图比较。": (
        "Adjacent projections were merged. Compare INT8 results with the original graph on independent inputs."
    ),
    "按完整文件摘要匹配 TorchVision 模型 {0}。请使用原权重的 RGB 预处理和类别顺序。": (
        "Matched TorchVision {0} by file hash. Use the original RGB preprocessing and class order."
    ),
    "SiLU、通道门控与分组卷积组合可能放大 INT8 误差。请用独立样本对照原模型，必要时选择 INT16 或 FP32。": (
        "SiLU, channel gates and grouped convolution can amplify INT8 error. Check independent "
        "inputs against the source model. Consider INT16 or FP32 if needed."
    ),
    "打开 PyTorch、ONNX 或 Safetensors": "Open PyTorch, ONNX or Safetensors",
    "先自动识别模型结构。\n识别不了时，仍可查看权重。": "Detect the graph automatically.\nIf unavailable, inspect the weights.",
    "选择模型文件…   Ctrl+O": "Open model…   Ctrl+O",
    "用训练代码补全结构": "Use training code",
    "适用于只保存了权重的文件。\n需要模型构造函数和输入形状。": "For weights without a graph.\nProvide a model factory and input shape.",
    "选择训练代码和权重…": "Select code and weights…",
    "导入与分析": "Import and analyze",
    "压缩与验证": "Compress and validate",
    "量化与导出": "Quantize and export",
    "导入并分析": "Import and analyze",
    "重新分析当前文件": "Analyze again",
    "打开其他模型…": "Open another model…",
    "模型路径": "Model path",
    "补充权重文件的输入尺寸": "Input shape for weights",
    "一维 CNN 输入宽度（可选）": "1D CNN width (optional)",
    "RNN / LSTM 序列长度（可选）": "RNN / LSTM length (optional)",
    "压缩 / 剪枝方法": "Compression method",
    "请求压缩比例 (%)": "Target reduction (%)",
    "独立校准输入": "Calibration inputs",
    "选择校准数据…": "Select calibration data…",
    "校准与输入预处理": "Calibration and preprocessing",
    "最多校准样本 (1～128)": "Calibration samples (1–128)",
    "导出精度": "Export precision",
    "优化目标": "Optimization goal",
    "量化与校准": "Quantization and calibration",
    "权重步长估计": "Weight scale estimation",
    "用训练样本优化量化": "Tune with training data",
    "自动合并线性层与卷积": "Fuse linear layers and convolutions",
    "只尝试可合并的相邻运算。用校准样本比较导出 C 的误差、参数和工作区。有设备记录时按实测周期选择，否则只能预估计算量。请另用独立样本复核。": "Try compatible adjacent operations. Check exported C on calibration data, parameter bytes and workspace. Rank by measured cycles when available, otherwise by estimated work. Verify on independent data.",
    " · 算子合并": " · Operator fusion",
    " 已合并 {0} 处，参数 {1:,} → {2:,} B，复核集 RMSE {3:.4g} → {4:.4g}。": " Fused {0} pairs. Parameters {1:,} → {2:,} B. Holdout RMSE {3:.4g} → {4:.4g}.",
    " 已按设备实测周期选择。": " Selected using measured device cycles.",
    " 未提供设备计时，按乘加次数估算。": " No device timing. Ranked by estimated MACs.",
    " 保留原图。没有满足全部条件的合并方案。": " Kept the original graph. No fusion passed all checks.",
    " 详细选择依据见 manifest.json 的 graph_algebra。": " See graph_algebra in manifest.json for details.",
    "动态量化参数搜索": "Search dynamic INT8 settings",
    "允许搜索静态激活量化方案": "Allow static activation ranges",
    "按矩阵评估混合精度": "Mixed precision per matrix",
    "保持分类决策（需标签）": "Preserve decisions (labels)",
    "训练数据（需 GCC）": "Training data (GCC required)",
    "选择 .npy 或 .npz…": "Select .npy or .npz…",
    "最多使用样本数（至少 16）": "Sample limit (at least 16)",
    "使用目标设备实测数据": "Use target measurements",
    "导出性能测试包": "Export benchmark.zip first",
    "已测数据（可选）": "Measurements (optional)",
    "选择实测 JSON…": "Select profile JSON…",
    "深度卷积激活精度": "Depthwise precision",
    "激活量化": "Activation quantization",
    "动态 · 逐样本": "Dynamic · Per sample",
    "动态量程计算": "Dynamic range search",
    "全动态 · 逐帧统计": "Full · Current input",
    "上界证明 · 提前停止": "Certified early stop",
    "步长预测 · 失准重算": "Predict and verify",
    "直流响应保护 · DC": "DC response protection",
    " 已为 {0} 层生成可选量程路径，实际执行取决于目标后端。":
        " Optional range kernels generated for {0} layers. Actual use depends on the backend.",
    " 本次没有符合条件的层，全部使用当前帧统计。":
        " No eligible layers. All ranges use full current-input statistics.",
    "按当前输入计算真实峰值，不使用历史帧。仅部分需要重算的卷积支持加速。":
        "Use current-input peaks. Only some replayed convolutions can use the faster paths.",
    "先统计本帧全部通道的峰值再编码。无需校准，不依赖输入顺序，适合首次部署。":
        "Measure all channel peaks before encoding. No calibration or input history is needed.",
    "只有证明剩余通道无法改变峰值时才省略重复计算。证明本身也需要时间。":
        "Skip range work only when a bound proves the peak cannot change. Checking it takes time.",
    ("用已算出的通道预测本帧步长，并检查所有剩余通道。预测失准时按真实峰值重算整层。\n"
     "最终结果与全动态一致，耗时可能增加。仅适用于部分需要重算的 1×1 卷积。"):
        ("Predict the scale from the current prefix. Check the rest and replay once on a miss.\n"
         "Matches full dynamic output but may take longer. Only for eligible 1×1 convolutions."),
    ("逐通道微调权重步长，同时检查权重误差和输入为常数时的响应误差。两项都不变差才接受。\n"
     "无需校准数据，设备不增加参数。仍需用独立样本核对分类结果。"):
        ("Refine channel scales only if neither weight MSE nor constant-input error increases.\n"
         "No calibration or extra device parameters. Check accuracy on independent samples."),
    "静态 · 校准数据": "Static · Calibrated",
    "校准方法": "Calibration method",
    "最小值与最大值 · MinMax": "MinMax calibration",
    "输出重建 · 无需标签": "Output reconstruction",
    "L3 误差最小化": "L3 range search",
    "类别均衡校准 · 需标签": "Class-balanced calibration",
    "保护类别（可选，如 2,3）": "Protected classes (e.g. 2,3)",
    "使用已拟合的分类头": "Use a fitted classifier",
    "分类头校准文件（可选）": "Classifier profile (optional)",
    "选择分类头 JSON…": "Select classifier JSON…",
    "训练集或代表性校准子集": "Representative training samples",
    "选择量化校准文件…": "Select calibration file…",
    "最多使用样本数": "Sample limit",
    "内存与算子设置": "Memory and operators",
    "重定标小数精度": "Requantization precision",
    "自动 · 基于权重": "Auto · Weight-based",
    "手动 · 固定小数位数": "Manual · Fixed bits",
    "倍率归一化": "Normalized multiplier",
    "小数位数": "Fractional bits",
    "循环投影与隐藏状态": "Recurrent projections and state",
    "循环门函数实现": "Recurrent gate functions",
    "自动 · 按资源预算": "Auto · Precision and budget",
    "整数查表": "Integer lookup table",
    "浮点计算": "Floating point",
    "卷积权重访问策略": "INT8 convolution weights",
    "权重缓存预算（字节，留空用默认值）": "Cache budget in bytes (optional)",
    "INT8 循环层的输入投影": "INT8 recurrent input projection",
    "自动 · 按工作区预算": "Auto · Fit budget",
    "单步投影": "One step · Min. workspace",
    "双步投影": "Two steps · Reuse weights",
    "更新资源估算": "Update estimates",
    "输入预处理与 C 接口": "Inputs and C API",
    "C 符号前缀": "C symbol prefix",
    "导出前验证 C 代码": "Verify C before export",
    "使用本机 GCC 运行验证": "Run locally with GCC",
    "独立验证数据": "Independent validation data",
    "选择验证文件…": "Select validation file…",
    "保存分析 JSON / CSV…": "Save analysis as JSON / CSV…",
    "输入量化步长": "Input scale",
    "输入零点": "Input zero point",
    "量化与导出 →": "Quantize and export →",
    "生成优化候选": "Create candidate",
    "恢复原始模型": "Restore original",
    "保留导入基线，可随时恢复。": "The original model stays available.",
    "另存候选 .pth…": "Save candidate as .pth…",
    "将自动建立独立的导出目录。": "Creates a new export directory.",
    "Ctrl+E 直接导出 C 模型": "Ctrl+E to export C code",
    "可直接部署，或先进入「压缩与验证」。": "Deploy now or compress and validate first.",
    "保存权重清单…": "Save weight inventory…",
    "JSON 含统计和检查结果，CSV 每行一个张量。": "JSON includes checks. CSV lists each tensor.",
    "输入设置已更改。": "Input settings changed.",
    "请检查文件或输入尺寸，再重新分析。": "Check the file and shape, then analyze again.",
    "打开模型文件…": "Open model file…",
    "最近一次导出": "Last export",
    "打开输出文件夹": "Open folder",
    "复制路径": "Copy path",
    "部署设置": "Deployment settings",
    "目标平台": "Target",
    "计算精度": "Precision",
    "执行方式": "Execution",
    "本机验证": "Host check",
    "调用函数": "Entry point",
    "输入格式": "Input format",
    "输出文件": "Files",
    "接入 C 工程": "C integration",
    "找不到导出目录，请检查文件夹是否已移动。": "Export folder not found. Check whether it was moved.",
    "已复制导出目录": "Export path copied",
    "整数运算": "Integer backend",
    "浮点单元与调用约定": "Floating point and ABI",
    "{0}_run_int8 接收 uint8，步长 {1}，零点 {2}": "{0}_run_int8 accepts uint8, scale {1}, zero point {2}",
    "自动安排输入投影": "Automatic input projection",
    " 步输入投影": " step(s) per projection",
    "{0}_run 接收 FP32\n{1}": "{0}_run accepts FP32\n{1}",
    "静态 ": "Static ",
    "动态定标": "Dynamic quantization",
    "按模型结构选择": "Based on model structure",
    "编译时选择内核": "Compile-time selection",
    "可移植标量": "Portable scalar",
    "RISC-V 标量": "RISC-V scalar",
    "RVV 向量": "RVV vector",
    "芯来 DSP": "Nuclei DSP",
    "动态 ": "Dynamic ",
    " · 输出重建": " · Output reconstruction",
    " · L3 误差最小化": " · L3 range search",
    " · 动态与静态量化搜索": " · Dynamic or static search",
    " · 动态量化搜索": " · Dynamic search",
    " · 自动混合精度": " · Mixed precision",
    " · 权重步长优化": " · Weight scale search",
    " · 深度卷积 FP32": " · FP32 depthwise",
    " · 深度卷积逐通道定标": " · Per-channel depthwise",
    " · 深度卷积逐张量量化（需验证精度）": " · Per-tensor depthwise (verify accuracy)",
    " · 倍率归一化": " · Normalized multiplier",
    " · 重定标小数位数 {0}": " · {0} fractional bits",
    " · 整数查表门函数": " · Gate lookup table",
    " · 浮点门函数": " · Floating-point gates",
    " · 门函数自动": " · Automatic gates",
    "   ·   权重 ": "   ·   Weights ",
    "未开启": "Off",
    "请选择验证文件": "Select validation data",
    "先导入具有已知计算图的模型，再选择目标平台和导出精度。": "Import a model with a known graph, then choose a target and precision.",
    "{0}。模型编译参数 {1}。": "{0}. Model compiler flags {1}.",
    "保留工程浮点选项，无 FPU 时使用 soft。": "Use project settings. Select soft when no FPU is available.",
    "请单独编译模型，固件链接参数见 README.txt。": "Compile the model separately. See README.txt for firmware linker flags.",
    "请核对芯片扩展和工程 ABI。": "Check CPU extensions and the project ABI.",
    "Tanh 和 Sigmoid 共用 516 B。连续流验证可比较整数查表和浮点门函数的输出。": (
        "Tanh and Sigmoid share a 516 B table. Stream validation compares the table "
        "against floating-point gates."
    ),
    "实验选项可能改变预测。长期连续输入建议保留逐时间步动态量化。": (
        "Experimental settings may change predictions. Dynamic per-step scaling is "
        "recommended for long streams."
    ),
    "请选择与推理预处理一致的训练输入。通用图使用 .npy 或 .npz 文件。": (
        "Select training inputs with the same preprocessing as inference. Use .npy or .npz "
        "for graphs."
    ),
    "编译和链接使用 {0}。请核对芯片扩展和启动配置，详见 README.txt。": (
        "Compile and link with {0}. Check CPU extensions and startup settings in "
        "README.txt."
    ),
    "按 README.txt 编译 model.c，并用训练时的输入布局和预处理核对输出。": (
        "Compile model.c as described in README.txt. Use the training layout and "
        "preprocessing to verify outputs."
    ),
    "当前目标使用标量内核。请在内存与算子设置中选择直接读取常量或复制到工作区。": "Scalar backend selected. Read weights directly or copy them to RAM.",
    "导出后按 README 编译运行库，再用独立输入核对 C 模型输出。": (
        "Follow the README to build the runtime and check C outputs with independent "
        "samples."
    ),
    "缺少校准数据": "Calibration data required",
    "缺少验证数据": "Validation data required",
    "请展开“导出前验证 C 代码”，选择独立的验证文件。": "Open Verify C before export and select independent validation data.",
    "工作区 {0:,} B，参数数组 {1:,} B。": "Workspace {0:,} B, parameters {1:,} B.",
    "预计额外重算 {0:,} 次乘加。": "Estimated extra MACs: {0:,}.",
    "超出部署预算": "Memory budget exceeded",
    "全部候选均超出预算，已阻止导出。": "No candidate fits. Export is blocked.",
    "请更新资源估算": "Update resource estimates",
    "资源已估算": "Resources estimated",
    "等待导入": "Waiting for a model",
    "请查看方法帮助，并验证候选精度。": "Read the method description and verify accuracy.",
    "0% 保留当前权重与结构，此次不需要校准数据。": "0% keeps all weights and the graph. No calibration data required.",
    "{0}必须为正整数": "{0} must be a positive integer",
    "CNN 输入宽度": "CNN input width",
    "序列长度": "Sequence length",
    "请先导入模型。": "Import a model first.",
    "导入设置已更改，请先重新分析当前文件。": "Import settings changed. Analyze the file again.",
    "当前为张量查看模式；需要受支持的图语义才能剪枝、验证或导出 C。": (
        "Only tensors are available. Pruning, validation and export require a supported "
        "graph."
    ),
    "操作失败 · 可修正设置后重试": "Check the settings and retry",
    "操作失败：": "Operation failed. ",
    "操作未完成": "Operation incomplete",
    "界面更新失败：": "Display update failed. ",
    "界面更新失败": "Display update failed",
    "请检查设置": "Check your settings",
    "PyTorch 模型": "PyTorch models",
    "所有文件": "All files",
    "选择验证输入": "Choose validation inputs",
    "验证数据": "Validation data",
    "选择独立校准输入（请勿选择最终验证集）": "Select calibration inputs separate from the validation set",
    "校准数据": "Calibration data",
    "选择量化校准样本": "Select quantization calibration samples",
    "校准输入": "Calibration inputs",
    "选择填好的设备实测记录": "Select the completed device profile",
    "设备实测记录": "Device profile",
    "选择与当前模型及校准样本配套的分类头": "Select the classifier matching this model and calibration set",
    "分类头校准文件": "Classifier calibration file",
    "几何中位数剪枝 · FPGM": "FPGM channel pruning",
    "导入成功：": "Imported ",
    " · 权重概览": " · Weight overview",
    "导入完成": "Import complete",
    "权重已读取 · 可查看统计或补充模型结构": "Weights loaded · Inspect tensors or provide the model graph",
    "兼容性报告 · ": "Compatibility report · ",
    "请查看本次检查结果。": "Review the check results.",
    "新计算图已保存并打开 · 可分析与导出 C": "Graph saved and opened · Ready for analysis and export",
    "运行训练模型构造函数并检查计算图": "Building and checking the graph",
    "请选择模型文件。": "Select a model file.",
    "加载与分析模型": "Loading and analyzing model",
    "尚未载入当前模型": "Model not loaded",
    "等待分析结果": "Waiting for analysis",
    "验证设置已改变 · 请重新验证": "Validation settings changed · Run validation again",
    "当前精度估算已更新": "Resource estimates updated",
    "请求压缩比例必须在 0%～100% 之间。": "Target reduction must be between 0% and 100%.",
    "基于重建的通道剪枝当前仅支持本工程 CNN；RNN/LSTM 请使用其他结构化方法。": (
        "Reconstruction-based pruning requires the built-in CNN. Use a different "
        "structured method for RNN or LSTM."
    ),
    "此方法需要独立校准输入，请先在左侧选择校准数据。": "Choose independent calibration data in the sidebar.",
    "校准样本数必须在 {0}～128 之间。": "Use {0} to 128 calibration samples.",
    "校准数据与验证数据指向同一文件。请分别准备校准集和独立验证集。": "Calibration and validation point to the same file. Use separate datasets.",
    "剪枝候选 · 质量待验证": "Pruned model · Validation pending",
    "候选已生成：": "Candidate created. ",
    "候选已生成 · 原始模型保留，可恢复": "Candidate ready · Original model retained",
    "生成剪枝候选": "Creating pruned model",
    "原始模型 · 质量尚未评估": "Original · Not evaluated",
    "已恢复原始模型。": "Original model restored.",
    "已恢复原始模型": "Original restored",
    "请选择代表性验证数据。": "Select representative validation data.",
    "已比较 {0} 个样本 · 仅此数据范围": "Samples compared: {0} · Results apply to this set",
    "验证完成：{0} 个样本 · 候选准确率 {1} · {2}": "Samples tested: {0} · Candidate accuracy {1} · {2}",
    "原始/候选 FP32 比较完成；INT8 C 仍需单独验证": "FP32 comparison complete · Verify INT8 C separately",
    "验证候选输出": "Validating candidate",
    "另存候选（请选择新文件名）": "Save candidate under a new name",
    "保存候选": "Saving candidate",
    "候选已保存：": "Saved candidate to ",
    "候选 checkpoint 已另存；源文件未修改": "Checkpoint saved · Original unchanged",
    "无 DSP 目标请使用直接读取常量或复制到工作区。": "Without DSP, read constants directly or copy them to RAM.",
    "请先选择具有代表性的训练样本作为校准数据。": "Choose representative training samples for calibration.",
    "权重步长优选至少需要 16 个训练样本。": "Weight scale search needs at least 16 training samples.",
    "输出重建至少需要 16 个训练样本。样本较少时请选择范围定标。": (
        "Output reconstruction requires 16 or more training samples. For fewer samples use "
        "MinMax."
    ),
    "请输入从 0 开始的类别索引，用逗号分隔。": "Enter comma-separated class indices starting at zero.",
    "校准和 C 验证需要两份独立数据，请更换验证文件。": "Use different files for calibration and C validation.",
    "量化校准与验证使用同一文件。要衡量泛化误差，请另选独立验证样本。": (
        "Calibration and validation use the same file. Select independent samples to "
        "measure generalization."
    ),
    "请展开“导出前验证 C 代码”，选择独立验证文件或取消勾选验证。": "Choose a separate validation file or turn off Verify C before export.",
    "找不到验证文件，请重新选择。": "Validation file not found. Choose another file.",
    "选择导出父目录（将创建独立子目录）": "Choose a parent folder for the new export directory",
    "已生成 model.c、model.h 和编译说明 README.txt。": "Created model.c, model.h and README.txt with build instructions.",
    "静态": "static",
    "动态": "dynamic",
    " 联合优选采用{0}激活，工作区 {1:,} B，参数及常量 {2:,} B。": " Selected {0} activations, {1:,} B workspace and {2:,} B constants.",
    " 待测模型和填写模板见 benchmark.zip。": " Find candidates and a profile template in benchmark.zip.",
    " {0} 实测 P95 为 {1} 周期。": " Measured P95 on {0} was {1} cycles.",
    " 加速幅度或精度未达要求，沿用通过验证的配置。": " Speedup or accuracy missed the target. Kept the verified configuration.",
    " 已按分类边界校准输出层。": " Classifier calibrated to preserve decisions.",
    " 已按场景校准输出层，分组误差见清单。": " Output layer calibrated by group. See the manifest for errors.",
    " 已根据量化模型的实际隐藏状态优化输出层。": " Output layer tuned on observed quantized hidden states.",
    " 已同时考虑浮点输出和真实目标，调整输出层步长。": " Output scales tuned with floating-point outputs and ground truth.",
    " 已根据整网输出误差调整输出层步长。": " Output scales tuned to minimize end-to-end error.",
    " 输出层调整未通过复核，已保留原先通过的方案。": " Output tuning failed validation. Kept the verified settings.",
    " 新候选未通过复核，沿用已验证的配置。": " Candidate failed validation. Kept the verified settings.",
    " 提高精度后未通过复核，保留已验证的权重量化方案。": " Higher precision failed validation. Kept the verified weight scales.",
    " 候选方案未通过复核，已保留原参数。": " Candidate failed validation. Kept the original parameters.",
    " 已按实际输入分布优化权重。": " Weights tuned for observed inputs.",
    " 已按隐藏状态优化投影。": " Projections tuned on hidden states.",
    " 已优选权重步长。": " Weight scales optimized.",
    " 保留原权重步长。": " Original weight scales retained.",
    " 相对浮点输出的复核集 RMSE {0:.4g} → {1:.4g}。": " Validation RMSE vs. FP32 {0:.4g} → {1:.4g}.",
    " 复核集分类错误率 {0:.2%} → {1:.2%}。": " Validation classification error {0:.2%} → {1:.2%}.",
    " 复核集回归 RMSE {0:.5g} → {1:.5g}。": " Validation regression RMSE {0:.5g} → {1:.5g}.",
    " 未提供任务真值，请用独立数据验证实际效果。": " No ground truth supplied. Validate task performance independently.",
    " {0} 个矩阵使用 INT16 输入，实际工作区 {1:,} B。": " Matrices with INT16 inputs: {0}. Workspace: {1:,} B.",
    " {0} 段使用整数重定标。": " Connections with integer requantization: {0}.",
    " 基准小数位数为 {0}。": " Base precision of {0} fractional bits.",
    " 按通道归一化倍率。": " Per-channel multiplier normalization.",
    "为满足工作区预算，{0} 层可能重算点积。": "To meet the budget, {0} layers may recompute dot products.",
    "其中 {0} 层最多只需重算部分通道。": "In {0} of these layers, only a subset of channels may need recomputation.",
    "请核对验证集输出。": "Check validation outputs.",
    " {0} 个插值节点。": " Resize nodes: {0}.",
    " 提前执行 1×1 卷积，减少 {0:,} MAC。": " Moving 1×1 convolution earlier saves {0:,} MACs.",
    " {0} 处卷积直接读取原图以节省 RAM。": " {0} convolutions read the original input directly to save RAM.",
    " {0} 个深度卷积的输入逐通道定标。": " {0} depthwise layers use per-channel inputs.",
    " 深度卷积使用逐张量量化，部署前请核对逐通道与浮点预测。": (
        " Depthwise layers use per-tensor scaling. Compare against per-channel and FP32 "
        "before deployment."
    ),
    " {0} 个深度卷积保留 FP32。": " {0} depthwise layers retain FP32.",
    " 静态校准使用 {0} 个样本，逐层尺度见 manifest.json。": " Calibrated on {0} samples. See manifest.json for scales.",
    " 为避免整数溢出，部分步长已增大，请检查校准覆盖范围。": " Scales increased to prevent integer overflow. Check calibration coverage.",
    "主机 C 已运行 {0} 个样本": "Host C ran {0} samples",
    "已验证 {0} 条连续流，最长 {1} 步": "Checked {0} streams, longest {1} steps",
    "，整数查表相对浮点门函数的输出 RMSE {0:.4g}（末段 {1:.4g}）": ", gate lookup RMSE vs. float {0:.4g} (last segment {1:.4g})",
    "，隐藏状态相对浮点 C 的 RMSE {0:.4g}": ", hidden-state RMSE vs. FP32 C {0:.4g}",
    "。完整数据见 manifest.json。\n": ". See manifest.json for details.\n",
    "导出目录：": "Export folder: ",
    "\n候选质量：": "\nCandidate quality: ",
    "C 模型已导出": "C model exported",
    "生成候选 C 模型": "Generating C model",
    "保存当前分析报告（新文件名）": "Save analysis under a new name",
    "逐张量 CSV": "Tensor CSV",
    "逐层 CSV": "Layer CSV",
    "保存权重清单": "Save weight inventory",
    "权重清单已保存：": "Weight inventory saved to ",
    "分析报告已保存：": "Analysis saved to ",
    "导出分析报告": "Export analysis",
    "未标明": "Unspecified",
    "（设置已改，请更新估算）": " (settings changed, update estimates)",
    "{0} 个计算节点   ·   {1} 资源估算{2}": "Operators: {0}   ·   {1} resource estimates{2}",
    "待更新": "Out of date",
    "   ·   {0} 次优化": "   ·   Changes: {0}",
    "权重概览": "Weight overview",
    "补充模型结构…": "Provide model structure…",
    "权重文件包含哪些数据": "Weight file contents",
    "按张量名称首段分组，按占用降序排列   ·   双击查看组内张量": (
        "Grouped by name prefix and sorted by size · Double-click a group to inspect "
        "tensors"
    ),
    "名称首段": "Prefix",
    "张量数": "Tensors",
    "元素数": "Elements",
    "占用 (B)": "Size (B)",
    "占用比例": "Size %",
    "（无前缀）": "No prefix",
    "元素总数": "Total elements",
    "张量数据占用": "Tensor data",
    "数据类型数": "Data types",
    "{0}    {1:,} 个张量 / {2:,} B": "{0}    {1:,} tensors / {2:,} B",
    "其中 {0:,} 个张量符合运行统计的命名习惯，含 {1:,} 个元素。": "{0:,} tensors look like running statistics and contain {1:,} elements.",
    "元素总数包含权重和可能的运行统计。": "Total includes weights and possible running statistics.",
    "需要模型结构才能确认参数用途、乘加次数和工作区。": "A graph is required to identify parameter roles, MACs and workspace.",
    "当前模型": "Current model",
    "输入    {0}\n输出    {1}\n\n选择左侧节点查看参数和连接。": (
        "Input    {0}\n"
        "Output    {1}\n"
        "\n"
        "Select a node to see its parameters and links."
    ),
    "\n\n各路数据在连续数组中的起点（按元素计）": "\n\nOffsets in the contiguous array (elements)",
    "\n{0} {1}    {2}    偏移 {3}": "\n{0} {1}    {2}    offset {3}",
    "\n\n理论计算量最大的层": "\n\nLayers with the most MACs",
    "\n\n权重与 {0} 的参数布局匹配。请确认训练模型的 forward 与上图一致。": (
        "\n"
        "\n"
        "The weights match the {0} layout. Verify that the graph matches the training "
        "forward method."
    ),
    "\n\n{0} 条导入提示，可在工具菜单查看诊断。": "\n\nImport notes: {0}. See diagnostics in Tools.",
    "部署图参数量": "Graph parameters",
    "可训练参数": "Trainable parameters",
    "理论乘加运算量": "MACs",
    "导出常量大小": "Exported constants",
    "当前为导入基线": "Original model selected",
    "已生成候选 · 累计 {0} 次压缩 / 剪枝": "Current candidate · Changes: {0}",
    "\n下一步：使用独立验证数据检查准确率与输出差异。": "\nCheck accuracy and output errors with independent validation data.",
    "\n原始 {0} → 候选 {1} · {2}": "\nBaseline {0} → Candidate {1} · {2}",
    "{0}：卷积权重缓存 {1} 已含在工作区下限。": "{0}. Workspace includes {1} of cached convolution weights.",
    "直接读取常量，无需额外的卷积权重缓存。": "Direct access uses no weight cache.",
    " 设备速度与完整 Flash / RAM 需编译、实测。": " Build and measure latency, Flash and total RAM on the target.",
    "导入文件另含 {0} 条历史压缩记录；上表以本次导入文件为基线。\n\n": (
        "The file includes {0} previous compression steps. Comparison uses the imported "
        "file as baseline.\n"
        "\n"
    ),
    "本次已应用的方法\n": "Changes in this session\n",
    "尚未应用压缩。CNN 可先尝试线性头 SVD；通道剪枝需验证精度。": (
        "No compression applied. Try classifier SVD for CNNs. Check accuracy after channel "
        "pruning."
    ),
    "导出后可用相同输入逐项核对 C 与 PyTorch 的输出。": "Compare C and PyTorch outputs on identical inputs after export.",
    "查找": "Find",
    "查找张量": "Find tensor",
    "显示全部": "Show all",
    "没有匹配的张量。请更换关键词，或点击“显示全部”。": "No tensors match. Try another query or choose Show all.",
    "没有匹配的节点\n按 Esc 清除搜索条件": "No matching nodes\nPress Esc to clear the filter",
    "输出直接引用输入，此图没有中间算子": "The output refers directly to the input. No intermediate operators.",
    "暂时无法还原计算图\n可在“张量参数”中查看权重": "Graph unavailable\nInspect weights in Tensors",
    "MAC  {0}      参数  {1}": "MACs  {0}      Params  {1}",
    "节点详情": "Node details",
    "{0} · {1}\n\n输入  {2}\n输出  {3}\n\n参数  {4}\n理论 MAC  {5}\n常量大小  {6}\n逻辑输出大小  {7}": (
        "{0} · {1}\n"
        "\n"
        "Input  {2}\n"
        "Output  {3}\n"
        "\n"
        "Parameters  {4}\n"
        "MACs  {5}\n"
        "Constants  {6}\n"
        "Output size  {7}"
    ),
    "\n\n算子设置\n": "\n\nOperator settings\n",
    "\n\n输入来自 ": "\n\nInputs from ",
    "\n\n权重与张量名称\n": "\n\nWeights and tensor names\n",
    "\n\n部署备注\n": "\n\nDeployment notes\n",
    "{0}  ·  {1}  ·  {2}\n{3} 个元素，{4}，零值 {5:.1f}%\n取值范围 {6} ～ {7}\n前 32 个值（预览）：": (
        "{0}  ·  {1}  ·  {2}\n"
        "{3} elements, {4}, {5:.1f}% zeros\n"
        "Range {6} to {7}\n"
        "First 32 values"
    ),
    "查看操作记录（最近 {0} 条）": "Activity log (last {0})",
    "联合规划需要卷积或全连接图、INT8、动态激活与自动平台。静态整数重定标部署包请使用 Arm 编译与调度。": (
        "Joint planning needs a convolution or linear graph, INT8, dynamic activations and Auto "
        "target. For static packages use Arm scheduling."
    ),
    "联合规划仅适用于单实例、单次推理。": "Joint planning supports one instance and single inference only.",
    "部署设置已更改，请在“量化与导出”中点击“更新资源估算”。": "Settings changed. Choose Update estimates under Quantize and export.",
    "检查部署预算": "Memory budget",
    "存储": "Memory",
    "总容量 (KiB)": "Total (KiB)",
    "预留 (KiB)": "Reserve (KiB)",
    "并发数": "Instances",
    "连续流（包含状态）": "Streaming (includes state)",
    "请预留代码、栈、输入输出等空间。参数共享，每个并发实例单独计算工作区。应用后，本次会话每次导出都将重新检查，超限时停止导出。": (
        "Reserve memory for code, stack and I/O. Each instance needs a workspace. "
        "Parameters are shared. Every export in this session must fit the applied budget."
    ),
    " 先排除超预算方案，再按当前目标比较，结果不代表实测耗时。": (
        " Candidates over budget are excluded. The goal ranks estimates, not measured "
        "latency."
    ),
    " 空间不足时尝试让卷积直接读取放大前的数据，耗时可能增加。": (
        " Under RAM pressure, reading the original image before resizing can increase "
        "latency."
    ),
    "请填写总容量。1 KiB = 1024 B": "Enter total capacity. 1 KiB = 1024 B",
    "并发数必须为正整数。": "Instance count must be a positive integer.",
    "并发数超出范围。": "Instance count out of range.",
    "请检查输入": "Check inputs",
    "部署预算已启用 · 修改…": "Budget active · Edit…",
    "下界已超出预算": "Minimum exceeds budget",
    "下界未超限，仍需核对整机": "Minimum fits · Verify system use",
    "输入已更改，请重新检查": "Inputs changed · Check again",
    "应用到导出": "Apply to exports",
    "解除限制": "Clear limits",
    "检查预算": "Check budget",
    "操作记录与诊断": "Activity and diagnostics",
    "暂无操作记录": "No activity yet",
    "运行环境    {0}\n\n{1}\n\n": "Environment    {0}\n\n{1}\n\n",
    "任务正在运行": "Task in progress",
    "请等待当前分析、验证或导出完成后关闭。": "Wait for analysis, validation or export to finish before closing.",
    "结构化剪枝与知识蒸馏": "Pruning and distillation",
    "基于重建的通道剪枝": "Channel reconstruction",
    "Taylor 剪枝与重建": "Taylor and reconstruction",
    "L1 范数结构化剪枝": "Structured L1 pruning",
    "非结构化剪枝": "Unstructured pruning",
    "INT8 · 量化推理": "INT8 · Quantized",
    "INT16 · 整数量化": "INT16 · Quantized",
    "FP32 · 浮点参考": "FP32 · Reference",
    "INT8 + FP32 · 同时导出": "INT8 + FP32 · Both",
    "均衡（推荐）": "Balanced (recommended)",
    "推理速度优先": "Minimize latency",
    "RAM 占用优先": "Minimize RAM",
    "最小化常量存储": "Minimize constant size",
    "最大绝对值 · MaxAbs": "Maximum absolute value",
    "最小均方误差 · MSE": "Minimum MSE",
    "最小二乘优化": "Least-squares refinement",
    "逐张量量化": "Per tensor",
    "逐通道量化": "Per channel",
    "保留 FP32": "Keep FP32",
    "直接读取常量": "Read constants directly",
    "复制到工作区": "Copy to workspace",
    "DSP 权重预打包": "Prepack for Cortex-M DSP",
    "此算子图可直接量化并导出 C。要剪枝，请在训练环境缩减网络后重新保存计算图，并用相同输入比较原模型和压缩模型的输出。": (
        "This graph supports quantization and C export. For pruning, reduce the network in "
        "your training environment, save its graph and compare outputs on identical inputs."
    ),
    "先裁去通道，再让小模型学习原模型的输出。至少需要 8 个代表性训练样本。": (
        "Prune channels and fit the smaller model to the original outputs. Provide at "
        "least eight representative training samples."
    ),
    "压缩 CNN 分类头；完整有效秩通常更稳妥。": "Factorize the CNN classifier. Full effective rank usually gives better fidelity.",
    "用校准激活选择通道并补偿权重；仅支持当前 CNN。": (
        "Use calibration activations to select channels and reconstruct weights. Built-in "
        "CNN only."
    ),
    "根据校准输入评估单元敏感性，再重建分类头。": "Estimate sensitivity on calibration inputs and reconstruct the classifier.",
    "根据权重相似性删除冗余单元，无需校准数据。": "Remove redundant units by weight similarity. No data needed.",
    "按权重 L1 大小删除通道，用于建立对照。": "Remove channels with low L1 weight norms as a baseline.",
    "仅置零，不缩小稠密数组，也不会自动加速。": "Sets weights to zero. Dense array sizes and MAC counts stay the same.",
    "{0}请填写非负数，单位 KiB。": "Enter a nonnegative {0} in KiB.",
    "{0}换算后需为整数个字节。": "{0} must convert to whole bytes.",
    " 总容量": " capacity",
    " 预留": " reserve",
    "{0} 总容量须大于零，预留不能超过总容量。": "{0} capacity must be positive and cover the reserve.",
    "至少超出": "over by at least",
    "最多余下": "remaining at most",
    "{0}    可分配 {1:,} B    下界 {2:,} B    {3} {4:,} B": "{0}    available {1:,} B    minimum {2:,} B    {3} {4:,} B",
    "当前预算不足": "Budget insufficient",
    "循环层使用 {0} 步输入投影": "Recurrent projection spans {0} step(s)",
    "没有可直连的整数层，保留浮点后处理": "No compatible integer connections. Floating-point postprocessing retained.",
    "定点方案超出预算，使用浮点重定标": "Integer path exceeds the budget. Using floating-point rescaling.",
    "按当前目标选用浮点重定标": "Floating-point rescaling selected for this goal.",
    "{0} 个卷积或全连接输出直接传递整数": "Conv / Linear outputs kept in INT8: {0}",
    "，部分激活使用浮点以节省查表空间": ", some floating-point activations save table space",
    "，部分数据变换保留浮点以满足存储预算": ", some tensor transforms stay in float to limit storage",
    "，部分输出使用浮点以减少重算": ", some floating-point outputs reduce recomputation",
    "缺少部署估算，请导入支持导出的模型并更新估算。": "Import a deployable model and update estimates.",
    "连续流": "Streaming",
    "单次推理": "Single inference",
    "{0}    {1} 份 × {2:,} B": "{0}    {1} × {2:,} B",
    "可选流式上下文    {0:,} B（已含单次工作区，另需预留状态 {1:,} B）": "Optional streaming context    {0:,} B (includes workspace, adds {1:,} B for state)",
    "动态整数重定标    全量保留 {0} 层，可能重算点积 {1} 层": "Dynamic requantization    {0} layers retain all sums, {1} may recompute dot products",
    "部分重算    其中 {0} 层合计至少可复用 {1:,} 个通道的结果": "Partial recomputation    {0} layers reuse at least {1:,} channel results",
    "重算开销    最多增加 {0:,} 次乘加（按稠密卷积或全连接估算）": "Estimated overhead    Up to {0:,} additional dense MACs",
    "{0} 占 {1:,} B": "{0} uses {1:,} B",
    "峰值节点 {0}    {1}": "Peak node {0}    {1}",
    "静态分块    {0} 组卷积按通道分块，点积次数不变": "Static tiling    {0} convolution groups tiled by channel, same dot count",
    "临时缓冲复用    已节省 {0:,} B": "Buffer reuse    saved {0:,} B",
    "最大参数    {0}    {1:,} B": "Largest parameter    {0}    {1:,} B",
    "最大工作区成员    {0}    {1:,} B": "Largest workspace buffer    {0}    {1:,} B",
    "浮点区峰值节点    {0}": "Float peak    {0}",
    "编码区峰值节点    {0}{1}": "Quantized peak    {0}{1}",
    "未提供标签": "No labels",
    "无变化": "Unchanged",
    "新增": "Added",
    "减少 {0:.2f}%": "Down {0:.2f}%",
    "增加 {0:.2f}%": "Up {0:.2f}%",
    "尚未验证当前候选": "Candidate not validated",
    "选择独立验证数据后点击“运行 FP32 对比”。": "Select independent data and choose Compare FP32 outputs.",
    "已比较输出 · 任务准确率未知": "Outputs compared · Accuracy unknown",
    "无标签": "Unlabeled",
    "{0:+.2f} 个百分点": "{0:+.2f} pp",
    "此批样本准确率下降 · 请降低压缩强度或恢复模型": "Accuracy fell on this set · Reduce compression or restore the original",
    "此批样本准确率未下降 · 仍需独立验收": "Accuracy held on this set · Confirm independently",
    "{0:,} 个样本 · CPU / PyTorch FP32": "{0:,} samples · CPU / PyTorch FP32",
    " · 比较用时 {0:.2f} s（含准备，不是设备推理耗时）": " · Comparison took {0:.2f} s including setup, excluding device timing",
    "验证数据与校准数据相同 · 仅供诊断": "Calibration and validation use the same data · Diagnostics only",
    "输出误差：RMSE {0:.4g} · 最大绝对误差 {1:.4g}": "Output RMSE {0:.4g} · Max. absolute error {1:.4g}",
    " · 矩阵权重 {0:,} → {1:,}": " · Matrix weights {0:,} → {1:,}",
    " · 保留秩 {0}": " · Retained rank {0}",
    "（完整有效秩，FP32 仅有舍入差异）": " (full effective rank, FP32 rounding only)",
    "（截断秩，可能损失精度）": " (truncated rank, possible accuracy loss)",
    "请选择新的输出文件名，目标已经存在：{0}": "File already exists. Choose a new name. {0}",
    "输出目录不存在：{0}": "Output folder does not exist. {0}",
    "计算图准备失败（退出码 {0}）\n{1}": "Graph capture failed (exit code {0})\n{1}",
    "训练进程未返回检查结果，请检查运行环境。": "The training process returned no report. Check the environment.",
    "导入向导 · 用训练代码补充结构": "Import wizard · Rebuild from training code",
    "浏览…": "Browse…",
    "1   选择权重和原模型": "1   Select weights and model definition",
    "模型权重": "Weights",
    "PyTorch 检查点": "PyTorch checkpoint",
    "选择 .py 或 .json…": "Select .py or .json…",
    "只读取源码，列出可能的无参入口。也可手动填写。": "Source scan only. Select a factory or enter one manually.",
    "导入根目录": "Import root",
    "模型入口": "Model factory",
    "选择匹配的 @vision: 架构（输入 1 3 224 224），或填写训练入口，如 models:build_model。": (
        "Select a matching @vision: graph (1 3 224 224) or enter a factory like models:build_model."
    ),
    "2   提供一条与训练时格式相同的输入": "2   Provide a sample in training format",
    "按形状生成全零输入": "Create zeros with this shape",
    "使用预处理好的 float32 样例": "Use a preprocessed float32 sample",
    "输入形状": "Input shape",
    "含 batch，示例为图像 1 3 32 32，序列 1 16 8 或 16 1 8。": "Include batch. Use 1 3 32 32 for an image, 1 16 8 or 16 1 8 for a sequence.",
    "输入样例": "Input sample",
    "NumPy 张量": "NumPy tensor",
    "仅支持一个 .npy 张量，包含批次维度，batch 为 1。": "Provide one .npy tensor with a batch dimension of size 1.",
    "3   检查并保存计算图": "3   Check and save the graph",
    "新图文件": "New graph file",
    "图检查点": "Graph checkpoint",
    "仅在检查通过后创建新文件，不覆盖原权重。仅 Python 入口会运行训练代码，请确认来源可信。JSON 与内置结构只读取数据。": (
        "Keeps your weights intact. Only Python factories execute training code. "
        "Choose trusted sources. JSON and built-in graphs use data only."
    ),
    "取消": "Cancel",
    "请检查导入设置": "Check import settings",
    "信任并运行检查": "Trust and run checks",
    "选择原模型定义": "Select model definition",
    "Python 源码": "Python source",
    "请重新选择源码，或手动填写模型入口。": "Select the source again or enter the factory manually.",
    "未能列出入口": "Could not list factories",
    "请手动填写入口": "Enter a factory manually",
    "请确认入口": "Confirm factory",
    "有 {0} 个候选，请选择入口": "Select one of {0} candidates",
    "源码检查 ({0} 条提示)": "Source scan ({0} notes)",
    "源码检查…": "Scan source…",
    "源码检查 · ": "Source scan · ",
    "请选择现有的权重文件。": "Select an existing weights file.",
    "请选择现有目录下尚未使用的新图文件名。": "Choose an unused graph filename in an existing folder.",
    "请选择包含训练模块的目录，或留空使用已安装的模块。": (
        "Select the directory containing your training module or leave it blank for an "
        "installed module."
    ),
    "请填写可导入的 模块名:无参构造函数，例如 my_training.models:build_model。": (
        "Enter an importable module and no-argument factory such as "
        "my_training.models:build_model."
    ),
    "请选择一个预处理后的 float32 .npy 输入。": "Select a preprocessed float32 .npy sample.",
    "输入形状需要 1 至 4 个正整数，用空格或逗号分隔。": "Enter 1 to 4 positive dimensions separated by spaces or commas.",
    "一次只接受一个样本。第一维应为 1，三维序列也可将第二维设为 1。": (
        "Provide one sample. The first dimension must be 1. For 3D sequences the second "
        "dimension may be 1 instead."
    ),
    "输入过大，超出 32 位浮点缓冲区的寻址范围。": "Input exceeds the addressable range for a float32 buffer.",
    "第 {0} 行   {1}": "Line {0}   {1}",
    "{0} 个候选，最多展示 20 个。\n": "{0} candidates, showing up to 20.\n",
    "源码检查 · 未执行训练代码": "Source scan · Training code has not run",
    "仅扫描当前文件。请核对入口和实际执行路径，最终以运行检查为准。": (
        "Only this file was scanned. Check the factory and executed path, then run the "
        "full check."
    ),
    "解析 Python 源码": "Parse Python source",
    "未找到明显的无参入口，可手动填写。": "No obvious zero-argument factory. Enter one manually.",
    "权重匹配和前向图": "Weight matching and forward graph",
    "本次未导入模型，也没有验证张量形状或算子是否支持转换。": "No model was imported. Tensor shapes and operator support remain unchecked.",
    "声明了多头注意力。仅在前向调用时才会阻塞转换。": "Multi-head attention is declared. It blocks conversion only if executed.",
    "{0} 沿固定轴归约时可取数值。使用索引或返回整个结果会阻塞转换。": (
        "{0} supports values over a fixed axis. Returning indices or the entire result "
        "blocks conversion."
    ),
    "最大池化可保留数值，暂不支持使用索引。": "Max pooling supports values only. Indices are unsupported.",
    "请核对 {0} 调用。当前没有对应的矩阵乘法规则。": "Check the {0} call. No matching matrix multiplication rule is available.",
    "固定尺寸可在转换时判断。改变输入形状后需要重新生成模型。": (
        "Dimensions can be resolved at conversion time. Regenerate the model after "
        "changing the input shape."
    ),
    "请选择定义模型的 Python 文件（.py）。": "Select the model definition (.py).",
    "文件或包名无法用 Python 导入。请手动指定可导入的模块和入口。": (
        "The file or package name cannot be imported. Specify an importable module and "
        "factory."
    ),
    "源码超过 2 MiB，请手动填写模型入口。": "Source exceeds 2 MiB. Enter the factory manually.",
    "无法分析源码，请检查 UTF-8 编码和语法或手动填写入口。\n{0}": "Cannot parse source. Check UTF-8 and syntax or enter the factory manually.\n{0}",
    "已使用图中记录的输入形状。更改形状时，请用新的样例输入重新捕获计算图。": "Using the recorded input shape. To change it, capture the graph with a new sample.",
    "训练图含 {0} 个参数，5 点和 1 点卷积分支已合并。下面显示转换后的图及常量占用。": (
        "Training graph parameters: {0}. The 5-tap and 1-tap convolutions were merged. The "
        "report covers the deployed graph and constants."
    ),
    "未知数量的": "unknown",
    "源图的恒等捷径已在导入时折入卷积核。": "The identity shortcut was folded into convolution weights at import.",
    "ECA 根据当前样本计算通道权重。INT8 模式的门值使用 FP32 计算。": "ECA computes channel weights per sample. INT8 uses FP32 gates.",
    "共享参数的 Flash 负载已计入首次使用它的节点。": "Shared parameters are counted at the first node that uses them.",
    "按新的轴顺序重排数据。MAC 为零，仍需读取、写入张量。": "Reorders axes. Zero MACs, but reads and writes are required.",
    "沿指定轴依次复制各输入到输出。MAC 为零，输出占用工作区。": "Copies inputs along the selected axis. Zero MACs. The output needs workspace.",
    "按当前输入求均值和方差，每组使用一次平方根。统计与仿射变换使用 FP32。": (
        "Per-input mean and variance with one square root per group. FP32 statistics and "
        "affine transform."
    ),
    "沿指定轴减去最大值后计算指数。输出保持 FP32，指数运算不计入 MAC。": (
        "Subtracts the maximum along the axis before exponentiation. FP32 output. MACs "
        "exclude exponentials."
    ),
    "按指定轴直接读原张量，使用 FP32 归约，无需转置副本。": "Reduces directly over the specified axis in FP32 without a transpose buffer.",
    "按目标尺寸划分窗口并取最大值。相邻窗口可以重叠。": "Maximum over adaptive windows. Adjacent windows can overlap.",
    "在工作区生成完整填充结果。请核对边界模式和填充后的张量大小。": "Materializes padding in the workspace. Check the boundary mode and padded shape.",
    "逐元素比较并选择，两个分支都会计算。": "Elementwise selection computes both branches.",
    "插值模式 {0}，坐标表占用 {1:,} B。": "Interpolation {0}. Coordinate table {1:,} B.",
    "在原分辨率执行 1×1 卷积，少算 {0:,} MAC。": "1×1 convolution at original resolution saves {0:,} MACs.",
    "卷积后原地扩展结果，省去放大后的输入副本。": "Expands in place after convolution, avoiding a resized input copy.",
    "卷积直接读取原图，省去放大后的输入副本。": "Convolution reads the original input directly, avoiding a resized copy.",
    "在工作区生成完整输出。插值和数据搬运未计入卷积 MAC。": (
        "Materializes the full output. Interpolation and memory traffic are excluded from "
        "convolution MACs."
    ),
    "量化分支沿用上游的 INT8 步长。": "The quantized path reuses the upstream INT8 scale.",
    "权重与 {0} 的参数布局匹配。请确认训练模型的 forward 与报告中的连接关系一致，或用 save_graph_checkpoint 保存实际计算图。": (
        "Weights match the {0} layout. Verify the connections against forward or use "
        "save_graph_checkpoint to capture the real graph."
    ),
    "已启用实验性循环量化。请复核分类和数值误差，连续流需按最长运行时间检查状态漂移。": (
        "Experimental recurrent quantization enabled. Check decisions and errors. Test "
        "state drift for the full stream duration."
    ),
    "从这里到 {0} 使用 INT8 整数重定标。": "INT8 requantization to {0}.",
    "保留 {0:,} B 累加值，原地压缩": "Keep {0:,} B of sums and compress in place",
    "至少保留前 {0} 个通道，最多重算末尾 {1} 个通道": "Keep at least {0} leading channels and recompute up to {1} trailing channels",
    "首遍求范围，第二遍重算全部点积": "Measure the range, then recompute all dot products",
    "{0}，输出 {1:,} B。": "{0}. Output {1:,} B.",
    "离线生成 {0} 字节激活表。": "Precompute a {0} B activation table.",
    "{0} 直接输出 INT8。全图共用 {1} B 查找表。小信号采用线性近似或相对峰值计算，极端量程仍保留浮点保护。": (
        "{0} emits INT8. The graph shares a {1} B table. Small signals use linear or "
        "relative scaling. Exceptional ranges can use floating-point protection."
    ),
    "跳连在定点域相加后只舍入一次。": "Round once after adding the residual in fixed point.",
    "此深度卷积的输入和权重保留 FP32。": "Depthwise inputs and weights stay in FP32.",
    "此深度卷积的每个输入通道独立计算量化步长。": "Each depthwise input channel uses its own scale.",
    "读取权重": "Read weights",
    "已读取并检查 {0:,} 个张量。": "Loaded and checked {0:,} tensors.",
    "权重可读，文件中的结构未通过检查": "Weights readable · Graph checks failed",
    "核对下方报错和保存时的模型配置，必要时用原训练代码重新生成计算图。": (
        "Review the error and saved model configuration. Rebuild from the original "
        "training code if needed."
    ),
    "权重可读，缺少可确认的计算图": "Weights readable · Graph required",
    "选择定义模型的 Python 文件和原模型入口，提供输入形状或样例。仅凭张量名和尺寸无法确定前向连接、步长和分支。": (
        "Choose the model source, factory and input shape or sample. Tensor names and "
        "sizes alone cannot determine connections, strides or branches."
    ),
    "可先在左侧补充训练时的输入尺寸并重新分析，或用导入向导指定原模型。": (
        "Enter the training input dimensions and analyze again or select the model in the "
        "import wizard."
    ),
    "文件未提供可用的计算图，权重名称也没有匹配到已知结构。": "No usable graph or recognized weight layout was found.",
    "循环权重没有记录实际使用的激活函数，请提供原训练模型。": "Recurrent weights do not record the actual activation. Provide the original model.",
    "参数布局匹配，请确认前向结构": "Weight layout matched · Confirm the forward graph",
    "结构检查通过，已生成部署估算": "Graph verified · Deployment estimates ready",
    "请对照训练代码核对连接、激活函数和输入尺寸。如不一致，请使用导入向导。": (
        "Compare the connections, activations and input shape with the training code. If "
        "they differ, use the import wizard."
    ),
    "可继续导出。请用相同的预处理输入对比 PyTorch 与生成的 C 输出。": "Ready to export. Compare PyTorch and C outputs on identical preprocessed inputs.",
    "依据权重布局识别": "Inferred from weight layout",
    "已解析模型结构": "Graph parsed",
    "部署规划": "Deployment planning",
    "{0} · 已估算计算量和常量占用。": "{0} · MAC and constant size estimates ready.",
    "需要有效的计算图。": "A valid graph is required.",
    "C 数值与设备性能": "C results and device performance",
    "导入检查不含 C 执行、精度评估或设备测速。": "Import checks exclude C execution, accuracy and target timing.",
    "打开或保存计算图": "Open or save graph",
    "读取与分析文件": "Read and inspect file",
    "运行导入向导": "Run import wizard",
    "未通过": "Failed",
    "请核对文件、导入设置和下方的错误信息。原文件已保留。": "Review the file, settings and error below. The original file is unchanged.",
    "通过": "Passed",
    "待补充": "Missing",
    "待确认": "Review",
    "未检查": "Not checked",
    "待确认    路径记录不完整": "Review    Incomplete path information",
    "说明    本次涉及的代码或模块声明": "Info    Referenced code or module declarations",
    "本次前向未执行    更换入口或输入尺寸后请重新检查": "Not executed    Check again after changing the factory or input shape",
    "保存 JSON…": "Save JSON…",
    "返回导入向导…": "Back to import wizard…",
    "已确认阻塞    ": "Confirmed blocker    ",
    "{0} {1} 项（最多列出 5 项，文件 → 原模型）\n": "{0}    {1} items (up to 5 shown, file → original model)\n",
    "源码提示    扫描范围为整份文件，可能包含未执行的分支。\n": "Source notes    The scan covers the whole file, including unused branches.\n",
    "另存兼容性报告（新文件名）": "Save compatibility report under a new name",
    "请使用 .json 文件名。": "Use a .json filename.",
    "无法保存报告": "Cannot save report",
    "{0} 种布局，{1} 个合格组合": "{0} layouts, {1} feasible combinations",
    "RAM {0:,} B，含工作区 {1:,} B 和模型栈估算 {2:,} B": "RAM {0:,} B including {1:,} B workspace and {2:,} B estimated model stack",
    "Flash 估算 {0:,} B，额外乘加 {1:,} 次": "Estimated Flash {0:,} B, extra MACs {1:,}",
    "实测选中 {0}，中位数 {1:,} 周期。": "Selected {0} with a median of {1:,} cycles.",
    "暂用 {0}。请按各自的布局测速，再导入计时文件。": "Provisional choice {0}. Time each layout and import the results.",
    "使用根目录的 model.o 和 model.h，链接后复核容量。": "Use model.o and model.h from the root directory. Check size after linking.",
    "联合规划 · 动态 INT8 整数重定标": "Joint planning · Dynamic INT8",
    "为卷积或全连接网络选择内存布局和内核": "Plan memory and kernels for convolution or linear graphs",
    "请填写模型可用容量。预先扣除系统、外部库和中断用量。": (
        "Enter model capacity after reserving memory for the system, libraries and "
        "interrupts."
    ),
    "RAM 已包含工作区、单帧输入输出、静态数据和模型栈。": "RAM includes workspace, one input and output, static data and model stack.",
    "栈上限 B（可选）": "Stack limit in B (optional)",
    "计时 JSON（可选）": "Timing JSON (optional)",
    "新输出目录": "New output folder",
    "允许延迟增加 (%)": "Latency allowance (%)",
    "导入计时后可选。0 优先速度，1–5 在限制内节省 Flash。": (
        "Requires timings. Set 0 for speed or 1–5 to save Flash within the limit."
    ),
    "开始规划": "Plan",
    "选择父目录": "Choose parent folder",
    "检查联合规划条件": "Check planning settings",
    "栈上限应为正整数字节数或留空。": "Enter a positive stack limit in whole bytes or leave it blank.",
    "请选择尚未创建的输出目录。": "Select an output folder that does not exist yet.",
    "请选择已填写的计时 JSON 或留空。": "Choose a completed timing JSON file or leave it blank.",
    "联合规划完成 · ": "Planning complete · ",
    "联合规划完成": "Planning complete",
    "正在搜索布局并编译合格内核": "Searching layouts and compiling eligible kernels",
    "自动推荐并生成测速文件": "Recommend a kernel and generate timing files",
    "已按同类网络的历史表现推荐，实际速度请用设备验证。": (
        "Recommendation based on similar networks. Verify speed on your device."),
    "预算内优先参考已校准的全连接网络。证据不足时沿用可用的基准方案。": (
        "Uses a calibrated dense model within budget. Otherwise keeps a feasible baseline."),
    "保留默认方案，生成测速文件": "Keep default and generate timing files",
    "按预算生成测速文件，保留最小装载段方案": "Generate under budget and keep smallest load size",
    "减小目标文件装载段": "Minimize loadable object size",
    "减小最大单函数栈帧": "Minimize largest stack frame",
    "按设备实测周期选择": "Select by measured cycles",
    "装载段 {0:,} B    最大单函数栈帧 {1:,} B": "Loadable size {0:,} B    Largest stack frame {1:,} B",
    "最终 Flash 和任务栈需要在链接和运行后确认。": "Check Flash after linking and task stack at runtime.",
    "所给 {0} 组计时的中位数为 {1:,} 周期。": "Median of {0} timing runs is {1:,} cycles.",
    "请分别测量 trials 中的 {0} 个目标文件，填写 timings.template.json。": "Time the {0} objects in trials and fill in timings.template.json.",
    "请将 model.o 和 model.h 接入工程，避免同时编译 model.c。": "Integrate model.o and model.h. Do not also compile model.c.",
    "Arm 编译与调度": "Arm compilation and scheduling",
    "选择可信的 INT8 整数重定标部署包和对应的 Arm GCC。": (
        "Select a trusted INT8 package with integer requantization and the matching Arm GCC."
    ),
    "部署包目录": "Package folder",
    "编译器": "Compiler",
    "处理器": "CPU",
    "选择目标": "Objective",
    "计时 JSON": "Timing JSON",
    "装载段上限 B": "Load size limit (B)",
    "单函数栈帧上限 B": "Stack frame limit (B)",
    "留空表示不限": "Blank means unlimited",
    "比较逐层混合调度（会增加编译时间）": "Compare per-layer schedules (longer compilation time)",
    "所选方案含 {0} 个逐层调度点。可在 schedule.json 查看各层和编译开关。":
        "The selected plan covers {0} layer sites. See schedule.json for layers and compiler flags.",
    "选择填好的计时 JSON。部署包、核心、编译器、预算和逐层选项须与第一步一致。另选新目录。":
        "Choose the completed JSON. Match step 1's package, core, compiler, limits and per-layer option. Use a new folder.",
    "开始编译": "Compile",
    "默认方案超限时，请改选按预算生成测速文件。程序不会访问开发板。": (
        "If the default exceeds the limits, generate timing files under budget. No board "
        "access."
    ),
    "只为符合上限的候选生成测速文件。请在实测选型时沿用相同上限。": (
        "Only qualifying candidates get timing files. Keep the same limits when importing "
        "measurements."
    ),
    "使用相同编译器和部署包，按相同输入顺序测量所有符合上限的候选。": "Use the same compiler, package and input order for every qualifying candidate.",
    "仅比较编译结果。实际速度和任务栈仍需在设备上验证。": "Compile-time comparison only. Check latency and task stack on the device.",
    "选择父目录，将自动填写新子目录名": "Select a parent folder to generate a new subfolder name",
    "检查部署包": "Check package",
    "请选择含 manifest.json 的部署包。": "Select a package containing manifest.json.",
    "检查计时文件": "Check timing file",
    "请选择已填写的计时 JSON。": "Select a completed timing JSON file.",
    "检查输出目录": "Check output folder",
    "请指定一个尚未创建的新目录。": "Specify a new folder that does not exist yet.",
    "检查资源上限": "Check resource limits",
    "请填写正整数字节数或留空。": "Enter a positive whole number of bytes or leave it blank.",
    "Arm 编译完成 · ": "Arm compilation complete · ",
    "Arm 编译完成": "Arm compilation complete",
    "编译并核对 Arm 候选": "Building and checking Arm candidates",
    "当前仅能查看张量；缺少受支持的计算图，不能生成 C。": "Tensors only. A supported graph is required for C export.",
    "导出通用图时请省略 FP32 候选验证记录，并用相同输入对比 C 与原模型。": (
        "For graphs, omit FP32 candidate validation records. Compare C with the original "
        "using identical inputs."
    ),
    "分析报告格式必须为 .json 或 .csv。": "Save the analysis as .json or .csv.",
    "报告不能覆盖源模型。": "The report cannot overwrite the model.",
    "已检查 CNNVoiceClassifier 的层类型、连接布局和卷积参数。": "Checked CNNVoiceClassifier layer types, connections and convolution settings.",
    "选择运行 Model Studio 的 Python 解释器": "Choose the Python interpreter for Model Studio",
    "环境检查未通过": "Environment check failed",
    "所选解释器需要支持 Tk、NumPy 和 PyTorch CPU 推理。": "The interpreter needs Tk, NumPy and PyTorch CPU inference.",
    "无法启动解释器": "Could not start interpreter",
}
