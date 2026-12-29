# AI4C Tool 变更记录 / Changelog

## 未发布 / Unreleased

- Arm 实测优化支持逐层混合调度。按形状与访存特征尝试短平面点积、分块转置、3×3 输入窗口复用及局部拆分流水线。实测记录给出逐项淘汰原因。桌面端默认勾选，命令行两步均添加 `--mix-layers`。既有整网计时可关闭此选项后重放。
- Arm measured mode can compare shape-aware layer plans for short projections, tiled transposes, packed 3×3 windows and optional pipeline splits. Results list failed checks per candidate. Studio enables these trials by default. Add `--mix-layers` to both CLI steps, or omit it to replay a global-only study.

- 动态 INT8 图新增可选的空间 SiLU 混合精度，支持无样本选层、查看选择依据、项目重放和方案比较。默认精度与部署接口保持不变。
- Dynamic INT8 graphs can protect selected spatial SiLU nodes with INT16 codes. Selection, planning, project replay and comparison work without calibration data. Existing exports keep their default precision and ABI.

- 通过文件完整摘要识别 12 个 TorchVision 检查点。新增 Safetensors、声明式 JSON 计算图和显式权重绑定。扩充 PyTorch 静态分块、通道与像素重排、ONNX 固定轴和子像素变换。支持在单读者下采样时复用输入前缀。目标头文件缺失时可退回 C99。
- Added offline graph binding for twelve exact TorchVision files, Safetensors and explicit JSON graphs. Expanded PyTorch partition and shuffle support and ONNX axis and subpixel operations. Eligible downsampling stages reuse input storage. Automatic Arm selection checks intrinsic header availability.

- 动态 INT8 导出增加 AArch64 短平面、卷积滑窗和 Cortex-M7 空闲工作区复用。受限内存下，部分一维卷积可用无损行标签减少重算。沿用原有接口，无需额外样本。请重新导出后复核应用栈和链接体积。
- Dynamic INT8 export now supports short AArch64 projections, convolution windows and reuse of free arena space on Cortex-M7. Eligible memory-constrained 1D convolutions can retain more exact sums. Re-export and check the stack and linked image on your target.

## 1.0.0-rc.5 · 本地候选版 / Local candidate

- 选择[通用 C · 标量内核](docs/guide.md#portable-c99)时，转换器按卷积形状选择窗口复用方式。静态 INT8 支持逐通道门控、长通道 1×1 投影和更紧凑的定点系数。独立 C99 库也更新了标量点积。C 接口保持兼容。
- 桌面版同步内置和外部 Python 环境使用的代码，更新中英文目标选择提示。请将已有项目重新导出到新目录，验证后整体替换。详见[桌面版验收](results/README.md#studio-c99)与[计算和存储开销](results/README.md#scalar-c99)。
- [Portable C · Scalar](docs/guide.en.md#portable-c99) now selects reusable convolution windows and compact integer coefficients for eligible graphs. Both Windows execution modes include the updated kernels. Re-export the complete package and verify it before replacing a previous deployment.

## 1.0.0-rc.4 · 本地候选版 / Local candidate

- 静态 INT8 按输入形状、内存约束和目标指令集选择卷积及通道门控。AArch64 优化 1×1 系数复用、深度卷积尾块和激活表写回。Cortex-M7 优化 5×5 相邻窗口复用和 1×1 四列写回。保留通用 C99 接口，已有部署需重新导出。详见[使用手册](docs/guide.md#arm-static)及[对照结果](results/README.md#mobilenet-bottleneck)。
- Static INT8 graphs share one Arm specialization policy. The exporter records channel gates and convolution candidates. Re-export to use the updated AArch64 and Cortex-M7 paths. See the [English guide](docs/guide.en.md#arm-static).

### 部署与调度

- 动态 INT8 的首层深度卷积支持逐平面直读，导出清单记录 `direct_input_planes`。Cortex-M7 DSP 与 AArch64 NEON 的 SiLU、Hardswish 可以复用已消费的累加区建表。沿用 C99 接口，重新导出后生效。见[适用条件](docs/algorithms.md#plane-input)和[双板对照](results/README.md#plane-gate)。
- Arm 联合规划与固定布局编译共用[离线性能预测](docs/algorithms.md#arm-predictor)。先检查预算，再对已校准的 M7、A35 全连接网络推荐内核。导入合格实测记录后按实测选择。适用范围和盲测误差见[实板报告](results/README.md#arm-first-choice)。
- `--schedule` 的默认目标改为 `auto`。需要固定原内核的脚本请显式使用 `--goal default`。联合规划用 `--no-prediction` 生成未预测的对照。固定布局的工作区报告现计入成员对齐和尾部填充。
- 新增按层缩小并行度的编译候选，扩展 FP32、整数卷积和 5×5 行窗口的标量、DSP、NEON 路径。加入[指令集代理验证](results/README.md#arm-proxy)和 FS01 的独立测试入口。

### 兼容性与维护

- 统一使用 Bytecoin 项目署名。源码、CMake 安装文件、独立运行库和 Windows 应用共用根目录的 [BSD 3-Clause 许可文本](LICENSE)，适用范围见 [NOTICE](NOTICE.md)。
- 优化 Arm NEON 的 INT8 卷积、动态重定标、全连接和循环投影。支持点积扩展时，运行库可对 UINT8 输入和 INT8 权重使用两组有符号点积。保留基础 NEON 和标量路径。[算法与限制](docs/algorithms.md#neon-kernels) · [数值与指令对照](results/README.md#neon-kernels)。
- 优化 Cortex-M4 上的动态 INT8 重定标、3×3 卷积与 1×1 投影。转换器按图形状筛选路径，保留对称限幅和中点取偶规则。可用 `NN_GRAPH_M4_DYNAMIC=0` 单独关闭。[算法与使用限制](docs/algorithms.md#m4-dynamic) · [速度、内存与一致性验证](results/README.md#m4-dynamic)。
- 调整[处理器内核选择](docs/algorithms.md#compiler-dispatch)。Armv7-M 和 Armv7E-M 的动态量化可在扫描峰值时检查非有限值。具备 DSP 的 Cortex-M7 在适用的 GCC 循环网络构建中合并旋转和符号扩展。工作区、模型接口和量化参数保持不变。
- 优化 NEON、RVV、芯来 DSP 与自动目标的 AVX2 整数点积。增加对非对齐输入、行尾、非有限值以及强制通用路径的检查。[实测记录](results/README.md#cpu-kernels)分别列出硬件计时和仿真验证范围。
- 区分[快速示例](docs/guide.md#offline-demo)与[未训练的示例模型](docs/guide.md#conversion)，更新 Arm 验证和候选包组装命令。公开报告图片的生成软件字段统一为 AI4C Tool。
- 修复从目录别名导入模型时的兼容性报告。工具同时识别导入路径和解析后的完整路径，避免把已执行的 `forward` 分支标为待确认。其他目录的同名文件不会被计入。
- C 单元测试和后端编译探针集中在 `ai_baseon_c/tests/c/`，需要单独运行的模型、性能及打包验证入口集中在 `ai_baseon_c/tests/validation/`。Make、CMake、跨平台检查和 QEMU 脚本已同步调整。
- 源码安装统一使用 `ai_baseon_c/requirements.txt`。开发测试和可选 ONNX 依赖仍可分别安装。文档检查覆盖变更记录、授权说明和部署技能中的内部链接。
- [使用手册](docs/guide.md)集中说明导出、预算和设备计时，[算法手册](docs/algorithms.md)记录设计及边界，[验证报告](results/README.md)统一收录实测证据。

<a id="studio-rc3"></a>
## 1.0.0-rc.3 · 本地候选版 / Local candidate

### 桌面体验与稳定性

- 圆圈感叹号支持悬停、点击和键盘操作。中英文说明按当前选项解释适用场景、预期变化和代价。例如，指定 RAM 优先时会提醒用户部分结果可能需要重新计算。
- 模型图只绘制新进入视口的行，选中节点时只更新相关背景。大表格分批显示，窗口关闭时取消待执行的刷新。后台任务提交失败时恢复控件，允许重试。
- 主窗口、导入向导、预算和调度窗口销毁时主动解除变量监听。在同一进程反复创建、切换语言和关闭 4 个主窗口，修复前仍有 4 个控制器和 380 个 Tk 变量存活，修复后两项均为 0。回归测试同时检查窗口和子控件的生命周期。
- 张量统计复用本轮有效性检查得到的范围，常量跳过后续扫描。普通权重用分块双精度统计，极端 FP64 值保留归一化保护。每次重新分析都会检查当前权重。
- 逐层诊断和多方案比较只在同一请求内复用独立计算图的编译产物。模型源码、头文件、编译器或参数不同就重新编译。正常模型和带探针的模型仍分别运行并核对输出。请求结束时删除临时目标文件。

### 同机对照 / Same-host measurements

| 测量项 | RC2 | RC3 | 观察 |
|---|---:|---:|---|
| Windows x64 单文件程序 | 113.17 MiB | 105.30 MiB | 缩小 6.96%，保留 CPU 计算库和完整性校验 |
| 主窗口可见时的解包文件总量 | 157.87 MiB | 149.95 MiB | 减少 5.01%，加载首个模型后还要展开计算库 |
| 窗口可见两秒后进程合计工作集 | 64.94 MiB | 65.02 MiB | 基本持平，未测峰值 |
| 进程启动至主窗口可见 | 1.633 s | 1.586 s | 首轮分别为 2.319 s 和 2.415 s |
| 新进程同时导出 FP32 和 INT8 | 4.198 s | 4.144 s | 两版生成的 `model.c` 逐字节相同 |
| 500 节点图，200 次滚动并切换选中项 | 580.31 ms | 34.26 ms | 画布处理时间减少 94.10%，最终均为 35 个图元 |
| 已载入的 9,437,184 个 FP32 权重统计 | 32.86 ms | 15.86 ms | 减少 51.73%，复核均值、标准差和零值数量 |
| 主机逐层诊断 | 5.721 s | 5.137 s | `model.c` 编译次数从 6 次降到 4 次 |
| 主机比较 FP32、动态 INT8、INT16 | 6.273 s | 4.863 s | `model.c` 编译次数从 8 次降到 3 次 |

在同一台 Windows x64 电脑上串行测量。使用 CPU 版 PyTorch 2.12.1、NumPy 2.2.6 和 GCC 15.2.0。进程指标取 5 次中位数，包含第一次。启动和单次导出的差异较小，受文件缓存等因素影响。更高的压缩级别增加了构建耗时。

画布测试固定 720 × 480 视口，预热后取 3 轮中位数，只统计 Tk 绘图调用。权重统计预热后取 9 轮中位数。诊断与比较使用同一合成卷积图和 12 个固定输入，各取 3 次独立请求的中位数。两版的逐层误差摘要和方案验收摘要分别一致。以上数据只描述桌面端，未测 MCU 推理速度。

验收覆盖 558 项主机回归，包含 71 项 GUI 测试。另检验打包程序的中英文窗口、六组导出和六类错误输入恢复。三张 ONNX 图各用 17 个输入对照 ONNX Runtime，FP32 与 INT8 最大绝对差分别为 `3.58×10⁻⁷` 和 `0.01007`。这些是固定样例的输出误差，不能据此推断实际任务的准确率。复测方法见 [CONTRIBUTING.md](CONTRIBUTING.md#desktop-performance)。

**English summary.** Contextual hints explain what changes and what it costs. Studio reuses visible rows, validates weights on every analysis and releases window callbacks on close. Host comparisons reuse matching graph objects within one request and rerun all checks. On this PC the EXE shrank by 6.96%, canvas processing time fell by 94.10% and comparison time fell by 22.48%. Startup and single-export changes were small. The same input produced byte-identical C source. All 558 host tests passed. Device inference was outside the scope of this release.

## 1.0.0-rc.2 · 本地候选版 / Local candidate

保留现有授权声明，仅供本地评估。Windows 桌面版与源码共用四项功能。详见[使用手册](docs/guide.md#projects)及 [English guide](docs/guide.en.md#projects)。

| 功能 | 使用变化 | English |
|---|---|---|
| 部署项目 | 整个目录可复制，重新打开时核对配置和文件摘要，导出时重新验收 | Portable snapshots with integrity checks and fresh verification |
| 方案比较 | 无数据估算资源，独立样本支持主机 C 评估，可加入静态 INT8 | Compare resource estimates or run independent host checks |
| 逐层诊断 | 仅在临时主机程序采集可读边界，与 FP32 C 比较误差并统计耗时 | Host-only probes at observable segment boundaries |
| ONNX | [固定尺寸浮点子集](docs/operators.md#onnx)复用计算图和 C99 后端。源码按需安装解析依赖 | Optional source dependencies. Windows includes the parser |

## 1.0.0-rc.1 · 本地候选版 / Local candidate

此版本供本地评估，未公开发布。保留现有 [LICENSE](LICENSE) 与 [NOTICE.md](NOTICE.md) 的适用范围。候选包没有授予额外分发权。使用 `RELEASE.json` 核对基线提交、工作区状态与源码摘要，使用 `SHA256SUMS.txt` 检查文件完整性。

Local evaluation only. See the existing license and notices for scope. A source snapshot may include uncommitted changes. The release record identifies the base revision and the files actually included. Checksums are integrity checks, not signatures.

| 功能 | 使用变化 | English |
|---|---|---|
| 离线入门 | 在欢迎页选择图像或传感器示例。有 GCC 时运行两个 C 入口，缺少时标明预览 | Synthetic image and sensor examples with expected scores. GCC enables host checks for both C entries |
| 输入输出 | 可声明布局、通道顺序、单位、归一化和标签，按调用方式核对状态重置 | Optional caller contract, validated against model dimensions and state lifetime |
| 验收 | 数值误差和分类准确率分别判定。未达标时终止导出，并列出错例编号 | Separate numerical and task checks. Failed gates block export and retain bounded diagnostic evidence |
| 资源规划 | 设备总量模式在选择候选前扣除外部占用。模型预算参数保留原义 | Device limits account for external allocations before planning. Existing model-only limits keep their meaning |
| 自动化 | CLI、MCP 和桌面端共用清单字段和版本 | Shared version, resource summary and acceptance fields across CLI, MCP and desktop |

### 兼容性 / Compatibility

- 新选项均可省略。旧项目仍可用 `--ram-budget-bytes`、`--flash-budget-bytes`。设备端 C99 接口不变。
- All new settings are optional. Readers should ignore unknown manifest keys. Existing C99 entry points remain unchanged.
- 设备端性能、链接后固件大小与栈峰值需要在实际项目中验证。Host checks cannot establish hardware speed or final memory fit.
