# 工程目录与Git管理

## 1. 版本管理边界

仓库根为AI4C_Tool；原研究电脑上可以仍位于更大的工作区目录中。Git只管理维护中的推理库、
转换软件、测试、合成示例和公开文档。根`.gitignore`先排除工作区顶层资料，再显式放行维护
入口；tools和Python tests也有进一步的发布名单。提交前仍须检查实际index，不能仅依赖ignore。

| 目录 | 维护规则 |
|---|---|
| `ai_baseon_c/include/ai_baseon_c/` | 公共C接口；接口变更需说明兼容性 |
| `ai_baseon_c/src/` | 运行库实现，含私有量化和平台内核 |
| `ai_baseon_c/tools/model_converter/` | PyTorch 通用算子图捕获、读取和校验，旧模板兼容，权重量化及 C 代码生成 |
| `ai_baseon_c/tools/model_studio/` | GUI、分析、验证和压缩服务；历史板测编排不属于公共应用 |
| `ai_baseon_c/packaging/windows/` | Windows x64 桌面版的打包配置。最终 EXE 放在本地 `ai_baseon_c/build/windows-x64/`，源码仓库保留复现入口。[使用与打包](guide.md#windows-exe) |
| `ai_baseon_c/tests/` | C数值测试与可移植Python测试 |
| `ai_baseon_c/examples/models/`、`ai_baseon_c/model/` | 明确列出的合成回归参数；不能用真实录音替换 |
| `docs/` | 一份使用手册、一份实验报告、目录规范和小型聚合图/JSON |
| `.github/workflows/` | 源码构建与合成模型CI，不访问真实开发板 |

库顶层的兼容 C/H 文件转发到维护中的实现。同时编译这些 C 文件和 `src/` 中对应的文件会产生重复定义。

## 2. 本地研究工作区

| 目录 | 内容与入口 |
|---|---|
| `vision/h743_focus/` | STM32H743 相机。采集、识别、对焦、共享降噪、媒体保存、实测及复现统一见 `vision/h743_focus/README.md`。训练与转换入口在该目录，板端集成与验证在 `h743/`，数据在 `data/`。 |
| `speech/training/` | 原语音 CNN 的训练与 WAV 验证入口。 |
| `speech/weights/`、`speech/samples/` | 原语音模型参数和本地验证用音频。 |
| `speech/vad_models/` | 原 `models/` 中的 00–10 号语音模型实验，含训练配方、共享代码和实验报告。 |
| `speech/shared_weight_cnn/` | 单独登记的 Git 工作树，存放共享权重 CNN 研究分支。可用 `git worktree list` 核对归属；此处的同名源码和文档随研究分支维护。 |
| `integration/cnn_C/` | 旧板端 C 集成、算子和基准程序。H743 构建使用此处的 2D 算子。 |
| `integration/demo/` | 旧演示工程及其测试脚本，包含 H743 导出所用的 2D 转换器 `scripts/cnn2c.py`。 |
| `datasets/` | 语音训练和验证输入，包括 F446 板测使用的 `test_int8/feat/`。 |
| `results/` | 实测日志、验收模型、固件、恢复镜像和历史摘要。H743 当前同频率 PLL3 修正版在 `h743_lcd_mapping_20261112/vco_medium/live/`；该轮的原理图、LCD 位映射、型号和时钟对照在 `h743_lcd_mapping_20261112/`。强光屏显、HDR 接缝修复和对焦计时基线在 `h743_focus_diagnostics_20261107/`，对焦保持基线在 `h743_focus_hold_20261107/`，影像链路性能对照在 `h743_imaging_chain_20261107/`，HDR/夜景画质对照在 `h743_hdr_night_20261107/`。共享降噪权重和冻结识别回放在 `h743_shared_small_20261107/`，拍摄锁焦验收在 `h743_burst_focus_lock_20261107/`，显示稳定性验证在 `h743_preview_guard_20261107/`。重建依赖见相机架构文档。 |
| `environment_migration/` | 换机恢复入口、环境清单和验证脚本。已封存的 ZIP 和校验文件在 `results/environment_migration_20261017/`。 |
| `workflow_skills/`、`.tools/`、IDE 配置 | 本地开发流程、工具链和配置。 |
| `ai_baseon_c/docs/guide.md` | 2026-10-28 的本地实验归档，保存训练记录、环境迁移说明与旧实验所引用的章节。当前操作步骤见[公开使用手册](guide.md)。 |

日常使用推理库、量化或转换 GUI，请从 `ai_baseon_c/` 进入。开发相机识别模型时从 `vision/h743_focus/`
进入，做语音实验时从 `speech/` 进入。研究数据、真实权重和恢复包仍受本地 Git 忽略规则保护。
`datasets/` 和已有实测记录保持原路径。冻结记录中的绝对路径反映测量当时的目录结构，当前入口以上表为准。

## 3. 新工作应该放哪里

| 产物 | 推荐位置 | 入Git |
|---|---|---|
| 临时对象、DLL、例程、导出包 | 根`build/`或库`build/` | 否 |
| 合成checkpoint、临时校准输入 | `build/`或`artifacts/` | 否 |
| 一次任务的草稿/辅助文件 | `.work/<任务名>/` | 否；完成后核依赖并清理 |
| 本地图像或语音模型的训练源码 | `vision/<项目名>/` 或 `speech/<项目名>/` | 否 |
| 必须保留的本地实验原始记录 | `results/<任务名>/` | 否；建立输入/源码/结果身份 |
| 公开聚合结果与报告图 | `docs/assets/`中的明确文件 | 是；检查匿名化与元数据 |
| 新源码/测试 | 对应维护目录 | 是；先检查许可与测试 |

<a id="tool-outputs"></a>

下列开发工具每次默认创建各自的运行目录。路径相对 `ai_baseon_c/build/`，用 `--output-dir` 可指定新目录或已有的空目录。

| 工具 | 默认目录 | 产生的内容 |
|---|---|---|
| `tools/test_platform_matrix.py` | `platform-matrix/run-*/` | 分目标编译与运行结果、各编译器日志和 `report.json` |
| `tools/verify_cnn_model.py` | `cnn-verification/run-*/` | 使用本地语音权重、测试特征和指定的 C 层输出程序核验旧 CNN 的结果 |
| `tools/train_models.py` | `marker-training/run-*/` | 合成标记回忆任务的 RNN/LSTM 权重、C 头和导出包。仅显式使用 `--refresh-fixtures` 时才更新库内夹具 |

`tests/verify_vision_compatibility.py`、`tests/verify_sequence_compatibility.py`、`tests/verify_operator_boundaries.py` 和 `tests/qemu/replay_graph.py` 是可复用的兼容性验收入口。复现命令见[使用手册](guide.md#validation)。本轮本地证据位于 `results/compatibility_matrix_20261124/`，其中 `weights/` 缓存官方视觉权重，`sequence_replay/` 存放循环模型、留出集输入与主机参考，JSON 保存每次实验的测量结果。公开仓库保留脚本与[聚合结果](benchmark_report.md#compatibility-matrix)。

`tools/prepare_graph.py` 按 `--output` 保存通用图检查点。`tools/convert_model.py` 按 `--output-dir` 生成 C 包。开发试验可将两者放在 `build/`。需要持续部署的图文件应与原始权重、训练模型定义、输入布局和预处理版本一起纳入项目自己的模型管理流程。

### 修改模型或算子时的入口

| 改动 | 实现位置 | 对应检查 |
|---|---|---|
| CNN 几何检查、卷积、池化和定点重标定 | `src/cnn.c`、`src/quantization.h` | `tests/test_kernels.c`、`tests/test_folded_pool.c`，再检查生成模型 |
| RNN/LSTM 状态更新与输入投影 | `src/rnn.c`、`src/lstm.c`。共用的尺寸校验和分类头在 `src/recurrent_internal.h` | `tests/test_recurrent_compact.c` 和独立模型数值参考 |
| 平台内核或自包含导出包缺少私有头 | `src/kernels/`、`tools/library_sources.py` | 重新导出并编译完整模型包，分别运行标量和目标后端 |
| 通用 PyTorch 图 | `tools/model_converter/graph_ir.py` 保存或读取带算子的检查点，`graph_ir_capture.py` 识别 PyTorch 调用，`graph_ir_ops.py` 验证形状，`recurrent_graph.py` 处理循环层与切片 | 用直接来自训练模型的输出检查图像、时序、分支与形状错误 |
| 通用 C 包 | `tools/model_converter/graph_emit.py` 计划工作区与生成代码。编译期模板和循环算子生成器与它同目录 | 独立编译生成的 `model.c`，核对 FP32 与动态混合 INT8 的输出和参数负载 |
| 旧模板与量化 | `schema.py` 分派模型，`cnn_features.py`、`repconv.py` 支持语音模板，`quantization.py` 提供共用权重量化，`calibration.py` 等负责旧模板的静态校准 | 同一检查点经 CLI 与工作台导出，比较参考分数、参数字节和工作区 |
| 工作台操作或导出目录更新 | `tools/model_studio/` 管理候选模型与界面，`tools/model_converter/publication.py` 管理文件发布 | GUI 流程、导出失败恢复和在同一目录切换模型的测试 |

以上路径相对 `ai_baseon_c/`。历史模型包随附的 README 仍指向 `ai_baseon_c/docs/model_conversion.md`，该页保留跳转至[使用手册](guide.md#conversion)的入口。

## 4. 提交与推送

```sh
git status --short
git diff
git add -p
git diff --cached --stat
git diff --cached --check
git ls-files
git commit -m "Describe the concrete change"
```

新增文件按实际路径使用 `git add -- <文件>`。需要向远程发布时，再核对分支、提交内容与分发范围。

实际提交前逐项检查stage清单：不包含真实录音/PTH、原始串口二进制、机器快照、凭据、编译器、
生成可执行文件和未知大文件。合成NPZ只按精确路径放行。不要使用force push覆盖他人的历史。
大模型/数据需要独立的授权、版本和分发方式，不能临时解除ignore将整个研究目录推上去。

## 5. 固定清理步骤

固定的保留范围、Windows 安全路径核验和清理后检查见[工程收尾要求](../AGENTS.md)。有独立 Git 工作树、重解析点或来源不明的文件时，先核对实际路径及其所有者。验证脚本仍会读取的固件、模型和日志继续按实验存放。

GNU Make 的 `clean` 按已知产物名删除对象、依赖文件、测试程序和配置记录。同目录的测量结果会保留，目录变空后才移除。仓库检查为每次运行分配独立目录，合成准确率报告也写在其中，适合重复执行。

源码发行的核验应来自Git index或commit导出的干净树，不能把整个原工作区复制后称为
“干净克隆”，因为本地数据和PYTHONPATH可能掩盖缺失依赖。

## 6. 文档维护规则

[仓库首页](../README.md)说明用途和最短上手步骤。[使用手册](guide.md)解释安装、API 与数值契约。[基准报告](benchmark_report.md)自带实验索引，记录对象、条件、结果、局限和来源。更新报告时区分参数个数、模型字节、完整固件和 RAM。已发布的历史实验摘要保留原始哈希和当时的测试范围。
