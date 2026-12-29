# AI4C Tool 开发与维护

[中文手册](docs/guide.md) · [English user guide](docs/guide.en.md) · [算子速查](docs/operators.md) · [算法技术手册](docs/algorithms.md) · [许可范围](NOTICE.md) · [收尾要求](AGENTS.md)

<a id="layout"></a>
## 工程目录

从仓库根目录运行本文命令。要集成模型，先读[使用手册](docs/guide.md)。要修改工具，先找下面的代码入口，再按[验证范围](#checks)选择测试。开发环境以仓库内的依赖清单为准。

| 要修改的内容 | 位置及职责 |
|---|---|
| C 算子和平台支持 | [include/ai_baseon_c/](ai_baseon_c/include/ai_baseon_c) 声明公共接口。[src/](ai_baseon_c/src) 实现 CNN、RNN、LSTM 和平台选择，`src/kernels/` 放平台内核 |
| 构建和安装 | [CMakeLists.txt](ai_baseon_c/CMakeLists.txt)、[Makefile](ai_baseon_c/Makefile) 与 `cmake/` |
| 用户入口 | [prepare_graph.py](ai_baseon_c/tools/prepare_graph.py) 准备计算图，[convert_model.py](ai_baseon_c/tools/convert_model.py) 执行转换，[model_studio_gui.py](ai_baseon_c/tools/model_studio_gui.py) 启动桌面程序 |
| AI 与脚本 | [ai4c.py](ai_baseon_c/tools/ai4c.py) 和 [ai4c_agent/](ai_baseon_c/tools/ai4c_agent/) 共用参数表与受限子进程。新增字段时同步检查 CLI、MCP、[Skill](.agents/skills/ai4c-deploy/SKILL.md) 及 [集成测试](ai_baseon_c/tests/python/test_model_agent.py)。量化与代码生成统一调用转换器 API |
| 转换器 | [tools/model_converter/](ai_baseon_c/tools/model_converter) 负责图捕获、形状校验、量化、内存规划和 C 生成。`tools/arm_profiles.py` 定义 Arm 目标组合、编译检查与链接参数，`tools/library_sources.py` 收集独立运行库文件 |
| 图形工作台 | [tools/model_studio/](ai_baseon_c/tools/model_studio) 负责导入、分析、剪枝、验证和交付。Windows 打包方案在 [packaging/windows/](ai_baseon_c/packaging/windows) |
| 单元测试 | [tests/c/](ai_baseon_c/tests/c) 放 C 单测与编译探针，[tests/python/](ai_baseon_c/tests/python) 放 Python 回归用例 |
| 独立验收 | [tests/validation/](ai_baseon_c/tests/validation) 验证跨模块流程，[tests/qemu/](ai_baseon_c/tests/qemu) 检查目标指令与数值。实板工具单独放在 [F446](ai_baseon_c/tests/f446)、[H743](ai_baseon_c/tests/h743) 和 [FS01](ai_baseon_c/tests/fs01) 下 |
| 固定测试输入 | [tests/fixtures/](ai_baseon_c/tests/fixtures) 中的 `recurrent/` 同时保存 C 头文件及 Python 的 NPZ 参考。`benchmark-summary.json` 用于检验报告计算与绘图，`studio_packaged_factory.py` 用于打包流程检查 |

### 研究与实现的入口

先在[研究路线图](docs/algorithms.md#research-map)确定要改善的指标，再按下表找转换阶段和运行代码。算法手册解释原理与适用条件，[验证记录](results/README.md)保存实验条件、正反例和取舍。[使用手册](docs/guide.md)只介绍当前功能。一次实验中跑得快的选项，只有在导出器中具备明确的启用条件和回退路径后，才按可用功能介绍。

### 从输入到部署包

命令行、Python 和 Studio 都使用 `model_converter/` 下的规划器。修改某个步骤时先检查它接收什么、交给谁，再沿下表定位实现。模型图和权重属于本次请求，规划与导出期间保持只读。剪枝、改输入尺寸或修改部署选项后要重新规划。

| 步骤 | 输入和产物 | 负责的代码 |
|---|---|---|
| 读取模型 | 从检查点获取状态字典和元数据，校验形状、连接和参数，得到 `ModelSpec` | `loaders.py`、`schema.py`、`model_types.py`。自定义前向先由 `graph_ir*.py` 捕获 |
| 选择部署策略 | `ModelSpec` 与 `DeploymentOptions` 生成本次 `DeploymentPlan`。手动与自动路径共用一次候选评估的实现 | [deployment.py](ai_baseon_c/tools/model_converter/deployment.py) 校验选项，`optimization.py` 生成候选并排序，`budget.py` 按对齐后的字节数判断能否部署。内置分类器由 `template_resources.py` 计算缓存、工作区及量化表 |
| 规划通用图 | 确定融合、定标、重算、上采样、流式状态和每个缓冲区的生存期，得到 `GraphLayout` | `graph_ops.py` 定义算子类别和张量约束，`graph_plan.py` 处理融合，`graph_q28.py` 和 `graph_resize.py` 选择路径，`graph_resources.py` 调用 `graph_memory.py` 分配空间 |
| 生成 C | 依据选定布局执行可选校准和权重量化，生成 C、头文件和清单 | `emitter.py` 分派，`c_graph.py` 生成公共接口和内置分类器。通用图由 `graph_kernels.py` 选择内核和配置，`graph_execution.py` 连接调用，`graph_emit.py` 组装文件 |
| 发布 | 在临时目录完成导出和验证后发布完整目录。部署包中的 `manifest.json` 描述实际配置 | `publication.py` 管理目录及冲突恢复，`tools/library_sources.py` 收集依赖。Studio 的 `services.py` 复用同一次规划并补充分析和来源 |
| [动态整数重定标联合规划](docs/guide.md#joint-plan) | 由同一张已校验图生成一组连续工作区布局，按布局重新编译，核对总 RAM、Flash 和可选栈上限 | `graph_resources.joint_layouts` 调用现有生命周期校验和重算规划，`joint_schedule.py` 管理候选和发布，`arm_object.py` 核算段与帧，`measurements.select_joint` 只对可比较的设备计时排序 |
| [可选的 Arm 编译与调度](docs/guide.md#arm-schedule) | 保持已发布的图、量化和工作区不变，编译若干内核实现并选择一份 `model.o` | `graph_q28.py` 判断层的适用条件，`arm_layers.py` 组合逐层候选，`compiler_schedule.py` 编译、去重和发布。`arm_object.py` 分析目标文件，`measurements.py` 核对实测数据并排序 |
| [首次自动调度](docs/algorithms.md#arm-predictor) | 在预算内为经过校准的全连接网络推荐等价内核 | `arm_cost.py` 只为同布局的可行候选排序。保留原始选择和预测理由，不修改候选标识或测速摘要。有设备计时时由 `measurements.py` 选择 |

**供脚本和 AI 助手使用。** 先按[示例模型生成步骤](docs/guide.md#conversion)创建 `build/examples/image.pth`，再用 [`--plan`](docs/guide.md#plan) 或下方的 Python 接口检查部署方案。修改模型定义、导出选项或生成器后，重新生成整包。应用层仅通过生成的 `model.h` 调用，避免把手工改动留在可重建的文件中。

```python
# 将 ai_baseon_c/tools 加入 PYTHONPATH 后运行
from dataclasses import asdict
from model_converter import DeploymentOptions, convert_checkpoint, plan_checkpoint

source = "build/examples/image.pth"
options = DeploymentOptions(precision="int8", optimize="balanced", ram_budget_bytes=65536)
plan = plan_checkpoint(source, options=options)
if plan["fits_budget"]:
    manifest = convert_checkpoint(source, "build/image-int8", **asdict(options))
    assert manifest["checkpoint_sha256"] == plan["checkpoint_sha256"]
else:
    print(plan["budget"])
```

<a id="runtime-flow"></a>
### 从一次推理读懂代码

先打开导出目录的 `model.h`，确认输入元素数、工作区和公开入口。再从 `model.c` 末尾的 `ai_model_run` 跟进实际分支。下图使用默认前缀，虚线表示只在符合条件时出现的路径。两条路线共用调用约定，断点位置由导出方式决定。

```mermaid
flowchart TD
    Init["初始化工作区 ai_model_init"] --> Run["每次输入调用 ai_model_run"]
    Run -->|fp32 或 both| Float["ai_model_run_fp32"]
    Run -->|int8 或 int16| Quant["ai_model_run_quantized"]
    Byte["已编码的字节输入 ai_model_run_int8"] --> Check["检查长度、对齐和缓冲区"]
    Float --> Check
    Quant --> Check
    Check --> Graph["通用图在 model.c 内执行"]
    Check --> Builtin["内置分类器调用运行库"]
    Graph -.-> First["first 直接处理首层输入"]
    Graph -.-> Advance["advance 推进循环状态"]
    Graph --> Execute["execute 执行余下节点"]
    First --> Execute
    Advance --> Execute
    Builtin --> Conv["cnn.c 卷积块和分类头"]
    Builtin --> Cell["rnn.c 或 lstm.c 时间循环"]
```

**通用计算图**的 `manifest.json` 包含 `nodes`。节点编号从 0 开始，输入编号 `-1` 表示模型输入。用编号在执行段搜索 `节点`，可以看到来源、合并执行的算子、结果类型、形状和字节偏移。深图可能拆成多个 `_part_` 函数，按调用顺序读。视图可以与原张量共享地址，融合的中间值也可能只在寄存器中存在。流式模型的 `_advance_` 负责更新状态，`_execute_` 负责后续计算。普通单次调用从零状态开始，连续输入要使用导出的流式接口。

**内置分类器**在 `model.c` 中组装参数，调用独立的 C 库。量化入口中的 `_infer_int8` 接收输入码。若包内有 `runtime/`，按 `bundled_runtime.sources` 编译，调试时打开该包中的对应文件。单独链接静态库时检查使用的头文件和库是否来自同一版本。

#### 跟踪一个通用图中的张量

用 [generate_example_models.py](ai_baseon_c/tools/generate_example_models.py) 的 `--image-graph` 示例导出动态 INT8 包。模型输入形状为 `[1, 3, 16, 24]`。下面以一种实际布局为例。修改形状、精度或内存预算后，地址以重新导出的代码为准。

| 在执行段查找 | 计算与存储 | 适合检查的值 |
|---|---|---|
| 节点 0 至 1 | 卷积与 ReLU 产生 FP32 特征图 | 首层入口的 `input_step` 和输入编码。量化点积也可以写出浮点结果 |
| 节点 2 | 最大池化写入 `workspace->arena + 3072u` | 指针类型为 `float *`，起始字节偏移为 `3072 × 4 = 12288` |
| 节点 3 至 4 | 深度卷积逐通道读取输入步长，ReLU 后保留 INT8 编码 | 输入步长见 `channel_steps`，输出码从偏移 0 开始，输出步长见 `q28_step[0]` |
| 节点 5 至 6 | 全局平均池化输出 8 个编码，展平只改变形状 | 先转换为字节指针，再加 `768u`，实际偏移为 768 字节。此时 `q28_step[0]` 已更新 |
| 节点 7 | 全连接读取节点 5 的视图 6 和新步长，得到 4 个 FP32 分数 | 在复制到 `logits` 前查看结果。偏移 0 此时已经复用 |

在目标节点完成后、下一次写入前设置断点，成对记录编码和步长。按 `实数值 ≈ (编码 − 零点) × 步长` 与浮点参考比较。检查 `manifest.json` 的 `unsigned_relu`，若当前节点使用全部 256 个码值，内存中仍按有符号字节保存，零点为 −128。不要把 `scratch_offsets_bytes` 中的临时输入位置当作节点输出。

#### 根据问题定位源码

| 观察到的现象 | 先看哪里 | 接着检查什么 |
|---|---|---|
| 通用图中某层数值首先偏离 | [graph_execution.py](ai_baseon_c/tools/model_converter/graph_execution.py) 中的 `_stages` 和生成的 `graph_cfg_编号` | 对照该调用引用的参数和步长。搜索 `内嵌源码` 找到对应模板，由 [graph_kernels.py](ai_baseon_c/tools/model_converter/graph_kernels.py) 选择实现 |
| 融合后看不到某个输出，或同一地址出现不同值 | [graph_plan.py](ai_baseon_c/tools/model_converter/graph_plan.py) 与 [graph_memory.py](ai_baseon_c/tools/model_converter/graph_memory.py) | 核对最后一个消费者和下一次写入。`graph_comments.py` 只解释已选方案，执行和地址分配分别由生成器与规划器负责 |
| 独立卷积的边缘或奇数列出错 | [cnn.c](ai_baseon_c/src/cnn.c) 的 `conv2d_int8_run_with_scratch` 与 [cnn_validation.h](ai_baseon_c/src/cnn_validation.h) | [nn_conv_window.h](ai_baseon_c/src/kernels/nn_conv_window.h) 区分完整窗口和补零边界。[nn_conv_patch.h](ai_baseon_c/src/kernels/nn_conv_patch.h) 处理 DSP 双窗口和末列 |
| 独立卷积点积一致，输出码相差一位 | [nn_conv_requant.h](ai_baseon_c/src/kernels/nn_conv_requant.h) | 对照逐通道倍率、偏置、舍入与限幅。动态路径可缓存点积，空间不足时由调用方选择不带暂存区的重算路径 |
| 循环分类器仅从第二帧开始偏离 | [recurrent_internal.h](ai_baseon_c/src/recurrent_internal.h) 中的 `nn_recurrent_frame` 和 `nn_recurrent_store_hidden` | 先核对上一帧的状态码、步长和零点，再进入 [rnn.c](ai_baseon_c/src/rnn.c) 或 [lstm.c](ai_baseon_c/src/lstm.c) 的单步函数。LSTM 的记忆状态保留 FP32 |
| 只在某个后端变慢 | 对同一模型和输入检查实际编译选项及反汇编 | 独立库从 [nn_dot.h](ai_baseon_c/src/kernels/nn_dot.h) 查后端选择，通用图看内嵌内核。对照目标文件的代码段和编译器栈报告，再用目标设备测时 |

## 修改代码时的职责边界

- **增加静态 Arm 调度**时，先在 [graph_specialization.py](ai_baseon_c/tools/model_converter/graph_specialization.py) 检查张量形状、编码、生命周期和预算。由 `graph_kernels.py` 按候选嵌入模板。候选名、预处理条件和通用调用应能相互追溯。禁止从开发机 CPU 推断目标指令集。新增路径必须测试关闭特化、关闭相应后端、非整块尾部、残差、宽倍率和栈预算。数值对照保存全部输出，计时区分插桩与未插桩构建。见[研究记录](results/README.md#mobilenet-bottleneck)。

- **增加算子**时，在 `graph_ir_capture.py` 解析 PyTorch 调用，用 `graph_ir_lower.py` 处理卷积、填充、池化和归一化的等价转换。先在 `graph_ir_ops.py` 独立校验参数与形状，再同步静态校准、工作区复用规则、C 代码生成和[算子速查](docs/operators.md)。使用 `test_model_graph_operators.py` 对照生成的 C 与 PyTorch，覆盖正常、拒绝、分支和量化路径。
- **改变内存或量化策略**时，在规划器里同时计算启用条件和开销。静态校准在导出时通过 `input_data.py` 读取数据。预览只计入表的大小。新增的逐行常量、对齐填充或临时数据必须有对应的预算边界测试。
- **调整 C 内核**时，`src/cnn.c`、`src/rnn.c`、`src/lstm.c` 各自实现公开接口。共享的按行量化放在 `src/quantization.h`，整数分类头在 `src/kernels/nn_affine_u8.h`，点积由 `nn_dot.h` 选择平台后端。私有头文件使用带双引号的直接包含，导出器会收集所有条件编译分支。通用图在 `model.c` 内展开所需的 C 模板，Windows 打包会收集转换器目录的 `.h` 和 `.c.in` 文件。
- **修改前端或自动化接口**时，保持 `model_converter` 独立于 `model_studio` 和 Tk。新增影响部署的选项应进入 `DeploymentOptions`，经命令行、Python、Studio 逐一验证。`test_model_deployment_plan.py` 对照规划、预览、清单和独立编译，`test_repository_tools.py` 检查导入方向与循环依赖。
- **新增调度策略**时，在 `optimization.py` 中限制合法候选并记录可复算的成本。所有候选共用部署评估器，禁止借机切换精度、定标粒度或校准方式。只在确定方案后读取校准样本和生成 C。检查 `ArenaTrace.verify` 是否覆盖新临时区的完整生命周期。用 `test_model_auto_compiler.py` 验证边界、候选选择和生成代码的结果。
- **更新性能预测器**时，用网络结构分组留出，同一网络的重复运行和编译版本归入同一组。先固定候选摘要、测试网络和预测结果，再测设备周期。报告命中数、平均与最大差距、P95 和容量变化。补充不支持的编译器、重算布局和超预算路径的测试。参见[调度测试](ai_baseon_c/tests/python/test_model_ports.py)和[首次选型对照](results/README.md#arm-first-choice)。
- **增加导出后的卷积选择**时，先在图规划中证明几何、缓冲区、定标和融合顺序等价，再让生成代码在层入口选路。编译参数只从固定开关和已校验的节点序号生成。保留整网对照，检查默认构建、尺寸优先、禁用 DSP、负 BN、奇数边缘与累加值重算。测试见 `test_model_graph_deployment.py`、`test_model_ports.py` 和 `tests/qemu/check_arm_kernels.py`。
- **修改行窗口或循环层内联**时，运行 `tests/qemu/check_arm_kernels.py --cases narrow separable pool-mixed rnn-fixed lstm-fixed` 和 `tests/qemu/check_riscv.py --cases narrow rnn-fixed lstm-fixed`，按本机安装位置提供工具链路径。使用 `narrow` 核对包含边界补零的整行与标量输出。还需检查 `--optimize flash`、不对齐的层宽和双模式导出，避免用单一模型的加速结果扩大适用条件。

- **新增导出后的内核开关**时，保留未定义宏时的行为，确认开关不会关闭必要的数值或内存检查。改变优化等级、目标内核或编译器后重新生成候选。用 `test_model_ports.py` 检查资源上限和错误计时，使用 `test_model_graph_deployment.py` 和 `tests/qemu/check_arm_kernels.py` 对照标量输出。禁止用目标文件大小或汇编指令数推断实测延迟。

## 文件保留与清理

| 内容 | 存放与保留方式 |
|---|---|
| 部署包、编译和打包结果 | 仓库根目录的 `build/` 或 `ai_baseon_c/build/`。GNU Make 的 `BUILD_DIR` 在后者内。Windows 打包输出到 `windows-x64/`，核验后的候选包放 `releases/<版本>/`，目录和校验清单一起保留 |
| 一次性文件 | `.work/<任务>/`。确认交付物和复核流程不再使用后清理 |
| 公开测试结果 | [实板验证报告](results/README.md)记录适用条件、测量方法、取舍和已知风险。[汇总表](results/benchmarks.csv)和[路线实板对照](results/optimization-map.html)只保留脱敏的配置和聚合指标。更新对照时一并核对原始计时分组、工作区分解、参数个数与字节数、栈和准确率的样本口径 |
| 原始输出、固件、恢复备份和详细实验记录 | 按项目和日期放在本地 `results/`。无外部路径引用的已结束项目可整组移入 `results/archive/`。保留输入、命令、版本和失败记录 |
| 业务模型、输入与集成 | `speech/` 放语音训练与权重，`vision/` 放视觉应用，`datasets/` 放数据，`integration/` 放本地集成示例。通用导出逻辑留在转换器中 |
| 参考资料和研究索引 | `literature/index.html` 为本地文献入口。`results/index.html` 为本地实验目录快照，可按主题、模型或日期查找。两者都可离线使用，不随公开源码分发 |
| 环境与依赖 | `environment_migration/` 放环境迁移清单，`workflow_skills/` 放工作流，`.tools/` 和 `.work/ai4c_planner_stream/` 中的工具与依赖单独维护。公开构建只依赖列明的环境 |

发布前用 `git status --short`、`git diff --cached --stat` 和 `git diff --cached --check` 核对清单。在只含公开文件的副本中复跑回归，以发现忽略规则漏收的依赖。切勿向公开仓库提交个人路径、设备标识、原始采集数据、厂商工具链、构建目录或本地候选包。

**新增实验**　使用 `results/<主题>_YYYYMMDD/`，先记录模型及权重摘要、输入划分、目标处理器、内存位置、编译选项与对照变量。保留协议、原始测量和可复核结论。只有立项协议时标注为待验证。归档后同步本地目录索引，公开文档只链接经过核验的汇总。尚在复核或被脚本引用的目录保留原路径。

**本地历史归档**　先查生产脚本、测试、文档、工程清单与回放工具对原路径的依赖。已结束且没有外部引用的实验可以按用途打包，使用 `results/archive/<批次>/index.csv` 记录原目录、文件数、字节数和压缩包 SHA-256。逐文件回读核对后再移除展开副本。恢复时先解到独立目录，核对原路径，避免覆盖现有数据。

`tools/train_models.py` 默认在 `ai_baseon_c/build/marker-training/run-*/model/` 生成合成模型的参考数组、头文件、检查点和 C 部署包。只有显式指定 `--refresh-fixtures` 才更新四个固定参考文件。`tools/test_platform_matrix.py` 和 `tools/verify_cnn_model.py` 的默认结果分别位于库内 `build/platform-matrix/` 和 `build/cnn-verification/`。可用 `--output-dir` 指定新目录。

清理前检查脚本、构建入口、清单和复现命令。可直接重建的编译缓存和一次性导出目录随任务清理。固定参考数据、外部依赖、原始测量和带校验值的候选包应单独管理。已被脚本引用的路径要同步迁移并复测。

<a id="checks"></a>
## 提交前检查

使用 Python 3.10+、Tk、GCC 兼容编译器和 CMake 3.21+，默认生成器为 Ninja。安装依赖后在根目录运行以下命令。

```sh
python -m pip install -r ai_baseon_c/requirements-dev.txt
python ai_baseon_c/tools/check_repository.py --build-system cmake
```

有桌面显示时加 `--require-gui`。独立 Make 入口使用 `--build-system make`。需要保存检查结果时，传入 `--output build/check.json` 并使用新文件名。默认检查在临时目录内编译 C 测试、生成示例模型、执行转换、编译并运行部署包，再检查 Python 回归。专用工具链和真实数据的验证需单独安排。

<a id="benchmark-protocol"></a>
### 统一测试方案

`platform.clock_hz` 始终记录 CPU 主频。使用外设计时器时，另填 `timing.counter_hz` 表示实际计数频率，并用同一时间窗的独立时钟交叉检查。未填写该项时，原始读数按 CPU 周期处理。声明计数器宽度和单次计时上限，不能把已经回绕的读数直接换算为耗时。

**先写条件，再写模型和结果。** 参照 [MLPerf Tiny 的测量维度](https://arxiv.org/abs/2106.07597)分开记录任务质量、单次推理延迟和可选能耗。下述是本工程的回归方法。未遵循[官方任务、数据和运行规则](https://github.com/mlcommons/tiny)的实验不得标作 MLPerf 分数。引用论文应写出模型变体、输入分辨率、任务、精度和计时范围，条件不齐时仅比较方法。

| 阶段 | 必须记录和检查的内容 |
|---|---|
| 1．冻结实验 | 先定问题和唯一干预项、基线版本、允许误差、资源上限、重复数和否决条件。写明板卡、核心与实际时钟、并行度、缓存、数据与代码位置、编译器及参数、入口、计数器、预热、计时边界和归约公式。 |
| 2．确定模型身份 | 对原检查点字节、计算图及张量规格、按名称排序的权重分别取 SHA-256。把这三项、输入输出形状、图节点数与参数统计口径写入模型记录。对规范 JSON 再取摘要得到模型 ID。表格可用前 12 位，冲突时加长，比较始终使用完整摘要。只有架构名或文件名不足以认定同一模型。 |
| 3．确定对照组 | 条件 ID 覆盖模型记录、样本序号和顺序、预处理后的输入字节、验证集、校准集与算法、权重及激活精度、重定标、工作区上限、重算计划、硬件、驱动和计时配置。固件与原始记录单独留摘要。条件不同的实验另列。若研究变量本身是量化或内存策略，明确放开的字段，报告精度、资源和时间三项取舍。 |
| 4．先验证再计时 | 用完整验证集执行主机参考和前后两版 C 模型，记录误差、任务指标与样本数。边界用例覆盖零值、极值、奇通道、短尾、工作区少一个字节和关闭优化。用模拟器检查兼容性，速度取目标板实测。保留未参与选型的输入或模型并标明留出范围。 |
| 5．整网比较 | 同一板卡依次装载 A、B、B、A，逐核串行测量。等权平均各次装载、各核、各帧的帧内计时中位数。报告样本数、调用次数和离散范围。分层插桩、冷启动、吞吐和整网热缓存时延分别报告。捕获失败、校验和或栈保护错误均隔离并记录原因。 |
| 6．决定合入 | 对声明无损的内核核对全部输出位。数值或任务变化单独评估。列明工作区、运行栈水位、参数数组和独立链接的 text+data，不能把已包含的参数再次相加。报告失败和无收益模型，保留可复算数据与恢复记录。 |

[成对检查器](ai_baseon_c/tests/validation/benchmark_protocol.py)仅依赖 Python 标准库。输入由板卡回读工具核对原始数据后生成，格式示例见[协议测试](ai_baseon_c/tests/python/test_benchmark_protocol.py)。`loads` 是每个版本的两次装载，每次按核号存放顺序一致的逐帧周期列表。检查器拒绝条件不一致、缺帧、超预算、复用同一份回读或得分摘要不同的无损对照。它不能代替板卡校验，也不能认证人为填写的记录。以下示例对本地证据设置 5% 的回退提醒，可按项目调整。

```powershell
python -I -B ai_baseon_c/tests/validation/benchmark_protocol.py results/dynamic_fs01_20261225/mv3.json --max-slowdown-percent 5
```

### 验证 Arm 内核

将下面的两个路径替换为本机 Vitis 安装目录和 Arm 交叉编译器路径。主机还需要能编译并运行本机程序的 GCC。第一条命令也可以从 `XILINX_VITIS` 和 `ARM_NONE_EABI_GCC` 读取这两个路径。第二条命令要求显式传入两个参数。

```sh
python ai_baseon_c/tests/qemu/check_operator_graph.py --vitis "Vitis/2022.2" --m-compiler "bin/arm-none-eabi-gcc" --profile cortex-m4-no-dsp
python ai_baseon_c/tests/qemu/check_arm_kernels.py --vitis "Vitis/2022.2" --m-compiler "bin/arm-none-eabi-gcc" --targets m4 m4-soft m7 virt-a7 zynqmp-a53 a64-dot a64-no-dot --cases signed unpooled projection narrow rnn-fixed lstm-fixed
```

第一条命令对比 CNN、RNN、LSTM 和统计分类图的模拟器、主机 C 与 PyTorch 结果。三种 M4 配置都禁用 DSP。`cortex-m4-no-dsp` 使用单精度 FPU 和硬浮点 ABI，`cortex-m4-no-dsp-softfp` 使用单精度 FPU 和软浮点调用约定，`cortex-m4-no-dsp-soft` 使用软件浮点。编译器需要提供对应的 Thumb 运行库。

第二条命令检查动态重定标、卷积和循环投影。它比较同目标标量输出和主机参考值，检查实际链接的指令，并在符合条件的 `signed` 用例中运行 NEON 边界测试。`m4-soft` 仍启用 DSP。两条命令都只使用模拟器，无法测得目标芯片延迟。

额外的 `five-mixed`、`five-pool`、`linear-tail-i16`、`linear-four` 和 `activations` 用例覆盖 5×5 卷积、尾部处理、并行行数和激活函数。按 `check_arm_kernels.py --help` 核对组合。代理执行只能证明所测程序在相应执行状态下的行为，目标硬件的缓存、执行单元和频率仍需单独测量。

<a id="fs01-checks"></a>
### FS01 的离线构建与回读验证

在构建终端将 `ANLOGIC_FD` 设为本机安路 FD 安装根目录。纯编译也可直接使用 PATH 中的 `aarch64-none-elf-*` 工具。下列命令生成探针与时钟测试镜像，不访问设备。

```sh
python ai_baseon_c/tests/fs01/build.py build/fs01 --only probe
python ai_baseon_c/tests/fs01/bench/build_bench.py build/fs01 clock
```

有原始采集目录时，用 `python ai_baseon_c/tests/fs01/run_board.py <采集目录>` 离线校验保存的记录。连接硬件另需显式指定 `--run`、板上已知的 PL 状态、经核验的镜像与厂商 OpenOCD。脚本通过外部 `anlogic-fs01` 的 `scripts/cable.py` 核对唯一适配器，用 `--skill` 指定可信工具目录。实板运行要求目标处于空闲 JTAG 启动状态。改变时钟和 DDR 训练有独立限制，训练会覆盖指定测试区。详见[运行守卫](ai_baseon_c/tests/fs01/run_board.py)和[验证范围](results/README.md#fs01-a35)。

上板前检查三项 JTAG ID、PL 状态及两核等待指令。先测试探针，再按 `jobs.json` 核对镜像和缓存模式。运行期间保持供电和线缆连接。发生通信错误时保留备份并检查恢复记录，切勿跨电源周期直接写回。

### 验证 RISC-V 内核

修改 RISC-V 后端或导出策略时，可用包含 `gcc/bin` 和 `qemu/bin` 的 NucleiStudio 工具链复测。将下面的目录替换为本机路径。

```sh
python ai_baseon_c/tests/qemu/check_riscv.py --toolchain "NucleiStudio/toolchain"
python ai_baseon_c/tests/qemu/check_riscv.py --toolchain "NucleiStudio/toolchain" --auto --targets rv32imc rv32imac-xxldsp rv32imafc-zve32x rv64gcv
```

第一条命令按目标分别导出，第二条让多种处理器复用同一个自动选择的部署包。用 `--cases backend` 可单独核对点积边界，用 `--report` 指定本地 JSON 输出文件。新增目标时检查目标配置、生成的编译参数、反汇编和标量对照结果。QEMU 的运行时间不能用于估计芯片延迟。

### 按改动追加验证

| 改动 | 复核入口 | 重点 |
|---|---|---|
| 算子、形状或融合 | [边界验证](ai_baseon_c/tests/validation/verify_operator_boundaries.py) 与 [上采样](ai_baseon_c/tests/validation/verify_resize.py) | 对照 PyTorch 与 C，覆盖不支持的组合、输入边界和校准重放 |
| 工作区或整数连接 | [算法验证流程](docs/algorithms.md#validation) 与 [规划代码](ai_baseon_c/tools/model_converter/graph_memory.py) | 检查视图、别名、尾部、分支最后一次读取，以及 INT32 写入和 INT8 保留两个时段的峰值 |
| 硬件内核 | [平台矩阵](ai_baseon_c/tools/test_platform_matrix.py) 与 [QEMU](ai_baseon_c/tests/qemu/) | 同一输入与标量版对照，区分执行通过、只编译通过和缺少工具链 |
| 模型或剪枝 | [图像](ai_baseon_c/tests/validation/verify_image_digits.py)、[序列](ai_baseon_c/tests/validation/verify_sequence_compatibility.py) 与 [压缩](ai_baseon_c/tests/validation/verify_compression_digits.py) | 先保存相同的输入和模型，再比较压缩前后数值及任务指标 |
| 桌面与打包 | [桌面性能](#desktop-performance) 与 [离线包](ai_baseon_c/tests/validation/verify_windows_exe.py) | 重复打开、失败后恢复、双语、已有项目重放及干净环境导出 |

这些独立脚本按需运行。先用 `--help` 确认各自的输入和可选依赖。涉及图像训练和压缩的脚本可能需要 scikit-learn、torchvision 或本地数据。独立 ONNX 验收另需 ONNX Runtime。

- 同步更新[算子速查](docs/operators.md)中的模块、函数、精度和限制。检查捕获、检查点加载、GUI 分析、导出、独立编译及数值结果。加入不兼容参数或形状的失败用例，避免把仅含权重的文件误识别为完整推理图。
- 更新工作台时，请同时核对中英文手册中的菜单路径和选项。固定文案用 `model_studio.i18n.tr`，需在切换语言后重新显示的报告提示用 `message`，导入时创建的选项表用 `labels`。在 `model_studio/english.py` 补齐英文模板，保留参数编号、格式和单位。路径、张量名、导出参数和清单字段不参与翻译。运行 `test_model_studio_gui` 检查词表覆盖、设置持久化和两种语言下的导出一致性。
- 内核与量化变更应使用独立参考，覆盖边界、溢出、对齐、缓冲重叠、异常后恢复、重复调用及不同优化级别。性能对照须固定模型、输入、编译参数和计时范围，分别记录参数量、常量字节、固件和运行内存。区分实际运行、编译检查和模拟结果。

## C 代码约定

采用 C99，保持公开 ABI、调用方持有工作区和浮点舍入约定。使用[格式配置](ai_baseon_c/.clang-format)，每级缩进四个空格，每行最多 100 列，控制语句使用花括号，指针星号紧贴变量名。

运行库、生成器模板、随包示例和 C 测试统一用 C99。GCC 和 Clang 的验收命令加入 `-std=c99 -pedantic-errors`。检查预处理条件内的代码，避免只在当前平台编译成功。编译期断言可使用带有明确错误含义的定长数组类型，工作区对齐使用具名结构体和 `offsetof`。平台内建函数和内联汇编须受后端能力开关保护，并保留通用路径。修改导出器时同时验证单文件模型、随包运行库和连续流接口。

- 局部声明、最外层控制块之后空一行。参数检查、准备、计算、写回和最终返回之间按职责分段。说明性注释放在对应代码的正上方，调用与对应错误检查放在一起，花括号内侧不留空行。
- 公共头文件可独立被 C99 和 C++ 包含。说明缓冲区类型、容量单位、所有权、可否重叠和返回值。参数较多时优先使用描述符。保留版权与许可声明。
- C 源码和生成代码统一使用 UTF-8 简体中文块注释。推理库头文件按功能分组声明接口，类型与字段旁标明布局、单位和有效范围。函数的 Doxygen 说明紧贴定义，写明参数方向、容量、重叠限制和返回值。内核头文件中的函数也在定义处说明。函数体内解释数据流、边界处理和选择不同计算路径的原因。调整热点函数后同时核对结果和目标机器码。
- 两条生成路径采用相同规范。`c_layout.py` 在符号替换后处理可选段和折行，权重数组单独流式输出。拆分长图时要确认跨函数张量已安排在工作区中，保留每步错误检查。

使用 clang-format 15 或更新版本检查手写 C 文件。

```powershell
$files = git ls-files 'ai_baseon_c/src/*.[ch]' 'ai_baseon_c/include/*.h' 'ai_baseon_c/tests/*.c' 'ai_baseon_c/tools/model_converter/*.h'
clang-format --dry-run --Werror $files
```

<a id="desktop-package"></a>
## Windows 单文件打包

在 Windows x64 构建机上准备带 Tcl/Tk 的 Python 3.10 和 MSVC v14 x64 运行库。以下命令使用隔离的 CPU 环境，最后一步还需要本机 GCC 和图形桌面。

打包配置同时维护内置环境和外部解释器的源码目录。新增桌面模块时更新 `model_studio.spec` 的 `studio_modules`。PyTorch 首次导入所需的模块保留预编译代码。其他 Python 源文件随包存入 ZIP，按导入请求写入进程私有目录，供 FX 等功能读取真实源码。修改打包逻辑后要检查首次导入、外部解释器和损坏文件的恢复路径。

```powershell
py -3.10 -m venv ai_baseon_c/build/studio-venv
$py = (Resolve-Path -LiteralPath 'ai_baseon_c/build/studio-venv/Scripts/python.exe').Path
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu'
& $py -m pip install 'numpy==2.2.6' 'pyinstaller==6.22.3' 'pyinstaller-hooks-contrib==2026.10' 'zstandard==0.25.0' 'safetensors==0.6.2'
& $py -m pip install -r ai_baseon_c/requirements-onnx.txt
& $py -m PyInstaller --noconfirm --distpath ai_baseon_c/build/windows-x64 --workpath ai_baseon_c/build/studio-work ai_baseon_c/packaging/windows/model_studio.spec
& $py -B -m unittest discover -s ai_baseon_c/tests/python -p test_model_studio_windows_cpu_kernel.py
& $py -B ai_baseon_c/tests/validation/verify_windows_exe.py ai_baseon_c/build/windows-x64/AI4C-Model-Studio.exe --report ai_baseon_c/build/windows-x64/verification.json
```

验收会复制 EXE 到独立目录，检查中英文窗口和无 GCC 时的示例行为。内置分类器逐文件核对原始源码与导出内容的摘要。静态 INT8 用含 7×7 通道门控的合成图覆盖尾块，要求 EXE 与同版本源码生成的 `model.c`、`model.h` 逐字节一致。4 帧校准后，另取 8 帧与关闭特化的 C 实现核对输出。若不一致，先检查构建目录是否混入旧模板，以及验收运行时的源码版本与换行符。

<a id="desktop-performance"></a>
### 复测桌面性能

在同一台空闲电脑上依次测试两个版本，保持 Python、PyTorch、NumPy、GCC、显示缩放与电源模式相同。只将 `--tools` 指向可信的源码目录。该命令会导入其中的 Python 代码。

```powershell
& $py -B ai_baseon_c/tests/validation/verify_studio_performance.py --tools ai_baseon_c/tools --runs 3
& $py -B ai_baseon_c/tests/validation/verify_windows_exe.py $exe --startup-runs 5
& $py -B ai_baseon_c/tests/validation/verify_windows_exe.py $exe --export-runs 5 --checkpoint $graph
```

第一条命令需要 Tk 和主机 GCC。它测量 500 节点下 200 次滚动和选择的画布处理时间、约 944 万个 FP32 权重的统计时间，以及同一合成图的逐层诊断和三方案比较。画布和统计各预热一次，诊断与比较每轮重新建立临时目录。先核对视口、图元数和数值摘要，再比较耗时中位数。计时不包含屏幕刷新，无法推断设备推理速度。

后两条命令在 Windows 上运行。请在各自版本的源码目录中执行，启动检查会读取该版本号来匹配窗口。将 `$exe` 设为候选程序路径，`$graph` 设为两版共用的图模型文件。每轮都用新进程，保留首次运行结果。导出同时生成 FP32 和 INT8，请核对输入和 `model.c` 的 SHA-256。

### 独立检查 ONNX 导入

转换只用 ONNX 解析器，独立数值验收另需 ONNX Runtime。完成打包后用测试环境运行下面的命令。省略 `--exe` 可测试源码。使用能在本机运行的 GCC。

- 六张合成图覆盖二维卷积与归一化、一维分组卷积与残差、全连接与广播、DCR 与 CRD 重排、固定轴变换与激活。每张图用 17 个输入运行 ONNX Runtime，对照 FP32 和 INT8 C99 的分数。
- 以二维卷积图执行项目迁移，核对重放的 `model.c`、`model.h`、`example.c` 和验收记录。分别执行无数据估算和四种精度配置的主机比较，再对照动态与静态量化诊断。主机时间只用来验证测量功能，不作为芯片性能基线。
- 在 CPU 上构建含深度可分离卷积的 PyTorch 模型，通过 `torch.onnx.export` 的 `dynamo=False` 路径导出 opset 17。用导出前的模块计算 29 组参考分数，分别验证 FP32、INT8 和 INT16 C99。误差上限仅适用于这些固定样例。异常输入由源码入口单独检查。

```powershell
& $py -m pip install 'onnxruntime==1.23.2'
& $py -B ai_baseon_c/tests/validation/verify_onnx.py --exe ai_baseon_c/build/windows-x64/AI4C-Model-Studio.exe --report ai_baseon_c/build/onnx.json
```

## 版本管理

提交前检查 `git diff --cached --stat` 和 `git diff --cached --check`。说明修改范围、兼容性影响、已执行的检查和未覆盖场景。只提交必要的源码、合成测试输入和文档。不要提交真实录音、私有权重、凭据、环境快照、SDK 或构建产物。

### 组装本地候选包

版本由 [ai4c_version.py](ai_baseon_c/tools/ai4c_version.py) 提供。先核对 `git ls-files --cached --others --exclude-standard`，本地快照会包含当前受管文件及未忽略的新文件。使用同一份源码构建和验收 EXE。候选目录必须尚不存在，先前版本单独保留。下例沿用打包环境的 `$py`，需要先完成上面的 ONNX 验收。未运行该项验收时省略 `--onnx-check` 及其文件路径。

```powershell
$version = & $py -B -c "import runpy; print(runpy.run_path('ai_baseon_c/tools/ai4c_version.py')['VERSION'])"
if ($LASTEXITCODE -ne 0 -or !$version) { throw "无法读取工具版本" }
& $py -B ai_baseon_c/packaging/local_release.py ai_baseon_c/build/windows-x64/AI4C-Model-Studio.exe "ai_baseon_c/build/releases/AI4C-Tool-$version" --windows-check ai_baseon_c/build/windows-x64/verification.json --onnx-check ai_baseon_c/build/onnx.json
```

脚本复查 EXE 的版本和两个离线示例，保存源码 ZIP、SHA-256 校验值、离线入门页、变更记录及原有授权声明。可以在运行 `verify_windows_exe.py` 时用 `--report` 保存验收 JSON，再将同一文件用 `--windows-check` 传给组装脚本。脚本会先比对 EXE 摘要。可另用 `--suite-check` 传入同一工作区的 `check_repository.py` 结果，记录 Python 回归统计。核对 `RELEASE.json` 的基线、未提交改动标志和逐文件摘要。该流程仅在本机组装，未自动签名、打标签或上传。授权范围确认前保留本地评估用途。
