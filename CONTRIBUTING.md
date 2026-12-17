# AI4C Tool 开发与维护

[用户使用手册](docs/guide.md) · [算子速查](docs/operators.md) · [许可范围](NOTICE.md) · [收尾要求](AGENTS.md)

<a id="layout"></a>
## 工程目录

从仓库根目录运行本文命令。产品代码与验证代码放在 `ai_baseon_c/`，用户文档集中在 `docs/`。

| 要修改的内容 | 位置及职责 |
|---|---|
| C 算子和平台支持 | [include/ai_baseon_c/](ai_baseon_c/include/ai_baseon_c) 声明公共接口。[src/](ai_baseon_c/src) 实现 CNN、RNN、LSTM 和平台选择，`src/kernels/` 放平台内核 |
| 构建和安装 | [CMakeLists.txt](ai_baseon_c/CMakeLists.txt)、[Makefile](ai_baseon_c/Makefile) 与 `cmake/` |
| 用户入口 | [prepare_graph.py](ai_baseon_c/tools/prepare_graph.py) 准备计算图，[convert_model.py](ai_baseon_c/tools/convert_model.py) 执行转换，[model_studio_gui.py](ai_baseon_c/tools/model_studio_gui.py) 启动桌面程序 |
| 转换器 | [tools/model_converter/](ai_baseon_c/tools/model_converter) 负责图捕获、形状校验、量化、内存规划和 C 生成。`tools/library_sources.py` 收集独立运行库文件 |
| 图形工作台 | [tools/model_studio/](ai_baseon_c/tools/model_studio) 负责导入、分析、剪枝、验证和交付。Windows 打包方案在 [packaging/windows/](ai_baseon_c/packaging/windows) |
| 回归和兼容性验证 | [tests/](ai_baseon_c/tests) 下的 `test_*.c` 覆盖算子，`python/` 覆盖转换和桌面服务，`verify_*.py` 覆盖跨模块功能。目标专用程序按目录隔离 |
| 固定测试输入 | [tests/fixtures/](ai_baseon_c/tests/fixtures) 中的 `recurrent/` 同时保存 C 头文件及 Python 的 NPZ 参考。`benchmark-summary.json` 用于检验报告计算与绘图，`studio_packaged_factory.py` 用于打包流程检查 |

### 从输入到部署包

命令行、Python 和 Studio 都使用 `model_converter/` 下的规划器。修改某个步骤时先检查它接收什么、交给谁，再沿下表定位实现。模型图和权重属于本次请求，规划与导出期间保持只读。剪枝、改输入尺寸或修改部署选项后要重新规划。

| 步骤 | 输入和产物 | 负责的代码 |
|---|---|---|
| 读取模型 | 从检查点获取状态字典和元数据，校验形状、连接和参数，得到 `ModelSpec` | `loaders.py`、`schema.py`、`model_types.py`。自定义前向先由 `graph_ir*.py` 捕获 |
| 选择部署策略 | `ModelSpec` 与 `DeploymentOptions` 生成本次 `DeploymentPlan`。手动与自动路径共用一次候选评估的实现 | [deployment.py](ai_baseon_c/tools/model_converter/deployment.py) 校验选项，`optimization.py` 生成候选并排序，`budget.py` 按对齐后的字节数判断能否部署。内置分类器由 `template_resources.py` 计算缓存、工作区及量化表 |
| 规划通用图 | 确定融合、定标、重算、上采样、流式状态和每个缓冲区的生存期，得到 `GraphLayout` | `graph_ops.py` 定义算子类别和张量约束，`graph_plan.py` 处理融合，`graph_q28.py` 和 `graph_resize.py` 选择路径，`graph_resources.py` 调用 `graph_memory.py` 分配空间 |
| 生成 C | 依据选定布局执行可选校准和权重量化，生成 C、头文件和清单 | `emitter.py` 分派，`c_graph.py` 生成公共接口和内置分类器。通用图由 `graph_kernels.py` 选择内核和配置，`graph_execution.py` 连接调用，`graph_emit.py` 组装文件 |
| 发布 | 在临时目录完成导出和验证后发布完整目录。部署包中的 `manifest.json` 描述实际配置 | `publication.py` 管理目录及冲突恢复，`tools/library_sources.py` 收集依赖。Studio 的 `services.py` 复用同一次规划并补充分析和来源 |
| [动态 Q28 联合规划](docs/guide.md#joint-plan) | 由同一张已校验图生成一组连续工作区布局，按布局重新编译，核对总 RAM、Flash 和可选栈上限 | `graph_resources.joint_layouts` 调用现有生命周期校验和重算规划，`joint_schedule.py` 管理候选和发布，`arm_object.py` 核算段与帧，`measurements.select_joint` 只对可比较的设备计时排序 |
| [可选的 Arm 编译与调度](docs/guide.md#arm-schedule) | 保持已发布的图、量化和工作区不变，编译若干内核实现并选择一份 `model.o` | `graph_q28.py` 判断层的适用条件，`arm_layers.py` 组合逐层候选，`compiler_schedule.py` 编译、去重和发布。`arm_object.py` 分析目标文件，`measurements.py` 核对实测数据并排序 |

**供脚本和 AI 助手使用。** 先用 [`--plan`](docs/guide.md#plan) 或下方的 Python 接口检查部署方案。修改的是模型定义、导出选项或生成器时，重新生成整包。应用层仅通过生成的 `model.h` 调用，避免把手工改动留在可重建的文件中。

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

### 修改时怎样划分职责

- **增加算子**时，在 `graph_ir_capture.py` 解析 PyTorch 调用，用 `graph_ir_lower.py` 处理卷积、填充、池化和归一化的等价转换。先在 `graph_ir_ops.py` 独立校验参数与形状，再同步静态校准、工作区复用规则、C 代码生成和[算子速查](docs/operators.md)。使用 `test_model_graph_operators.py` 对照生成的 C 与 PyTorch，覆盖正常、拒绝、分支和量化路径。
- **改变内存或量化策略**时，在规划器里同时计算启用条件和开销。静态校准在导出时通过 `input_data.py` 读取数据。预览只计入表的大小。新增的逐行常量、对齐填充或临时数据必须有对应的预算边界测试。
- **调整 C 内核**时，`src/cnn.c`、`src/rnn.c`、`src/lstm.c` 各自实现公开接口。共享的按行量化放在 `src/quantization.h`，整数分类头在 `src/kernels/nn_affine_u8.h`，点积由 `nn_dot.h` 选择平台后端。私有头文件使用带双引号的直接包含，导出器会收集所有条件编译分支。通用图在 `model.c` 内展开所需的 C 模板，Windows 打包会收集转换器目录的 `.h` 和 `.c.in` 文件。
- **修改前端或自动化接口**时，保持 `model_converter` 独立于 `model_studio` 和 Tk。新增影响部署的选项应进入 `DeploymentOptions`，经命令行、Python、Studio 逐一验证。`test_model_deployment_plan.py` 对照规划、预览、清单和独立编译，`test_repository_tools.py` 检查导入方向与循环依赖。
- **新增调度策略**时，在 `optimization.py` 中限制合法候选并记录可复算的成本。所有候选共用部署评估器，禁止借机切换精度、定标粒度或校准方式。只在确定方案后读取校准样本和生成 C。检查 `ArenaTrace.verify` 是否覆盖新临时区的完整生命周期。用 `test_model_auto_compiler.py` 验证边界、候选选择和生成代码的结果。
- **增加导出后的卷积选择**时，先在图规划中证明几何、缓冲区、定标和融合顺序等价，再让生成代码在层入口选路。编译参数只从固定开关和已校验的节点序号生成。保留整网对照，检查默认构建、尺寸优先、禁用 DSP、负 BN、奇数边缘与累加值重算。测试见 `test_model_graph_deployment.py`、`test_model_ports.py` 和 `tests/qemu/check_arm_kernels.py`。

- **新增导出后的内核开关**时，保留未定义宏时的行为，确认开关不会关闭必要的数值或内存检查。改变优化等级、目标内核或编译器后重新生成候选。用 `test_model_ports.py` 检查资源上限和错误计时，使用 `test_model_graph_deployment.py` 和 `tests/qemu/check_arm_kernels.py` 对照标量输出。禁止用目标文件大小或汇编指令数推断实测延迟。

### 文件如何归类

| 内容 | 存放与保留方式 |
|---|---|
| 部署包、编译和打包结果 | `build/` 或 `ai_baseon_c/build/`。GNU Make 的 `BUILD_DIR` 必须在后者内。Windows 桌面成品在 `ai_baseon_c/build/windows-x64/` |
| 一次性文件 | `.work/<任务>/`。确认交付物和复核流程不再使用后清理 |
| 公开测试结果 | [实板验证报告](results/README.md)记录适用条件、测量方法、取舍和已知风险。[汇总表](results/benchmarks.csv)只包含脱敏的配置和聚合指标 |
| 原始输出、固件、恢复备份和详细实验记录 | 本地 `results/<项目>_<日期>/`，同组材料放在一起。保留原始数据、版本、限制和复现命令，不放入用户手册 |
| 训练数据、业务模型及开发环境 | 本地 `datasets/`、`speech/`、`vision/`、`integration/`、`environment_migration/` 等独立目录。公开源码检出不依赖这些内容 |

`tools/train_models.py` 默认在 `ai_baseon_c/build/marker-training/run-*/model/` 生成合成模型的参考数组、头文件、检查点和 C 部署包。只有显式指定 `--refresh-fixtures` 才更新四个固定参考文件。`tools/test_platform_matrix.py` 和 `tools/verify_cnn_model.py` 的默认结果分别位于库内 `build/platform-matrix/` 和 `build/cnn-verification/`。可用 `--output-dir` 指定新目录。

## 提交前检查

使用 Python 3.10+、Tk、GCC 兼容编译器和 CMake 3.21+，默认生成器为 Ninja。安装依赖后在根目录运行以下命令。

```sh
python -m pip install -r ai_baseon_c/requirements-dev.txt
python ai_baseon_c/tools/check_repository.py --build-system cmake
```

有桌面显示时加 `--require-gui`。独立 Make 入口使用 `--build-system make`。需要保存检查结果时，传入 `--output build/check.json` 并使用新文件名。默认检查在临时目录内编译 C 测试、生成示例模型、执行转换、编译并运行部署包，再检查 Python 回归。专用工具链和真实数据的验证需单独安排。

验证 Cortex-M 无 DSP 的算子图时，设置 `XILINX_VITIS` 为 Vitis 安装目录、`ARM_NONE_EABI_GCC` 为支持 Thumb 软浮点的 GCC 路径，然后运行 `python ai_baseon_c/tests/qemu/check_operator_graph.py`。该检查编译 CNN、RNN、LSTM 和统计分类图，对比模拟器、主机 C 与 PyTorch 的输出。

修改 RISC-V 后端或导出策略时，可用包含 `gcc/bin` 和 `qemu/bin` 的 NucleiStudio 工具链复测。将下面的目录替换为本机路径。

```sh
python ai_baseon_c/tests/qemu/check_riscv.py --toolchain "NucleiStudio/toolchain"
python ai_baseon_c/tests/qemu/check_riscv.py --toolchain "NucleiStudio/toolchain" --auto --targets rv32imc rv32imac-xxldsp rv32imafc-zve32x rv64gcv
```

第一条命令按目标分别导出，第二条让多种处理器复用同一个自动选择的部署包。用 `--cases backend` 可单独核对点积边界，用 `--report` 指定本地 JSON 输出文件。新增目标时检查目标配置、生成的编译参数、反汇编和标量对照结果。QEMU 的运行时间不能用于估计芯片延迟。

- 新增算子时，先确认 `graph_ir_capture.py` 支持的 PyTorch 写法，在 `graph_ir_ops.py` 中独立复核形状、属性和参数。循环层另见 `recurrent_graph.py`。
- 通用图用 `graph_plan.py` 规划融合与张量复用，`graph_memory.py` 为临时数组寻找空闲区间。参考 [TFLite Micro 内存规划](https://android.googlesource.com/platform/external/tensorflow/%2B/632ff3f6169ef18a6947c53bd6f3cb5bf7fc26a6/tensorflow/lite/micro/docs/memory_management.md)，偏移在导出时确定。新增算子需核对最后一次读取、视图、原位写入和共享分支。除了已证明可以原位覆盖的同一块存储，同一步的读写按冲突处理。INT32 写入临时峰值与压缩后保留的 INT8 区间分开检查。
- 内核的适用条件和临时存储需求应能在 PC 上计算，可对照 [CMSIS-NN 卷积分派](https://raw.githubusercontent.com/ARM-software/CMSIS-NN/main/Source/ConvolutionFunctions/arm_convolve_wrapper_s8.c)和 [NMSIS-NN 卷积缓冲区查询](https://doc.nucleisys.com/nmsis/nn/api/public/nnconv/api_getbuffersizennconv.html)。本工程使用自己的 C 内核。引入形状特化时同时提供通用路径、资源估算和两条路径的数值对照。编译目标未提供所需指令时，生成包仍须能够选择标量实现。
- `graph_calibration.py` 在 CPU 上按白名单重放前馈图。新增前馈算子需同步验证校准语义。`graph_emit.py` 与同目录 C 模板生成通用图，专用结构使用 `schema.py`、`c_graph.py` 和 `emitter.py`。两条路径共用 `budget.py`，均需检查工作台估算与实际导出的一致性。
- `graph_q28.py` 处理动态连接和定点投影，`graph_integer.py` 规划静态整数分支并生成常量和激活表，`graph_resources.py` 按预算选择保留、搬移或重算。分别保护首遍写入的 INT32 区和压缩后仍在使用的 INT8 前缀。若搬移池化结果，复制期间源和目标必须同时存活且互不重叠，候选布局需通过 `ArenaTrace.verify`。核对三种路径的逐位一致性，同时检查步长传递、累加上界、负 BN 缩放、分支共享、广播别名、浮点回退和双版本包中的 FP32 入口。
- 同步更新[算子速查](docs/operators.md)中的模块、函数、精度和限制。检查捕获、检查点加载、GUI 分析、导出、独立编译及数值结果。加入不兼容参数或形状的失败用例，避免把仅含权重的文件误识别为完整推理图。
- 内核与量化变更应使用独立参考，覆盖边界、溢出、对齐、缓冲重叠、异常后恢复、重复调用及不同优化级别。性能对照须固定模型、输入、编译参数和计时范围，分别记录参数量、常量字节、固件和运行内存。区分实际运行、编译检查和模拟结果。

## C 代码约定

采用 C11，保持公开 ABI、调用方持有工作区和浮点舍入约定。使用[格式配置](ai_baseon_c/.clang-format)，每级缩进四个空格，每行最多 100 列，控制语句使用花括号，指针星号紧贴变量名。

- 局部声明、最外层控制块之后空一行。参数检查、准备、计算、写回和最终返回之间按职责分段。说明性注释放在对应代码的正上方，调用与对应错误检查放在一起，花括号内侧不留空行。
- 公共头文件可独立被 C11 和 C++ 包含。说明缓冲区类型、容量单位、所有权、可否重叠和返回值。参数较多时优先使用描述符。保留版权与许可声明。
- C 源码和生成代码统一使用 UTF-8 简体中文注释。声明处写调用约束，实现处说明算法、数据流与边界原因。平台专用算术放在内核头文件。调整热点函数后同时核对结果和目标机器码。
- 两条生成路径采用相同规范。`c_layout.py` 在符号替换后处理可选段和折行，权重数组单独流式输出。拆分长图时要确认跨函数张量已安排在工作区中，保留每步错误检查。

使用 clang-format 15 或更新版本检查手写 C 文件。

```powershell
$files = git ls-files 'ai_baseon_c/src/*.[ch]' 'ai_baseon_c/include/*.h' 'ai_baseon_c/tests/*.c' 'ai_baseon_c/tools/model_converter/*.h'
clang-format --dry-run --Werror $files
```

## Windows 单文件打包

在 Windows x64 构建机上准备带 Tcl/Tk 的 Python 3.10 和 MSVC v14 x64 运行库。以下命令使用隔离的 CPU 环境，最后一步还需要本机 GCC 和图形桌面。

打包配置同时维护内置环境和外部解释器的源码目录。新增桌面模块时更新 `model_studio.spec` 的 `studio_modules`。PyTorch 首次导入所需的模块保留预编译代码。其他 Python 源文件随包存入 ZIP，按导入请求写入进程私有目录，供 FX 等功能读取真实源码。修改打包逻辑后要检查首次导入、外部解释器和损坏文件的恢复路径。

```powershell
py -3.10 -m venv ai_baseon_c/build/studio-venv
$py = (Resolve-Path -LiteralPath 'ai_baseon_c/build/studio-venv/Scripts/python.exe').Path
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu'
& $py -m pip install 'numpy==2.2.6' 'pyinstaller==6.22.3' 'pyinstaller-hooks-contrib==2026.10' 'zstandard==0.25.0'
& $py -m PyInstaller --noconfirm --distpath ai_baseon_c/build/windows-x64 --workpath ai_baseon_c/build/studio-work ai_baseon_c/packaging/windows/model_studio.spec
& $py -B -m unittest discover -s ai_baseon_c/tests/python -p test_model_studio_windows_cpu_kernel.py
& $py -B ai_baseon_c/tests/verify_windows_exe.py ai_baseon_c/build/windows-x64/AI4C-Model-Studio.exe
```

## 版本管理

提交前检查 `git diff --cached --stat` 和 `git diff --cached --check`。说明修改范围、兼容性影响、已执行的检查和未覆盖场景。只提交必要的源码、合成测试输入和文档。不要提交真实录音、私有权重、凭据、环境快照、SDK 或构建产物。
