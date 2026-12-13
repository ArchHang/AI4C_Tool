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

### 转换器分层

1. `model_types.py` 放通用模型类型和张量检查。`schema.py` 选择模型解析器，图捕获与各模型前端依赖基础类型，不回调入口。
2. `input_data.py` 负责校准和验证文件的格式、容量与安全检查。转换器可以独立于桌面程序使用，禁止从转换器导入 `model_studio` 或 Tk。
3. `quantization.py` 定义编码范围、点积上限和权重编码。`graph_plan.py` 选择融合及复用策略，`graph_resources.py` 的 `plan_layout` 统一计算工作区布局和常量字节。资源估算和 C 渲染共用该结果，估算阶段不读取校准样本。
4. `graph_emit.py` 按执行计划生成 C 调用。`graph_quantization.h` 负责输入编码及浮点重定标，`graph_dot.h` 选择量化点积内核，`graph_q28.h` 定义共用的编码规则及静态内核，`graph_dynamic.h` 实现动态 Q28。修改模板后须检查单文件打包清单和独立编译。
5. `src/cnn.c` 维护公开算子、参数检查和调度，`src/kernels/nn_fir_f32.h` 处理连续一维浮点卷积和融合池化。内部头文件新增后同时检查 `tools/library_sources.py` 的独立部署清单。

### 文件如何归类

| 内容 | 存放与保留方式 |
|---|---|
| 部署包、编译和打包结果 | `build/` 或 `ai_baseon_c/build/`。GNU Make 的 `BUILD_DIR` 必须在后者内。Windows 桌面成品在 `ai_baseon_c/build/windows-x64/` |
| 一次性文件 | `.work/<任务>/`。确认交付物和复核流程不再使用后清理 |
| 实验报告、指标、原始输出、固件与恢复备份 | 本地 `results/<项目>_<日期>/`，同组材料放在一起。按需保留原始数据、版本、方法、限制和复现命令，不放入用户手册 |
| 训练数据、业务模型及开发环境 | 本地 `datasets/`、`speech/`、`vision/`、`integration/`、`environment_migration/` 等独立目录。公开源码检出不依赖这些内容 |

`tools/train_models.py` 默认在 `ai_baseon_c/build/marker-training/run-*/model/` 生成合成模型的参考数组、头文件、检查点和 C 部署包。只有显式指定 `--refresh-fixtures` 才更新四个固定参考文件。`tools/test_platform_matrix.py` 和 `tools/verify_cnn_model.py` 的默认结果分别位于库内 `build/platform-matrix/` 和 `build/cnn-verification/`。可用 `--output-dir` 指定新目录。

## 提交前检查

使用 Python 3.10+、Tk、GCC 兼容编译器和 CMake 3.21+，默认生成器为 Ninja。安装依赖后在根目录运行以下命令。

```sh
python -m pip install -r ai_baseon_c/requirements-dev.txt
python ai_baseon_c/tools/check_repository.py --build-system cmake
```

有桌面显示时加 `--require-gui`。独立 Make 入口使用 `--build-system make`。需要保存检查结果时，传入 `--output build/check.json` 并使用新文件名。默认检查在临时目录内编译 C 测试、生成示例模型、执行转换、编译并运行部署包，再检查 Python 回归。专用工具链和真实数据的验证需单独安排。

- 新增算子时，先确认 `graph_ir_capture.py` 支持的 PyTorch 写法，在 `graph_ir_ops.py` 中独立复核形状、属性和参数。循环层另见 `recurrent_graph.py`。
- 通用图用 `graph_plan.py` 规划融合与张量复用，`graph_memory.py` 为临时数组寻找空闲区间。参考 [TFLite Micro 离线内存规划](https://github.com/tensorflow/tflite-micro/blob/main/docs/memory_management.md)，偏移在导出时确定。新增算子需核对最后一次读取、视图、原位写入和共享分支，读写发生在同一步时按冲突处理。
- `graph_calibration.py` 在 CPU 上按白名单重放前馈图。新增前馈算子需同步验证校准语义。`graph_emit.py` 与同目录 C 模板生成通用图，专用结构使用 `schema.py`、`c_graph.py` 和 `emitter.py`。两条路径共用 `budget.py`，均需检查工作台估算与实际导出的一致性。
- `graph_q28.py` 处理动态连接和定点投影，`graph_integer.py` 规划静态整数分支并生成常量和激活表，`graph_resources.py` 按预算选择保留或重算。动态路径需分别保护首遍写入的 INT32 区和压缩后仍在使用的 INT8 前缀，并验证两种模式的逐位一致性。修改连接规则时需验证步长传递、累加上界、负 BN 缩放、分支共享、广播别名、浮点回退、工作区生命周期和双版本包中的 FP32 入口。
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

```powershell
py -3.10 -m venv ai_baseon_c/build/studio-venv
$py = (Resolve-Path -LiteralPath 'ai_baseon_c/build/studio-venv/Scripts/python.exe').Path
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu'
& $py -m pip install 'numpy==2.2.6' 'pyinstaller==6.22.3' 'pyinstaller-hooks-contrib==2026.10' 'zstandard==0.25.0'
& $py -m PyInstaller --noconfirm --distpath ai_baseon_c/build/windows-x64 --workpath ai_baseon_c/build/studio-work ai_baseon_c/packaging/windows/model_studio.spec
& $py -B ai_baseon_c/tests/verify_windows_exe.py ai_baseon_c/build/windows-x64/AI4C-Model-Studio.exe
```

## 版本管理

提交前检查 `git diff --cached --stat` 和 `git diff --cached --check`。说明修改范围、兼容性影响、已执行的检查和未覆盖场景。只提交必要的源码、合成测试输入和文档。不要提交真实录音、私有权重、凭据、环境快照、SDK 或构建产物。
