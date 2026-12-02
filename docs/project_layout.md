# 工程目录与文件管理

## 源码入口

下表路径相对于 `ai_baseon_c/`。修改 CNN 算子，从 `src/cnn.c` 开始；修改工作台识别或导出 PyTorch 模型的方式，从 `tools/` 开始。

| 工作内容 | 维护位置 | 验证入口 |
|---|---|---|
| C 公共接口与算子实现 | `include/ai_baseon_c/` 提供模型接口，公用返回码见 `nn_status.h`，循环分类缓冲区见 `nn_recurrent.h`。`src/cnn.c`、`src/rnn.c`、`src/lstm.c` 实现算子。`src/quantization.h` 定义量化舍入，`src/recurrent_internal.h` 处理循环状态与尺寸检查 | `tests/test_kernels.c`、`tests/test_fused.c`、`tests/test_folded_pool.c`、`tests/test_recurrent_compact.c` |
| 平台与构建 | `src/kernels/`、`src/platform.c`、`cmake/`、`CMakeLists.txt`、`Makefile` | CMake 的 CTest 或 GNU Make 的 `check`；交叉平台用 `tests/qemu/` |
| F446 实板模型测试 | `tests/f446/` 提供小模型构造、转换、裸机测试入口和 SRAM 结果读取协议 | `tests/f446/check_models.py` 的 `build` 生成测试固件，`audit` 核对通过 SWD 读回的记录。[实板验收口径](benchmark_report.md#f446-retained-features) |
| 图捕获、权重与量化 | `tools/model_converter/`；`graph_ir_capture.py` 捕获算子，`graph_ir_ops.py` 验证形状，`schema.py` 读取结构说明，`quantization.py` 计算权重量化参数 | `tests/python/` 中的图、量化和导出回归 |
| 部署包 | `tools/prepare_graph.py` 从训练工程准备检查点，`tools/convert_model.py` 导出；`tools/model_converter/graph_emit.py` 生成通用图代码，`tools/library_sources.py` 收集模型需要的 C 算子库文件 | 编译导出的 C 并与 PyTorch 和独立整数参考比较 |
| 桌面工作台 | `tools/model_studio_gui.py` 启动界面，`tools/model_studio/` 提供导入、分析、压缩、验证和导出服务 | `tests/python/test_model_studio_gui.py` |
| Windows 桌面版 | `packaging/windows/` 管理单文件打包与 CPU 计算库的按需还原。本地成品在 `build/windows-x64/AI4C-Model-Studio.exe` | `tests/verify_windows_exe.py` 验证独立运行、C 导出和桌面性能。`tests/python/test_model_studio_windows_cpu_kernel.py` 验证损坏和并发时的还原行为。[打包与验收](guide.md#windows-exe) |
| 合成测试数据 | `examples/models/` 中的参数头供 C 测试编译，`model/` 中的参数文件供 Python 数值参考读取 | `tools/verify_models.py` 核对两端计算 |

## 测试、实验与交付

- **回归测试**随源码维护。运行测试所产生的检查点、C 导出副本、临时 DLL 和逐帧结果放入本次运行的临时目录，测试结束后清理。`tools/check_repository.py` 可通过 `--output` 显式保留检查报告。
- **构建产物**放在库内或仓库根的 `build/`。需要交付的是当前 EXE 或目标固件；不把中间对象、打包环境或可执行文件加入源码 Git。
- **本地研究**按项目存放。视觉项目见 `vision/`，语音训练与模型见 `speech/`，板级集成见 `integration/`。训练数据在 `datasets/`，环境恢复工具在 `environment_migration/`。
- **实验记录**放在 `results/<实验>/`。保留能核对结论的模型、数据、板测记录和恢复固件。一次性尝试和重复构建在最终结果核对后清理。[工程收尾要求](../AGENTS.md)

<a id="tool-outputs"></a>
### 需要主动保留输出的工具

`tools/prepare_graph.py --output` 指定检查点文件，`tools/convert_model.py --output-dir` 指定 C 部署包目录。用于正式部署时，将其与原始权重、模型定义、输入形状及预处理版本一起管理。

下列研究工具默认在 `ai_baseon_c/build/` 下为每次运行创建目录，可用 `--output-dir` 指定位置。

| 工具 | 默认目录 | 用途 |
|---|---|---|
| `tools/test_platform_matrix.py` | `platform-matrix/run-*/` | 各目标的编译、执行与报告 |
| `tools/verify_cnn_model.py` | `cnn-verification/run-*/` | 核对时域 CNN 的逐层输出 |
| `tools/train_models.py` | `marker-training/run-*/` | 合成 RNN/LSTM 的训练权重和导出包；显式给出 `--refresh-fixtures` 时才更新测试数据 |

## 文档与版本管理

[首页](../README.md)提供安装和转换入口，[使用手册](guide.md)说明模型格式、算子、压缩、量化和 C 接口，[实验报告](benchmark_report.md)保存测量条件、历次对照及局限。历史设计只在对应实验记录中说明。

本地 Git 管理库、工作台、测试、选定的合成示例与公开文档。提交前用 `git diff --cached --stat` 核对清单，确保真实录音、私有权重、工具链、固件和本机快照保存在各自的本地目录。贡献和验收流程见[贡献说明](../CONTRIBUTING.md)。
