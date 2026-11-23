# AI4C Tool

[![Portable checks](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml/badge.svg)](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml)

面向资源受限设备的 **C11 神经网络推理库**与 **PyTorch → C 模型转换工作台**。
支持已定义的 CNN、单层 tanh RNN、单层 LSTM，提供 FP32 与混合 INT8 推理。
C 运行时不依赖 MMU、Python、操作系统或动态堆分配；激活与工作区由调用方管理。

## 功能与边界

| 组件 | 提供的能力 |
|---|---|
| C 推理库 | CNN 池化输出双缓冲、RNN/LSTM 滚动隐藏态、可查询大小的固定工作区、FP32/INT8 数值路径 |
| 平台后端 | 按编译目标选择标量 C、Arm DSP、NEON 或 AVX2。需要纯标量部署时可显式选择 portable 或 STM32F407 严格无 DSP 配置 |
| 转换器 | 已支持 schema 的 `.pth` → `model.c/.h` 和自包含运行库。时域 CNN 支持全局平均池化、训练分支和恒等残差折叠、ECA 通道注意力，以及用代表性训练数据校准静态 INT8 激活 |
| 桌面 GUI | 逐层查看张量尺寸、参数和 MAC，生成并验证压缩候选。支持结构化剪枝、训练数据重建、剪枝后蒸馏及线性头 SVD |
| 验证 | 合成模型的 PyTorch/C 对拍、整数参考、边界测试、GUI 控制器测试与可移植构建检查 |

**转换器不是任意 PyTorch 计算图编译器。** 未支持的二维、堆叠、双向或自定义图需要扩展
schema、算子和参考测试。MAC 是理论工作量，不是芯片实测时间；压缩也不保证准确率无损。
支持范围见[使用手册](docs/guide.md#supported-models)。

三段时域 CNN 可同时使用训练并联分支、恒等残差、ECA 和全局平均分类头。此配置已在 NUCLEO-F446RE 上用同一检查点回放 1,769 个真实片段，并与 PC 逐分数对比。[实板验证报告](docs/benchmark_report.md#f446-all-features)

## 快速开始：只使用 C 库

需要 C11 编译器和 CMake 3.21+。从仓库根目录执行：

```sh
cmake -S ai_baseon_c -B build/portable -DCMAKE_BUILD_TYPE=Release -DNN_BACKEND=portable -DNN_BUILD_TESTS=ON
cmake --build build/portable --config Release --parallel
ctest --test-dir build/portable -C Release --output-on-failure
```

C 库本身不需要 PyTorch。上面的 CTest 不等于完整模型准确率验收；它的检查范围和额外
转换验证入口见[验证流程](docs/guide.md#validation)。

## 快速开始：转换器与 GUI

需要 Python 3.10+、NumPy、PyTorch 2.6+；GUI 还需要可用的 Tk。CPU 版 PyTorch 即可，
GPU 不是转换和示例的前提。建议新建虚拟环境，按[安装说明](docs/guide.md#installation)
安装依赖。

生成固定随机种子的**未训练合成模型**，不需要语音数据或下载权重：

```sh
python ai_baseon_c/tools/generate_example_models.py --output-dir build/example_models
python ai_baseon_c/tools/convert_model.py build/example_models/cnn.pth \
  --output-dir build/cnn_export --precision int8 --weight-scaling mse --bundle-runtime
python ai_baseon_c/tools/model_studio_gui.py build/example_models/cnn.pth
```

PowerShell 请把多行命令写为一行，或将续行符改为反引号。Windows 也可双击
`ai_baseon_c/start_model_studio.cmd`。在命令行追加 `--choose-python` 可选择解释器，
追加 `--check-environment` 可验证当前环境的 CPU 推理能力。合成模型只演示转换与正确性，
没有说话人识别准确率承诺。

在工作台按 **Ctrl+O** 导入模型，点击某层可看输入、输出和参数。进入“压缩与验证”比较候选，再到“量化与导出”核对目标、精度和生成文件。部署到 F407 且要求禁用 DSP 时，可在界面选择“STM32F407 · 严格无 DSP”，或在 CLI 传入 `--runtime-target stm32f407-no-dsp`。导出目录内的 `README.txt` 给出整套工程应使用的指令集和软浮点 ABI 参数。

![Model Studio 显示一份合成 CNN 的逐层结构、乘加数与参数](docs/assets/model-studio.png)

## 开发检查

```sh
python -m pip install -r ai_baseon_c/requirements-dev.txt
python ai_baseon_c/tools/check_repository.py --build-system cmake
```

默认 CMake 检查需要 Ninja。可用 GNU Make 时可选 `--build-system make`，有桌面和 Tk 时增加 `--require-gui`。该命令在独立临时目录中构建、转换三种合成模型并运行数值测试。板级计时另见实测报告。

安装了 Vitis 2022.2 时，还可以在 Cortex-M、Cortex-A 和大端 MicroBlaze 模拟机上运行导出的部署包，逐帧核对分类分数。[QEMU 使用方法](docs/guide.md#qemu-validation) · [机型、工具链与验证结果](docs/benchmark_report.md#vitis-qemu)

## 实测报告

在 168 MHz STM32F446 上，第 11 节的静态 CNN 对 1769 帧答对 1599 帧，中位耗时为 8.756655 ms，工作区为 3232 B。第 12 节的动态 INT8 结构对照中，改用全局平均池化后，整机 Flash 节省 6728 B，中位耗时降低 1.11%。两组实验的模型和量化配置不同。逐类召回、误报、参数字节、整机资源以及本轮代码整理前后的对照见[基准报告](docs/benchmark_report.md)。

![同一最终模型的参数和存储](docs/assets/model-resources.png)

公开仓库只包含脱敏的聚合结果和必要图片。真实语音、已训练说话人权重、原始串口记录、
板卡 SDK/RTOS 工程、工具链和本机环境快照不随源码分发；公开聚合结果不能代替完整原始审计。

## 仓库结构与文档

| 要做的事 | 从这里开始 |
|---|---|
| 在已有 C 工程中接入算子或生成的模型 | [运行库入口](ai_baseon_c/README.md) · [C 调用与工作区](docs/guide.md#c-api) |
| 转换自己的模型、选择校准数据或压缩方法 | [使用手册](docs/guide.md) |
| 修改内核、导出器或工作台，定位应改的文件 | [目录与模块职责](docs/project_layout.md) · [贡献与验证要求](CONTRIBUTING.md) |
| 反馈可复现问题 | [GitHub Issues](https://github.com/ArchHang/AI4C_Tool/issues) |

## 许可与归属

保留现有 C 文件的 BSD 3-Clause 版权和许可声明，见 [LICENSE](LICENSE)。其他新增组件尚未
确认统一的授权范围；请按 [NOTICE](NOTICE.md) 和各文件声明判断，不将已有 C 许可理解为
对整个仓库的自动重新授权。外部依赖遵循各自许可证。
