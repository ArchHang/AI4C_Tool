# AI4C Tool

[![Portable checks](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml/badge.svg)](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml)

面向资源受限设备的 **C11 神经网络推理库**与 **PyTorch → C 模型转换工作台**。
把 PyTorch 训练的图像 CNN、时序 CNN、RNN 和 LSTM 导出为具有固定输入形状的 C 模型。转换器按 `forward` 中的算子与连接关系生成代码，支持 FP32 和动态混合 INT8。目标设备只需 C 编译器、数学库和调用方提供的工作区，适用于无 MMU 的 MCU。

## 功能与边界

| 组件 | 提供的能力 |
|---|---|
| 通用模型转换 | 在训练环境以模型和样例输入捕获计算图。CLI 与 GUI 均能读取同一个 `.pth` 并导出独立的 `model.c`、`model.h` |
| 图像与时序算子 | 一维与二维卷积、分组和深度卷积、池化、全连接、绝对值、SiLU、GELU、Softplus、Hardswish 等激活，广播加乘、分支拼接，以及堆叠或双向 RNN/LSTM。输入、输出和状态使用固定形状 |
| 内存与平台 | 通用图按张量生命周期复用工作区，自动优化 1×1 卷积、卷积后处理和重复编码。可移植 C 支持严格无 DSP 导出，自动模式可按编译目标选用 Arm DSP 或 NEON。C 算子库还支持 AVX2 |
| 桌面 GUI | 打开文件后自动识别结构，显示各节点的输入、尺寸、参数、乘加次数和工作区。支持 MaxAbs/MSE 权重量化。内置时序分类器支持剪枝和蒸馏，其中三段 Conv1d 分类器还支持静态校准。[压缩后的准确率与存储实测](docs/benchmark_report.md#studio-compression-compatibility) |
| 验证 | 官方预训练视觉网络、手写数字分类和时序回归的 PyTorch/C 数值对照，独立整数参考，异常输入检查，以及多种 CPU 上的 QEMU 回放。见[兼容性实测](docs/benchmark_report.md#compatibility-matrix) |

含计算图的检查点可直接打开。若文件只保存了 `state_dict`，在首页选择“只有训练权重”，提供原模型构造函数和输入形状即可准备计算图。含深度卷积的网络可比较整张量 INT8、输入逐通道 INT8 与保留 FP32 三种方案。导出前可在工具菜单检查部署预算。[选择量化方案](docs/guide.md#depthwise-quantization) · [支持的算子与文件格式](docs/guide.md#supported-models) · [MobileNetV3 和 QEMU 对照](docs/benchmark_report.md#graph-optimizations)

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

**Windows x64 桌面版**自带 CPU 计算环境，可直接双击 `ai_baseon_c/build/windows-x64/AI4C-Model-Studio.exe`。

1. 在首页点击**打开模型文件**（Ctrl+O）。打开带计算图的模型后，可以直接查看输入形状、各层参数和计算量。只有自定义训练权重时，请选择**从训练权重准备计算图**，提供训练时的模型构造函数。
2. 点击**量化与导出 →**，选择 FP32、INT8 或两者。部署预览会显示目标平台、数值格式和将要生成的文件。
3. 点击**导出 C 模型**，选择保存位置。完成后点击**打开输出文件夹**，即可取得 C 源码、头文件及该模型的编译说明。[桌面版使用与打包](docs/guide.md#windows-exe) · [启动、磁盘占用与首次转换实测](docs/benchmark_report.md#studio-desktop)

![打开二维图像 CNN 后，工作台显示输入形状、参数、工作区和逐层计算量](docs/assets/model-studio.png)

**从源码运行**需要 Python 3.10+、NumPy、PyTorch 2.6+ 和 Tk。CPU 版 PyTorch 即可。建议新建虚拟环境，按[安装说明](docs/guide.md#installation)安装依赖。

以下命令生成一个固定随机种子的 RGB 示例，用命令行导出 FP32 和 INT8 两套实现，也可在工作台中打开同一模型。输入是一张 `3 × 16 × 24` 的图片，输出为四个类别分数。示例使用未训练权重，供检查转换链路。在仓库根目录运行。

```sh
python ai_baseon_c/tools/generate_example_models.py --image-graph --output-dir build/example_models
python ai_baseon_c/tools/convert_model.py build/example_models/image.pth --output-dir build/image_export --precision both
python ai_baseon_c/tools/model_studio_gui.py build/example_models/image.pth
```

Windows 也可双击
`ai_baseon_c/start_model_studio.cmd`。在命令行追加 `--choose-python` 可选择解释器，
追加 `--check-environment` 可验证当前环境的 CPU 推理能力。将自己的已训练模型接入这条链路，见[从训练权重到 MCU](docs/guide.md#custom-checkpoint)。

生成包中的 `README.txt` 列出对应编译命令。部署到 F407 且要求禁用 DSP 时，可在界面选择“STM32F407 · 严格无 DSP”，或传入 `--runtime-target stm32f407-no-dsp`。[工作台、压缩与验证](docs/guide.md#gui)

## 开发检查

```sh
python -m pip install -r ai_baseon_c/requirements-dev.txt
python ai_baseon_c/tools/check_repository.py --build-system cmake
```

默认 CMake 检查需要 Ninja。可用 GNU Make 时可选 `--build-system make`，有桌面和 Tk 时增加 `--require-gui`。该命令在临时目录中生成图像与时序模型，编译导出的 C 并核对数值。

安装了 Vitis 2022.2 时，还可以在 Cortex-M、Cortex-A 和大端 MicroBlaze 模拟机上运行导出的部署包，逐帧核对分类分数。[QEMU 使用方法](docs/guide.md#qemu-validation) · [机型、工具链与验证结果](docs/benchmark_report.md#vitis-qemu)

## 实测报告

**图像分类。** 在 360 张留出的手写数字图上，PyTorch 和生成的 FP32 C 均答对 353 张，动态混合 INT8 C 答对 354 张。将同一二维 CNN 编译给 F407 无 DSP 的 QEMU 模拟设备后，两种精度各自的 3,600 个分数均与主机 C 逐位一致。报告也给出了双层双向 RNN、LSTM 和卷积接循环层的验证结果。[图像与时序模型的转换验证](docs/benchmark_report.md#operator-graph-validation)

**F446 计算图对照。** 在五个能放入片上存储的测试网络上，与 `c8c2229` 相比，字节输入 INT8 耗时下降 **7.65%～42.06%**。两版在相同输入上的 FP32 与 INT8 输出分别相同。[板测条件与逐模型周期](docs/benchmark_report.md#studio-ops)

**F446 说话人测试。** 在 168 MHz NUCLEO-F446RE 上，第 13 节记录的静态 INT8 CNN 单帧中位耗时为 **6.943 ms**，工作区为 **3,584 B**，答对 **1,622/1,769 帧（91.69%）**。同一批输入上，动态 INT8 CNN、两步 INT8 RNN、两步 INT8 LSTM 的中位耗时分别为 8.717、7.267、27.082 ms。七种模式共 49,532 个分数与两个基线固件分别逐位相同。两个目标说话人的测试片段各来自一段录音。[说话人板测与多模型边界验证](docs/benchmark_report.md#f446-retained-features) · [静态校准与目标召回](docs/benchmark_report.md#f446-static-target-a)

公开仓库只包含脱敏的聚合结果和必要图片。真实语音、已训练说话人权重、原始串口记录、
板卡 SDK/RTOS 工程、工具链和本机环境快照不随源码分发；公开聚合结果不能代替完整原始审计。

## 仓库结构与文档

| 要做的事 | 从这里开始 |
|---|---|
| 在已有 C 工程中接入算子或生成的模型 | [运行库入口](ai_baseon_c/README.md) · [C 调用与工作区](docs/guide.md#c-api) |
| 转换自己的模型、选择校准数据或压缩方法 | [使用手册](docs/guide.md) |
| 查找其他模型或平台的测量、限制和复现资料 | [基准报告与实验索引](docs/benchmark_report.md) |
| 判断 MobileNetV3 是否适合目标硬件 | [H743 实板、53 个算子图与整网测速](docs/benchmark_report.md#h743-physical) · [H743 测试步骤](docs/guide.md#h743-ram) · [PC 精度与工作区](docs/benchmark_report.md#graph-optimizations) |
| 修改内核、导出器或工作台，定位应改的文件 | [目录与模块职责](docs/project_layout.md) · [贡献与验证要求](CONTRIBUTING.md) |
| 核对本次算子重构的数值、速度与代码体积 | [同模型逐帧对照与跨平台验证](docs/benchmark_report.md#runtime-style-20261202) |
| 反馈可复现问题 | [GitHub Issues](https://github.com/ArchHang/AI4C_Tool/issues) |

## 许可与归属

保留现有 C 文件的 BSD 3-Clause 版权和许可声明，见 [LICENSE](LICENSE)。其他新增组件尚未
确认统一的授权范围；请按 [NOTICE](NOTICE.md) 和各文件声明判断，不将已有 C 许可理解为
对整个仓库的自动重新授权。外部依赖遵循各自许可证。
