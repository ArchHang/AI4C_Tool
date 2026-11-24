# AI4C Tool

[![Portable checks](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml/badge.svg)](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml)

面向资源受限设备的 **C11 神经网络推理库**与 **PyTorch → C 模型转换工作台**。
把 PyTorch 训练的图像 CNN、时序 CNN、RNN 和 LSTM 导出为具有固定输入形状的 C 模型。转换器按 `forward` 中的算子与连接关系生成代码，支持 FP32 和动态混合 INT8。目标设备只需 C 编译器、数学库和调用方提供的工作区，适用于无 MMU 的 MCU。

## 功能与边界

| 组件 | 提供的能力 |
|---|---|
| 通用模型转换 | 在训练环境以模型和样例输入捕获计算图。CLI 与 GUI 均能读取同一个 `.pth` 并导出独立的 `model.c`、`model.h` |
| 图像与时序算子 | 一维与二维卷积、分组和深度卷积、池化、激活、全连接、同形残差相加、多分支张量拼接，以及堆叠或双向 RNN/LSTM。输入、输出和状态使用固定形状 |
| 内存与平台 | 通用算子图复用生命周期不相交的临时缓冲区，生成可移植标量 C。旧模板可按目标启用 Arm DSP、NEON 或 AVX2 |
| 桌面 GUI | 显示各节点的输入来源、张量尺寸、参数、乘加次数和工作区。通用图支持 MaxAbs/MSE 权重量化；旧模板另提供静态校准、剪枝、蒸馏和候选比较。见[压缩后的准确率与存储实测](docs/benchmark_report.md#studio-compression-compatibility) |
| 验证 | 官方预训练视觉网络、手写数字分类和时序回归的 PyTorch/C 数值对照，独立整数参考，异常输入检查，以及多种 CPU 上的 QEMU 回放。见[兼容性实测](docs/benchmark_report.md#compatibility-matrix) |

自定义网络要提供一次原模型的结构和输入形状。只有裸 `state_dict` 时，先在训练工程中恢复权重，用 `save_graph_checkpoint` 生成带计算图的检查点。已保存的语音模型仍可按旧模板直接导入。实际可转换范围、输入布局和不支持时的处理见[算子支持表](docs/guide.md#supported-models)。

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

**Windows x64 桌面版**可直接双击 `AI4C-Model-Studio.exe`。按 **Ctrl+O** 打开模型，在“量化与导出”中选择精度并指定输出目录。本地生成的 EXE 位于 `ai_baseon_c/build/windows-x64/`。[桌面版使用与打包](docs/guide.md#windows-exe)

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

在工作台按 **Ctrl+O** 导入，点击节点查看实际输入来自哪里，再到“量化与导出”选择精度和目标。生成包中的 `README.txt` 列出对应编译命令。部署到 F407 且要求禁用 DSP 时，可在界面选择“STM32F407 · 严格无 DSP”，或传入 `--runtime-target stm32f407-no-dsp`。旧模板的压缩与验证流程见[工作台手册](docs/guide.md#gui)。

![Model Studio 查看旧模板合成 CNN 的逐层结构、乘加数与参数](docs/assets/model-studio.png)

## 开发检查

```sh
python -m pip install -r ai_baseon_c/requirements-dev.txt
python ai_baseon_c/tools/check_repository.py --build-system cmake
```

默认 CMake 检查需要 Ninja。可用 GNU Make 时可选 `--build-system make`，有桌面和 Tk 时增加 `--require-gui`。该命令在独立临时目录中构建，转换一个图像算子图和 CNN、RNN、LSTM 三个旧模板，并运行数值测试。板级计时另见实测报告。

安装了 Vitis 2022.2 时，还可以在 Cortex-M、Cortex-A 和大端 MicroBlaze 模拟机上运行导出的部署包，逐帧核对分类分数。[QEMU 使用方法](docs/guide.md#qemu-validation) · [机型、工具链与验证结果](docs/benchmark_report.md#vitis-qemu)

## 实测报告

**图像分类。** 在 360 张留出的手写数字图上，PyTorch 和生成的 FP32 C 均答对 353 张，动态混合 INT8 C 答对 354 张。将同一二维 CNN 编译给 F407 无 DSP 的 QEMU 模拟设备后，两种精度各自的 3,600 个分数均与主机 C 逐位一致。报告也给出了双层双向 RNN、LSTM 和卷积接循环层的验证结果。[图像与时序模型的转换验证](docs/benchmark_report.md#operator-graph-validation)

同一个全特性 CNN 在 168 MHz NUCLEO-F446RE 上回放 1,769 帧。留用的静态 INT8 配置答对 1,622 帧（91.69%），目标 A 召回 128/139，中位耗时 8.421 ms，模型工作区 3,584 B。重新拟合分类头的候选找回 1 帧 A，整体少判对 8 帧，复测后恢复原配置。两个目标说话人的测试片段各来自一段录音。[同模型实板验证](docs/benchmark_report.md#f446-all-features) · [静态校准前后对照](docs/benchmark_report.md#f446-static-target-a)

公开仓库只包含脱敏的聚合结果和必要图片。真实语音、已训练说话人权重、原始串口记录、
板卡 SDK/RTOS 工程、工具链和本机环境快照不随源码分发；公开聚合结果不能代替完整原始审计。

## 仓库结构与文档

| 要做的事 | 从这里开始 |
|---|---|
| 在已有 C 工程中接入算子或生成的模型 | [运行库入口](ai_baseon_c/README.md) · [C 调用与工作区](docs/guide.md#c-api) |
| 转换自己的模型、选择校准数据或压缩方法 | [使用手册](docs/guide.md) |
| 查找其他模型或平台的测量、限制和复现资料 | [基准报告与实验索引](docs/benchmark_report.md) |
| 修改内核、导出器或工作台，定位应改的文件 | [目录与模块职责](docs/project_layout.md) · [贡献与验证要求](CONTRIBUTING.md) |
| 反馈可复现问题 | [GitHub Issues](https://github.com/ArchHang/AI4C_Tool/issues) |

## 许可与归属

保留现有 C 文件的 BSD 3-Clause 版权和许可声明，见 [LICENSE](LICENSE)。其他新增组件尚未
确认统一的授权范围；请按 [NOTICE](NOTICE.md) 和各文件声明判断，不将已有 C 许可理解为
对整个仓库的自动重新授权。外部依赖遵循各自许可证。
