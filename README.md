# AI4C Tool

[![Portable checks](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml/badge.svg)](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml)

把 PyTorch 训练的 CNN、RNN 和 LSTM 转成可在嵌入式设备上运行的 **C11 源码**。模型可以用于图像分类、时序预测、回归或特征提取。转换在电脑上完成，设备端不需要 Python、GPU、操作系统或动态堆。

[使用手册](docs/guide.md) · [PyTorch 算子速查](docs/operators.md) · [C 算子库](ai_baseon_c/README.md) · [工程目录与开发](CONTRIBUTING.md#layout)

## 我的模型能转换吗？

通用转换器读取 `forward` 中的实际运算和连接。模型需要固定形状、批量为 1、一个输入张量和一个输出张量。支持残差、拼接、深度卷积和多层双向循环网络。请按[具体函数和参数限制](docs/operators.md)核对模型。

| 你手上的文件 | 下一步 |
|---|---|
| 已包含 AI4C 计算图或受支持结构声明的 `.pth` / `.pt` | [直接打开并导出](docs/guide.md#gui) |
| 只有 `state_dict` 和训练代码 | [提供原模型构造函数与样例输入](docs/guide.md#custom-checkpoint) |
| Python 中已经有训练好的 `nn.Module` | [在训练环境保存计算图](docs/guide.md#save-graph) |
| 已有 `model.c` 和 `model.h` | [加入 C 工程并调用](docs/guide.md#c-api) |

## 第一次使用

**Windows 桌面版**可直接运行 `AI4C-Model-Studio.exe`。选择**打开模型文件**或**从训练权重准备计算图**，核对输入和输出，再进入**量化与导出**。源码仓库不附带 EXE。

**从源码运行**需要 Python 3.10+。在仓库根目录、已激活的 Python 环境中运行以下命令。GUI 还需要 Tk。

```sh
python -m pip install -r ai_baseon_c/requirements.txt
python ai_baseon_c/tools/model_studio_gui.py
```

![Model Studio 中的图像模型、逐层尺寸、参数量和工作区](docs/assets/model-studio.png)

**命令行示例**生成一个未训练的 RGB 分类器，并导出浮点和量化两套入口。首次运行请选择尚不存在的示例目录。

```sh
python ai_baseon_c/tools/generate_example_models.py --image-graph --output-dir build/examples
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --output-dir build/image --precision both
```

打开 `build/image/README.txt` 查看编译命令。该示例接收 `[1,3,16,24]` 的连续浮点图像，返回 4 个分数。用自己的模型部署时，务必复用训练预处理，并用真实输入[核对输出和内存预算](docs/guide.md#validation)。

通用图会自动规划工作区。默认使用动态 INT8，无需校准集。对分数误差敏感时，可用 `--precision int16` 导出 [16 位权重和输入、64 位累加](docs/guide.md#int16)的模型。

INT8 可选用 [Q28 定点重定标](docs/guide.md#q28) 连接卷积和全连接。符合条件的卷积与最大池化会合并，每个池化窗口只对选中的值做一次重定标。

- **动态 Q28** 默认保留点积结果并原地压缩。单独导出 INT8 时，可用 `--ram-budget-bytes` 限制工作区，让部分层重算以节省 RAM。
- **静态 Q28** 需要[代表性训练样本](docs/guide.md#static-calibration)。符合条件的层能直接写出 INT8，残差、门控、平均池化和部分非线性激活也能在整数域执行。

可在[部署预算](docs/guide.md#deployment-budget)中分别限制参数数组和工作区的大小。

## 许可和反馈

现有 C 文件的 BSD 3-Clause 条款见 [LICENSE](LICENSE)。其他组件的授权范围请查看 [NOTICE](NOTICE.md) 和各文件声明。反馈问题请附可公开的最小示例、输入形状和错误信息，提交到 [GitHub Issues](https://github.com/ArchHang/AI4C_Tool/issues)。
