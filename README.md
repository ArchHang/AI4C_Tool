# AI4C Tool

[![Portable checks](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml/badge.svg)](https://github.com/ArchHang/AI4C_Tool/actions/workflows/portable-check.yml)

把 PyTorch 训练的 CNN、RNN、GRU 和 LSTM 转成可在嵌入式设备上运行的 **C11 源码**。模型可以用于图像分类、时序预测、回归或特征提取。转换在电脑上完成，设备端不需要 Python、GPU、操作系统或动态堆。

[使用手册](docs/guide.md) · [PyTorch 算子速查](docs/operators.md) · [C 算子库](ai_baseon_c/README.md) · [实板性能与精度报告](results/README.md) · [工程目录与开发](CONTRIBUTING.md#layout)

## 我的模型能转换吗？

通用转换器读取 `forward` 中的实际运算和连接，要求固定形状、批量为 1。支持残差、拼接、深度卷积、LayerNorm、GroupNorm 和多层双向循环网络。多路输入和字典输出可通过[命名端口](docs/guide.md#named-ports)打包。请按[具体函数和参数限制](docs/operators.md)核对模型。

| 你手上的文件 | 下一步 |
|---|---|
| 已包含 AI4C 计算图或受支持结构声明的 `.pth` / `.pt` | [直接打开并导出](docs/guide.md#gui) |
| 只有 `state_dict` 和训练代码 | [提供原模型构造函数与样例输入](docs/guide.md#custom-checkpoint) |
| Python 中已经有训练好的 `nn.Module` | [在训练环境保存计算图](docs/guide.md#save-graph) |
| 已有 `model.c` 和 `model.h` | [加入 C 工程并调用](docs/guide.md#c-api) |
| 模型含 RNN、GRU、LSTM 或卷积与循环层的组合 | [按内存选择单步或两步投影](docs/guide.md#recurrent-projection)。连续流建议保留逐步动态定标 |
| 已知可用 RAM 和 Flash，希望在电脑上自动规划 | [动态 INT8 Q28 联合规划](docs/guide.md#joint-plan)，无需填写地址。比较工作区布局、重算通道、输入打包和融合方式，支持导入实测周期选型 |
| 使用 Arm GCC 部署到 Cortex-M4 或 M7 | [比较 INT8 Q28 卷积的编译方案](docs/guide.md#arm-schedule)，可比较 DSP 窗口、普通乘加、不同宽度的输入打包和卷积池化融合。先按装载段和栈帧筛选，再按设备实测周期选择 |
| 有代表性的训练输入，希望减小动态 INT8 输出误差 | [使用 GCC 对照生成的 C，优选权重步长](docs/guide.md#weight-matching)。适用于独立样本，无需标签 |
| 有独立验证样本，想确认生成代码的数值 | [导出前编译并验证 C](docs/guide.md#host-check)，可设误差、准确率和类别召回要求 |
| 有多个并发任务、流状态或多块 SRAM | [按实际调用方式规划内存，链接后核对 ELF](docs/guide.md#deployment-budget) |

## 第一次使用

**Windows 桌面版**可直接运行 `AI4C-Model-Studio.exe`。按 `Ctrl+O` 打开模型。若文件只保存了权重，可在首页选择训练代码和权重，补全结构。进入**量化与导出**核对资源和 C 接口，按 `Ctrl+E` 导出。需要对照预测时，展开**导出前验证 C 代码**并选择独立样本。[桌面操作说明](docs/guide.md#gui) · [从源码打包](CONTRIBUTING.md)。源码仓库不附带 EXE。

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

**首次部署建议使用默认的动态 INT8 和自动均衡。** 无需校准集。电脑在导出前比较可用的计算路径和工作区布局，芯片只运行选中的方案。对分数误差敏感时，可以试用 [INT16](docs/guide.md#int16)。加上 `--precision int16` 重新导出后，点积使用 16 位权重和输入、64 位累加。多行全连接在不需要跨层共享编码时只为一行输入预留编码空间。选型时可参考[不同位宽的吞吐与内存开销](results/README.md#width-results)和[量化转换开销、DSP 开关与整网性能](results/README.md#dsp-cost)。新版选择策略的收益与例外见[自动规划实测](results/README.md#auto-quant)。

对 INT8 算子图，编译器会尝试用 [Q28 定点重定标](docs/guide.md#q28) 连接卷积和全连接。遇到需要浮点运算的算子或存不下的查找表，可以只让相关连接传递浮点数，保留后续整数计算。符合条件的卷积与最大池化会合并，每个池化窗口只对选中的值做一次重定标。

- **动态 Q28** 默认保留点积并原地压缩。符合条件的 [Sigmoid、Tanh 和自适应最大池化](docs/guide.md#dynamic-gates) 可以直接把 INT8 结果交给下一层。支持共享分支、残差加法、门控乘法和平均池化。单独导出 INT8 时，可用 `--ram-budget-bytes` 限制工作区。详见[内存预算与部署选择](docs/guide.md#deployment-budget)。
- **静态 Q28** 需要[代表性训练样本](docs/guide.md#static-calibration)。符合条件的层能直接写出 INT8，残差、门控、平均池化和部分非线性激活也能在整数域执行。通用前馈图可选[输出重建](docs/guide.md#output-reconstruction)，在导出时用样本调整 INT8 权重的舍入方向。

**深度可分离卷积** 可用 PyTorch 的分组卷积和 1×1 卷积直接组合。深度卷积默认[逐通道定标](docs/guide.md#depthwise-quantization)，符合条件的连续深度卷积可直接传递 INT8 特征和步长。生成的 C 按编译目标选择可用内核，无需手工修改层连接。

**选择处理器**　默认 `auto` 按目标编译器启用的扩展选择 Arm DSP、NEON、RISC-V 向量或芯来 RV32 DSP 等实现，无匹配扩展时使用通用 C。在 Model Studio 的“部署平台”中指定 [RISC-V 指令集和 ABI](docs/guide.md#riscv)，可随部署包获得对应的交叉编译参数。

**上采样** 可使用 `nn.Upsample` 或 `F.interpolate`，支持一维和二维最近邻、一维线性、二维双线性插值。转换器能在原分辨率提前执行符合条件的 1×1 卷积。RAM 紧张时，还能让卷积从原图直接取数。[查看支持范围](docs/operators.md#resize) · [选择部署策略](docs/guide.md#resize)

**特征处理与分类输出** 可在模型中保留[边界填充](docs/operators.md#padding)、InstanceNorm、[按轴求平均或最大值](docs/operators.md#reduce)以及 [Softmax 和 LogSoftmax](docs/operators.md#activations)。模型若已输出概率，应用端可直接读取对应分数。

输入直接进入单向 RNN、GRU 或 LSTM 的通用图，可查看[流式推理接口](docs/guide.md#streaming)，每次只送入新增时间步。

**按预算自动选择部署方案**　在 Model Studio 的“优化目标”选择“自动均衡（推荐）”并更新资源估算，或用下列命令给一份工作区分配 64 KiB。先读 JSON 中的 `fits_budget`，满足预算后再导出。内存特别紧张时可将两条命令的 `balanced` 都改为 `ram`，允许用额外计算换取更小的工作区。

```sh
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --plan --optimize balanced --ram-budget-bytes 65536
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --output-dir build/image-auto --optimize balanced --ram-budget-bytes 65536
```

按需选择 `balanced`（默认）、`speed`、`ram` 或 `flash`。Flash 预算只约束模型常量，最终程序请核对链接映射。`--optimize manual` 可固定基线做对照。查看 `manifest.json` 的 `optimization` 了解选择依据，速度与精度仍需独立验证。[选择规划目标](docs/guide.md#auto-plan) · [权重步长细化](docs/guide.md#refine) · [静态定点精度](docs/guide.md#adaptive-q28)

## 许可和反馈

现有 C 文件的 BSD 3-Clause 条款见 [LICENSE](LICENSE)。其他组件的授权范围请查看 [NOTICE](NOTICE.md) 和各文件声明。反馈问题请附可公开的最小示例、输入形状和错误信息，提交到 [GitHub Issues](https://github.com/ArchHang/AI4C_Tool/issues)。
