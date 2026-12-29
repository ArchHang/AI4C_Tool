# AI4C Tool

[English guide](docs/guide.en.md) · [中文使用手册](docs/guide.md) · [算子支持](docs/operators.md) · [开发指南](CONTRIBUTING.md) · [变更记录](CHANGELOG.md)

AI4C Tool 在电脑上将 PyTorch 模型和受支持的 ONNX 模型转换为可移植的 **C99 推理代码**。可在离线环境完成量化、工作区规划和数值检查。设备端无需 Python、PyTorch 或操作系统。

支持图像、时序等固定形状的推理任务，包括卷积、残差、RNN、GRU、LSTM 及其组合。转换取决于计算图中的操作、参数和张量形状，批量大小为 1。模型文件能够打开时，仍需检查它是否包含可导出的计算图。

| 从哪里开始 | 输入 | 得到什么 |
|---|---|---|
| [桌面工作台](docs/guide.md#gui) | 模型文件、可选的样本 | 图结构、逐层开销、压缩比较和部署包 |
| [命令行与自动化](docs/guide.md#ai-agent) | 模型、部署参数和资源预算 | 可重复的规划、导出与主机校验结果 |
| [已有 INT8 的 TFLite 图](docs/guide.md#lite-int8) | 受支持的单文件量化图，可限制工作区字节数 | 源码 CLI 保留原量化参数，按通道分块生成独立 C99 代码 |
| [通用 C99 部署](docs/guide.md#portable-c99) | 需要在多种处理器上复用的模型 | 按模型形状优化的标量内核，可用同一份源码分别编译速度和体积优先的版本 |
| [Arm 实测优化](docs/guide.md#arm-targets) | 自动导出的动态 INT8 图、Arm GCC、用户设备计时 | 根据算子形状尝试局部标量、DSP、NEON、打包与跨层流水线，按[整网测量和资源上限](docs/algorithms.md#layer-trials)选择目标文件 |
| [Arm 联合规划](docs/guide.md#joint-plan) | 可调度的 INT8 图、交叉编译器、RAM 和 Flash 额度 | 经过预算筛选的目标文件、调度理由和可选的测速候选 |
| [无样本合并相邻投影](docs/guide.md#graph-algebra) | 动态 INT8 前馈图和权重 | 比较原图与合并图的参数、工作区和乘加量。需手动开启，结果可能改变 |
| [局部提高 SiLU 精度](docs/guide.md#mixed-activations) | 含空间 SiLU 的动态 INT8 图 | 无需校准即可保护部分小信号。私有连接可向逐通道深度卷积直接传递编码，导出清单列出实际命中位置 |
| [Arm 静态 INT8 部署](docs/guide.md#arm-static) | 固定输入形状和有代表性的校准样本 | 按层选择卷积、激活写回和通道门控，保留 C99 通用实现 |
| [独立 C99 库](ai_baseon_c/README.md) | 已有的 C 或 C++ 工程 | 可直接链接的算子、平台探测和状态接口 |

## 运行第一个示例

从源码运行需要 Python 3.10 或更高版本，CPU 版 PyTorch 即可。先在仓库根目录、独立 Python 环境中执行以下两条命令。离线安装请提前备好依赖。要在电脑上执行生成的 C，请将本机 GCC 加入 PATH。

```sh
python -m pip install -r ai_baseon_c/requirements.txt
python ai_baseon_c/tools/convert_model.py --demo image --output-dir build/first-image
```

选择一个新目录，在 `build/first-image/demo.json` 中检查 `status`。

| 状态 | 已完成的检查 | 下一步 |
|---|---|---|
| `preview` | 已生成示例输入和参考答案，尚未运行 C | 安装主机 GCC，换一个新目录再试 |
| `host_verified` | FP32 和 INT8 的 C 代码均通过四条示例输入的分类和误差检查 | 按 `c99/README.txt` 编译示例，再用真实数据验证自己的模型 |

快速示例把模型保存在 `build/first-image/model.pth`，并附带可核对的答案。手册中的工作区规划和 Arm 编译示例使用另一份未训练模型 `build/examples/image.pth`，请先用[示例模型生成器](docs/guide.md#conversion)创建它。

**使用图形界面**　已安装 Tk 时运行 `python ai_baseon_c/tools/model_studio_gui.py`。Windows 本地候选包可运行 `AI4C-Model-Studio.exe`，功能以包内版本为准。在欢迎页试用示例或按 `Ctrl+O` 打开模型，进入[导入与分析](docs/guide.md#gui)。界面默认中文，可在 [Language](docs/guide.md#language) 切换为英文。

![在 Model Studio 中查看模型、逐层尺寸和资源估算](docs/assets/model-studio.png)

## 换成自己的模型

| 你手上的材料 | 操作 |
|---|---|
| 包含计算图的 `.pth` 或 `.pt`，或已保存的部署项目 | [导入模型](docs/guide.md#gui)或[重开整个项目](docs/guide.md#projects) |
| TorchVision 官方权重、Safetensors、普通 `state_dict` | [检查权重与结构](docs/guide.md#weight-graphs)。已登记的官方原文件可直接打开。自定义权重可提供 JSON 连接、匹配的内置图或可信的 Python 构造函数 |
| 训练好的 `nn.Module` | [保存计算图](docs/guide.md#save-graph)，多输入或字典输出使用[命名端口](docs/guide.md#named-ports) |
| 单文件 FP32 `.onnx` | [检查 opset、形状和算子](docs/operators.md#onnx)，源码版另装 `ai_baseon_c/requirements-onnx.txt` |
| 已有 `model.c` 和 `model.h` | 先读部署包内的 `README.txt` 和 `manifest.json`，再按[编译说明](docs/guide.md#platforms)和 [C 接口](docs/guide.md#c-api)接入工程 |

首次部署可用默认的动态 INT8 和均衡模式，无需校准集。按训练时的顺序准备输入，用独立样本[核对数值与任务指标](docs/guide.md#host-check)。工作区估算只覆盖推理所需的部分内存，最终请核对[链接结果、栈和并发状态](docs/guide.md#deployment-budget)。

## 深入使用与开发

| 任务 | 入口 |
|---|---|
| 选择精度和目标处理器 | [精度选择](docs/guide.md#quantization) · [自动规划](docs/guide.md#auto-plan) · [Arm](docs/guide.md#arm-targets) · [RISC-V](docs/guide.md#riscv) |
| 比较方案、定位误差 | [方案比较](docs/guide.md#compare-plans) · [逐层诊断](docs/guide.md#diagnose) · [连续流](docs/guide.md#streaming) |
| 选择布局、内核和测速方式 | [联合规划](docs/guide.md#joint-plan) · [已有 C 包](docs/guide.md#arm-schedule) · [预测范围](docs/algorithms.md#arm-predictor) |
| 判断哪种优化能解决部署瓶颈 | [研究路线图与收益归属](docs/algorithms.md#research-map) · [查看大图](docs/assets/research-map.svg) · [按模型和板卡对比实测收益](results/optimization-map.html) · [研究优先级](results/README.md#research-priorities) |
| 修改工具或复核性能 | [目录和测试入口](CONTRIBUTING.md#layout) · [算法技术手册](docs/algorithms.md) · [实测报告](results/README.md) |

## 许可与反馈

AI4C Tool © 2026 Bytecoin。部分 C99 运行库文件采用 [BSD 3-Clause](LICENSE)，适用范围见 [NOTICE](NOTICE.md)。用户提供的模型、权重与数据归各自权利人所有。

反馈问题时请附版本、输入形状、复现命令和可公开的最小示例，移除私有权重、数据与本机路径。
