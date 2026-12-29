# AI4C Tool 使用手册

[项目首页](../README.md) · [English user guide](guide.en.md) · [切换界面语言](#language) · [术语对照](algorithms.md#terminology) · [命令行自动化](#ai-agent)

用 AI4C Tool 可以把训练好的 PyTorch 模型或受支持的 ONNX 模型导出为 C 源码、头文件和资源清单。电脑完成模型解析与量化，目标程序只需准备输入、输出和一块可复用的内存。图像、时序和回归模型使用相同的转换流程。

| 你想做什么 | 直接阅读 |
|---|---|
| 确认自己的模型能否导出 | [文件和输入要求](#supported-models) · [逐项查 PyTorch 函数](operators.md) |
| 第一次使用 | [安装或启动](#installation) · [桌面操作](#gui) · [命令行示例](#conversion) |
| 换电脑、比较部署方案或定位误差 | [保存与复现](#projects) · [自动比较](#compare-plans) · [逐层诊断](#diagnose) |
| 让 AI 或脚本自动部署 | [无界面 CLI、MCP 与 Skill](#ai-agent) |
| 把训练结果交给转换器 | [只有权重文件](#custom-checkpoint) · [已有模型实例](#save-graph) |
| 选择精度和内存用量 | [动态与静态量化](#quantization) · [重定标](#q28) · [预算规划](#joint-plan) · [检查最终占用](#deployment-budget) |
| 按模型特点部署 | [深度卷积](#depthwise-quantization) · [上采样](#resize) · [循环投影](#recurrent-projection) · [连续推理](#streaming) |
| 已有样本，想减小误差或缩减模型 | [动态优选](#joint-ptq) · [静态校准](#static-calibration) · [剪枝](#compression) |
| 研究算法与改进实现 | [算法技术手册](algorithms.md) · [开发入口](../CONTRIBUTING.md#layout) |
| 在设备上运行 | [编译部署包](#platforms) · [Keil 与 C99](#keil-c99) · [调用 C 接口](#c-api) · [检查结果与排错](#validation) |
| 为 Arm 选择内核 | [有原始图和资源预算](#joint-plan) · [已有 C 部署包](#arm-schedule) · [判断初选依据](#prediction) |

<a id="supported-models"></a>
## 1. 先确定需要提供什么

**自定义模型优先使用通用计算图。** 转换器跟踪 `forward` 的实际运算和连接。模型名称、层数和训练任务可以不同。先对照[算子速查](operators.md)检查每个模块、函数和张量操作。

| 手上的内容 | 可以直接打开吗 | 如何处理 |
|---|---|---|
| 含 `torch_graph_v1` 计算图的 `.pth` 或 `.pt` | 可以 | 用工作台打开或直接传给 `convert_model.py`。接收方无需训练代码 |
| 已登记的 TorchVision 原始文件 | 可以 | SHA-256 完全匹配时自动加载[内置计算图](#weight-graphs) |
| `.safetensors` 或 PyTorch 格式的 `.pt`、`.pth`、`.ckpt`、`.bin` 权重 | 可以查看张量 | 按[权重建图](#weight-graphs)补 JSON、显式指定内置图，或[指定训练入口](#custom-checkpoint)。扩展名不能证明文件格式 |
| 训练环境中可运行的 `nn.Module` | 先保存计算图 | [调用 Python 接口](#save-graph)。任意完整模型的 pickle 文件不能直接通用导入 |
| 含内置时序分类器结构声明的检查点 | 可以 | 导入时检查尺寸和连接。可使用[专用校准与剪枝](#compression) |
| 单文件浮点 ONNX | 有条件支持 | 先核对 [ONNX 算子与限制](operators.md#onnx)。桌面候选版自带解析器，源码运行另装可选依赖 |
| 已量化的 INT8 TFLite | 源码 CLI，限定子集 | 使用 [已有量化参数导出](#lite-int8)，需要可选解析器 |
| TFLite、TorchScript 或已量化的 QAT 计算图 | 不支持直接导入 | 从原训练工程取回受支持的浮点模型再捕获 |

**输入约定**　批量为 1，形状固定，模型须处于 `eval()` 模式。可直接使用单张量接口，也可将[多路输入和字典输出](#named-ports)打包为一份输入和一份输出。更换分辨率或序列长度时，检查后续层的尺寸并重新捕获。

| 数据 | 形状示例 | 连续存放顺序 |
|---|---|---|
| RGB 图像 | `[1,3,16,24]` | 整个 R 平面，再 G 和 B，每个平面按行存放 |
| 一维卷积特征 | `[1,8,64]` | 每个通道连续存放 64 个位置 |
| RNN / GRU / LSTM | `[1,64,8]` 或 `[64,1,8]` | 每个时间步连续存放 8 个特征，批次轴由 `batch_first` 决定 |

尺寸相同也可能输入错误。例如摄像头的交错 RGB 像素需要先重排，BGR 还要交换通道。裁剪、缩放、均值、标准差和频域特征提取都应与训练时一致。已包含在计算图中的步骤不要重复执行。

### 确认模型输出的含义

导出的浮点数组保留 `forward` 的输出语义。即使 C 接口把参数命名为 `logits`，最后一层是 `Softmax` 时拿到的也是概率，最后一层是 `LogSoftmax` 时拿到的是对数概率。只需要类别时，可以在应用端沿类别轴取最大值的位置。

例如，卷积特征 `[1,C,H,W]` 经过下面的分类头得到 `[1,类别数]` 的概率。训练时的 `self.classifier` 是输入宽度为 `C` 的 `nn.Linear`。

```python
def forward(self, x):
    features = self.encoder(x)
    pooled = features.mean(dim=(-2, -1))
    return self.classifier(pooled).softmax(dim=-1)
```

在 Model Studio 中，空间平均可能显示为自适应平均池化和形状调整。它可以与量化投影连接。最后的 Softmax 仍按 FP32 计算。分割模型通常需要为每个像素分别计算概率，若类别在轴 1，请保留空间维并使用 `dim=1`。详见[按轴统计](operators.md#reduce)和[激活与概率](operators.md#activations)。

<a id="installation"></a>
## 2. 安装或启动

<a id="offline-demo"></a>
### 先用有答案的示例确认环境

使用本地候选包时先读同目录的 `START_HERE.html`。可用 `Get-FileHash -Algorithm SHA256 .\AI4C-Model-Studio.exe` 与 `SHA256SUMS.txt` 比对。校验和能发现传输损坏，不能验证发行者身份。源码方式请先按本节准备依赖，离线机器可提前备好相同操作系统、架构和 Python 版本的 wheel 包。

欢迎页点 **图像分类** 或 **传感器趋势**，读完输入说明后选择一个保存位置。无需下载权重。也可在源码目录生成示例。

```sh
python ai_baseon_c/tools/convert_model.py --demo image --output-dir build/first-image
python ai_baseon_c/tools/convert_model.py --demo sensor --output-dir build/first-sensor
```

两个模型都用四个非零位置做匹配，匹配一个位置加 0.25 分。图像用 4×4 灰度像素除以 255，首张图只有第二行点亮，横条与竖条分数为 1 和 0.25。传感器按时间从早到晚输入 8 个百分数，除以 100，前四次为 0，后四次为 1，上升与下降分数为 1 和 0。示例用于验证接线和数值，不能代表实际任务的泛化效果。

1. 打开 `demo.json` 核对首条输入和四条答案。状态为 `preview` 表示还没运行 C。把本机原生 GCC 的 bin 目录加入 PATH，重启后在新目录再试。只安装面向 MCU 的交叉编译器不能执行主机验证。
2. `host_verified` 表示 FP32 与 INT8 均在本机执行，两个入口对四条样本的分类全部正确，最大绝对误差各自不超过 0.01。可在 `c99` 目录按 `README.txt` 编译，运行 `example.c` 单独复核第一条样本。
3. 打开生成的 `model.pth`。在 **导出前验证 C 代码** 中选 `wrong_order.npz`，最低准确率填 `0.9`，观察导出被拦截及错例编号。该文件交换图像高宽或反转时间，原标签保持不变。换回 `samples.npz` 再试。不要对已归一化的样本再除一次。

<a id="windows-exe"></a>
### 使用 Windows x64 桌面版

双击 `AI4C-Model-Studio.exe` 即可。程序自带 CPU 计算环境，首次读取模型时会加载计算库，请给系统临时目录留出空间。若训练模型需要额外的 Python 包，可从 EXE 所在目录运行 `.\AI4C-Model-Studio.exe --choose-python`，选择训练环境的 `python.exe`。

### 从源码运行

在仓库根目录使用 Python 3.10 及以上版本，建议先激活独立环境。依赖包括 NumPy 和 PyTorch 2.6 及以上版本，CPU 版即可。图形界面还需要 Tk。

```sh
python -m pip install -r ai_baseon_c/requirements.txt
python ai_baseon_c/tools/model_studio_gui.py
```

Windows 也可运行 `ai_baseon_c/start_model_studio.cmd`。遇到环境问题时，给启动命令加 `--check-environment` 查看解释器和依赖，或加 `--choose-python` 切换环境。无图形桌面可直接使用[命令行](#conversion)。

已经拿到 C 部署包的用户可以直接跳到[编译](#platforms)。只需要底层算子时，见 [C 运行库接入说明](../ai_baseon_c/README.md)。

<a id="gui"></a>
## 3. 用 Model Studio 导出

<a id="language"></a>
### 切换界面语言

首次启动默认中文。在菜单栏点 **语言 / Language → English** 切换到英文，点 **Language → 中文** 切回中文。选择会保存到当前用户的本机设置。切换时保留模型、量化选项和已完成的验证结果。请先关闭子窗口，等待正在运行的任务结束。

如需临时指定启动语言，可运行 `AI4C-Model-Studio.exe --language en` 或 `python ai_baseon_c/tools/model_studio_gui.py --language zh`。启动参数只对本次有效。切换语言时会保留文件名、张量名、编译器原始诊断和已有日志。两种界面共用相同的 C 接口和清单字段。

### 从打开模型到导出

把鼠标停在设置旁的圆圈感叹号上，或用 `Tab` 移到图标后按空格或回车。按 `Esc` 可关闭提示。量化、剪枝和内存等下拉选项会按当前选择说明收益和代价。例如，选 **RAM 占用优先** 可能节省暂存空间，同时增加重复计算。改动后点 **更新资源估算**，再用同一批独立样本比较输出。

![用工作台查看示例图像模型的输入输出、各层乘加量和内存估算](assets/model-studio.png)

图中打开的是[命令行示例](#conversion)生成的图像模型。它有 340 个参数，单独导出 INT8 时参数存储量为 480 B，推理工作区下限为 15 KiB。这三项分别表示模型规模、常量存储和推理时的临时内存。

1. **打开模型。** 按 `Ctrl+O` 选择 `.pth` 或 `.pt`。如果出现[权重概览](#inventory)，可以先查看统计，再用[导入向导](#custom-checkpoint)补充结构。已有计算图的文件会直接显示模型结构。
2. **核对输入和输出。** 在**导入与分析**中检查形状、输出节点和分支。按 `Ctrl+F` 搜索层名或算子。**逐层分析**和**张量参数**可查看明细，大表按需分批显示。MAC 是乘加次数。转置或激活的 MAC 即使为零，执行也需要时间。
3. **选择部署设置。** 在**量化与导出**中选择平台、精度和优化目标。通常可保留自动选择和动态 INT8。要对照量化误差，选 **INT8 + FP32 · 同时导出**。预览中会列出输入类型、函数名和输出文件。
4. **核对资源。** 看到“待更新”时，点击**更新资源估算**。参数存储量只算模型常量，工作区下限不含应用栈和固件的其他内存。用**检查部署预算**设置容量和预留量，选择**应用到导出**可阻止超限导出。详见[设置预算](#deployment-budget)。
5. **导出。** 点击**导出 C 模型**或按 `Ctrl+E`，选择父目录。软件会创建独立子目录。点击**打开输出文件夹**，按 `README.txt` 中的命令编译。用实际输入复核预处理和预测。

**需要调整默认值时**，展开对应的小节即可。界面只显示当前模型和精度能使用的选项。

| 目的 | 在“量化与导出”中打开 |
|---|---|
| 修改权重步长、深度卷积或静态校准 | **量化与校准**。没有合适的校准数据时保留动态方式 |
| 控制卷积缓存或循环层投影 | **内存与算子设置**。先检查 RAM，再比较目标芯片上的时间 |
| 使用字节输入或同时集成多个模型 | **输入预处理与 C 接口**。核对输入步长、零点和 C 符号前缀 |
| 在发布文件前运行 C 并查看误差 | **导出前验证 C 代码**。勾选本机 GCC 验证，选择独立样本 |

**本机验证需要 PATH 中有可运行的本机 GCC。** 连续流请使用[带序列边界的 NPZ](#stream-data)。独立样本可选 `.npy`、含 `inputs` 的 `.npz` 或受支持的 `manifest.csv`。要计算准确率，在 `.npz` 中加入 `labels`。要对比训练模型的分数，加入形状为 `[样本数, 输出元素数]` 的 FP32 数组 `reference`。验证使用文件中的全部样本，校准和验证请用两份独立数据。编译、输入检查或运行失败时不会发布本次部署包。执行成功后查看 `manifest.json` 的 `host_check`，根据业务要求判断误差是否可接受。

<a id="inventory"></a>
### 只看到权重，能确认什么

**权重概览**显示张量数、元素总数、张量数据占用和数据类型数。双击分组查看组内张量，按 `Ctrl+F` 查找张量名，点**显示全部**取消筛选。选中一行可查看形状、取值范围及前 32 个值。**保存权重清单**可导出 JSON，或导出每个张量一行的 CSV。

- 名称 `encoder.0.weight` 和 `encoder.1.bias` 都归入 `encoder`。名称分组只用于整理清单，不能由此推断层的执行顺序。
- 张量数据占用等于每个张量的元素数乘以单个元素的字节数，再求和。共享存储的条目分别计数。文件封装、导出常量和推理工作区各有自己的计算方式。
- `running_mean`、`running_var` 和 `num_batches_tracked` 常用来保存运行统计。界面按名称提示这些条目。权重文件也可能含冻结参数、共享权重和其他缓冲区，所以不能把元素数直接当作可训练参数量。没有可靠的计算图时，乘加次数和工作区保持未估算。

打开**兼容性报告**查看各项检查的依据和下一步。需要与同事核对时，点**保存 JSON**，选择一个未使用的文件名。分享前请检查原始诊断中有无本机路径或项目名称。

| 状态 | 含义与操作 |
|---|---|
| 通过 | 该项已完成。导入阶段的通过范围不含 C 数值验证和设备测速 |
| 待补充 | 已读到张量。按提示提供输入尺寸或原模型代码 |
| 待确认 | 参数布局匹配到已知结构。核对训练时的激活、连接和输入尺寸 |
| 未通过 | 查看首个失败阶段、节点或源码位置。匹配权重时会分类列出数量，每类最多显示 5 个例子 |
| 未检查 | 本次还没有运行此项。前一步失败时，后续检查不会被计为通过 |

<a id="projects"></a>
### 保存和重新打开一个部署项目

1. 导入模型，选定要交付的候选、精度、目标内核、输入编码和内存预算。需要换电脑后再次检查结果时，勾选「导出前验证 C 代码」，选一份独立数据并填写验收门槛。
2. 选择 **文件 → 另存为部署项目**，指定父目录。程序创建新子目录，保存 `project.ai4c`、当前模型快照 `model.pth` 和所选数据。原来是 ONNX 也保存为已转换的计算图。保存的是当前候选，不包含训练代码、优化历史、工具本体或已经通过的结论。
3. 复制**整个目录**到另一台已安装相同工具版本的电脑。在 **文件 → 打开部署项目** 中选择 `project.ai4c`。检查输入顺序、预算和目标配置，重新导出。原数据有变化时请从可信的原文件另存一个项目。

项目只接受自包含的 `.npy` 和 `.npz` 样本。确认保存后，所选文件会被完整复制，包括其中未使用的字段。分享前检查敏感内容。配置、模型、数据分别核对 SHA-256。摘要能发现意外更改，无法证明发送方可信。请只接收可信来源的项目。项目记录 Python、PyTorch、NumPy 版本，未封装编译器、硬件或依赖，跨平台时仍需重新验收。需要复现命令行专用设置时使用下面的 `--project`，不追加覆盖参数。

以下命令均在仓库根目录运行，每次指定新的输出目录。使用 Windows 候选版也可把 `python ai_baseon_c/tools/convert_model.py` 换为 `.\AI4C-Model-Studio.exe --convert`。成功后检查生成的文件。

```sh
python ai_baseon_c/tools/convert_model.py --demo image --output-dir demo
python ai_baseon_c/tools/convert_model.py --save-project demo/model.pth --io-contract demo/io.json --runtime-target portable --verify-data demo/samples.npz --verify-max-abs 0.01 --verify-min-accuracy 1 --output-dir image_project
python ai_baseon_c/tools/convert_model.py --project image_project/project.ai4c --output-dir image_c
```

<a id="compare-plans"></a>
### 同一模型选哪种部署精度

选择 **工具 → 比较部署方案**。没有开启 C 验证时，选择“否”可直接查看资源估计。想检查数值或主机耗时，选“是”并提供独立样本。勾选了导出前验证时会沿用所选数据和门槛。比较使用各精度的默认执行策略，保留目标、优化目标、输入编码和预算。自定义缓存、通道策略、定点位数、循环投影与校准搜索不参与这组基准比较。精确复现一套自定义配置请用部署项目。

| 手上的数据 | 可以回答什么 |
|---|---|
| 无 | 比较 FP32、动态 INT8、INT16 的参数字节、已知 RAM 和预算缺口。缺少验证数据时不编译 C |
| `inputs` | 需要本机 GCC。运行 C 并与 FP32 C 比较量化误差，可测单次调用的主机耗时 |
| 再加 `reference` | 用原模型的浮点输出核对转换结果，能发现 FP32 C 和量化 C 共有的偏差 |
| 再加 `labels` 或 `task_targets` | 分别计算分类准确率或回归 RMSE。分类标签和回归目标二选一 |
| 另有校准输入 | 加入静态 INT8 MinMax。请选与验证集独立、分布有代表性的样本。没有训练集时也可以另行采集 |

```sh
python ai_baseon_c/tools/convert_model.py --compare demo/model.pth --output-dir sizes
python ai_baseon_c/tools/convert_model.py --compare demo/model.pth --verify-data demo/samples.npz --verify-min-accuracy 1 --output-dir checked
```

每份 `report.json` 列出所有候选的状态与失败原因。★ 对应 `frontier.candidates`。例如一个方案更快，但多用了 RAM，两个都可能带星。只有另一方案在所有可比指标上都不差且至少一项更优时，才排除前者。无数据仅按已知 RAM 和参数比较。有数据时仅比较已通过所设门槛的实测候选，加入各方共同具备的指标。无合格候选时名单为空。**参数字节不等于固件 Flash，主机耗时不能代表 MCU 速度。**

<a id="diagnose"></a>
### 逐层定位数值偏差与耗时

选好量化方案并打开 **工具 → 逐层误差与耗时**，或执行下面的命令。使用独立帧和常规量化。连续状态回放、校准搜索及设备性能记录请用正式导出流程。

```sh
python ai_baseon_c/tools/convert_model.py --diagnose demo/model.pth --precision int8 --verify-data demo/samples.npz --output-dir trace
```

先看整网 `output_error`，再按执行顺序查看首次可观测差异与误差明显放大的段。`worst_sample` 和 `element` 从 0 开始，分别表示样本编号和该段输出展平后的位置。误差以相同输入的 FP32 C 为基准，包含前序层传来的误差。单个峰值不等于根因。回到原模型检查相应样本，并用独立验收数据确认改动收益。

诊断最多取前 64 帧，单份中间轨迹上限 32 MiB，超限时减少帧数后重试。融合层按执行段展示。没有可读边界时误差留空，固定结构模型可能只有整网结果。整网在未插桩的 C 函数上计时，预热后取七轮每帧平均时间的中位数。分段计时有探针开销，不宜相加。诊断不会应用验收门槛，最终仍须检查正式导出包的 `manifest.json`。

<a id="custom-checkpoint"></a>
## 4. 把自己的模型交给转换器

<a id="weight-graphs"></a>
### 无训练代码时怎样恢复结构

1. 直接打开文件。与登记的官方原文件**完整 SHA-256** 一致时，工具自动取得图结构，输入为 `[1,3,224,224]` 的 FP32 RGB 张量。改文件名不影响识别。工具离线工作，不会自动下载权重或执行同名 Python 文件。
2. 自行微调、重新保存或改用 Safetensors 后，文件摘要会变。若确认模型构造和训练时完全一致，在**补充模型结构 → 模型入口**选择对应的 `@vision:...`，或使用下面的命令。权重形状相同仍可能有不同的池化步长、分支和激活。若改过分类头、输入尺寸或前向逻辑，应使用实际结构。
3. 核对权重版本对应的缩放、裁剪、归一化和类别顺序。先验收 FP32，再用独立样本比较量化后的分数与任务指标。有门控和深度卷积的网络尤其需要检查。若 INT8 超出误差预算，可复测 INT16 和 FP32，并核对参数占用。

| TorchVision 权重版本 | 内置图名称 |
|---|---|
| `IMAGENET1K_V1` | `squeezenet1_0`、`squeezenet1_1`、`mobilenet_v3_small`、`resnet18`、`shufflenet_v2_x0_5`、`shufflenet_v2_x1_0`、`efficientnet_b0`、`mnasnet0_5` |
| `IMAGENET1K_V2` | `mobilenet_v2`、`mobilenet_v3_large`、`resnet50`、`regnet_x_400mf`、`efficientnet_b1` |

注意 `efficientnet_b1-c27df63c.pth` 的尺寸。内置部署图统一使用 224×224。TorchVision 的 B1 V2 验证预处理将短边缩放至 255 后裁剪到 240×240。若需复现官方预处理，请用 `save_graph_checkpoint` 和形状为 `[1,3,240,240]` 的样例重新捕获。两种输入下的分数与计算量需要分开比较。

查阅 [TorchVision 权重与预处理](https://docs.pytorch.org/vision/stable/models.html) 和[本地完整摘要与算子连接](../ai_baseon_c/tools/model_converter/vision_recipes.json)。内置图只有结构和参数绑定，不含训练权重。以下命令适用于同结构的自有权重。

```powershell
python ai_baseon_c/tools/prepare_graph.py weights.safetensors --vision-model mobilenet_v3_small --output graph.pth
python ai_baseon_c/tools/convert_model.py graph.pth --precision fp32 --runtime-target portable --output-dir deploy
```

**手工连接算子。** 例如文件里有 `head.weight`（形状 `[2,3]`）和 `head.bias`（`[2]`），实际执行三输入、两输出的全连接后接 ReLU。将下列内容存为 `head.json`。向导中选择该文件，或执行 `python ai_baseon_c/tools/prepare_graph.py head.safetensors --graph-json head.json --output head_graph.pth`。

```json
{
  "input_shape": [1, 3],
  "nodes": [
    {"op": "linear", "inputs": [-1], "params": {"weight": "head.weight", "bias": "head.bias"}},
    {"op": "relu", "inputs": [0]}
  ],
  "output": 1
}
```

`-1` 表示模型输入，节点从 0 编号，只能引用已出现的节点。最后一个节点为输出。参数键与原始文件严格对应。可以填写唯一的 `name` 和算子所需的 `attrs`。仅接受固定形状、可达的静态图，最多 8192 个节点，JSON 最大 4 MiB。缺权重、形状不符、未使用的参数或重复字段均拒绝。工具可以检查连接和尺寸，手动提供的前向语义仍需和原模型核对。

### 用可信训练代码恢复结构

权重文件可以直接保存张量字典，也可把它放在 `state_dict`、`model_state_dict`、`model`、`net` 或 `weights` 字段中。若同一文件有多套候选权重，先从训练环境中明确选出一套。PyTorch 文件使用 `weights_only=True` 读取，Safetensors 使用独立读取器。按构造函数加载时，优先匹配原始键名。若所有键都有相同的 `module.` 或 `_orig_mod.` 前缀，会逐层尝试去除，最多四层。最终的键名、形状和数据类型必须与模型一致。

假设训练工程 `training/` 中有 `network.py`，其中的 `build_model()` 无需参数即可构造与训练时相同的模型。若原构造函数需要参数，在训练工程里编写一个无参函数，填入训练时的类别数、通道数和其他配置，返回 `nn.Module`。

点击**权重概览 → 补充模型结构**，或打开**工具 → 从训练权重准备计算图**。点击**选择 .py 或 .json…** 后，向导仅读取所选文件的源码并列出候选入口。有多个候选时，请选择训练时创建完整模型的入口。自动扫描支持 2 MiB 以内的 UTF-8 源文件，其他情况可手动填写入口。

要先检查代码，请点击**源码检查**，可直接保存 JSON 报告。此时不会执行训练代码。提示覆盖整份文件，可能包含未执行的分支。没有出现提示也无法保证所有算子都能转换。

| 字段 | 填写示例 | 注意事项 |
|---|---|---|
| 模型权重 | `training/weights.pth` | 使用与原模型配置匹配的一套权重 |
| 导入根目录 | `training` | 选中 `network.py` 后自动填写。若使用包，填写能导入最外层包的目录。模块已安装时可留空 |
| 模型入口 | `network:build_model` | 模块名后填写可无参调用的类名或函数名，省略 `.py` 和括号 |
| 输入形状或输入样例 | `1 3 16 24` 或 `sample.npy` | 填形状会生成全零输入。真实样例须为预处理后的单个有限 FP32 张量。包含批次维，批量为 1。三维序列允许批次在第二维 |
| 新图文件 | `build/network_graph.pth` | 选择已有目录和新文件名，避免覆盖已有文件 |

**点击“信任并运行检查”会执行所选模块及其依赖。** 独立进程没有安全隔离，请只使用可信代码。向导检查样例、读取权重、创建模型、严格匹配张量并跟踪前向计算。捕获后会用所给样例核对 PyTorch 原模型与 FX 图的输出。通过导入检查后才会保存并打开新图。失败时可从报告返回向导修改设置。一条全零样例无法检验真实数据上的精度，请另用独立样本验证导出的 C。

**如何读前向检查结果**

| 报告标记 | 含义和下一步 |
|---|---|
| 已确认阻塞 | 从第一个失败阶段开始处理。若给出文件和行号，先看该处的调用及返回值用途。例如 [`max` 和 `min`](operators.md#reduce) 可以只取数值，使用索引则无法导出 |
| 待确认 | 跟踪提前中断、调试器占用跟踪接口或缺少足够的行记录。修复阻塞后再检查 |
| 说明 | 本次触及的源码行或模块声明。仅在文件中声明某个层，不代表前向图调用了它 |
| 本次前向未执行 | 本次固定输入跟踪没有经过该行。更换模型入口或尺寸后需重新检查 |

路径提示只覆盖可读取的入口文件，按行记录，最多列出 20 条静态提示。同一行包含多个表达式时，不能据此判断每个表达式是否执行。无源码时仍可查看分阶段检查。JSON 中的 `checks` 记录检查阶段，`path_checks` 中的 `blocked`、`potential`、`info`、`inactive` 分别对应上表四项。只有前向检查执行且入口源码可分析时才有该列表。

如果模型用 `if x.dim() == 4` 区分图像和序列，转换器会按[固定输入形状](operators.md#shapes)选择路径。改变图像分辨率或序列长度后需要重新生成 C 文件。依赖传感器读数、预测分数等实时数值的 Python 分支无法用这一方式处理。

命令行可完成同一操作。要使用真实样例，把 `--input-shape 1 3 16 24` 换为 `--example-input sample.npy`。可选的 `--compatibility-report` 输出本次准备计算图的分阶段结果，请指定已有目录下的新 JSON 文件。失败时先查看报告，成功后再运行转换命令。

```sh
python ai_baseon_c/tools/prepare_graph.py training/weights.pth --project-dir training --factory network:build_model --input-shape 1 3 16 24 --output build/network_graph.pth --compatibility-report build/checks.json
python ai_baseon_c/tools/convert_model.py build/network_graph.pth --output-dir build/network --precision both
```

<a id="save-graph"></a>
### 训练程序已经持有模型

将下面的代码放在载入选定权重之后。`model` 是训练好的模型，`sample` 是准备部署的单个输入，含批次维。示例假设工作目录是仓库根目录。

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path("ai_baseon_c/tools").resolve()))
from model_converter import convert_checkpoint, save_graph_checkpoint

model = model.float().eval()
graph = save_graph_checkpoint(model, sample.float(), "build/network_graph.pth")
info = convert_checkpoint(graph, "build/network", precision="both")
print(info["dimensions"]["input_shape"], info["dimensions"]["output_shape"])
```

工具会在模型副本上比较原始前向和跟踪前向的形状及数值。成功后可把 `network_graph.pth` 交给另一台电脑。该检查只覆盖提供的样例，正式部署前还应[验证实际输入](#validation)。

<a id="named-ports"></a>
### 模型有多个输入或返回字典

在训练环境调用 `save_named_graph_checkpoint`。假设模型的签名为 `forward(self, hour, minute)`，返回 `{"score": score, "aux": aux}`。每个张量均为 FP32，首维是大小为 1 的批量轴。下面的输入名须与模型的关键字参数一致。

```python
from model_converter import save_named_graph_checkpoint, convert_checkpoint

samples = {"hour": x_hour.float(), "minute": x_min.float()}
path = save_named_graph_checkpoint(model.float().eval(), samples, "build/dual.pth")
info = convert_checkpoint(path, "build/dual", precision="fp32")
print(info["ports"])
```

输入和输出按各自字典的插入顺序排列。名称使用字母、数字和下划线，首字符不能是数字，最长 48 字符，同一方向不区分大小写后必须唯一。仅支持固定的一级张量字典。需要输入多路、只输出一个张量时，可用包装模块返回 `{"score": score}`。

在 C 中，将每路数据按原顺序展平，复制至 `input + AI_MODEL_INPUT_HOUR_OFFSET` 等位置。数量见相应的 `_ELEMENTS` 宏。调用原推理函数成功后，从 `output + AI_MODEL_OUTPUT_SCORE_OFFSET` 读取该路结果。偏移量以元素计，单位与模型预处理约定相同。使用自定义前缀时宏名随之改变。校准和验证文件也要按这个顺序排列为 `[N, 总元素数]`。

所有端口共用字节入口的一个步长和零点。各路数据单位或量程差别较大时，优先使用浮点输入的 `_run_quantized`。该接口需要切片、拼接和对应的工作区。不要跨多个输出头做一次全局分类。

<a id="conversion"></a>
## 5. 从命令行生成第一个 C 模型

下面的命令不需要训练数据。生成器会创建未训练的 `image.pth`、`cnn.pth`、`rnn.pth` 和 `lstm.pth`。请为 `build/examples` 选择尚不存在的目录。

```sh
python ai_baseon_c/tools/generate_example_models.py --image-graph --output-dir build/examples
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --output-dir build/image --precision both
gcc -std=c99 -O2 -ffp-contract=off -fno-fast-math build/image/model.c build/image/example.c -lm -o build/image_example
```

Linux 或 macOS 运行 `./build/image_example`，Windows 运行 `.\build\image_example.exe`。程序用全零输入打印四个浮点分数，供确认编译与调用流程。示例权重没有实际分类能力。

| 常用参数 | 用途 |
|---|---|
| `--plan` | [只读检查](#plan)并输出一份 JSON，与 `--output-dir` 二选一 |
| `--output-dir` | 指定部署包目录。不同模型和候选精度建议各用独立目录 |
| `--precision fp32` / `int8` / `int16` / `both` | 浮点、8 位量化、16 位量化或 FP32 和 INT8 双版本。命令行默认为 `int8`，纯浮点算子图要显式选 `fp32` |
| `--optimize balanced` / `speed` / `ram` / `flash` / `manual` | 选择[规划目标](#auto-plan)，默认 `balanced`。`manual` 用于固定方案做对照 |
| `--weight-scaling maxabs` / `dc` / `mse` / `refine` | 为每行权重选择步长，默认 `maxabs`。[比较各方法](#refine) |
| `--calibration-method dynamic_fit` | 提供 `--calibration-data` 后[自动优选动态 INT8](#joint-ptq)。可用 `--profile-candidates` 和 `--device-profile` [按实测数据选型](#device-profile) |
| `--calibration-method joint` | 显式允许在前馈图上比较静态范围，最终激活方式见导出清单 |
| `--integer-rescale` / `--normalize-multiplier` | 要求通用图存在可用的整数连接。后者还会为动态投影逐通道选 K，或为静态投影离线选择[系数小数位](#adaptive-q28) |
| `--fraction-bits BITS` | 手动指定前馈重定标的小数位数，范围 16 至 48。与 `--normalize-multiplier` 互斥。省略两项时根据实际权重选位 |
| `--recurrent-block` / `--recurrent-policy` | 调整 [INT8 循环层的输入投影与反馈定标](#recurrent-projection)。默认自动选择步数，反馈逐时间步动态量化 |
| `--prefix sensor_a` | 更改默认 C 符号前缀 `ai_model`。同一程序链接多个模型时使用不同前缀，并分目录管理同名文件 |
| `--runtime-target` | 选择[目标实现](#platforms)，默认 `auto` |
| `--bundle-runtime` | 为内置时序分类器附带所需的 C 算子源码。通用图已包含所需实现 |

更多选项见 `python ai_baseon_c/tools/convert_model.py --help`。命令行允许更新已有部署包，手工修改的运行库文件可能与清单冲突。将应用代码放在导出目录之外。

<a id="plan"></a>
### 批量转换前先检查模型

脚本或 AI 助手可以先读取模型、检查算子连接并计算内存布局。下面试算图像模型的动态 INT8 部署方案，给一份工作区留 64 KiB。命令会把结果写到标准输出，不会创建部署目录。

```sh
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --plan --precision int8 --ram-budget-bytes 65536
```

Windows 单文件版也支持 `.\AI4C-Model-Studio.exe --convert`。如果终端没有显示窗口程序的输出，请使用上面的 Python 命令。自动化程序应先检查退出码，再按 UTF-8 解析标准输出中的 JSON，确认 `format` 为 `ai4c_plan_v1`。使用 [AI 助手接口](#ai-agent)时按该接口的返回字段处理。

| 退出码 | 含义 | 下一步 |
|---|---|---|
| `0` | `ok=true`，满足已指定的预算 | 把 `--plan` 换成 `--output-dir build/image-int8`，其余选项保持一致 |
| `3` | 模型可以规划，`fits_budget=false` | 模型预算查看 `budget`，设备总量查看 `resources`，按各自的 `ram_shortfall_bytes` 和 `flash_shortfall_bytes` 调整方案后重新检查 |
| `2` | 模型读取、选项或图校验失败，`ok=false` | 读 `error`。例如先补齐输入尺寸，或更换该图支持的精度 |

在可规划的结果中，`budget.parameter_bytes` 是常量数组字节数，`budget.workspace_bytes_aligned` 是含预计对齐填充的一份工作区。实际使用多份或流式上下文时，查看 `budget.ram_required_bytes`。代码、栈和输入输出需[另计](#deployment-budget)。通用图的 `nodes` 按执行依赖排列，`inputs` 中的 `-1` 代表模型输入，其他数字是从 0 开始的节点索引。融合见 `graph_optimizations`，定点路径和上采样策略可分别查看 `memory.q28`、`memory.resize`。

**检查的边界。** 规划会读取权重文件，跳过校准、生成 C 和推理。选择 `--activation-policy static` 可以先估算用量，看到 `calibration_required=true` 后在正式导出时提供校准数据。若 `inferred_from_weights=true`，还需核对训练程序的 `forward`。导出后比较清单和规划中的 `checkpoint_sha256`，再用同一批输入[验证数值](#validation)。

<a id="lite-int8"></a>
### 已有 INT8 的 TFLite 图怎样导出

如果拿到的是已经量化好的 `.tflite`，使用源码命令行的 `--lite-int8`。它沿用文件内的权重、步长和零点，无需训练数据或再次校准。只使用这个入口时，安装下面的依赖即可，无需 PyTorch。该入口与 PyTorch 的动态量化分开，桌面打开对话框和 MCP 暂未接入。从仓库根目录运行，先检查计划，再导出到不存在的新目录。

```shell
python -m pip install -r ai_baseon_c/requirements-lite.txt
python ai_baseon_c/tools/convert_model.py --lite-int8 network.tflite --plan --workspace-bytes 43008
python ai_baseon_c/tools/convert_model.py --lite-int8 network.tflite deploy_int8 --workspace-bytes 43008
```

预算以字节计，示例为 42 KiB，只含中间激活和算子暂存。栈、输入、输出和其他任务须单独留出。省略预算时，工具会按形状分组。降低预算可能需要多次读取输入，建议比较几档预算下的整网速度。`--full-planes` 可保留所有中间通道用于对照。规划失败时查看标准错误和退出码，不会生成残缺包。规划器采用启发式搜索，报出的需求量不代表数学最小值。

**进一步减小参数区**　可在规划和导出命令中同时加 `--compact-zero-channels`。当“卷积 → 深度卷积 → 卷积”的中间值没有其他读者时，转换器可以删除深度卷积中必定编码为实数零的通道，并修正下游偏置。只移除四个一组的完整通道。清单中的 `zero_channels` 列出受影响的张量和原始通道下标。列表为空表示没有符合条件的通道。该选项无需样本，不按权重大小猜测通道重要性。参数区可能减小，峰值工作区和速度取决于具体形状。

1. 检查 `manifest.json` 的 `checkpoint_sha256`、输入形状和编码。把 `model.c` 和 `model.h` 加入工程，不需要在设备上运行解释器。可用 `NN_FORCE_SCALAR=1` 编译可移植对照版本。
2. 每个并发实例分配独立的 `ai_model_workspace_t arena`，调用 `ai_model_init(&arena, sizeof arena)`。较大的工作区放在静态存储区，避免用尽任务栈。
3. 按原模型预处理。按 `q = clip(round(x / scale) + zero_point, -128, 127)` 编码，舍入遵循原输入管线。图像按 NHWC 连续排布。形参虽为 `const uint8_t *`，传的是有符号 INT8 的原始比特，不能额外加 128。使用 `ai_model_run_int8((const uint8_t *)q, AI_MODEL_INPUT_ELEMENTS, scores, AI_MODEL_OUTPUT_ELEMENTS, &arena)`。输入、浮点输出、工作区互不重叠。两个接口都以 0 表示成功。
4. 输出是反量化后的原图分数，工具不另加 softmax。用相同输入字节对照参考解释器的全部输出。卷积与深度卷积按两次舍入处理，全连接按单次舍入处理。不同解释器版本及优化内核可能采用不同舍入，发布前需验证自己的模型。

仅使用可信文件。当前限制为单子图、单入单出、批量 1、固定尺寸、有符号 INT8 激活、常量 INT8 权重和 INT32 偏置。图像为四维，向量可为二维。支持无分组 Conv2D、深度倍率为 1 的方形 DepthwiseConv2D（卷积步长 1 或 2、无膨胀）、卷积前常量空间 PAD、同形 ADD、全局平均池化、不重叠 VALID 最大池化、保持编码的 RESHAPE 和普通全连接。融合激活限 NONE、ReLU、ReLU6。浮点混合图、广播相加、独立 softmax 和自定义算子不在此入口范围内。文件最大 32 MiB，最多 1024 个算子，具体版本、尺度和累加边界以规划检查为准。

<a id="ai-agent"></a>
### 用 CLI、MCP 和 Skill 自动部署

已有终端权限的助手可以直接用 `ai4c.py`。MCP 让客户端发现工具和参数，Skill 描述检查顺序、何时停止及怎样解读结果。三者共用现有转换器。使用[源码环境](#installation)中安装了依赖的 Python 3.10+，无需安装 MCP SDK、启动 GUI 或使用 GPU。`-I` 会忽略用户级 Python 包，请把依赖装在所选环境内。

**直接调用。** 在仓库根目录运行，沿用本节生成的示例。模型和样本均相对 `--root`，也可以位于其中的子目录。先确认 `ok` 和 `fits_budget` 都为真，再执行导出。每次请选择全新目录名。

```sh
python -I -B ai_baseon_c/tools/ai4c.py info --root build/examples
python -I -B ai_baseon_c/tools/ai4c.py plan image.pth --root build/examples --ram-budget-bytes 65536
python -I -B ai_baseon_c/tools/ai4c.py export image.pth image_int8 --root build/examples --ram-budget-bytes 65536
```

| MCP 工具 | 等价命令 | 重点看什么 |
|---|---|---|
| `ai4c_info` | `info` | `root`、可选后端 `targets`、依赖版本、`gcc_found` 与资源上限。仅查询安装信息，不加载权重 |
| `ai4c_plan` | `plan` | `dimensions`、`inferred_from_weights`、`budget`、`calibration_required`、`checkpoint_sha256`。未传预算时没有对应上限，整机程序、栈和 I/O 另计 |
| `ai4c_export` | `export` | `output_dir` 内的 C99 文件和 `manifest.json`，以及返回的 `verification`。内置分类器自动附带运行库 |

自动化时将规划返回的摘要传给 `--expected-sha256`，保持精度、目标、预算等选项一致。模型内容不匹配会在加载前停止。默认是动态 INT8。静态方案在规划和导出时都指定 `--activation-policy static`，仅在导出时加 `--calibration-data train.npy`。

要在电脑上编译运行 C，请先确认能找到 GCC，再给导出命令加 `--verify-data eval.npz`。独立验证集可以用 `.npy` 输入，也可以用含 `inputs` 的 `.npz`。可选的 `labels` 用于判断准确率，`reference` 是形状为 `[N,输出数]` 的 float32 参考值。`--verify-max-abs` 优先与参考值比较，量化模型没有参考值时与 FP32 C 比较。`--verify-min-accuracy` 需要标签。阈值未通过时不发布。状态 `not_run`、`measured`、`passed` 分别表示未验证、仅测量、已通过指定阈值。实板速度需要另测。

**接入 AI。** 用部署时的 Python 和实际数据目录生成配置。命令只打印配置，不会修改客户端。将第一种输出合并到 [Codex MCP 配置](https://developers.openai.com/codex/mcp/)，或将第二种输出的 `mcpServers.ai4c` 合并到兼容客户端。换电脑或移动仓库后重新生成。

```sh
python -I -B ai_baseon_c/tools/ai4c.py config --root build/examples
python -I -B ai_baseon_c/tools/ai4c.py config --root build/examples --format json
```

客户端按配置启动 `mcp --root …`，通过[本地标准输入输出](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)通信，无需监听端口。支持逐请求版本 `2026-07-28` 和使用 `initialize` 的 `2025-11-25` 等版本。Codex 可从[仓库内的 Skill](../.agents/skills/ai4c-deploy/SKILL.md)读取工作流。没有配置 MCP 时也可用 CLI。可直接对助手说「用 `$ai4c-deploy` 评估 image.pth，工作区 64 KiB。满足预算才导出到 image_new，告诉我哪些结果已验证。」

MCP 参数用下划线。例如 `ai4c_plan` 的参数为 `{"checkpoint":"image.pth","ram_budget_bytes":65536}`。导出时再传 `output_dir` 和 `expected_sha256`。CLI 的三条业务命令按 UTF-8 输出单行 JSON，退出码 0 为成功，3 为规划超预算，2 为失败。MCP 检查 `isError`，再读 `ok`、`fits_budget` 或错误中的 `code` 和 `message`。

如果 64 KiB 是**整个设备的 RAM**，改用 `device_ram_bytes`。可另设 `reserved_ram_bytes`、`stack_bytes`、`instances` 等[设备预算参数](#deployment-budget)。导出时 `io_contract` 指向根目录内的相对 JSON 路径。优先读取 `acceptance.numerical`、`acceptance.task` 和 `resources`。保留的 `verification.status` 仅汇总已设置的主机验收条件。例如只设置误差门槛时，`passed` 不能说明分类准确率已达标。

**资源与权限。** 选择只含可信数据的本地目录。每次只启动一个转换任务，默认超时 120 秒。Windows 用 Job Object 限制子进程组提交内存，默认 3072 MiB。Linux 默认每进程虚拟地址空间上限 6144 MiB。其他系统没有本工具强制的内存上限。可在 CLI 或生成配置时用 `--timeout-seconds` 和 `--memory-mib` 调整，MCP 请求不能更改它们。不同客户端进程各自计数。

仅接收 `.pth`、`.pt` 和上述 NumPy 数据，每个文件最多 64 MiB，ZIP 展开上限 128 MiB、8192 项。拒绝路径越界、符号链接、目录联接和既有输出目录。工具没有任意脚本、烧录或删除命令。受限加载和资源上限无法隔离所有恶意文件，详见 [PyTorch 序列化说明](https://docs.pytorch.org/docs/stable/notes/serialization.html)。如需自定义模型构造、流式运行等进阶功能，使用第 4 节和完整版 `convert_model.py`。

<a id="auto-plan"></a>
### 让工具按预算选择方案

先给应用代码、输入输出、栈、其他任务和必要的流式状态留出空间。剩余的 RAM 才是可给模型工作区的上限。如果暂时不知道设备上限，先不设预算，比较候选方案的开销。

在 Studio 的**量化与导出**里选择精度。第一次部署可保留 **INT8**、**动态**和**均衡（推荐）**。在**优化目标**中切换偏好，点击**更新资源估算**。有硬性上限时，打开**检查部署预算**并应用。只有适用的模型会出现相关选项。

| 目标 | 命令行选项 | 在满足预算的候选中如何选择 |
|---|---|---|
| 均衡（推荐） | `--optimize balanced`，默认 | 先减少额外乘加，比较循环投影的数据读写量，尽量连续传递整数。整数方案的前述代价和窗口策略相同时优先节省 RAM |
| 推理速度优先 | `--optimize speed` | 先减少额外运算，再优先让更多卷积和全连接的输出元素直接传递整数。实际速度须在目标芯片上测量 |
| RAM 占用优先 | `--optimize ram` | 先比较全部实例的 RAM。动态 INT8 单版本还会尝试只保存部分累加结果，用重算减少工作区 |
| 最小化常量存储 | `--optimize flash` | 先比较权重、偏置、步长、查找表等常量数组总字节数。程序代码和对齐开销以链接结果为准 |

**模型里已经有很多零权重时，怎样减小存储？** 选择动态 INT8、按行最大绝对值和「最小化常量存储」（命令行 `--optimize flash`）。工具会检查全连接层是否适合用位图保存非零权重。导出后查看 `manifest.json` 的 `sparse_linear.layers` 和 `saved_bytes`。每个块由位置图和非零值组成，`block_columns` 标出块宽。请把同次导出的模型代码与参数一起部署。读取路径由目标架构和编译选项决定，详情见[分块存储及解码](algorithms.md#sparse-storage)。这些数字只统计常量数组，实际 Flash 以链接结果为准。此步骤保留全部 INT8 码，不会主动剪枝。原模型经过剪枝时，请另用测试集复核精度。若解码拖慢推理，改用「速度优先」并重新导出。

**怎样对照非线性重定标？** 清单出现 `q28.signed_gate_index` 时，所有相关投影都接有符号的 SiLU 或 Hardswish 后处理。AArch64 NEON 或 Cortex-M7 DSP 构建可直接算出按最近偶数舍入的索引。编译 `model.c` 时设置 `-DAI4C_GATE_INDEX=0` 可对照通用实现。强制设为 `1` 仍须通过转换器的适用性检查。只影响 28 位小数的分支，不改变权重、量化步长或工作区。

**为什么一张图可以同时使用两种路径？** 例如 `卷积 → Tanh → 卷积 → ReLU → 卷积`。第一段可用查找表把 Tanh 直接转换成下一层的 INT8 输入，第二段的 ReLU 无需这张表。常量空间紧张时，编译器可以让 Tanh 输出浮点数，保留第二段的整数连接。每次调整都重新检查分支、使用者和缓冲区寿命。共享同一张表的层会一起评估。

这里的额外乘加是重算引入的次数减去上采样前移卷积所节省的次数。上述目标只在导出时生效。芯片无需读取 JSON、枚举方案或在线调优。

例如为单个模型留 16 KiB 工作区和 160 KiB 模型常量，先尝试均衡方案。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --plan --optimize balanced --ram-budget-bytes 16384 --flash-budget-bytes 163840
```

1. **检查是否放得下。** 自动模式优先选择同时满足两项预算的候选。全部超限时，规划只展示两项缺口之和最小的方案，正式导出会停止。可调整预留量、重新选精度或缩小模型。
2. **看选中了什么。** 在规划 JSON 中取 `memory.optimization.candidates[memory.optimization.selected]`。下标从 0 开始。`workspace_bytes` 含对齐填充，`replay_macs` 是每次推理额外重算的乘加数。`saved_resize_macs` 是提前卷积节省的乘加数。导出后的清单将同一记录放在顶层 `optimization`。
3. **看内存为何够用。** 通用图的 `memory.arena` 只描述复用区。`capacity_bytes` 是该区的容量，`peak_live_bytes` 是同一时刻需保留的最大字节数，`peak_live_index` 是首次达到该值的节点。两者之差可能来自连续空间要求。放在区外的步长等数组另占工作区，判断能否部署请用完整的 `budget.workspace_bytes_aligned`。
   动态 INT8 会自动检查相邻卷积能否共用暂存和最终编码区。导出清单的 `dynamic_pipeline.channel_pairs` 列出分块交接，`head_gap_bytes` 表示首层临时借用的空闲空间。它们已计入规划结果，无需手动再减。比较方案时还应检查栈水位和固件链接体积。详见[分块共享原理](algorithms.md#shared-sums)。
4. **确认层间格式。** 通用图的 `memory.optimization.projection_outputs` 按节点名列出卷积和全连接的输出。标记 `q28` 表示定点重定标，`channel_encoded` 表示逐通道编码，`fp32` 表示浮点输出。输出为浮点的层仍可使用 INT8 权重和整数点积。模型最终输出为浮点分数。
5. **按相同选项导出并验证。** `--plan` 返回的 `memory.optimization.decision` 解释了选择。常见的 `integer` 表示采用可用的定点连接，`without_tables` 表示去掉需要查表的连接，`no_integer_path` 表示未找到兼容连接，`integer_over_budget` 表示整数候选均超出预算。未强制使用整数重定标时，后两种情况可以保留浮点衔接。

**固定对照方案。** 命令行和 Python 接口允许开发者固定选项。通用图用 `--optimize manual` 或 `optimize="manual"` 保留浮点重定标，用 `--optimize manual --integer-rescale` 固定可用的定点路径。单独加 `--integer-rescale` 会要求图中有可用的整数连接，无法满足时会报错。它不保证全图无浮点。未指定 `--integer-rescale` 或在 Python 传入 `q28=False` 时，自动目标仍会评估定点路径。手动模式仍会规划缓冲区，清单省略 `optimization`。

普通内存规划保持精度、权重步长选择方法、激活校准方式和深度卷积粒度。显式启用[联合优选](#joint-ptq)后，转换器会另行比较量化参数与可用的激活方案。它不读取验证集挑选方案。改变重定标路径可能改变分数。候选比较只覆盖当前实现的合法组合，实际耗时还受访存、缓存和编译目标影响。需要比较精度时，固定输入和预处理，逐项检查分数、类别和关键类别召回率。

<a id="quantization"></a>
## 6. 如何选择精度

| 目标 | 先选 | 下一步 |
|---|---|---|
| 确认导出的图和训练模型一致 | `fp32` | 对同一份预处理输入比较 PyTorch 和 C 输出 |
| 希望减少权重占用 | `int8` 和 MaxAbs | 在独立验证集上比较任务指标、参数字节和工作区 |
| 少量大权重使精度下降 | `int8` 和 MSE 或 Refine | 搜索使各行重建误差较小的步长。可能裁剪极端值，需要重新检查预测 |
| INT8 的分数偏移较大 | 通用图选 `int16` | 比较分数误差、任务指标与运行开销，核对 [INT16 使用条件](#int16) |
| 想在同一个程序中比较浮点和量化结果 | `both` | 包含两套入口和参数。确定方案后再导出所需的单一精度 |

<a id="mixed-activations"></a>
**空间 SiLU 的量化误差较大时**，在 Model Studio 选择动态 INT8，展开“量化与校准”，勾选“提高 SiLU 精度（INT16）”。该选项仅在包含空间 SiLU 且配置兼容时显示。也可在转换命令或代理命令中添加 `--mixed-activations`，在 Python 和 MCP 中设置 `mixed_activations` 为真。权重仍为 INT8。转换器根据计算图、卷积权重和归一化增益选择部分 SiLU，在算子内部使用 INT16 输入和输出编码。无需训练集或校准集。该选项默认关闭。

```powershell
python ai_baseon_c/tools/convert_model.py network.pth --precision int8 --mixed-activations --output-dir out
```

- 适用于单次运行的动态 INT8 通用图，排除静态校准、显式 FP32 深度卷积和投影融合。开启整数重定标时保留直接交给下一卷积的整数连接。全局平均池化前可单独生成 SiLU。1×1 空间的门控和 Hardswish 保留原路径。
- 查看 `manifest.json` 的 `graph_optimizations.int16_activation_nodes`。空对象表示全部沿用原路径。`activation_gain_inf` 如存在，记录部分 SiLU 后继卷积的局部误差放大上界。它不能预测具体图像是否会识别正确。
- 若下一级是逐通道深度卷积，`graph_optimizations.silu_plane_readers` 列出无需再分配编码暂存的连接。转换器检查读者数量和地址重叠情况，无法保证安全的连接保留独立暂存。查看实际工作区请以导出接口 `ai_model_workspace_size()` 为准。若可执行空间较小，可选存储优先目标 `--optimize flash`，单独核对链接体积和耗时。
- `graph_optimizations.packed_silu` 列出可压缩暂存的逐点卷积。点积用 INT32 计算，常规压缩每项占三字节。若同时看到 `silu_sum_bytes = 2`，则每项暂存两字节，超出可直接保存范围时从原输入精确重算。这样可降低工作区峰值，但每帧耗时可能变化。`silu_replay_max_macs` 给出单次推理中这部分最多新增的乘加次数。有严格时限时请按最坏情况评估。
- `m7_projection_offsets_bytes` 给出 Cortex-M7 输入重排区的字节偏移。该区复用已有工作区，只有开启相应 DSP 内核时才使用。实际任务栈请在目标平台另测。
- 命中时全图共用 770 B 表，可能增加耗时。无需分配完整的 INT16 特征图，拆开池化前的融合仍可能改变峰值工作区。先用 `--plan` 核对预算，再用相同输入比较两次导出。`--compare` 配合该选项会添加独立的混合精度候选。详见[选择规则与计算公式](algorithms.md#mixed-activations)。

**非负激活的小数值容易丢失时**，可以在源码命令行试用 `--full-range-relu`，或在 Python 的 `convert_checkpoint` 中设置 `full_range_relu=True`。该选项只用于按当前帧定标的动态 INT8 图。它把符合条件的 ReLU 或 ReLU6 输出从 128 个非负等级扩展到 256 个，仍然每个元素占一个字节。下一层必须是独占该输入、无填充、无分组且满足整数范围检查的 1×1 卷积。转换器自动跳过不安全的连接。没有合格连接时会说明原因，移除选项即可按普通模式导出。

先用 `python ai_baseon_c/tools/convert_model.py model.pth --precision int8 --full-range-relu --plan` 查看预算，再把 `--plan` 改为 `--output-dir build/full`。导出清单中的 `full_range_relu.edges` 列出实际转换的连接，`correction_bytes` 是新增的常量字节数。此选项会改变舍入结果，也可能增加耗时。请用相同的输入和同一浮点参考比较输出误差与业务指标，默认关闭。

**定标和位宽分开选。** W 表示权重，A 表示参加点积的输入激活。先选数字格式，再决定激活步长由谁计算。下表列出编译器可组合的实现路径，同一个 INT8 部署包可以同时使用两种重定标方式。

| 通用图的执行路径 | 单个权重 | 点积输入 → 累加器 | 层间处理 |
|---|---:|---|---|
| FP32 | 4 B | FP32 → FP32 | 浮点 |
| INT8，浮点重定标 | 1 B | INT8 → INT32 | 按步长恢复 FP32，计算偏置、分支或激活，再按需编码 |
| INT8，整数重定标 | 1 B | INT8 → INT32 | 符合条件的连接用定点系数直接产生下一层的 INT8 码。其余连接仍使用浮点 |
| INT16，浮点重定标 | 2 B | INT16 → INT64 | 参与点积的输入和权重用 16 位。非线性函数、偏置和循环状态保留 FP32 |

例如“静态 INT8 + 浮点重定标”和“静态 INT8 + 整数重定标”都用 8 位权重和 8 位点积输入。**K 表示重定标系数的小数位数**。若换算比例为 0.25，带 28 位小数的整数系数就是 $0.25\times2^{28}=67\,108\,864$。累加值为 120 且偏置为零时，转换后的编码是 30。两条路径可能因为舍入顺序、激活近似或中间饱和而得到不同结果。

**网上下载的模型怎样用上优化**　已登记的[官方文件](#weight-graphs)可直接打开。其他模型请提供带连接关系的计算图。已有模型代码和权重时，先在可信的环境中加载权重，调用 `model.eval()`，用实际部署形状的样例执行 `save_graph_checkpoint(model, sample.float(), "network.pth")`。也可以直接导入符合[算子表](operators.md)限制的 ONNX。只含权重的 `state_dict` 通常无法确定分支、步长和池化，修改文件名或补输入尺寸也无法恢复这些信息。

转换器按算子、连接、张量形状、数据类型和资源预算选择实现。对默认的全动态 INT8，假如另一条分支的卷积恰好写在本分支卷积和激活之间，转换器会检查能否把只读本分支结果的后续算子移到一起。共享张量的其他读者和相加、拼接的输入顺序都受保护。无需指定网络系列。

**怎样核对导出结果**　打开 `manifest.json`。`graph_optimizations.conv_epilogues` 列出卷积后融合，`q28.integer_operators` 列出整数节点，`q28.float_boundaries` 解释浮点交接原因。出现 `optimization.operator_order` 时，查看 `selected`、`reason` 和两种计划的开销。`source_indices[i]` 给出执行节点 `i` 对应的原图下标，从 0 起算。未出现该字段时，仍可能有算子融合和硬件优化。整数量化边界改变会影响舍入，部署前请用独立样本检查输出，在目标设备上比较时延。

**多分支网络怎样选方案**　先试全动态 INT8 和“均衡”。若 `optimization.branch_fusion` 存在，`selected` 表示最终是否采用这组布局。`baseline_routes_and_trials` 中的 `routes` 记录原计划的相加、相乘和拼接路径。`encode_edges` 把浮点分支按同一个实测峰值直接编码给后层。`pools` 中 `block=8` 表示每次生成 8 个卷积输出通道并立即池化，`block=0` 表示按原通道顺序分别池化各分支。比较 `original_bytes`、`candidate_bytes` 和 `reason`。未通过前置条件时没有候选字节数。

内存紧张时可比较“均衡”和“RAM 优先”。明确选择 Cortex-A35 和“速度优先”时，转换器倾向保留连续池化。Cortex-M7 的 `dynamic_m7_gate` 列出广播乘法的专用候选。实际调用还取决于编译选项及本帧的倍率，未满足条件时沿用通用整数实现。若只想核对原始布局，可固定量化策略后与手动模式对照。

**怎样确认中间张量也用了 INT8**　先看 `q28.paths` 中的连接，再看 `q28.scale_preserving_nodes`。这里列出直接处理字节的填充、轴重排和取负节点。它们可以串联，要求共用一个对称步长，末端由兼容的卷积或全连接读取。非零常量填充、逐通道输入步长或需要浮点的分支会限制这项优化。

**找出连续传递 INT8 的位置**　动态整数图在规划结果的 `memory.q28.segments` 和导出清单的 `q28.segments` 中列出相连的整数段。按 `transfers` 逐项查看生成节点 `producer`、融合后的输出 `output` 和读取节点 `readers`。`per_channel` 表示沿这条连接逐通道传递步长。一个张量供两个分支读取时，`logical_bytes` 只计一份。它描述传递的编码量，不能据此推算峰值 RAM、总线流量或延迟。末端读取节点仍可能输出浮点。没有动态整数传递时省略此字段。

轻量 CLI 与 MCP 的规划和导出响应使用 `integer_segments` 摘要，分别用 `count`、`transfers` 和 `logical_bytes` 表示段数、传递的张量数和逻辑字节总数。要查看每个节点，可使用 `convert_model.py --plan` 输出的完整计划或导出的清单。

静态查表时，`q28.lookup_entries` 表示可访问的逻辑点数，`q28.lookup_storage_bytes` 表示实际表数组的字节数。例如 Tanh 和 Abs 各用 512 B 表示 1,023 个点。评估 Flash 时还要把编译后的代码和对齐计算在内。详见[整数路径与查表原理](algorithms.md#integer)。

<a id="int16"></a>
### 何时使用 INT16

选择 **INT16 · 整数量化**，或运行下列命令。输入必须是含卷积、全连接或循环投影的 `torch_graph_v1` 通用图。只有训练权重时，先[准备计算图](#custom-checkpoint)。仅含激活的图或内置分类器入口没有此选项。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/w16 --precision int16
```

默认无需样本。前馈图可加 `--activation-policy static --calibration-data train_inputs.npy`。RNN、GRU 和 LSTM 逐时间步分别给输入和上一步隐藏状态定标，两次投影分别恢复单位，再按各自的门控公式更新状态。INT16 不与 `--integer-rescale` 组合。`both` 始终指 FP32 与 INT8。

INT16 单项乘积最多为 $32767^2$，三个同号满幅项就能超过 INT32 上限，所以点积使用 INT64。最终分数仍是浮点数。权重数组通常接近 FP32 的一半，模型参数个数不变。步长、偏置、代码和工作区需要另算。

- **如何选择位宽**。Flash 紧张时优先试 INT8。如果误差超出要求，或主要耗时来自连续的长点积，再试 INT16。支持双半字乘加的处理器可以直接读取两个 INT16 值。INT8 每次读入更多数据，但需要扩展字节。请用同一批输入比较任务指标、整网时间和编译后的占用。
- **如何传入字节**。使用 `ai_model_run_int8` 时，函数名中的 8 表示入口字节。模型内部按导出精度处理。动态 INT16 直连首层、零点为零时，转换器先核对 256 种字节的舍入结果。只有全部相同且本次输入包含 255，才用移位和加法编码。其余输入按声明的比例解码并量化。请勿自行把帧拉伸到 255。
- **如何核对工作区**。多行全连接可以复用一行 INT16 编码，整张输入仍共用一个步长。例如 16 行、每行 64 项的编码从 2,048 B 缩至 128 B。需要跨分支复用编码时保留完整缓冲。可在 `manifest.json` 的 `graph_optimizations.dense_row_buffers` 中查看应用此策略的层、行数与每行字节数。其他层可能需要更大的缓冲，请按 `ai_model_workspace_size()` 分配。

### 没有校准数据时，非线性函数怎样计算

令当前张量的步长为 $s_x$，编码为 $q_x$。同一个编码 20 在步长 0.1 和 0.01 时分别表示 2 和 0.2。非线性函数收到的实际输入差了十倍，固定查表时不能忽略步长。若输出也要量化，目标是

$$
q_y=\operatorname{clip}\left(R\left(\frac{f(s_x q_x)}{s_y}\right),-L,L\right).
$$

动态定标在推理时扫描当前输入，取 $s_x=\max(\max|x|/L,10^{-12})$。INT8 的 $L=127$，INT16 的 $L=32767$。选择输出步长有三种常见情况。

- **保持同一单位。** 零点为 0 且 $s_y=s_x$ 时，绝对值可直接取 $|q_x|$，ReLU 可直接取 $\max(0,q_x)$。通用图的 INT8 Abs 使用前一种方式，符合条件的整数重定标连接可合并 ReLU 和最大池化。
- **根据本次步长计算编码。** INT8 SiLU 保持 $s_y=s_x$，目标是 $R(q_x/(1+\exp(-s_xq_x)))$。常规路径对短张量逐值计算，达到 64 个元素后按本次步长生成 256 项表，再将结果还原到浮点工作区。并入动态整数重定标时直接用整数阈值决定输出编码，无需这张临时表。
- **按激活后的量程定标。** 动态 INT8 整数重定标下，符合条件的 [Sigmoid 和 Tanh](#dynamic-gates) 可直接生成下一层需要的整数码。动态 GELU、未合并的 Sigmoid 和 Tanh 以及 INT16 激活仍先计算浮点结果。若有代表性训练输入，也可以让静态 INT8 整数重定标为适用的激活生成离线查找表。

切换位宽前，先确保传入的数据保留了需要的细节。把已经舍入到 8 位的输入送进 INT16 无法恢复丢失的信息。有原始浮点特征时，优先使用 `ai_model_run_quantized`。

<a id="q28"></a>
### 让算子和分支直接传递整数

先在 **量化与导出** 选择 INT8 或双版本。没有代表性样本时选动态量化，有训练样本且想提前固定激活范围时可试[静态校准](#static-calibration)。这两种模式都可以使用**整数重定标**，将点积结果直接换算成下一层的整数编码。

默认按[优化目标](#auto-plan)决定可用路径。下面三条命令分别用于检查动态方案、限制单份工作区为 8 KiB，以及用训练数据生成静态方案。每次请指定不同的输出目录。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/dynamic-int8 --precision int8 --integer-rescale
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/limited-int8 --precision int8 --integer-rescale --ram-budget-bytes 8192
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/static-int8 --precision int8 --integer-rescale --activation-policy static --calibration-data train.npz
```

在 `manifest.json` 中查 `q28.paths` 和 `q28.integer_operators`，确认实际连接。一个节点可能属于多条路径，路径数无法预测运行时间。下表用于排查已经支持转换、但仍有浮点交接的模型。函数名、参数和形状限制统一见[算子表](operators.md)。

| 条件 | 可以直接传递整数的情况 |
|---|---|
| 动态和静态 | Conv1d、Conv2d、Linear 之间可传递整数。允许紧邻卷积的推理态 BN、ReLU、保持顺序的视图。支持分组卷积 |
| 沿用输入步长 | 支持 `permute`、`transpose`、`neg`，以及零值、反射、复制和循环填充。[算子速查](operators.md#padding)列出具体写法。清单中的 `q28.scale_preserving_nodes` 列出选中的变换 |
| 最大池化 | 窗口与步幅同为 2 或 2×2，无填充，膨胀为 1，关闭向上取整。动态模式只接卷积，可带 BN 和一个单调激活（ReLU、ReLU6、Hardsigmoid、Sigmoid 或 Tanh）。空间轴须保持不变。动态定标只统计完整窗口的输出 |
| 动态自适应最大池化 | AdaptiveMaxPool1d/2d 可在非负输出的卷积或 Linear 与下一层卷积或 Linear 之间沿用 INT8 步长。支持已合并的 ReLU、ReLU6、Hardsigmoid 和 Sigmoid。允许只改变形状的连续视图 |
| 动态激活 | 单个 ReLU6、Hardsigmoid、abs、SiLU、Hardswish、Sigmoid 或 Tanh 可以并入前面的卷积或 Linear。abs、SiLU 和 Hardswish 后接最大池化时保留浮点交接 |
| 动态和静态平均池化 | AvgPool1d/2d 的步幅等于窗口，无补零、无指定除数、向下取整。AdaptiveAvgPool1d/2d 的每个空间输出维度为 1。窗口元素数乘以 127 不能超过 INT32 上限 |
| 静态激活 | 紧接卷积、卷积加 BN 或 Linear 的单个激活可合并。ReLU6、Hardsigmoid 可用定点限幅。SiLU、Hardswish、GELU、Sigmoid、Tanh、Softplus、LeakyReLU 和 Abs 可查表 |
| 动态和静态分支 | 两个整数张量相加或相乘，支持同形状或逐通道广播，如 `[1,C,H,W] × [1,C,1,1]`。一个张量可交给多个读取者，前提是所有读取者都能使用相同编码。动态分支也可接 ReLU |
| 动态逐通道深度卷积 | 上游卷积及其融合操作保持输出形状，只有紧接的一个深度卷积读取结果，且深度卷积可输出整数时，直接传递 INT8 编码和各通道的步长。上游本身也可为深度卷积。深度卷积作为首层时可从输入逐通道编码 |
| 静态逐通道深度卷积 | 单一上游卷积可按输出通道定标，直接交给保持原形状的深度卷积。要求该深度卷积也能输出整数。上游查表激活或共享分支不满足条件时，先走浮点交接，再按通道编码 |
| 其他情况 | 拼接、一般广播、固定浮点常量参与的加乘、显式保留 FP32 的层和不满足条件的连接仍可使用浮点。后续符合条件的部分可以继续用整数重定标 |

<a id="dynamic-gates"></a>
#### 看懂哪些位置仍有浮点计算

例如 `Conv2d → Tanh → MaxPool2d(2) → Conv2d`，当池化窗口符合上表要求时，可以只处理每个完整窗口的最大值，用本次输入确定步长。逐点的浮点中间张量可以省去，范围端点、尺度计算或最终分数仍可能使用浮点。

| 想确认的内容 | 在 `manifest.json` 中查找 |
|---|---|
| 哪条连接仍需重新编码 | `optimization.projection_outputs` 和 `q28.float_boundaries` |
| 两条分支是否一次舍入完成残差相加 | `q28.fused_residuals`。先对齐两路的量化单位才能相加 |
| 最大池化是否合并 | `q28.fused_max_pools`。若分支还要读取池化前的结果，可能保留独立步骤 |
| 查表占用和逐通道连接 | `q28.lookup_entries` 和 `q28.channel_links`。只有适用的图才会出现相关记录 |

若输出偏差增大，先用[逐层诊断](#diagnose)找到误差首次明显增大的节点，再核对输入预处理和步长。不同硬件上的内核选择见[编译与后端](#kernel-selection)，整数换算及非线性近似见[算法技术手册](algorithms.md#integer)。

#### 工作区不够时怎样选择

需要限制工作区时，在**检查部署预算**中填写 SRAM 总容量和预留量，点击**检查预算**查看策略，再点**应用到导出**。仅单独导出动态 INT8 时启用分层选择。双版本共用的工作区还要容纳 FP32 张量。

| 导出时的选择 | 首遍做什么 | 得到步长后做什么 |
|---|---|---|
| 保留累加值（默认） | 求范围，同时存下点积。融合最大池化时只存每个完整窗口的胜出值 | 逐个读出点积，在同一缓冲区前部顺序写入 1 字节编码。点积只算一次 |
| 部分重算 | 照常求范围，保留前若干输出通道的点积，独立定标的通道可立即压缩 | 先压缩已保存的点积，再对剩余通道重算并直接追加 INT8。适用于单批次卷积 |
| 全部重算 | 只求范围，不存点积 | 用同一份输入和权重再算一遍，直接写出 INT8。舍入规则不变，耗时可能增加 |

点积始终用 INT32 计算。指定 RAM 上限后，如果需要重算，转换器会检查部分卷积的池化结果能否无损存入 3 字节。例如，128 个点积通常占 512 B，通过范围检查后可以占 384 B，最终 INT8 编码只需 128 B。省出的空间可以多保留几个通道，减少重复计算。这个选择可能增加程序体积。空间充足时无需手动压低预算。

部分 SiLU 和 Hardswish 层可借用已经读完的点积空间建表。表会随着本次输入重新生成，无需提供校准数据。单独检查栈水位和固件大小，工作区不增加时这两项仍可能增加。

**调整 SiLU 的实现。** 先在 `manifest.json` 的 `q28.dynamic_buffers` 中确认 SiLU 层有 `post_gate_table`。在使用 DSP 的 Cortex-M7 快速路径和 AArch64 NEON 路径上，转换器可自动使用紧凑整数分界。目标是保持逐码输出不变。调试时可以给 `model.c` 加 `-DAI4C_COMPACT_SILU=0` 恢复完整分界，或用 `=1` 在其他兼容平台试用。若需要逐码一致，请同时关闭有损插值 `AI4C_APPROX_SILU`。详见[算法说明](algorithms.md#compact-silu)。

在 `manifest.json` 的 `q28.dynamic_buffers` 中逐层核对以下字段。策略在导出时确定，设备无需在运行时搜索或申请堆内存。

| 字段 | 读法 |
|---|---|
| `mode` | 基础计划分为 `retain` 全部保留、`partial` 部分重算和 `recompute` 按整层重算预留开销。若还有自适应字段，实际重算量可能更少 |
| `retained_channels`、`recomputed_channels` | 至少能保存的通道数、最多需重算的通道数。两者之和是该层输出通道数 |
| `dot_passes`、`extra_macs` | 最多计算几遍，以及额外的稠密乘加估算。两遍可能只涉及末尾几个通道。估算含实际内核可跳过的补零位置 |
| `accumulator_bytes`、`output_bytes` | 基础计划中的点积暂存量与最终 INT8 输出大小。两者可共享空间。矩阵借用输出区时，前者可以为零 |
| `sum_storage_bits`、`sum_magnitude_bound` | 使用紧凑暂存时显示 16 或 24 和点积绝对值的证明上界。乘加仍用 INT32。未显示时仍可能启用下述自适应策略。对比同一预算下的重算通道数和工作区 |
| `adaptive_rows` | 一维卷积按行、二维和深度卷积按输出通道的整张特征图暂存。`plane_scan` 表示先扫描整面再压缩。`narrow_bytes` 与 `wide_bytes` 是两种长度，`max_retained` 和 `max_replay` 分别为可保留和可能重算的通道数上限 |
| `adaptive_matrix` | 常权重线性层借用 `capacity_bytes` 字节输出空间。`min_retained` 至 `max_retained` 是可保存的点积个数，按元素计数，允许在一行中间停止。`terms` 是每个点积的乘加项数 |
| `peak_write_bytes` | 该层输出写入期间的峰值，按 4 字节对齐。整网大小以 `ai_model_workspace_size()` 为准 |

这两种自适应策略不需要额外校准，工作区上限不变。栈和程序体积仍需通过目标编译器核对。若策略变慢，检查 `q28.planning.pool_relocation` 是否引入了复制，再看 `extra_macs` 是否增加。动态方案在 RAM 充足时可保留点积。静态 INT8 若超出预算，可查看 `q28.channel_tiles` 是否将扩张卷积和深度卷积分块执行。分块能减小中间张量，也可能增加内核调用次数。用同样的输入和编译参数进行对照。更多细节见[内存复用和重算](algorithms.md#memory)。

<a id="adaptive-q28"></a>
#### 怎样选择重定标小数精度

进入 **量化与导出 → 内存与算子设置 → 重定标小数精度**。此项只在适用的 INT8 计算图中显示。这里选的是乘数和偏置保留多少位小数，公式中用 $K$ 表示。调整它不会把 8 位权重改为更宽的数据类型。第一次部署建议保留 **自动 · 基于权重**。

| 选择 | 适用情形 | 命令行 |
|---|---|---|
| 自动 · 基于权重 | 导出器读取最终的量化权重，估计最长点积的舍入风险，为图内普通投影选择常量移位。动态推理仍按本次输入求步长 | 默认按优化目标规划。加 `--integer-rescale` 要求存在可用的整数连接 |
| 手动 · 固定小数位数 | 对照指定格式或复现实验。在下方选择 16 至 48 的整数。选得太小可能增加舍入误差，太大可能需要更宽的计算 | `--fraction-bits 23` |
| 倍率归一化 | 长点积或很小的倍率容易引起舍入分歧时试用。动态模式按输出通道选位，静态模式在校准后选一个共同的安全位数 | `--normalize-multiplier` |

例如，要和另一套实现对齐到 23 位小数，选 **手动 · 固定小数位数**，在 **小数位数** 中填写 `23`。如果只是希望降低量化误差，先尝试改变 **权重步长估计** 或提供代表性校准样本。小数位数只影响重定标系数，无法恢复已经在权重量化时丢失的信息。

**输入要沿用训练时的预处理。** 默认用归一化峰值 1 作参考。字节入口默认把 0 至 255 映射到 0 至 1。浮点入口直接接收已预处理的数值，不会再除以 255。若训练前还做了减均值、除标准差等处理，请在输入端保持一致。动态模式无需校准文件，静态模式需要代表性样本。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/auto --precision int8 --integer-rescale
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/manual --precision int8 --fraction-bits 23
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/normalized --precision int8 --normalize-multiplier
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/calibrated --precision int8 --activation-policy static --calibration-data train.npz --normalize-multiplier
```

**检查选位是否生效。** 这两个显式选位选项互斥，适用于有对应连接的通用图 INT8 或双版本。Python 用 `fraction_bits=23` 或 `adaptive_q28=True`。动态门函数专用查表、平均池化、循环门和反馈不使用普通投影的 K。只含查表门连接的动态图无法指定投影 K。

导出后查看 `manifest.json` 的 `integer_rescale`。其中 `selection` 记录选择方式，`fraction_bits` 记录常量 K，按通道运行时归一化时为 `null`。`signed_dot_bound` 来自量化权重。动态模式若发现非零斜率会丢失或乘加可能溢出，受影响通道会改用安全整数倍率，即使手动指定 K 也保留这项保护。静态模式会检查系数和点积范围，必要时调整步长。请用独立输入比较任务指标、耗时和部署体积。

为兼容已有脚本，`--q28` 和 `--adaptive-q28` 仍可分别替代 `--integer-rescale` 和 `--normalize-multiplier`。`q28.paths` 等字段仍用于诊断连接，`q28.fraction_bits` 是内部基准。实际投影位数以 `integer_rescale` 为准。

若要推导换算系数、理解负乘数的池化方向、静态查表和自适应小数位的安全上界，请看[算法技术手册的前馈整数计算](algorithms.md#integer)。

<a id="resize"></a>
### 上采样怎样和卷积一起部署

先按[上采样算子表](operators.md#resize)核对输入维度、插值模式和坐标规则。例如对 `[1,3,12,16]` 的输入使用 `nn.Upsample(scale_factor=2, mode="nearest")`，再接 `nn.Conv2d(3,4,1)`，得到 `[1,4,24,32]`。要和编码器的分支拼接时，先确认空间尺寸完全一致。

**先核对插值模式**　最近邻逐点复制原值。`nearest` 和 `nearest-exact` 的取样位置可能不同。线性插值使用相邻两点，双线性插值使用相邻四点。`align_corners=True` 让首尾像素中心对齐，`False` 按像素边界对齐。非整数倍率下，`recompute_scale_factor=True` 先确定输出尺寸再计算采样间距。请保持这些参数与训练时一致。[可用写法和限制](operators.md#resize)

**再选择部署策略**　工作台采用自动策略，在层详情中说明执行方式。命令行可用 `--resize-policy` 指定下表中的选项，Python 使用同名下划线参数 `resize_policy`。

| 选项 | 执行方式 | 适用情形 |
|---|---|---|
| `auto` | 优先把安全的 1×1 卷积提前。设置 RAM 预算后，若超限或需要重算点积，再比较直接读取原图的方案 | 日常导出。先看预览，再按目标硬件设置部署预算 |
| `compact` | 还允许较大卷积核在原图上读取放大后的逻辑窗口 | RAM 紧张。省去中间大图，地址计算可能增加耗时 |
| `off` | 保留插值后再卷积的顺序，在工作区生成完整插值结果 | 与优化版逐元素对照。该选项不关闭整数重定标 |

对于符合条件的 1×1 卷积，在较小的特征图上先完成卷积，可以避免对重复像素做同一组乘加。[技术手册](algorithms.md#operators)给出调整顺序的条件。

**如何检查结果**　查看 `manifest.json` 中的 `resize`。每项记录模式、输入输出尺寸、坐标表字节数 `table_bytes`、节省的乘加次数 `saved_macs`，以及量化分支是否传递整数编码 `integer_edge`。`strategy` 为 `pointwise_first` 表示卷积先算，`fused_window` 表示卷积直接读取原图，`materialize` 表示生成完整输出。两种优化都要求最近邻、各轴按 2 的整数次幂放大、下一层卷积独占该结果。共享分支、不能安全移动的池化或残差会保留原有计算顺序。线性或双线性插值也保留原有顺序。

动态和静态整数重定标都可以在符合条件的连接上传递 INT8。整数双线性插值使用 10 位小数表示每轴权重，两轴累加后只舍入一次。其余支持的插值可用 FP32。仅包含插值且没有量化算子的模型请选择 FP32。若要衡量量化损失，应在相同输入上比较原始 PyTorch、C FP32 和 C 量化输出。

### 全动态量化、提前停止和步长预测

首次部署保留默认的**动态 · 逐样本**和**全动态 · 逐帧统计**。每帧根据本次输入计算量程。权重在电脑上量化，不必提供训练数据。需要固定激活步长时，另选**静态 · 校准数据**，并提供与实际输入相同预处理的代表性数据。静态与动态的快慢取决于实际算子和存储布局。

在 Studio 的**内存与算子设置 → 动态量程计算**中，可以为支持整数重定标的 INT8 卷积图选择以下方法。对应 Python 参数为 `peak_policy`，命令行用 `--peak-policy`。

| 选项 | 运行时行为 | 适合的情况 |
| --- | --- | --- |
| `full`（默认） | 统计本帧的全部通道，再按实际峰值编码。部分 AArch64 内核可借用已释放的空间，向量化处理重算通道 | 首次部署、输入来源变化大、需要稳定的时延 |
| `certified` | 用本帧输入和权重界证明某些通道不会改变峰值，省去这些通道重复的范围探测 | 已有部分重算的 1×1 卷积、3×3 卷积接最大池化，或带版本 2 设备记录的部分深度卷积 |
| `predict` | 先用本帧前几个输出通道的峰值试编码，检查剩余全部通道。出现更大峰值就丢弃试算结果，按真实峰值重新编码整层 | 部分重算的 1×1 卷积，峰值常落在已暂存通道。预测常失败时会更慢 |

三种方法使用同一量程定义，不读取上一帧，不保留历史状态。加速选项只影响符合条件的层。整层已放得下、发生内存重叠、只许最小代码或使用不兼容的后端时，可能没有加速。不要为了触发预测而主动缩小工作区。切换权重算法、静态校准、量化小数精度或算子融合后，应重新验证误差。

如果 Cortex-M7 有 DSP 并且程序存储空间充裕，可先保持 `full`，只切换到 `--optimize speed`。某些 1×1 卷积会增加双通道内核，让两组权重共享输入读取。查看 `dynamic_pointwise.m7_pair` 核对候选层，按目标编译器的链接映射和栈高水位确认开销。需要测试预测时再单独改变 `--peak-policy`，避免把两项改动的收益混在一起。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --plan --precision int8 --integer-rescale --ram-budget-bytes 65536 --peak-policy predict
```

按设备可用字节数替换示例预算。导出时把 `--plan` 换成 `--output-dir build/predict`。查看 `manifest.json` 的 `peak_policy` 和 `peak_search`。`predicted_layers`、`certified_layers` 列出生成了对应路径的节点，不代表运行中每次都成功。列表为空表示没有选中该路径。`q28.dynamic_buffers` 给出每层最坏重算量。静态量化、训练样本优选和投影融合不能与这两个动态加速选项同时指定。

<a id="replay-profile"></a>
### 选配一次实测，让转换器判断是否重算

动态 INT8 深度卷积需要先确定输出范围。它可以先写下点积，再读回来编码，也可以只找范围，第二遍直接计算并编码。前一种省计算，后一种省存储访问。同一处理器换了工作区位置，选择可能反转。

**普通导出无需配置。** 如果能在目标机上运行一段 C 程序，可以为这套编译选项、缓存设置和工作区位置生成一份计时记录。它可以在多个模型之间复用，无需训练样本、存储地址表或手填带宽。

1. 用 `python ai_baseon_c/tools/convert_model.py --replay-probe --output-dir build/probe` 生成独立的 C99 测量程序。选一个新目录。它使用自己的小模型，请单独编译 `model.c`，保持与部署相同的处理器选项和优化级别。
2. 将下面的 `arena` 放到实际使用的工作区存储器。提供单调递增的 32 位计数器，确保单次测量非零且少于 $2^{31}$ 个计数。关闭会影响计时的后台任务。一次测量包含预热和正反顺序对照。

```c
#include "probe.h"

static ai_model_workspace_t arena;
static uint32_t record[AI4C_PROBE_WORDS];

extern uint32_t read_ticks(void);

/* 成功后用调试器或已有传输接口读取 record。 */
int measure_memory_cost(void)
{
    return ai4c_probe(&arena, read_ticks, record, AI4C_PROBE_WORDS);
}
```

3. 仅在返回 0 时，将 `record` 的 64 个小端 32 位字按原顺序保存为 256 字节的 `device.bin`。按以下命令复用。Python 接口为 `convert_checkpoint(..., replay_profile="device.bin")`。

```powershell
python ai_baseon_c/tools/convert_model.py model.pth --plan --replay-profile device.bin
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/network --replay-profile device.bin
```

**查看结果。** `manifest.json` 的 `replay_cost.layers` 按层标明 `replay`（额外重算）、`peak_replay`（用上界减少峰值探测）、`retain`（保留暂存）或 `preserve`（原方案不变）。`private_layers` 标出使用独立内核的节点。记录只在转换阶段使用。部署模型无需计时器。

给上述命令增加 `--peak-policy certified` 后，版本 2 设备记录可为需要重算的部分 3×3 深度卷积启用 `peak_replay`。只读界表大小见 `replay_cost.bound_table_bytes`。仅提供设备记录时仍按全动态统计。

**检查部分重算。** 若只有一部分通道能放进工作区，查看 `q28.dynamic_buffers` 内的 `suffix_schedule.method`。有设备记录时还可以查看 `replay_cost.suffix_layers` 中的节点编号。CLI 和 MCP 的简要结果在 `peak_search` 中列出所选策略和适用层数。层数为零时使用常规路径，层数大于零也不能说明每一帧都会预测成功。

| 方法 | 运行时发生的变化 |
| --- | --- |
| `positive_window` | 3×3 卷积接最大池化时，利用非负输入和权重正负号判断哪些通道能跳过首次峰值扫描。 |
| `plane_bound` | 用本帧各输入通道的范围检查 1×1 卷积，并复用已经腾出的暂存区。 |
| `repack` | 保留原有峰值扫描。第二遍借用已经压缩的空间，批量计算、编码一个输出平面。 |
| `auto_repack` | 在满足条件的 AArch64 NEON 目标上自动复用已释放空间，其他后端保留原路径。 |
| `predict` | 预测失准最多重放一遍。`max_repeated_channels` 包括可能要重算的前缀。 |

没有这些字段时沿用原路径。常见原因包括整层已经放得下、测量记录不适用、存储区有重叠或已设 Flash 上限。复用区已计入工作区，不能再次扣减。上界检查仍可能增加函数栈和代码大小。详见[原理与限制](algorithms.md#普通卷积与逐点卷积的逐通道提前终止)。

**确认空间。** `replay_cost.record_version` 为 2 时，转换器会在完整重算后尝试回收已不再需要的累加区。只有全图工作区至少缩小 5% 且通过安全检查，才会列出原大小 `prior_workspace_bytes` 和节省量 `reclaimed_bytes`。版本 1 的记录仍可使用，测量选择阶段沿用原布局。重新导出后，请同步更新 C 文件和头文件，按 `ai_model_workspace_size()` 分配每个实例的工作区。独立内核可能增加程序空间，请核对最终链接结果。

**适用边界。** 命令行和 Python 接口支持单次推理、动态 INT8 通用图，自动启用整数重定标。使用默认、速度或手动目标，关闭投影融合。当前只评估通过读写安全检查的部分 3×3 ReLU 深度卷积。计时记录损坏或与显式后端冲突时会报错。自动后端无法识别你是否移动了工作区。换处理器、编译器、缓存配置、存储位置或主频后应重测。不方便测量时省略该选项。详见[代价模型和判据](algorithms.md#replay-cost)。

<a id="depthwise-quantization"></a>
### 深度卷积怎么选

在**量化与导出 → 量化与校准 → 深度卷积**中选择。以下选项仅针对含深度卷积的通用图，作用于量化路径，与权重步长的选择方法相互独立。

这里选择的是**输入激活的步长**。以形状 `[1,32,28,28]` 的输入为例，逐张量量化在 25,088 个值中找一个绝对峰值，得到一个步长。逐通道量化在每个通道的 784 个值中分别找峰值，得到 32 个步长。两种方法都用 1 字节存放一个 INT8 编码。通道间幅度相差很大时，优先验证逐通道量化，特别是 MobileNet 一类大量使用深度卷积的网络。

| 选项 | 适用情况 | 命令行 |
|---|---|---|
| 逐通道量化（默认） | 每个输入通道独立计算步长，保护幅度较小的特征 | 无需附加选项，也可写 `--depthwise-per-channel` |
| 逐张量量化 | 仅在独立验证集上确认精度满足要求、且目标设备确有收益时选用 | `--depthwise-per-tensor` |
| 保留 FP32 | 判断误差是否集中在深度卷积，允许该层多用存储 | `--fp32-depthwise` |

以 INT8 为例，两个通道的峰值为 12.7 和 0.0127。共用步长 0.1 时，弱通道全部舍入为零。逐通道量化后，它的步长约为 0.0001，可以保留细节。三个命令行选项互斥。Python 接口省略 `depthwise_per_channel` 时按模型和精度自动选择，显式传 `False` 选择逐张量。若保留深度卷积为 FP32 后图中没有其他可量化算子，请直接选 `fp32`。

**核对实际执行方式**　量化包的 `manifest.json` 用 `depthwise_activation` 标明 `per_channel` 或 `per_tensor`，保留浮点的层列在 `fp32_depthwise_nodes`。动态整数重定标的 `q28.channel_links` 列出直接传递步长的上游卷积和深度卷积。该字段缺省时没有这样的直连。工作区不足时，规划器可以重算点积，仍保留所选定标方式。

**如何判断能否改用逐张量**　先导出默认版本，再用另一个目录导出逐张量版本。固定模型、预处理、输入顺序、整数重定标选项和目标设备，逐条比较两包与 FP32 的结果。分类任务应检查总正确数、逐类召回率以及原来正确而现在判错的样本。若要求预测不变，须逐条核对类别。没有标签时只能报告预测一致性。工具不会依据 RAM 上限自行切换粒度，也不会替用户认证精度。

在深度卷积中，每个输出通道只读取一个输入通道，因此可以沿用该通道自己的步长。若后面接普通逐点卷积，需要先让参与同一个点积的数值使用兼容的单位。具体推导见[权重和激活的单位](algorithms.md#quant)与[整数重定标](algorithms.md#integer)。

**一个可直接导出的例子**　输入为 8 通道的二维特征。第一层把通道数扩展到 16，第二层在各通道内独立提取空间特征，最后一层将 16 个通道混合成 12 个输出。把下例放在已安装 PyTorch、且能导入 `model_converter` 的环境中运行。

```python
import torch
from torch import nn
from model_converter import convert_checkpoint, save_graph_checkpoint

net = nn.Sequential(
    nn.Conv2d(8, 16, 1), nn.ReLU6(),
    nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16), nn.ReLU(),
    nn.Conv2d(16, 12, 1),
).eval()
example = torch.zeros(1, 8, 32, 32)
save_graph_checkpoint(net, example, "block.pth")
manifest = convert_checkpoint("block.pth", "block_c", precision="int8", q28=True)
print(manifest["q28"]["channel_links"])
print(manifest["q28"]["depthwise_tile_candidates"])
```


以上模型使用随机权重演示导出。部署时请换成训练后的权重。

<a id="refine"></a>
### 如何给每一行权重选择步长

Studio 的**权重步长估计**和命令行的 `--weight-scaling` 使用相同设置。以下方法都按输出行处理。卷积的一个输出通道对应一行，整行包含该通道所有输入和卷积核位置的权重。无需校准样本，额外计算全部发生在转换时。

| 选项 | 操作 | 何时尝试 |
|---|---|---|
| `maxabs` | 让最大绝对值对应编码上限，并对步长设下限 | 先建立基准，转换开销最低 |
| `dc` | 直流响应保护。微调步长，逐行确认权重均方误差和常量输入下的响应误差均不高于 MaxAbs | 适合尝试含非零均值特征的模型。设备参数数量不变，整网分类仍需验证 |
| `mse` | 默认在基准步长的 50% 至 100% 之间试 101 个值，保留重建均方误差最小者 | 少量极端值让多数小权重难以表示时 |
| `refine` | 从 MSE 结果出发，交替优化步长和整数码，最多 8 次 | 允许增加转换时间，想在相同参数字节数下进一步降低权重误差时 |

对一行权重 $w_j$，固定整数码 $q_j$ 后，让 $\sum_j(w_j-sq_j)^2$ 最小的步长为

$$
s^*=\frac{\sum_j w_jq_j}{\sum_j q_j^2}.
$$

分母为零时保留原步长。否则将结果限制在搜索范围内，转成实际要写入模型的 FP32 步长，再按此步长重新舍入和裁剪编码。只有该行重建误差严格下降才接受更新。因此在相同的搜索设置下，Refine 的逐行权重误差不会高于 MSE。不同层的误差可能相互抵消或放大，最终分类精度需要单独验证。导出后可在 `weight_quantization_error` 中比较每个数组的 `grid_mse`、`mse` 和 `refined_rows`。

<a id="joint-ptq"></a>
### 有训练样本时，怎样让电脑选择量化方案

**动态优选**适合含可量化权重的单输出 PyTorch 通用图。训练结束后即可使用，无需修改模型或重新训练。电脑会生成并运行多份 C 程序，所以导出用时比直接转换长。设备只运行选中的一份程序。没有代表性输入或本机 GCC 时，可直接使用默认动态 INT8。

1. 在 Studio 的**量化与导出**中选择动态 INT8 或 `both`。展开**量化与校准**，勾选**用训练样本优化量化**，保留**动态量化参数搜索**。若部署时需要始终按输入定标，请保持**允许搜索静态激活量化方案**未勾选。循环图不显示静态选项。
2. 选择与设备预处理一致的训练输入。建议先用 256 条，独立输入至少需要 16 条。连续流请按[流式格式](#stream-data)提供完整序列和复位标志，设置足够的样本上限。系统 PATH 中需要有可在本机运行的 GCC。
3. 另选独立验证文件。有分类标签时把 `labels` 放进训练文件，软件自动保护校准集里基准方案已判对的样本。连续值回归可用 `task_targets`。只有输入时，软件只能检查与浮点输出的偏差。
4. 导出到新目录，查看结果中的激活方式、临时工作区和参数常量字节数。最后用独立样本复核准确率、召回率或回归误差。实际部署以最终包为准，导出前的预算预览尚未看到训练数据。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/dynamic --precision int8 --calibration-method dynamic_fit --calibration-data train.npz --verify-data eval.npz --bundle-runtime
```

| 模型或限制 | 优选时会做什么 |
|---|---|
| 前馈图，例如卷积、深度卷积和全连接分类器 | 用真实 C 编码和步长调整权重。若非负 ReLU 只供一个全连接分类头读取，还会尝试使用全部 256 个字节码值。超出拟合预算的层保留常规量化 |
| 有反馈的循环图 | 在逐时间步动态量化下比较各矩阵的临时精度。符合条件的独立序列从零状态逐步回放。连续流保留原始复位与有效长度 |
| 可接受静态激活范围 | 另选“允许搜索静态激活量化方案”或 `--calibration-method joint`。这时前馈图还会比较静态候选 |
| 已测得实际设备性能 | 可选[用实测数据再次选型](#device-profile)。未提供测量表时，选择依据包括误差、任务约束和模型资源估算 |

在 `manifest.json` 中看 `activation_policy` 和 `weight_matching.selected`。后者是 `trials` 中从零开始的编号。选中全范围 ReLU 时，`unsigned_relu` 列出产生和读取该编码的节点。`weight_matching.joint.projection` 记录拟合范围，`excluded` 记录无法使用的候选。复核未通过时保留已通过的方案，`veto` 会说明原因。选中静态激活时，`activation_calibration` 只统计实际参与拟合的样本。输入分布变化会增加饱和风险，请在新场景中重新验证。详见[算法与选择规则](algorithms.md#joint-ptq)。

<a id="graph-algebra"></a>
### 让转换器尝试合并相邻算子

当两层全连接之间没有非线性激活时，可以把权重矩阵和偏置在电脑上合成一次，设备端只做一次投影。还有两类常见的机会。

- 同一输入分别经过居中对齐的 3×3 和 1×1 卷积，再把输出相加，可以把小卷积核加到大卷积核中心。尺寸和分组匹配的恒等跳连也可折入中心。
- 先做逐点卷积再对整个空间求均值时，可以先做全局平均，再对每个通道的平均值做一次投影。中间若接了 ReLU，就要保留原顺序。

内部结果还要被其他分支使用、参数共享、通道分组不匹配、广播相加或几何条件不满足时，转换器会保留相关边界。即使是相邻的全连接层，若中间维度很小，合并后也可能更费计算。

**只有模型和权重时**，选择动态 INT8、单次推理，在量化设置中勾选**允许融合线性子图（无需样本）**。默认关闭。该选项适用于前馈通用图，无需训练集、校准集或本机 GCC。若不能接受 INT8 输出改变，请保持关闭。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/projections --precision int8 --projection-fusion --optimize speed --bundle-runtime
```

转换器会重新规划张量地址、累加暂存和算子调用。候选须满足预算，参数数组、工作区和计入重算的乘加量均不能增加。通常要求整图乘加量减少至少 5%，有全局平均前移时为 2%。若参数数组或工作区减少至少 10%，也可采用。百分比只用于筛选，实际耗时请在目标芯片测量。两种布局都超限时拒绝导出。

检查 `manifest.json` 中的 `projection_fusion.selected` 和 `reason`。若存在 `changes`，其中 `parallel`、`global_mean`、`linear` 和 `pointwise` 对应并联合并、均值前移、全连接串联合并和逐点投影合并。只有 `selected=true` 才表示实际采用。

有独立验证输入时，可加 `--verify-data eval.npz`。验证使用本机 GCC，把结果和**未合并原图**的 FP32 C 比较，不会重新选择合并方案。`evidence` 为 `structure_only` 时只检查了结构和资源，`unlabelled` 表示已比较数值，`labelled` 表示另有分类标签。实际误差、准确率和验收状态见 `acceptance`。只测得数值且未设阈值时，状态为 `measured`。

**另有校准样本时**，可以改用下列基于样本的搜索。两种合并方式不能同时选择。

1. 选择**动态 INT8**、单次推理、单输出前馈通用图。勾选**用训练样本优化量化 → 自动合并线性层与卷积**。该项与动态量化参数搜索互斥。
2. 提供至少 16 条独立样本，尽量覆盖每个类别、幅值和使用场景。先打乱按类别排列的文件，确认样本上限没有截掉部分场景。每四条中的第四条留作复核，最终验收要用另一份数据。可用 `labels` 或回归用的 `task_targets`。此模式不使用连续流和 `calibration_groups`。
3. 查看导出结果。预览预算对应原图。最终的 `analysis.json` 对应所选程序，`manifest.json` 中的 `graph_algebra.trials` 逐个列出算子、误差和资源。编号 0 是原图，`selected` 指向实际导出的一项。保留原图也是正常结果。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/fused --precision int8 --calibration-method algebra --calibration-data train.npz --verify-data eval.npz --bundle-runtime
```

没有设备计时时，只把乘加次数当作速度线索。要按真实设备选型，先加 `--profile-candidates` 导出 `benchmark.zip`，在相同条件下测量每个程序的 P95 周期、链接镜像和栈峰值。填写包内的 `profile.json`，保留散列和编号，再用相同模型、样本及选项，换一个输出目录，把上述开关改为 `--device-profile profile.json`。仅在这一流程中额外评估整图批归一化折叠。请按设备分别保存记录，数据只适用于实测的编译参数和硬件。

合并会改变 INT8 舍入。若必须保持每个输出值逐位相同，请保持此选项关闭。选中**保持分类决策**还会拒绝丢失任何原先分类正确的校准样本的方案。详情见[合并判据](algorithms.md#graph-algebra)。

<a id="weight-matching"></a>
### 用训练样本优选动态 INT8 的权重步长

逐行重建误差最小的权重，经过多层和激活函数后，可能让模型输出偏得更远。有代表性输入时，可以在 Studio **量化与导出**中选动态 INT8，展开**量化与校准**并勾选**用训练样本优化量化**，再取消**动态量化参数搜索**和 **按矩阵评估混合精度**（若可见）。选一个基准方法，提供与实际推理预处理相同的 `.npy` 或 `.npz` 文件。电脑的 PATH 中需要有本机 GCC。没有训练样本或编译器时，保留默认设置即可。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/matched --precision int8 --calibration-method match --calibration-data train.npy --calibration-samples 256 --verify-data eval.npz
```

- 适用于单输出、含可量化权重矩阵的通用图，精度为 `int8` 或 `both`。默认每条输入从初始状态开始。连续流使用[按序列划分的训练数据](#stream-data)。激活步长仍在运行时动态计算。对循环网络，若允许部分输入临时使用 INT16，可以[逐矩阵实测并自动选择精度](#matrix-sensitivity)。
- 独立样本按文件顺序读取前若干条，至少 16 条，默认最多 256 条。先按场景抽样再打散，避免按类别或时间顺序排列。浮点样本直接进入模型，字节样本需要提供正确的 `--input-scale` 和 `--input-zero-point`。
- 转换器在电脑上编译 FP32 参考包和多份候选 C。除全图采用同一方法外，也会单独尝试切换卷积、全连接、循环输入投影、循环反馈投影等一组矩阵的方法。每个输出行仍有独立步长。相同源码只运行一次，设备上仅部署最终方案。
- 独立样本从第 4 条开始，每隔 4 条留一条复核。其余样本用来拟合，按所有输出分数相对 FP32 C 的均方根误差（RMSE）排序。若提供了真实目标，先排除使拟合任务误差增加的候选。只有复核时输出 RMSE 严格下降且任务表现没有变差，候选才会通过。
- 若模型以独立的 `nn.Linear` 输出一个分数向量，转换器还会尝试[输出层校准](#output-calibration)。这一步复用上游计算结果，只调整最后一层的量化参数。

若有 $M$ 条样本，每条输出 $D$ 个分数，选型依据为

$$
\operatorname{RMSE}=\sqrt{\frac{1}{MD}\sum_{i=1}^{M}\sum_{j=1}^{D}
\left(y^{\mathrm{INT8}}_{ij}-y^{\mathrm{FP32}}_{ij}\right)^2}.
$$

`manifest.json` 的 `weight_matching` 记录各候选的误差、选择结果和源码摘要。`weight_quantization.methods` 给出各矩阵实际使用的方法。**RMSE 更小也可能改变临界样本的类别**。上面命令中的 `eval.npz` 应独立于校准数据。分类任务建议再用[准确率或类别召回门槛](#host-check)决定是否接受。使用 `--plan` 时只给出方法，省略数据路径和验证选项。

<a id="output-calibration"></a>
#### 用真实任务检查输出层

在校准文件里选择与任务相符的内容。下表中的 $N$ 是样本数，$D$ 是输出分数个数。连续流中每个有效块对应一条样本。输入须使用设备端实际采用的预处理和归一化方式。

| 校准文件内容 | 转换器如何使用 |
|---|---|
| `inputs` | 比较量化 C 和浮点 C 的输出。可以使用只有输入数组的 `.npy` |
| `inputs`、`labels` | 在 `.npz` 中放入形状为 `[N]` 的整数类别编号。从 0 开始，按最高分对应的类别计算错误率。适用于至少有两个分数的分类模型 |
| `inputs`、`task_targets` | 在 `.npz` 中放入形状为 `[N, D]` 的有限 `float32` 真值。转换器会兼顾浮点输出和回归真值的误差。单输出也要保留第二维，即 `[N, 1]` |

分类和回归字段只能选一个。请将 `--calibration-samples` 设为能覆盖文件的样本数，尤其是回归或流式数据。验证文件的 `reference` 用来核对模型预测。只有校准文件里的真实目标才会参与选参。

```python
import numpy as np

# x_train 是按模型输入顺序排列的代表性样本，y_train 为实际测量目标。
np.savez("train.npz", inputs=np.asarray(x_train, dtype=np.float32),
         task_targets=np.asarray(y_train, dtype=np.float32).reshape(len(x_train), -1))
```

**何时会自动尝试**　使用 `match`、`sensitivity` 或 `joint` 时，若最后一层是未共享权重、按行量化且直接输出一个向量的全连接层，转换器会检查调整输出步长能否降低整网误差。若该层直接读取循环网络最后一步的隐藏状态，并且有可用的状态跟踪数据，还会根据量化 C 实际产生的状态重新拟合这一层。常规输出校准最多额外编译两个候选，分组校准最多再增加一个。末层权重超过 262,144 个、输出还有非线性处理或无法确认输入来源时，会跳过相应的尝试。

**怎样判断是否采用**　查看 `manifest.json` 的 `weight_matching`。用 `selected` 作为下标查看 `trials`。选中项的 `output_method` 为 `trajectory` 表示使用实测隐藏状态，为 `output_balance` 表示只调整末层步长，`decision_guard` 表示按分类分差调整步长，`group_codes` 表示按使用条件调整末层整数权重。该字段缺失时沿用通过复核的原有候选。`output_reconstruction.parent` 是拟合集选出的上游方案，`previous_selected` 是这一步未通过时可回退的方案。工作区请以最终导出清单为准。

<a id="decision-calibration"></a>
#### 保护已经判对的样本

动态优选和联合优选检测到 `labels` 后自动保护分类边界。手动选择其他方法时，在 Studio 勾选**用训练样本优化量化**，关闭联合优选，再勾选**保持分类决策（需标签）**。命令行在 `match` 或 `sensitivity` 中增加 `--protect-decisions`，Python 使用 `protect_decisions=True`。需要校准文件中的 `labels` 和至少两个输出分数。单分数阈值分类、多标签分类请另做任务验收。

```powershell
python ai_baseon_c/tools/convert_model.py classifier.pth --output-dir build/classifier --precision int8 --calibration-method match --calibration-data train.npz --calibration-samples 1024 --protect-decisions --verify-data eval.npz
```

启用后，候选即使总体准确率相同，只要把基准判对的一条校准样本改错，就可能被否决。最后一层会优先尝试保留正确类与竞争类的分差。清单中的 `protect_correct_labels` 表示开启了这项检查，`veto` 包含 `lost_correct_label` 表示发生了这类回退。逐样本判对记录只在转换时使用。保护可能使分数 RMSE 增大，也无法保证新数据零误判。请用独立样本检查准确率和重点类别的召回率。

<a id="group-calibration"></a>
#### 按输入条件分组校准

将采集条件写入训练文件。比如用 `0` 表示近场，用 `1` 表示远场。`calibration_groups` 是形状为 `[N]` 的整数数组，取值为 0 到 15，至少包含两个组。组号表达采集条件，类别仍填在 `labels`。连续流每个块填一个组号，同一条序列内组号必须相同。

```python
# 每个块有一个组号。独立样本可省略 stream_start 和 stream_steps。
np.savez("train_stream.npz", inputs=blocks, stream_start=starts,
         stream_steps=valid_steps, calibration_groups=condition_ids)
```

1. 准备与部署环境相符的训练数据。不要把同一段数据的变体分到拟合和预留两侧。每四个独立样本或每四条完整序列预留一个。每组至少要有 4 行拟合数据和 1 行预留数据，仍需满足整份数据的最小样本要求。`--calibration-samples` 应覆盖全部行。
2. 使用 `dynamic_fit`、`joint`、`match` 或 `sensitivity`。转换器读取分组后，在 `weight_matching.calibration_groups` 列出组号和数量，`trials[i].groups.fit` 与 `holdout` 按组号升序给出对 FP32 C 的 RMSE。有 `task_targets` 时还可查看 `group_task`。编译器不会自行生成增强样本。
3. 对能跟踪末步状态、直接接独立全连接层的循环模型，未提供分类标签且拟合规模在限额内时，转换器最多再编译一个逐组检查的候选。它只改变末层 INT8 权重及步长。拟合和复核时，任何一组比相应基准变差都可否决这个候选。其他网络或只有分组统计时，请根据每组结果自行验收。未提供 `calibration_groups` 则跳过分组功能。

<a id="compression"></a>
## 7. 校准与剪枝何时可用

**通用计算图如何剪枝？** 如果模型已有规则零权重，请直接导出。选择动态 INT8、MaxAbs 和“最小化常量存储”，在 `manifest.json` 搜索 `indexed_pointwise`。有该字段才代表使用了共享列索引。`layers` 给出每层的原始列数、实际保留列数和点积次数，`saved_bytes` 已扣除索引。导出不会主动删除非零系数，密集的 1×1 卷积仍可照常转换。

若要改变模型，下面三种方式由 Python 接口提供。在工程根目录把 `ai_baseon_c/tools` 加入 `PYTHONPATH`。桌面程序可直接转换处理好的图，界面中的结构化剪枝选项仍限于下表的时序分类器。

1. **训练时锁定稀疏位置**。对 `groups=1` 的 1×1 卷积使用 `pointwise_mask`。`2:4` 在每连续四个输入中保留两个，同一组四个输出共用位置。`block50` 会将半数 4×4 权重块整体置零。`3:4`、`block25` 可作较轻的训练约束，导出时一般维持稠密计算。

```python
import torch
from model_converter import pointwise_mask

mask = pointwise_mask(conv.weight, pattern="2:4")
with torch.no_grad():
    conv.weight.mul_(mask)
# 在每次 optimizer.step() 之后重复上面的掩码操作，微调完成后重新捕获。
```

2. **对已训练的 SE 倒残差块缩窄内部通道**。输入为 `torch_graph_v1` 文件，样本为完成同样预处理的浮点数组，形状为 `[N,C,H,W]`，不需要标签。输出必须使用新的文件名。默认用 CPU，已安装 CUDA 版 PyTorch 时可显式传入 `device="cuda"`。

```python
from model_converter import prune_bottlenecks

report = prune_bottlenecks(
    "image.pth", "image_small.pth", "train_inputs.npy",
    amount=0.125, max_samples=128,
)
print(report["blocks"])
```

`amount` 的范围为 0.0625 到 0.25，对每个候选块按 8 向下取整。仅识别独占、尺寸匹配、含 Hardswish 和 SE 的扩张块。没有适合的块时会给出错误。样本应覆盖实际部署场景，可提供多个 `.npy` 或含 `inputs` 的 `.npz` 文件。剪枝会改变预测，必须用未参与拟合的样本复核任务指标。实际速度、代码体积与栈峰值请在目标编译配置下测量。

3. **让转换器比较稠密、稀疏和物理通道剪枝**。适用于能重新拟合权重、有标注样本、愿意在电脑上多次编译模型的分类任务。只想保持原有分数时继续用普通导出。该功能通过 Python 调用，要求本机 PATH 中有 GCC。桌面程序可以打开生成的 `selected.pth`。

```python
from model_converter import PruningPolicy, convert_pruned_checkpoint

policy = PruningPolicy(
    processor="cortex-a35",
    parameter_bytes=2_540_000,
    workspace_bytes=453_900,
    max_top1_drop=0.025,
    max_relative_l2=0.225,
)
report = convert_pruned_checkpoint(
    "image.pth", "image_deploy",
    fit=["train_a.npy", "train_b.npy"],
    validation="selection.npz", policy=policy,
)
print(report["selected"], report["parameters"], report["workspace"])
```

- `processor` 选 `cortex-a35` 或 `cortex-m7`，用于给候选方案排序。请按目标芯片实际能力配置 C 编译器、NEON 或 DSP。只对[已测量的卷积形状和安全连接](algorithms.md#joint-pruning)尝试改写，其他层保留原结构。仅接收 `torch_graph_v1` 单输入 NCHW、输出 `[1, 类别数]` 的分类图。导出配置固定为动态 INT8、逐行 MaxAbs、`optimize="flash"` 和整数重定标。
- `fit` 使用与部署预处理相同的浮点输入，可提供单个文件或最多 16 个分片。按顺序最多读取 512 帧。`validation` 提供独立 `.npz`，含浮点 `inputs` 和整数 `labels`。使用至少 32 帧、最多 512 帧的偶数样本，大图会进一步限制数量。前后两半均需代表部署类别，前半筛选，后半只能否决。最终评估另留测试集。
- 例中的两个字节数分别限制参数区和单实例工作区。另核算链接代码、输入输出和栈。`0.025` 允许相对原动态 INT8 少答对 2.5 个百分点，`0.225` 允许整体输出分数的相对 L2 偏差达到 22.5%。这些是示例阈值，不能保证新输入的精度。
- 目标目录必须是新目录。生成 C 包、`selected.pth` 和 `pruning.json`。查看 `selected` 中的图节点编号、候选方式、目标删除比例以及 `indexed` 中实际启用索引内核的层。若没有候选通过且原图符合预算，`selected` 为空。若原图也超限，转换器报错并放弃发布。原文件保持不变。

<a id="cnn-features"></a>
### 按检查点确认可用功能

| 检查点的结构声明 | 预期结构 | 额外选项 |
|---|---|---|
| `cnn_voice_v1`、`cnn_voice_gap_v1` | 三段 Conv1d、BN、ReLU、最大池化，展平或全局平均后接两个线性层 | 剪枝、蒸馏、静态校准、权重缓存 |
| `cnn_voice_rep_v1`、`cnn_voice_features_v1`、`cnn_voice_rep_features_v1` | 同一骨干，依声明加入可合并卷积分支、恒等残差或通道注意力 | 同上，具体配置由检查点提供 |
| `rnn_tanh_v1`、`lstm_ifgo_v1` | 单层单向 tanh RNN 或标准 LSTM，末状态接线性分类头 | 剪枝、蒸馏、一或两步输入投影 |

某些裸权重能匹配内置布局。仍要核对训练时的连接、激活和输入长度。时域 CNN 缺少宽度时可用 `--input-length` 补充，循环模型用 `--seq-length`。若无法确认结构，请用[原模型定义](#custom-checkpoint)捕获。

### 准备校准与验证数据

使用与训练一致的预处理。`.npy` 可存一批输入，`.npz` 使用 `inputs` 和可选的 `labels`。标签为长度 `N` 的整数数组，类别编号从 0 开始。浮点输入使用训练数值范围，`uint8` 输入使用导出时指定的步长与零点。

通用图保留单样本的维度顺序。例如输入是 `[1,3,32,32]` 时，准备 `[N,3,32,32]`，也可以按相同顺序展平为 `[N,3072]`。内置时序 CNN 输入为 `[N,C,L]`，循环分类器验证输入为 `[N,T,F]`。

**从训练数据中取代表性样本做校准，另留独立样本做验证。** 没有标签时，只能判断两份模型是否给出相同预测，不能判断哪一份更准确。

<a id="static-calibration"></a>
### 选择静态激活校准

在**量化与导出**选择 `int8` 或 `both`，通用前馈图还可选 `int16`。展开**量化与校准**，把**激活量化**设为**静态 · 校准数据**，选择数据文件。默认读取前 256 个样本。样本按类别排序时，请先打散或自行选取代表性子集。没有代表性数据，或输入范围随场景变化很大时，优先用动态量化。

| 模型 | 可选方法 | 运行时行为 |
|---|---|---|
| 通用前馈图 | 默认 MinMax。INT8 或 both 还可选[范围搜索](#lp3)或[输出重建](#output-reconstruction)，使用 `.npy` 或 `.npz` | 固定卷积、Linear 的输入步长，逐通道深度卷积按输入通道定标。INT8 还会固定 Abs、SiLU 的输入步长，可配合整数重定标 |
| 内置时序 CNN | MinMax 或均衡校准 | 可为卷积和第一层全连接生成定点系数 |
| 含 RNN、GRU 或 LSTM 的图、内置循环分类器 | 保持动态 | 隐藏状态随时间变化，输入和隐藏态逐步定标 |

```sh
python ai_baseon_c/tools/convert_model.py cnn.pth --output-dir build/static --precision int8 --activation-policy static --calibration-data train.npz --calibration-samples 256 --bundle-runtime
```

**通用图如何定标？** 工具在 CPU 上逐个样本执行已解析的 FP32 图。对每个待量化节点，观察其输入绝对值在所有校准样本上的最大值 $M$，写入步长 $s_x=\max(M/L,10^{-12})$，其中 INT8 的 $L=127$，INT16 的 $L=32767$。校准不需要标签。可在 `manifest.json` 的 `activation_calibration` 中检查实际使用的样本数、输入摘要、`input_scales` 和 `zero_range_channels`。若有通道始终为零，应检查样本覆盖面。遇到计算量上限时，可减少样本数或先筛选子集。

**静态定点计算。** 对接入整数重定标的卷积和 Linear，导出器用完整的整数输入范围检查乘数和舍入结果能否分别放入 32 位。查看 `activation_calibration.affine_bounds` 的 `gain_int32` 与 `rounded_int32` 即可了解检查结果。通过检查时自动采用较短的计算路径，乘积和偏置相加仍用 64 位。没有通过的步骤继续使用宽整数。两种路径都采用中点取偶和饱和裁剪，无需设置额外开关。

**怎样检查饱和？** 例如校准峰值为 2.54，步长为 0.02。部署时 +3.0 会被截到编码 127，还原后仅为 2.54。请用包含强信号、弱信号和异常幅值的独立数据比较动态和静态结果。若关键类别召回下降，补充相应训练样本重新校准，或改回动态量化。

<a id="lp3"></a>
#### 用 LP3 平衡静态激活的舍入和截断误差

如果少数较大的激活值拉宽了量化范围，绝大多数小值会挤进少量整数编码。可在工作台选择 **静态 · 校准数据 → 校准方法 → L3 误差最小化**，提供与部署预处理一致、无需标签的校准样本。使用命令行时，可以同时给出一份独立的验收集。

```powershell
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/lp3 --precision int8 --integer-rescale --activation-policy static --calibration-data train.npy --calibration-method lp3 --verify-data eval.npz
```

对共享一个步长的中间激活，转换器从观测绝对峰值的 100% 到 50% 每次降低 1 个百分点。每个候选范围 $T$ 对应步长 $s=T/127$。设直方图第 $j$ 桶的绝对值中心为 $x_j$，样本数为 $n_j$，则选取下式最小的范围。相同时保留较大的范围。

$$
L(T)=\sum_j n_j\left|s\min(127,\operatorname{RNE}(x_j/s))-x_j\right|^3
$$

RNE 表示就近舍入，恰好在中点时取偶数。三次方使较大的截断误差获得更高权重。搜索在电脑端完成，使用有界抽样和 2,048 桶直方图。模型入口、逐通道深度卷积的独立步长和有界门函数保留原有定标规则。搜索不会增加推理时的参数或计算步骤。校准结果见 `manifest.json` 的 `activation_calibration.lp3`，其中 `range_before_after` 记录调整前后的范围。

LP3 与输出重建二选一。极端输入仍可能饱和。请用同一批独立样本和 MinMax 进行比较，核对任务指标和关键类别的召回，再选择部署包。

<a id="output-reconstruction"></a>
#### 让卷积和全连接层的输出更接近 FP32

如果静态 INT8 的误差较大，先保留一份 MinMax 导出包，再在**校准方法**选择**输出重建 · 无需标签**。适用于含有可量化 Conv1d、Conv2d 或 Linear 的通用前馈图，精度选 `int8` 或 `both`。至少提供 16 个有代表性的训练样本。推荐先用 256 个，保持预处理、输入步长和零点与部署时一致。下面的命令假设输入是默认的 UINT8 编码，实数值为字节值除以 255。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/minmax --precision int8 --optimize balanced --activation-policy static --calibration-data train.npz
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/reconstruct --precision int8 --optimize balanced --activation-policy static --calibration-data train.npz --calibration-method reconstruct
```

1. 例如一个权重除以步长后等于 3.4，通常会编码成 3。若其他权重的舍入已经让该通道的输出偏低，改用 4 有机会抵消这部分误差。工具在 PC 上保留 MinMax 激活步长和所选权重步长，只试相邻的编码。
2. 工具按样本将每层采集到的输入分为拟合和复核两组，只有两组的局部输出误差都下降，才接受该通道的改动。额外开销发生在转换时。部署包沿用相同的权重格式、工作区和推理接口。`both` 的 FP32 权重保持原样。
3. 在 `activation_calibration.reconstruction` 检查每层改动数 `changed_codes` 和复核误差 `check_mse_before/after`。共享权重或超出主机计算预算的层会标记 `skipped`，保留原舍入。若没有合适的层，请使用 MinMax。
4. **用另一批有标签的数据比较准确率、关键类别召回和误报。** 局部误差只反映该层的近似效果，不能保证分类结果。若指标下降，保留 MinMax 包，或用动态量化重新比较。不要用测试集选择校准样本或方法。

#### 内置 CNN 的均衡校准

追加 `--calibration-method balanced` 和标签，每个输出类别至少包含 4 个选中的训练样本。工具均衡抽样、搜索激活范围并调整分类偏置。可用 `--calibration-protected-classes` 指定优先保护的类别。每个受保护类至少需要 4 个动态模型预测正确的校准样本，且至少保留一个非保护类。提高召回可能增加误报。

<a id="static-head-profile"></a>
#### 使用已经拟合的分类头

若已有离线拟合的分类头，可在均衡校准中展开**使用已拟合的分类头**，或传入 `--static-head-profile head.json`。该文件必须与模型、权重量化和校准条件匹配。没有配套文件时保持空白。

<details>
<summary>内置时序 CNN 如何使用无符号激活和整数重定标</summary>

内置时序 CNN 由检查点中的结构声明识别，转换器已知各层的连接方式，直接调用 C 运行库。它使用无符号字节，实数近似为 $x=s_x(q_x-z_x)$。同一个网络若通过 `save_graph_checkpoint` 捕获，则按前文的通用图规则导出。内置时序 CNN 无需附加 `--integer-rescale`。

对冻结的 BN，可先把缩放和平移折入卷积。令 $k_c=\gamma_c/\sqrt{\sigma_c^2+\epsilon}$，则折叠后的权重为 $W'_c=k_c W_c$，偏置为 $b'_c=k_c(b_c-\mu_c)+\beta_c$。权重逐输出通道量化并采用零点 0。

$$
a_c=\sum_j(q_{x,j}-z_x)q_{w,c,j},\qquad
y_c\approx s_xs_{w,c}a_c+b'_c .
$$

非负 ReLU 输出可用无符号编码 $[0,255]$，零点为 0。权重需保留符号，对称编码为 $[-127,127]$。若直接将偏置加到整数累加器，应使用 $R(b'_c/(s_xs_{w,c}))$。这里把偏置单独换算到输出单位，避免提前舍入。

动态卷积利用正步长和 ReLU 的单调性。每个通道先在空间位置 $p$ 上取整数最大值，再用少量浮点运算求出整层峰值

$$
M_y=\max\left(0,\max_c\left[s_xs_{w,c}\max_p a_{c,p}+b'_c\right]\right).
$$

正常量程下取 $s_y=M_y/255$，再为本次输入计算各通道系数。全零等特殊情况会为步长设置正下限。静态校准则在转换时固定 $s_y$ 与零点 $z_y$。令 $Q=2^{28}$，把下面两个系数预先写入部署包。

$$
A_c=R(Qs_xs_{w,c}/s_y),\qquad B_c=R(Qb'_c/s_y)+Qz_y .
$$

卷积和第一层全连接可用整数系数完成重定标。

$$
q_{y,c}=\operatorname{clip}\left(R((A_ca_c+B_c)/Q),0,255\right).
$$

这里 $R$ 仍为最近偶数舍入。ReLU 输出的零点为 0，带负值的全连接激活需保留零点。最后的分类分数为浮点值。转换器会检查定点运算范围，遇到溢出风险时请检查校准数据或改用动态策略。

</details>

### 比较剪枝候选

1. 进入**压缩与验证**，先在同一份独立验证集上记录原模型表现。
2. 选择方法和比例，点击**生成优化候选**。比较另一个方法前先点击**恢复原始模型**，防止连续裁剪。
3. 比较任务指标、实际参数字节、MAC 和工作区。需要继续编辑时选择**另存候选 .pth**。最终还要导出并核对所选精度的 C 结果。

| 方法 | 适用情况 |
|---|---|
| L1 范数结构化剪枝、几何中位数剪枝 · FPGM | 分别依据权重大小、滤波器冗余删减通道或隐藏单元，无需校准数据 |
| 结构化剪枝与知识蒸馏 | 用原模型输出指导小模型，至少提供 8 个代表性训练输入 |
| Taylor 剪枝与重建、基于重建的通道剪枝 | 用校准数据评估敏感度或补偿误差，后者仅用于内置 CNN |
| 分类头低秩分解 · SVD | 内置 CNN 的相邻线性层之间没有非线性时，尝试降低矩阵秩 |
| 合并分类头 · 可选分组剪枝 | 内置一维 CNN 的最后两层是连续线性层，且类别数少于隐藏宽度时，可合为一层。动态 INT8 能省去一次中间量化 |
| 非结构化剪枝 | 适合研究权重敏感性，稠密存储和运算量一般不会减少 |

**使用合并分类头。** 仅在选中这一方法时，填 `0` 也会合并两层，但保留所有输入特征。建议先用动态 INT8、逐通道最大绝对值定标导出，单独验证这一步。原分类头中间有一次动态量化，合并后可能改变分数和类别。若必须保留原输出，请恢复原模型。

存储仍紧张时，先恢复原模型，再试填 `12.5`。工具会按每 8 个连续特征一组，去掉约八分之一的组，向下取整。比例只作用于分类头输入。需要 16～128 个有代表性的训练输入，建议先用 128 个，另留一批独立数据验证。分组要求展平长度为 8 的倍数且至少有两组，暂不支持带 ECA 或全局平均池化的分类头。收集特征也要耗时，要在目标设备比较实际延迟。

检查 `manifest.json` 的 `int8_classifier`。其中 `projected` 表示单层稠密投影，`shared8` 表示位图压紧，`stored_columns` 是实际参与点积的列数。静态 INT8 和 FP32 仍按候选文件里的两层执行。请保存包含元数据的完整候选 `.pth`，用独立验证集对比导出的 C 分数、各类召回率和任务指标。需要调整比例时请从原模型重新开始。

<a id="platforms"></a>
## 8. 编译部署包

| 你现在有的文件 | 先做什么 | 接入应用 |
|---|---|---|
| 普通部署包 | 核对下方文件清单，配置 [C99 编译选项](#keil-c99) | 编译 `model.c` 和清单列出的依赖 |
| 模型与 Arm 交叉编译器，尚未确定布局 | 按[联合规划](#joint-plan)输入 RAM、Flash 额度 | 使用选中布局的根目录文件 |
| 已确定布局的 C 包，希望比较不同内核 | 打开 [Arm 编译与调度](#arm-schedule) | 选择满足限制的目标文件 |
| 已有 `schedule.json`、`model.o` 和 `model.h` | 核对 `selected` 与处理器 ABI | 直接链接 `model.o`，同一目标不要再编译 `model.c` |

#### 普通部署包需要哪些文件

先看导出目录里的 `README.txt`。通用图只需编译 `model.c` 并包含 `model.h`。若包内有 `runtime/`，请一并添加 `manifest.json` 中 `bundled_runtime.sources` 列出的源文件，并把 `runtime/` 加入头文件搜索路径。没有附带运行库的专用模型需链接 [C 算子库](../ai_baseon_c/README.md)。

| 文件 | 在应用中的用途 |
|---|---|
| `model.c`、`model.h` | 模型参数、推理实现、输入输出常量、工作区类型和调用接口 |
| `manifest.json` | 核对模型来源、数据布局、量化设置、参数字节和工作区估算，无需嵌入固件 |
| `example.c` | 独立运行示例。已有 `main` 的项目中不要重复编译 |
| `README.txt` | 当前部署包使用的源文件和编译选项 |

<a id="keil-c99"></a>
### 用 Keil 或 GCC 编译 C99 源码

将 `.c` 文件按 **C99** 编译。C++ 项目可以包含公开头文件，模型和运行库仍按 C 编译。已有部署包需要用新版转换器重新导出，替换模型及其配套的 `runtime/`，然后清理工程中的旧目标文件并重新构建。

`auto` 在**编译时**按目标指令集选择内核。请按最终运行的处理器配置编译器。用电脑验证通用图 INT8 时，确认主机支持 AVX2 后可使用 `-mavx2`。用 `-DNN_GRAPH_USE_AVX2=0` 可单独关闭图内的 AVX2 点积。要让二进制兼容没有 AVX2 的主机，还要去掉 `-mavx2` 和其他会启用该扩展的编译选项。Arm 和 RISC-V 交叉编译请采用导出包的目标参数。

| 工具链 | 推荐设置 |
|---|---|
| Keil Arm Compiler 5（armcc） | 在 [µVision 的 C/C++ 选项](https://www.keil.com/support/man/docs/uv4/uv4_dg_adscc.asp)中勾选 **C99 Mode**，或加入 `--c99`。首次接入建议选择 `portable`，先确认标准库和基础推理可用。 |
| Keil Arm Compiler 6（armclang） | 在 C 语言选项中选择 C99，或加入 `-std=c99`。可用 `-pedantic-errors` 检查标准符合性。 |
| GCC、Clang | 使用 `-std=c99 -pedantic-errors`，按部署包说明设置目标内核和浮点参数。 |

保留编译器默认的结构体对齐。不要用 `#pragma pack(1)` 包围模型头文件，也不要对运行库强制一字节打包。按模型头文件声明工作区，由编译器安排对齐。若错误中出现 `model_workspace_exceeds_ram_budget_t`，说明目标平台上的实际工作区超过了导出时设置的 RAM 上限。请调整内存计划或核实可用内存后重新导出。

老工具链还需要提供 `<stdint.h>`、`uintptr_t`、64 位整数和模型所用的单精度数学函数。遇到数学符号缺失时，先检查是否使用了裁剪版运行库。若缺少 DSP 或 NEON 专用头文件，请用 `--runtime-target portable` 重新导出。

**目标设置**　`auto` 按目标编译器能力选择内核，`portable` 强制使用通用 C。指定平台可参考 [Arm 目标与编译参数](#arm-targets)和 [RISC-V 指令集与 ABI](#riscv)。

**浮点设置**　目标需要 IEEE 754 单精度浮点及数学库。GCC 使用 `-ffp-contract=off -fno-fast-math`，链接时保留 `-lm`。运行环境采用最近偶数舍入，保留次正规数。默认使用标准数学路径。窗口索引、通道系数和连续逐元素运算的优化随导出自动生效。更新转换器后请重新导出并编译 `model.c`，已有的部署包不会自动改变。

**可选快速数学**　如果性能分析显示指数运算占用较多时间，可统一添加 `-DNN_FAST_ACTIVATIONS=1`。它会改变 Softmax 和 LogSoftmax 的指数实现，也会影响 Sigmoid、SiLU、Tanh、Softplus 等激活。快速模式下，标准 GELU 在 $|x|<6$ 时用六段七次多项式近似正态分布尾概率，在区间外使用饱和值。请在主机和目标使用相同的宏与浮点选项，对比整网延时、最终分数、接近决策阈值的样本和代码大小。只在末尾使用少量类别的 Softmax 时，通常可保留默认设置。

<a id="joint-plan"></a>
### 只按可用 RAM 和 Flash 联合规划

**有原始 PyTorch 卷积或全连接计算图时优先使用这一入口。** 它在电脑上为同一张图生成不同的工作区布局，分别编译多种内核，再检查每个组合是否能放下。设备只需要一块连续工作区和所选模型。无需输入物理地址、存储区名称、内存数量或链接脚本。

适用于单实例、单次推理、动态 INT8 整数重定标的 `torch_graph_v1`。图中至少需要一个可重定标的 Conv1d、Conv2d 或 Linear。只有末层浮点输出的单个 Linear 通常没有可规划的中间累加区。只有导出的 C 包或使用静态重定标时，请用[固定布局调度](#arm-schedule)。

| `--core` | 指令与浮点配置 | GCC 程序名 |
|---|---|---|
| `m4`、`m7` | Thumb，DSP，硬浮点，分别用 `fpv4-sp-d16`、`fpv5-d16` | `arm-none-eabi-gcc` |
| `a7`、`a9` | AArch32，Arm 状态，NEON，硬浮点，分别用 `neon-vfpv4`、`neon` | `arm-none-eabi-gcc` |
| `a35`、`a53` | AArch64，Advanced SIMD，AAPCS64 | `aarch64-none-elf-gcc` |

上述配置限小端。交叉编译器目录中还需要同前缀的 `objdump`。桌面端会随内核切换默认编译器，手工指定的路径会保留。核对处理器实际支持的扩展、浮点 ABI 和固件编译参数。配置不匹配时请使用普通源码导出。

#### 桌面版

1. 导入模型，选择 INT8、动态激活和自动平台，检查输入步长、零点和权重步长估计方法。打开**工具 → RAM 与 Flash 联合规划**。联合搜索要求启用整数重定标，使用当前模型，包括尚未另存的结构调整。
2. 输入可分给模型的 **RAM 和 Flash**，单位 KiB。核对处理器和 Arm GCC 路径。可选的栈上限按字节填写，属于 RAM 内的附加限制。首次留空计时文件，选择新输出目录，点击**开始规划**。
3. 如果只需一份可编译、满足模型预算的初始方案，使用根目录的 `model.o` 和 `model.h`。若要比较速度，按照下面的步骤测量一次，再以相同设置导入计时 JSON，使用另一个新输出目录。

#### 预算怎么算

请先从芯片容量中扣除系统、应用、共享库、外部调用栈和中断预留。若有多块不连续的 RAM，确保模型工作区能在一块连续内存中放下。软件不会跨存储区拼接缓冲区。

- **RAM** 包括按 Arm ABI 对齐的工作区、一帧 UINT8 输入和 FP32 输出、目标文件的可写静态段、模型内部栈估算。输入按 4 B 对齐。若调用 FP32 输入入口或同时缓存多帧，需另外预留增加的空间。
- **模型栈** 采用 GCC 栈记录，将生成代码各静态函数的帧大小向上对齐至 8 B 后求和。这会重复计入不会同时运行的函数，可能筛掉实际可用的方案。栈大小不确定的候选不进入测速。无需再从模型 RAM 额度中重复扣除这项估算。
- **Flash** 计入目标文件中需要装载的代码、权重、常量和数据初值。可写初值也占 RAM。每个非空段按其对齐要求预留最多的填充字节。最终仍需用固件链接映射和设备任务栈高水位验收。

#### 命令行与测速

例如应用为模型留出 24 KiB RAM 和 144 KiB Flash。命令行按字节计数，默认 M4、`-O3`、输入步长 1/255、零点 0。若编译器不在 PATH，请补充 `--compiler`。可以使用 `--core m7`、`--level O2`、`--stack-bytes`、`--input-scale`、`--input-zero-point` 和 `--weight-scaling`。Windows EXE 支持同名的 `--joint` 入口。

```sh
python ai_baseon_c/tools/convert_model.py --joint model.pth --ram-bytes 24576 --flash-bytes 147456 --emit-trials --output-dir build/joint
python ai_baseon_c/tools/convert_model.py --joint model.pth --ram-bytes 24576 --flash-bytes 147456 --timings build/joint/timings.json --output-dir build/selected
```

两条命令之间需要在目标设备上采集周期。首次命令省略 `--emit-trials` 时只发布初选方案及报告。软件不会自行连接或改写开发板。

<a id="prediction"></a>
#### 初选结果怎么看

打开 `schedule.json`，先看 `selected`，再看 `prediction`。联合规划先排除超预算的目标，优先选择少重算、少复制的布局，然后在同一布局中比较内核。预测在电脑端执行，无需上传模型或连接设备。

- `predicted` 表示根据历史数据换了内核。`baseline` 是原方案。候选的 `relative_cycles` 以基准为 1，0.95 表示预计少用约 5% 周期。它不代表测得的周期数。
- `retained` 表示模型适用，但预期收益不足或不满足切换条件。`fallback` 表示处理器、编译器或网络超出校准范围。两种情况都保留可行的基准。加 `--no-prediction` 可直接生成基准作对照。

当前预测适用于 `-O3` 下的 Cortex-M7 配 Arm GCC 14.3.1，以及 Cortex-A35 AArch64 配 Arm GCC 11.2.0。限单样本、2 至 4 层全连接、层间 ReLU、末层 5 个输出、无重算的动态 INT8 网络，具体尺寸限制见[技术手册](algorithms.md#arm-predictor)。其他模型沿用原有调度。外部存储、缓存与时钟配置可能改变排序。导入合格的实测记录后，直接按实测选择。

| 文件 | 使用方法 |
|---|---|
| `schedule.json` | `layouts` 记录每种布局的重算通道和复制开销。`candidates` 逐项给出容量、编译选项和超限原因。`selection=provisional` 表示未测速，预测依据见上文 |
| `trials/<id>.o` | 仅包含合格且去重的目标。每次只链接一个。按该项的 `layout` 取 `layouts/<layout>/model.h` 并使用相应的工作区大小，不能给所有目标套用初选头文件 |
| `timings.template.json` | 复制为 `timings.json`，沿用下节的设备、输入、输出哈希、重复性和保护值检查。各候选至少 5 个同序输入，所有布局的输出必须与同一份主机 C 参考一致 |
| 第二次导出的根目录 | `selection=measured` 默认选实测中位周期最少的组合。并列时依次比较 P95、RAM 和 Flash。最终链接 `model.o` 或用 `@flags.rsp` 编译根目录的 `model.c`，二者选一 |

**用少量时间换取更小的固件。** 导入实测 JSON 后，可将“允许延迟增加”设为 1 到 5，命令行对应 `--latency-slack-pct 3` 等选项。例如设为 3 时，候选的中位周期和 P95 都不能超过最快候选相应值的 103%。在合格方案中先选 Flash 最小的，再比较 RAM。默认值 0 保留最快方案。`measurement.fastest` 与 `selected` 分别记录最快和最终选择的编号。请另取一批输入，在最终链接位置复测。

联合搜索有意限制候选数量。它比较可行的原位、直写和复制布局，并在工作区上限附近、中间和接近最小用量处试算重算比例。只有具备相应算子条件的层才会比较打包列数、通道组、窗口和池化融合。预算、模型、编译器或候选发生变化后重新生成模板。最终结论限于已测组合和输入，不保证覆盖所有可能布局。

<a id="deployment-budget"></a>
### 设置部署预算

在 `--optimize speed` 模式下，适合的动态 INT8 点卷积可以复用工作区中的累加值，同时计算多个输出通道。只设参数数组上限时仍可启用。若显式设置栈预留，则至少需要 8,192 B。设置设备 Flash 总量时保留保守路径。请检查最终链接体积和实测栈水位，工作区不变也可能需要更多栈。

先看你手头的数值代表什么。**模型可用空间**用于已扣除其他占用的推理额度。**从设备总量估算**用于芯片标称容量或为整个应用分配的容量，允许只填一项。桌面填 KiB，命令行和 MCP 填字节。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --plan --device-ram-bytes 65536 --device-flash-bytes 262144 --reserved-ram-bytes 8192 --reserved-flash-bytes 32768 --stack-bytes 2048
```

在设备模式下，规划器先扣除应用预留、栈和新增的输入输出，再为推理选择方案。模型上限与设备上限同时指定时取更严格的约束。运行 `--plan` 查看 `resources`，导出时保留相同参数。核算口径如下。

- 已知 RAM = 并发实例数 ×（单份对齐工作区 + 流状态 + 浮点输入 + 浮点输出）+ 应用预留 + 栈预留 − 已计入应用预留的输入输出。报告各项已按实例数汇总。每个浮点元素计 4 B，采用常规调用示例的缓冲区约定。这里估算的是数据缓冲区，即使选择 INT8 权重，默认接口仍可使用浮点输入。
- 输入已由应用提供时可选 **复用输入缓冲区** 或 `--reuse-input`，输出对应 `--reuse-output`。预留的 RAM 必须覆盖全部已复用缓冲区。复用表示复用调用方的分配，输入、输出与工作区仍须互不重叠。栈单独填，未填时峰值未知。
- 已知 Flash = 共享参数数组 + 应用预留。固件指令、链接对齐和库函数需按最终工程复核。`within_known_limits` 只表示所填上限内的已知用量未超限。`exceeded` 时查看 `ram_shortfall_bytes` 与 `flash_shortfall_bytes`，更改容量后可能选中不同方案。没有完成链接和实测栈水位时，无法判断整机能否运行。

#### 只限制模型自身

工作台用 KiB 填写 Flash、SRAM 容量和各自的预留量，1 KiB 等于 1,024 字节。**应用到导出**后，本次工作台会话的后续导出都要满足剩余容量。重新打开预算窗口可修改或**解除限制**。仅点击**检查预算**不会改变已启用的限制。单独导出[动态 INT8 整数重定标](#q28) 时，预览和导出都按可用 SRAM 选择保留或重算点积。

命令行直接传入扣除预留量后的**可用字节数**。两个选项可单独使用。下例允许参数数组使用 256 KiB，单份工作区使用 64 KiB。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/limited --precision int8 --flash-budget-bytes 262144 --ram-budget-bytes 65536
```

超限会报告所需量和超出字节数，并取消本次导出。成功时可在 `manifest.json` 的 `deployment_budget` 中核对结果。

- **Flash** 只统计部署参数数组，含权重、偏置、步长等。还要为推理代码、只读配置、对齐和应用程序预留空间。
- **RAM** 默认计算一份单次工作区。选择连续流后计算包含状态的完整上下文。每个并发实例独占一份上下文，常量由所有实例共享。指定上限后，C99 编译期检查还会核对目标编译器的 `sizeof`。请单独预留输入输出、栈、堆和其他任务的空间。

例如两路独立的有状态会话，分别使用两块互不重叠的内存。每块提供 64 KiB，不能将两块拼成一个 128 KiB 连续数组。这里给出的容量应已扣除起始地址对齐和系统预留。

```sh
python ai_baseon_c/tools/convert_model.py stream.pth --plan --usage stream --instances 2 --ram-region 65536 --ram-region 65536
```

导出时保留相同选项，把 `--plan` 换为 `--output-dir build/stream`。`--usage once` 表示单次调用。`stream` 仅适用于提供[流式接口](#streaming)的图。总预算 `--ram-budget-bytes` 和多个 `--ram-region` 同时提供时，两者都要满足。工作台的预算窗口可选择调用方式和并发数，独立分区使用命令行指定。

在规划 JSON 中查 `memory.arena.peak_live_index` 和 `largest_peak_buffers`，可以看到峰值时最大的八块缓冲区。编号对应图节点，偏移量以字节计。已共享的存储只算一次。该表只描述图的复用区，完整上下文还可能包含流状态和其他成员。

#### 链接完成后检查地址分布

在已设置 `PYTHONPATH=ai_baseon_c/tools` 的源码环境下运行。下列地址是示例，请按链接脚本填写每个存储区的名称、起点和容量。

```sh
python -m model_converter.elf_memory firmware.elf --region FLASH 0x08000000 1048576 --region RAM 0x20000000 131072 --alignment 8
```

工具读取裸机 ELF32/64 可执行文件的 `PT_LOAD` 段，以物理地址作为装载地址，以虚拟地址作为运行地址。`load_bytes` 包含初始化数据的存储副本，`runtime_bytes` 包含零初始化区，`occupied_bytes` 是同一地址区间去重后的并集。静态工作区已经在段中时不要再加一次。若有未覆盖地址，`unmapped_bytes` 大于零并返回退出码 3。地址重映射、单独预留的栈或 DMA 缓冲区仍需核对链接脚本。`largest_aligned_gap_bytes` 仅表示段之间的对齐空隙。

<details>
<summary>如何降低 RAM 使用或用 RAM 换取速度？</summary>

- 通用图在导出时自动安排内存。一个张量的最后一次读取结束后，空出的区域可用来存放其他张量、INT8 编码、SiLU 表或循环层临时数据。分支共享的输入要等到最后一个分支读完。INT16 编码放在独立的 `int16_t` 数组中，各投影按生命周期复用。空间不足或无法节省时保留独立缓冲，设备端无需运行分配器。
- 查看 `workspace_peak_node` 和 `quant_scratch_node` 定位峰值来源。`scratch_offsets_bytes` 记录复用区域相对 `arena` 起点的字节偏移。`scratch_reuse_bytes` 是与单独分配临时数组相比减少的成员字节，结构体末尾对齐可能使实际差值不同。
- 内置 INT8 CNN 默认直接读取常量。`--cache-policy copy --cache-budget-bytes 1024` 最多为完整卷积层的权重副本预留 1,024 字节，另有初始化标记和对齐开销。`packed` 在自动目标下为适用的 Arm DSP 内核预展开权重，通常需要更多 RAM。
- 含循环层的通用 INT8 图和内置 INT8 RNN / LSTM 均可固定[输入投影步数](#recurrent-projection)。两者的暂存布局不同。通用图复用当前门值区，额外保存下一步点积和输入编码，最终以完整工作区估算为准。内置分类器在两步时额外暂存 $2H$ 或 $8H$ 个 `int32_t`，其中 $H$ 为隐藏宽度。

</details>

<a id="kernel-selection"></a>

### 量化算子如何选择处理器指令

通用图导出时保留默认目标 `auto`，在编译 `model.c` 时指定实际处理器。转换器先根据卷积核、步幅和张量大小筛选可用路径，编译器再根据目标指令集选择实现。同一个部署包可以为不同处理器分别编译。设备端无需探测 CPU、重排整个输入或分配堆内存。

| 实际编译目标 | 可使用的加速方式 |
|---|---|
| 小端 Cortex-M，编译器声明 DSP 和 SIMD32 | INT8 输入在寄存器内扩展为半字，用 `SMLAD` 一次累加两个乘积。INT16 路径用 `SMLALD` 保留 64 位累加范围。整数 DSP 可与软浮点 ABI 一起使用。 |
| Cortex-A7、A9、A35、A53 等启用 NEON 的目标 | 连续卷积窗口一次处理 8 个 INT8 或 4 个 INT16 输出位置。全连接及循环层的输入、状态投影按向量做点积。 |
| NEON 且编译器声明 Dot Product 扩展 | 有符号 INT8 点积每次用 `SDOT` 处理 16 对元素。普通 NEON 目标沿用扩宽乘法，部署时无需为它们开启点积扩展。 |
| 芯来 RV32，启用 Xxldsp | `SMAQA` 每次累加 4 对有符号字节，`SMAQA.SU` 处理有符号权重和无符号输入。适合连续点积，尾部逐项计算。 |
| RISC-V Zve32x 或标准 V 向量扩展 | INT8 点积先扩宽乘法，再以 32 位精度归约。通用图中的连续卷积窗口、部分步幅为 2 的卷积、1×1 卷积也可向量化。具备 64 位向量元素时，INT16 点积可扩大到 64 位累加。 |
| 无匹配扩展、主动禁用加速，或导出时选择 `portable` | 使用通用 C。边界、尾部和不连续窗口也有对应的通用实现。 |

<a id="portable-c99"></a>
### 用同一份 C99 源码部署到多种处理器

在 **量化与导出 → 自动适配或指定处理器** 中选 **通用 C · 标量内核**，或在导出命令中加 `--runtime-target portable`。同一份部署包可以分别交给各目标的 C99 编译器。需要让库按目标编译选项启用 DSP 或 NEON 时，请选 **自动选择后端 · 编译时适配**。

升级工具后，先保留原部署包。沿用原模型、输入约定和校准数据，导出到新目录。用同一组独立样本核对输出，再整体替换 `model.c`、`model.h` 和随包生成的 `runtime/`。量化参数、输入格式和工作区的使用方法保持不变。

- 追求速度时，可先用 `-O3`。标量 INT8 内核会按卷积形状复用相邻窗口的权重。部分长通道的静态 1×1 投影可以一次处理 16 个位置。指定栈预算时，转换器不会主动请求这种扩宽。
- Flash 紧张时，用同一个包试编 `-Os`。定义 `__OPTIMIZE_SIZE__` 的编译器会选择更短的单列循环。对比最终链接文件中的代码和常量，也要检查任务的栈水位。参数表变小后，编译器展开循环仍可能使整个镜像变大。
- `portable` 关闭库中显式的指令集加速。芯片支持哪些浮点、DSP 或向量指令，仍由目标编译参数决定。不要在工程中手工定义编译器的内置宏。

静态 INT8 图中的逐通道乘法可以先读一个门值，再顺序处理整个通道。`manifest.json` 的 `channel_gates.broadcast_input` 记录乘法节点和门值来源。例如键 11 对应值 10 表示节点 11 使用节点 10 的门值。没有这个字段的模型仍可正常运行。详见[标量计算与存储选择](algorithms.md#scalar-c99)。

<a id="dynamic-pointwise"></a>
### 检查动态 INT8 的 1×1 卷积加速

选择动态 INT8 和速度优先构建，目标选自动、Cortex-M7 DSP 或小端 AArch64 NEON。无需校准数据或手工重排权重。使用自动目标时，编译参数仍要选对指令集。若 M7 工程未提供内核标识，可为 `model.c` 定义 `NN_GRAPH_M_CORE=7`，同时启用编译器的 DSP 指令支持。

打开 `manifest.json` 的 `dynamic_pointwise`。`m7_pair` 和 `a64_panels` 分别列出两类候选节点。`planned_groups` 按层给出首遍保留区的预计分组。例如 `{"4": 2, "3": 1}` 表示两次处理四个通道，再处理三个，共 11 个。其余需要重算的通道另见 `q28.dynamic_buffers`。这份计划用于核对导出结果，实际执行还取决于指令集、数据范围和可用空间。没有该字段时工具会沿用常规路径。

`workspace_extra_bytes` 为零表示并行计算借用已有空间，`dynamic_neon.quad_panel_bytes` 中的临时用量无需重复分配。任务栈和代码体积可能增加。若二者受限，导出时填写栈或 Flash 预算，工具将避开这组特化。部署前请按正式编译配置复核栈水位。详见[工作区复用原理](algorithms.md#dynamic-pointwise)。

**AArch64 上怎样少做输入重排？** 导出动态 INT8 后，打开 `manifest.json` 的 `dynamic_neon.input_reuse`。工具优先尝试让上游按下游 1×1 卷积需要的顺序写出，其他合适的层仍可在消费端预排。两个开关分别生效。

| 清单字段 | 部署时的行为 | 单独关闭 |
|---|---|---|
| `direct_layouts` | 上游编码时交错相邻通道。`channel_block` 为 2 或 4，表示一次按几个通道组织数据。`in_place` 使用原地址，`contiguous` 借用现有工作区中的连续空闲段。`tail_bytes` 保留普通顺序 | `-DNN_GRAPH_USE_DIRECT_LAYOUT=0` |
| `candidates` | 下游借输出区预排输入。`enabled_by_default` 仅控制这条路径，`repeated_interleave_bytes` 估计可省的重复排列规模 | `-DNN_GRAPH_USE_INPUT_PANEL=0` |

无需修改输入、输出或分配额外工作区。`borrowed_bytes` 是暂借的空间。清单给出编译候选，实际执行还受目标指令集和配置约束。若代码或栈空间紧张，先对 `model.c` 关闭直写，保留其他编译选项，用同一批输入核对分数、整网时延、链接体积和栈水位。要完全禁用两条路径，可同时关闭两个开关。缺少上述字段时无需设置。

**Cortex-M7 上如何检查投影布局？** `dynamic_m7.transpose_offsets_bytes` 给出可借用的转置区，键为消费层编号。若 `m7_direct_layout.edges` 列出了对应层，门控层可直接写出按位置排列的通道数据。`offset_bytes` 为相对工作区内数据区 `arena` 的字节偏移，`panel_bytes` 已包含在工作区内。不要把两个后端的临时区大小相加。若需核对直写的收益，编译 `model.c` 时加 `-DNN_GRAPH_USE_M7_FEED=0`，保留 DSP 点积和消费端预排。用相同的输入检查分数、链接体积和栈水位。

<a id="arm-static"></a>
### 检查静态 INT8 的 Arm 加速路径

1. 在 **量化与导出** 中选择 INT8 和静态激活量化，提供与实际输入分布相近的校准样本。校准与验证请分开取样。已有部署可以保留原来的输入类型、零点和步长。
2. 导出后打开 `manifest.json`。`arm_convolutions.candidates` 给出卷积节点编号和候选内核。支持 Arm 特化的包还保留 `arm_channel_gates` 字段，已有脚本可以继续读取。
3. 用目标编译器构建整个部署包。候选能否启用还取决于指令集、编译选项和定点范围。若要比较，保留同一份 `model.c`，只在对照组增加 `-DNN_GRAPH_SPECIALIZE=0`。这个开关关闭本组按层特化，基础 DSP 和 NEON 仍可使用。
4. 固定输入、时钟和缓存设置，对照全部输出分数、整网耗时、链接体积和任务栈水位。工作区大小不包括调用栈。若资源更紧，导出时填写栈预算或选择优先减小 Flash。具体条件见[内核选择规则](algorithms.md#static-arm-conv)。

**需要逐字节复现时**，请归档整个导出目录。重新校准还要固定校准样本顺序、预处理、PyTorch 版本、设备和线程配置。CPU 并行归约次序变化会影响浮点统计值，进而改变整数倍率。使用 MKL 时，可在启动应用或调用命令行前把 `MKL_NUM_THREADS` 和 `OMP_NUM_THREADS` 设为同一个正整数，并记录程序中显式设置的线程数。跨机器重新导出后，比较 `model.c` 的 SHA-256 和验证集逐样本输出。总正确率相同也可能有个别预测互换。

<a id="arm-targets"></a>
### 如何指定 Arm 目标

在 **量化与导出 → 自动适配或指定处理器** 选择导出方式。需要对照设备计时，可以在自动导出后继续做实测优化。

| 你掌握的信息 | 操作 | 获得的结果 |
|---|---|---|
| 已有工程，想让同一份 C 源码适配不同平台 | 保留 **自动选择后端 · 编译时适配**（`auto`） | 转换器根据算子和张量形状保留候选。目标编译器按指令集和优化选项选择内核，不依赖导出电脑或 USB 设备。换处理器要重新编译 |
| 已确定核心和工程配置 | 在同一下拉框指定处理器，核对可选的 **整数运算** 和 **浮点单元与调用约定** | 随包给出目标配置和编译选项。显式选择可以消除核心识别歧义，仍需匹配芯片和链接库 |
| 已有目标 Arm 设备，可重复测量 | 对自动导出的动态 INT8 图点 **实测优化 · Arm…** | 先生成一组目标文件，再读入设备计时，交付通过检查的 `model.o` 和 `model.h`。软件不连接设备或写入固件 |

图部署包的 `manifest.json` 在 `backend_schedule` 中记录导出选择。编译后查看 `schedule.json` 的 `compiled_dispatch`，其中 `backend` 表示编译时后端，`core_hint` 表示 M 系列调度提示，`gates` 列出编译允许的优化。具体层还要满足形状、容量和边界要求。

核心名不限定芯片厂商。选择 M4、M7、M33 后，**沿用工程的 FPU 和 ABI** 保留目标工程已有的浮点编译和链接选项。此时清单中的 `arm_fpu`、`arm_float_abi` 均为 `project`。部署包 `README.txt` 的 `<project-float-flags>` 是占位符，手动编译时必须替换为工程实际使用的选项，例如 `-mfloat-abi=soft`，或者经过确认的 `-mfpu=fpv5-sp-d16 -mfloat-abi=hard`。

| 核心 | 桌面端默认选择及等价命令行目标 | 需要核对的选项 |
|---|---|---|
| Cortex-M0+、M3 | `cortex-m0plus`、`cortex-m3`，标量、`soft` | 不提供 DSP 和硬件浮点选项 |
| Cortex-M4 | `cortex-m4-project`，DSP，浮点配置沿用工程 | 无 FPU、单精度 FPU 均可使用。关闭 DSP 可选 `cortex-m4-no-dsp-project` |
| Cortex-M7 | `cortex-m7-project`，DSP，浮点配置沿用工程 | 确认是否支持硬件单精度、双精度，或只使用软浮点 |
| Cortex-M33 | `cortex-m33-project`，DSP，浮点配置沿用工程 | 核对芯片是否实现 DSP 扩展，无 DSP 时选标量。按需使用单精度 FPU |
| Cortex-A7、A9 | `cortex-a7`、`cortex-a9`，AArch32、NEON、`hard` | 只有 VFP 时关闭 NEON。没有浮点单元时先选标量，再选软浮点 |
| Cortex-A35、A53 | `cortex-a35`、`cortex-a53`，AArch64、Advanced SIMD | 遵循 AAPCS64，使用 32 位系统时改用 `auto` 和系统工具链 |

**先看芯片，再看固件工程。** DSP 负责整数乘加，FPU 处理浮点计算。即使输入权重都是 INT8，步长计算、舍入和输出分数也可能使用 FPU。关闭 DSP 可以保留 FPU，没有 FPU 的 M4 也能使用整数 DSP。单精度 FPU 不会把模型中的所有 `double` 计算变成硬件指令。

- `--arm-backend dsp|scalar|neon` 选择整数后端，`--arm-fpu none|single|double` 选择可用浮点精度。AArch32 的 NEON 需要对应的浮点硬件。
- `--arm-float-abi hard|softfp|soft` 要与固件及链接库一致。`hard` 允许用浮点寄存器传递合适的函数参数。`softfp` 同样可执行硬件浮点指令，传参采用基础调用约定。`soft` 使用编译器和运行库提供的软件浮点例程。没有浮点硬件时选择 `none`，工具会选 `soft`。不要混用 `hard` 和基础调用约定的目标文件。
- 选了硬件浮点，启动代码就要在第一次使用浮点指令前启用 FPU，RTOS 也需按端口要求保存浮点上下文。芯片规格、启动代码和预编译库仍需在工程中核实。浮点参数含义见 [GCC Arm 选项](https://gcc.gnu.org/onlinedocs/gcc/ARM-Options.html)。

**示例**　Cortex-M4 使用标量整数运算，保留单精度硬件浮点和 `hard` 调用约定。以下命令从仓库根目录执行。将 `model.pth` 换成自己的文件。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --runtime-target cortex-m4 --arm-backend scalar --arm-fpu single --arm-float-abi hard --plan
python ai_baseon_c/tools/convert_model.py model.pth --runtime-target cortex-m4-no-dsp --output-dir export_m4
```

两条命令使用相同的配置。使用 CLI 时，`cortex-m4`、`cortex-m7`、`cortex-m33` 是带明确参数的预设，分别指定单精度 `hard`、单及双精度 `hard`、`soft`。如需保留工程配置，请使用表中带 `-project` 的目标。

**编译与链接要分别核对。** 部署包的 `README.txt` 提供命令，`manifest.json` 的 `bundled_runtime` 记录 `arm_cpu`、`arm_backend`、`arm_fpu`、`arm_float_abi`。自动构建可直接读取以下两个数组。

1. 用 `arm_gcc_target_flags` 编译 `model.c` 和包内所有运行库源文件。禁用 M4/M7 的 DSP 时，编译器使用 Armv7-M 标量指令集和对应内核的调优参数。指定浮点预设时会给出对应选项。使用 `project` 时请为编译和链接都补上工程实际的浮点参数。该组合请单独编译，关闭链接时优化（LTO）。
2. 用 `arm_gcc_link_flags` 链接已有目标文件。标量 M4/M7 保留 FPU 时，GCC 需要按真实 CPU 选择匹配的 Thumb 浮点运行库。不要在链接步骤重新编译模型。可在同组选项下用 `-print-multi-directory` 核对运行库目录。
3. 要求整个固件都不含 DSP 时，还要反汇编最终 ELF 检查启动代码、HAL 和预编译库。仅选择 `portable` 关闭的是 AI4C 提供的显式整数加速内核，编译器仍可使用工程允许的指令。

**如何区分 M4 与 M7**　优先使用工程传给 `model.c` 的 `NN_GRAPH_M_CORE`（`4`、`7` 或通用调度 `0`），其次读取该文件编译时可见的 CMSIS `__CORTEX_M`。两者都没有时，启用 DSP 和双精度浮点的 Armv7E-M 在非尺寸优化构建中使用 M7 调度。单精度 M4 和 M7 可能给出相同的能力宏。此时保留通用 DSP 路径，已知核心可直接指定。核心提示不会开启未授权的指令扩展，不需要为了调度改变浮点 ABI。

**在 M4 上比较动态 INT8 的速度**　导出 INT8 卷积图，选择 Cortex-M4 和 DSP，用 Arm GCC 8 或更新版本按固件的浮点配置编译。转换器会按形状自动选择内核。要单独对比这项[卷积与重定标优化](algorithms.md#m4-dynamic)，给同一份 `model.c` 加 `-DNN_GRAPH_M4_DYNAMIC=0` 再编译一次。两次保持输入、时钟、存储位置和编译优化等级一致。这个开关保留其他 DSP 加速。`--optimize flash` 和 `-Os` 已经关闭这项优化。

**怎样兼顾速度和程序大小**　先选实际芯片及可用的 DSP、FPU 或向量扩展，保留默认优化即可。转换器会按层尺寸筛选内核，编译器再根据目标指令集决定能使用哪些实现。模型的输入、权重布局和调用接口不变。小型堆叠循环层展开后可能增加 Flash，占用接近上限时，重新导出并选择 `--optimize flash`，或用 `-Os` 编译，再查看链接结果和栈水位。工作区大小不包含函数调用栈。

**核对实际使用的内核**　`q28.kernel_candidates` 表示形状满足哪些条件。最终实现取决于目标指令集、编译宏和编译器。`temporary_stack_arrays_bytes` 只统计局部数组，完整栈占用请查编译器的栈报告或设备实测。需要了解打包、窗口复用或回退条件时，请查[硬件调度](algorithms.md#compiler-dispatch)。

**怎样减少整数与浮点之间的转换**　先检查部署清单的 `optimization.projection_outputs`。某个连接需要浮点输出时，下一层可能要重新编码。对含连续卷积、Tanh 或 Sigmoid 的模型，可以用 `--optimize speed` 对照默认方案，再检查 `q28.paths` 和实际耗时。动态整数重定标仍需为部分通道计算范围和系数。M 系列 DSP 在系数可放入 INT32 时可使用 32 位乘数和 64 位乘积，保留偏置精度与中点取偶的舍入规则。手动截断乘积或将 INT16 点积的累加器改为 INT32 都可能导致溢出。

**如何在自己的设备上比较**　每次只修改一个编译选项，保持时钟、缓存、权重位置、输入和编译优化级别相同。分别比较输出、推理耗时和镜像大小。使用 `-Os` 时，常规卷积优先缩小代码体积。

| 编译 `model.c` 时添加 | 作用 |
|---|---|
| `-DNN_GRAPH_USE_Q28_TILES=0` | 仅关闭整数重定标的深度卷积和步幅 2 专用窗口，回到通用窗口。便于在同一编译目标上对照。 |
| `-DNN_GRAPH_USE_WINDOW=0` | 关闭常规卷积的显式向量窗口、整数重定标专用窗口和小型 FP32 四列窗口。默认 `2` 按形状选择。`1` 保留常规窗口，可用于对照自动四列和整行路径。该开关独立于 1×1 和借用工作区的八列分块。 |
| `-DNN_GRAPH_INLINE_Q28=0` | 关闭小型动态 INT8 图的专用内联调度。Arm Compiler 6 会回到分开调用的卷积与扫描，GCC 会关闭合并池化短图的四列内联窗口。可用相同权重比较速度、Flash 和栈。 |
| `-DNN_GRAPH_INLINE_RECURRENT=0` | 关闭 GCC 在 M4/M7 上对小型堆叠循环层的专用内联，减少多份相似代码。适合单独检查 RNN、LSTM、GRU 的 Flash 开销。不会改变量化位宽或门函数。 |
| `-DNN_GRAPH_DSP_POINTWISE=0` | 关闭 M 系列的 1×1 INT8 通道配对。 |
| `-DNN_GRAPH_DSP_PANEL=0` | 关闭静态整数重定标的 1×1 输入复用。默认 `2` 在识别为 M4 或 M7 且启用 DSP 时自动选择。设为 `1` 允许在其他满足条件的 M 系列 DSP 上试用。 |
| `-DNN_GRAPH_STATIC_PACK=0` | 关闭静态整数重定标的一维卷积打包，省去打包数组。M4 仍可直接用 DSP 计算符合条件的卷积与最大池化。默认 `2` 在 M4 启用 DSP 时自动选择打包。`1` 允许在其他具备 DSP 的 M 系列上试用。此开关不影响动态整数重定标。 |
| `-DNN_GRAPH_DUAL_ROW=0` | 关闭量化全连接及循环投影中可选的双行输入复用。INT8 下 M4 与 NEON 默认允许双行，M7 通常用单行，小型循环层启用专用内联时也允许双行。INT16 下 M4、M7 的 DSP 路径默认从 32、96 项起尝试双行，输入宽度需为 4 的倍数且输出至少 4 项。`=1` 可让 M7 从 32 项起尝试。以体积为优先的 `-Os` 关闭 INT16 双行展开。 |
| AArch64 静态 INT8 的栈预算 | 符合条件的 3×3 降采样层用 288 B 输入面板，3×3 和 5×5 深度卷积用 400 B 局部数组。两者均在栈上，工作区数字不含它们。请测量完整调用链的峰值栈。栈紧张时可关闭下方的 NEON 调度。 |
| `-DNN_GRAPH_NEON_TUNE=0` | 在同一导出图中关闭[NEON 的新调度](algorithms.md#neon-kernels)，保留基础向量运算。适合检查动态 INT8 重定标、无池化整行卷积、1×1 卷积和全连接的实际收益。`--optimize flash` 或 `-Os` 已关闭这组调度。 |
| `-DNN_GRAPH_NEON_TRIPLES=0` | 仅关闭静态 INT8 逐点卷积的[三项合并](algorithms.md#pointwise-reduction)。如果清单有 `neon_pointwise`，可保留其他 NEON 调度，对照目标程序的速度与大小。此开关不改变权重、量化步长或输出值。 |
| `-DNN_GRAPH_USE_DOTPROD=0` | 仅关闭图内显式 `SDOT`，保留基础 NEON。要同时关闭随包运行库的显式点积扩展，给所有相关源文件加 `-DNN_USE_DOTPROD=0`。只有实际处理器支持点积扩展时才能使用 `+dotprod` 编译。 |
| `-DNN_GRAPH_USE_ARM_DSP=0` 或 `-DNN_GRAPH_USE_NEON=0` | 禁用相应的显式图内核。只要目标指令集允许，编译器仍可能将普通 C 表达式编译成 DSP 或向量指令，例如将两个半字的乘加编译为 `SMLABB`。严格禁用时还要约束目标指令集，检查最终反汇编并核对链接库。硬件浮点可独立配置。 |

<a id="arm-schedule"></a>
### 可选的 Arm 编译与调度

当同一模型在不同编译器上表现不同时，可以让工具在电脑上编译几种等价实现。最终固件只链接一种实现。普通 C 导出流程保持不变，设备端无需保存候选、运行测速程序或解析 JSON。

**适用范围**　选择 `auto` 后端，单独导出 `torch_graph_v1` INT8 整数重定标图。卷积支持静态或动态模式，全连接逐层调度支持动态模式。处理器、工具链和 ABI 要求详见[联合规划的配置表](#joint-plan)。早期全连接部署包若缺少候选信息，请先重新导出。

**在桌面版中**打开**工具 → Arm 编译与调度**，选择可信的部署包目录、编译器和处理器。选择目标并指定尚不存在的新目录。首次使用选**自动推荐并生成测速文件**。如需固定默认内核，改选**保留默认方案，生成测速文件**。如只想缩小装载段或单函数栈帧，直接选择相应目标即可。编译在电脑上完成，软件不会连接或改写开发板。

**命令行示例**　先按[第 5 节](#conversion)生成 `build/examples/image.pth`。若编译器未加入 PATH，在调度命令中增加 `--compiler "编译器的完整路径"`。Windows 桌面版也可将下面命令中的 `python ai_baseon_c/tools/convert_model.py --schedule` 换成 `.\AI4C-Model-Studio.exe --schedule`。

```sh
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --precision int8 --integer-rescale --runtime-target auto --output-dir build/image-int8
python ai_baseon_c/tools/convert_model.py --schedule build/image-int8 --core m4 --output-dir build/trial --emit-trials
python ai_baseon_c/tools/convert_model.py --schedule build/image-int8 --core m4 --goal size --output-dir build/small
```

| 目标 | 如何选择 |
|---|---|
| `auto`（默认） | 在预算内按[联合规划](#joint-plan)的条件预测。缺少依据时优先原内核，原内核超限时选可行的最小装载段方案 |
| `default` | 保留原内核。加 `--emit-trials` 可取得不重复的候选文件和空白计时模板 |
| `size` | 比较目标文件中同时标记为 ALLOC 和 LOAD 的段的总字节数，包含只读参数 |
| `stack` | 比较 GCC `-fstack-usage` 报告的最大单函数栈帧，排除含动态栈帧的方案 |
| `measured` | 只根据与本次编译匹配的设备计时和验证记录选速度 |

命令行可加 `--max-load-bytes` 或 `--max-frame-bytes` 限制上述两项。若默认方案超限，`default` 会报错，可改用其他目标。优化等级默认 `--level O3`，也支持 `O2` 和 `Os`。`Os` 仅编译默认实现。重复生成相同目标文件的候选只需测一次。

<a id="measured-kernels"></a>
#### 用整网实测选择标量、DSP 或 NEON

桌面端打开 **实测优化 · Arm…**，选择同一份自动导出的部署包、实际处理器与匹配的 GCC。第一步生成候选，第二步读取计时文件。两步使用相同配置、预算和不同的输出目录。支持 Cortex-M4、M7、A7、A9、A35 和 A53 的预设编译配置。请先检查 `flags.rsp` 和工程的指令集、FPU、ABI 是否一致。需要其他配置时保留 C 包，在自己的工程中测量。

网络较小、通道数较少时，输入打包和水平求和的代价可能抵消并行计算的收益。命令行选项 `--compare-kernels` 可以在同一个部署包上比较不同实现。它适用于已导出的通用动态 INT8 整数重定标图，运行库随包提供，目标选 `auto`，使用 `O2` 或 `O3`。桌面端默认勾选**比较逐层混合调度**。命令行需在生成候选与读取计时的两步都加 `--mix-layers`。关闭它可节约编译和测量时间，只比较整网开关。以下示例用 M7，AArch64 的 A35 改用 `--core a35`。交叉编译器不在搜索路径时，两条命令都加 `--compiler` 指向相同的 GCC。

```sh
python ai_baseon_c/tools/convert_model.py --schedule build/net --core m7 --compare-kernels --mix-layers --emit-trials --output-dir build/trials
python ai_baseon_c/tools/convert_model.py --schedule build/net --core m7 --compare-kernels --mix-layers --timings build/trials/timings.json --output-dir build/chosen
```

1. 先执行第一条命令。没有计时数据时，`auto` 保留默认实现。若想对比的默认目标超过编译预算，请先核对限制。逐个链接 `trials/` 内的目标文件，每次只用一个。`scalar` 在 M4、M7、A35、A53 上限制编译目标并关闭自动向量化，保留浮点 ABI。`portable` 禁用显式加速内核，编译器仍可产生向量指令。`separate` 只拆开可选流水线，`planar` 关闭适用的输入交错或直接供数。`panel` 在默认保留平面布局时单独试用交错打包。以模板中实际存在的候选为准。
2. 将 `timings.template.json` 复制为 `timings.json`，保留 `ai4c_arm_reloads_v1` 格式和编译摘要。固定时钟、内存位置、工具链和输入顺序，第一轮正序、第二轮逆序重载候选。`cores` 填实际测试核数，`loads[轮次][核序号]` 填独立回读对象。每份包含原始回读的 `sha256`、实测 `stack_bytes` 和 `cycles`。`clock_hz` 填 CPU 主频。若计时单位是外设计时器的计数，`counter_hz` 填每秒计数，留空或 `null` 表示每个 CPU 周期计一次。`cycles` 每行填写同一帧三次完整推理的原始计数，不计预热。同一轮比较只能使用一种计时单位。每个候选两轮合计至少五个帧中位数，建议用更多不同输入。
3. 填写模型独立链接的 `image_bytes`（含参数的 `text+data`）、ELF、输入及输出摘要。逐帧核对主机与设备输出的原始字节，验证重复执行和保护区后再填写验证标记。采集方负责确认计数器未回绕、摘要与原始回读相符。`limits` 可限制链接字节数、实测栈或工作区加栈，不限制的字段保留 `null`。另给中断、调用方和输入输出预留空间。
4. 执行第二条命令。在 `schedule.json` 查看 `measurement.shortlist` 和 `selected`。若默认实现合规，切换要求各轮各核的均值范围完全分离、平均时延下降超过 1%、中位数至少降低 2%、P95 最多增加 1%，且配对胜率不低于 60%。若默认超出实测预算，优先选择满足预算的候选。最终链接 `build/chosen/model.o` 并使用同目录的 `model.h`，换一批输入复核。更改编译器、时钟或存储布局后重新测量。

**为什么仍然选择默认内核？** 在 `measurement.candidates` 的 `rejected_by` 查看每个方案没有通过的条件。`compile_budget` 或字节数相关字段表示超出资源上限。`load_order` 表示没有在所有装载和核上稳定领先。`mean`、`median`、`p95`、`paired_wins` 分别表示平均值、中位数、尾部时延或配对胜率未达标。若多个方案都通过，查看 [整网排序规则](algorithms.md#layer-trials)。

**怎样读逐层方案？** 先看 `schedule.json` 中的 `selected`，再到同名候选下查看 `layer_overrides`。其中 `index` 对应导出图中的节点序号，`kernel` 表示该节点可尝试的路径。相同条件的多个节点可能共用一个开关。只有部分节点具备安全替代路径。清单列出候选作用范围，不能据此判断某一帧实际执行了多少次该内核。

| 场景 | 应检查的选项与代价 |
|---|---|
| 空间点很少的 1×1 投影 | `shortc` 试用固定长度 C 循环，AArch64 可增加 `shortvec`。观察向量归约是否抵消收益 |
| 输入是否值得重新排列 | M7 的 `block` 每次转置四个位置，`direct` 在部分层跳过转置。AArch64 的 `reuse` 只在输出组能复用输入时尝试打包 |
| 常规 3×3 卷积恢复浮点输出 | `patch` 将一个邻域复制到栈上供各输出通道共用，`patchlite` 限制暂存，`shared` 限制 GCC 复制函数，`localc` 仅替换该窗口的点积。查看**实测栈**和链接体积 |
| 跨算子流水线 | `partial` 只拆开有完整回退缓冲的部分算子对。`joint` 测试多项改动叠加后的效果 |

个别配置可能生成相同的机器码，工具会按目标文件摘要去重。若只有原有选项，请确认部署包由新版导出、任务形状满足条件、预算允许。更换图或编译开关后，已有计时文件不能复用。即使某一层在微基准中提速，最终决策仍以整网测量为准。

#### 什么时候启用逐层混合调度

在桌面版勾选**比较逐层混合调度**，或在生成测速文件和读取计时结果的两次命令中都加上 `--mix-layers`。使用 `O2` 或 `O3`。M4、M7 可以逐层比较卷积窗口。配置表中的六种内核也能为适用的动态全连接层单独降低一次并行度。关闭逐层比较后仍会评估整网候选。若要强制保留原内核，请选择 `default`。

| 层的特点 | 工具会比较什么 |
|---|---|
| 核宽为 3、5 或 7，横向步幅和膨胀为 1，有完整的连续窗口 | 用 DSP 双半字乘加同时处理两个乘积，或用普通整数乘加，省去字节扩展和组合的开销。边缘和尾列仍按原规则处理 |
| 导出时已为该层规划输入打包 | 比较保留打包和让指定层直接读输入。只在已有临时区内操作，关闭某层打包不会自动缩小工作区 |
| 动态整数重定标的 3×3 卷积，随后融合 2×2 最大池化 | 尝试让四个卷积窗口共享输入和权重。需要单批次、单位步幅与膨胀、每侧填充至多 1，且保留全部池化后的累加值。深度卷积、重算、特殊的逐通道路径和融合上采样不走这条路径 |
| 动态 INT8 全连接 | DSP 每次取 4 个输入，尝试单行或双行。NEON 比较 8 或 16 个输入的循环，以及单行、双行和满足对齐条件时的四行。剩余元素使用短循环 |

**先查适用性。** 在 `manifest.json` 查看 `q28.kernel_candidates.layer_windows` 和 `dense_layers`。前者列出卷积窗口条件，后者给出输入宽度、输出通道、是否重算等信息。`schedule.json` 的 `hardware.dense_layers` 记录默认主循环的输入块宽和并行行数。联合规划按布局分别记录在 `layouts.<编号>.hardware`。实测候选的 `switches` 和 `layer_overrides` 可覆盖这些默认值。固定布局下，工具最多增加 6 个卷积组合和 3 个逐层全连接变体。

**打包宽度怎么选。** 默认一次准备 8 列输入。改为 4 列可以缩小部分局部数组，但会增加相邻窗口重复读取的次数。动态整数重定标还可以把每组输出通道从 16 个减到 8 个。一次保留的通道更少，遍历次数可能增加。工作区按导出时的布局保留，栈帧请查编译结果。

| 候选名 | 对满足条件的层做什么 |
|---|---|
| `strip4` | 改用 4 列打包，保留其他窗口策略 |
| `strip4x8` | 4 列打包，动态整数重定标每组处理 8 个输出通道 |
| `pool3_all_strip4` | 4 列打包，并对可融合的 3×3 卷积和最大池化启用联合计算 |
| `strip4_plain` | 4 列打包，关闭其他卷积的 DSP 窗口 |

例如已有符合条件的部署包 `build/net`，可先生成候选，完成下节的设备计时，再按项目预算选型。这里的 32768 B 和 384 B 仅为示例，分别限制目标文件的装载段和最大单函数栈帧。

```sh
python ai_baseon_c/tools/convert_model.py --schedule build/net --core m4 --mix-layers --goal size --emit-trials --max-load-bytes 32768 --max-frame-bytes 384 --output-dir build/compare
python ai_baseon_c/tools/convert_model.py --schedule build/net --core m4 --mix-layers --goal measured --timings build/compare/timings.json --max-load-bytes 32768 --max-frame-bytes 384 --output-dir build/selected
```

桌面版可选**按预算生成测速文件，保留最小装载段方案**。第一条命令先编译，再把满足限制的不同目标文件写入 `trials/` 和计时模板。即使默认内核超限，也能测试其余合格方案。此时 `model.o` 只代表装载段最小的合格方案。第二条命令才按速度选择。收紧预算可沿用完整的测速记录，放宽预算后若出现未测的目标文件，需先补测。

在 `schedule.json` 中按 `selected` 找到对应的 `candidates` 项。`layer_overrides` 列出被单独调整的节点，`plain` 表示普通窗口，`dsp` 表示 DSP 窗口，`pool3` 表示卷积与池化联合计算。`pool3_all` 对全部符合条件的层启用联合计算，其他层沿用原有规则。请同时检查 `switches` 中的整网选项和 `identical_to` 标出的重复目标。

#### 怎样按设备速度选择

1. 将 `trials/` 中每个 `.o` 分别链接到同一个测试工程，使用配套的 `model.h`。保持主频、链接布局、缓存、输入顺序和计时范围一致。每个输入做重复推理，核对工作区边界及每个输出分数。保留部分输入供最后复测。
2. 复制 `timings.template.json` 为 `timings.json`。保留工具填好的标识和哈希。在顶层填写设备 `device`、主频 `clock_hz`、工作区和权重位置 `memory`、`weights_memory`、测量方法 `timing_protocol`。用按顺序拼接的输入原始字节及主机 C 输出字节分别计算 `input_sha256` 和 `host_sha256`。约定相同的数据类型、字节序和排列，哈希写成 64 位小写十六进制。
3. 在每条 `runs` 记录填写对应固件的 `elf_sha256` 和实际设备输出的 `board_sha256`。按同一顺序填写 `cycles`，每个输入一个正整数周期数，各方案数量要相同且至少为 5。只有确认重复输出一致、缓冲区保护值完整后，才能将 `repeat_verified` 和 `guards_verified` 设为 `true`。工具核对填报内容，无法代替实际采集。设备输出哈希与主机 C 不同、缺少候选或目标文件变化都会拒绝选型。
4. 使用桌面版的**按设备实测周期选择**或执行下面的命令。以最终工程和留出的输入再次核对结果、最坏延迟及内存余量。

```sh
python ai_baseon_c/tools/convert_model.py --schedule build/image-int8 --core m4 --goal measured --timings build/trial/timings.json --output-dir build/chosen
```

先排除超出资源限制的候选。默认方案可用时，替代方案需同时满足三个条件。中位周期数至少降低 2%，P95 至多增加 1%，且至少 60% 的同序输入更快。P95 按升序第 $\lceil 0.95n\rceil$ 个样本计算。只有 5 至 19 帧时，P95 就是本批最大值，建议增加有代表性的输入后再评估尾部延迟。

逐层候选还需与通过上述筛选的最快整网方案比较，满足相同的三个条件。可在 `measurement.global_reference` 查看对照方案。若预算排除了所有整网方案，仅在剩余候选中选取。设备、主频、数据、链接位置、缓存设置或编译器发生变化后，请重新采样。

**接入工程**　把选中的 `model.o` 和 `model.h` 加入工程，排除原 `model.c` 及其他候选，避免符号重复。查看 `schedule.json` 中的 `selected`、编译器版本和各项资源数据。`flags.rsp` 记录重编译选项，可在原部署包目录执行 `arm-none-eabi-gcc @路径/flags.rsp -c model.c -o model.o`，重编后应重新核对哈希。链接后用 [ELF 检查](#deployment-budget)核对实际占用。最大单函数栈帧没有计入完整调用链、中断嵌套和 GCC 未统计的内联汇编，仍需检查任务栈高水位。

<a id="riscv"></a>
### 如何部署到 RISC-V

先查看板级工程中已经使用的 `-march` 和 `-mabi`。前者决定编译器可以生成哪些指令，后者决定函数调用时怎样传递数据。相同的处理器系列可能有不同的浮点、向量和 DSP 配置，优先以实际芯片和 SDK 为准。

| Model Studio 的 RISC-V 选项对应的命令行值 | GCC 编译与链接选项 | 适用条件 |
|---|---|---|
| `rv32imc` | `-march=rv32imc -mabi=ilp32` | 32 位整数、乘除法和压缩指令，软浮点。无需原子指令 |
| `rv32imac` | `-march=rv32imac -mabi=ilp32` | 在 IMC 上增加原子指令，软浮点 |
| `rv32imafc` | `-march=rv32imafc -mabi=ilp32f` | 32 位单精度硬浮点 ABI |
| `rv32imac-xxldsp` | `-march=rv32imac_xxldsp -mabi=ilp32` | 芯来 RV32 Xxldsp，需要工具链提供 `rvp_intrinsic.h` |
| `rv32imafc-zve32x` | `-march=rv32imafc_zve32x -mabi=ilp32f` | 单精度浮点与嵌入式整数向量扩展 |
| `rv64gc` | `-march=rv64gc -mabi=lp64d` | 64 位通用指令集，双精度硬浮点 ABI |
| `rv64gcv` | `-march=rv64gcv -mabi=lp64d` | 64 位通用指令集和标准向量扩展 |

例如，已有工程使用 RV32IMC，准备给模型工作区留 32 KiB。可以在**量化与导出 → 自动适配或指定处理器**中选择 **RISC-V · RV32IMC**，或使用以下命令。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --plan --runtime-target rv32imc --optimize balanced --ram-budget-bytes 32768
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/rv32 --runtime-target rv32imc --optimize balanced --ram-budget-bytes 32768
```

在规划结果中查看 `riscv_gcc_target_flags` 和 `riscv_backend`。导出后，`manifest.json` 的 `bundled_runtime` 中有相同的字段。导出目录的 `README.txt` 给出本模型需要编译的文件。将它们加入原有 SDK 工程，沿用板级启动代码、内存映射和链接脚本。示例中的 `riscv64-unknown-elf-gcc` 需要安装对应的 32 位多库，也可以使用芯片 SDK 提供的编译器。

**现有工程的组合不在表内时**，可选 `auto` 并使用 SDK 的实际指令集和 ABI。需要附带内置模型的运行库时再加 `--bundle-runtime`。例如带浮点的芯来 DSP 核，若 SDK 已经设置单精度硬浮点 ABI，就保留 SDK 的参数。不要为了选用表中某一项而单独改变模型的 ABI。

**部署时请检查以下条件。**

- **普通 MCU**　INT8 模型的部分定标、非线性和分数输出仍会用到浮点。无 FPU 时需要与 ABI 匹配的软件浮点库和数学库。允许任意字节地址的输入无需手工补齐，要求严格对齐的目标可加 `-mstrict-align`。
- **向量处理器**　需要支持标准 RVV 内建函数 0.12 或更新版本的编译器及 `riscv_vector.h`。启动代码须启用向量状态，使用 RTOS 时须确认上下文切换能够保存和恢复向量寄存器与相关状态。仅有厂商早期非标准向量扩展时选用通用 C。
- **确认结果**　先用相同输入与主机标量结果对比。显式目标会检查 RISC-V 编译时的位宽、浮点 ABI 和必要的扩展。主机仍能编译用于参考。选择 `portable` 或定义 `NN_FORCE_PORTABLE=1` 可以关闭显式加速路径。若设备不支持某条指令，还须从编译器的 `-march` 中去掉相应扩展。

<a id="c-api"></a>
## 9. 在 C 程序中调用

以下代码使用默认前缀 `ai_model`。将 `init_inference` 放在启动阶段调用一次。初始化成功后，每个输入调用一次 `predict`。示例使用独立的静态工作区，适合单任务串行调用。

```c
#include "model.h"

static ai_model_workspace_t workspace;

/** @brief 初始化模型工作区，返回 0 表示可开始推理。 */
int32_t init_inference(void)
{
    return ai_model_init(&workspace, sizeof(workspace));
}

/**
 * @brief 使用当前部署包的默认精度推理，输入、输出缓冲区不得重叠。
 * @param[in] input 预处理后的连续浮点输入。
 * @param[in] input_count 输入元素数，必须等于 AI_MODEL_INPUT_ELEMENTS。
 * @param[out] output 至少可容纳 AI_MODEL_OUTPUT_ELEMENTS 个 float。
 * @param[in] output_capacity 输出容量，按 float 元素数填写。
 * @return 返回 0 时可以读取输出，其他值表示推理失败。
 */
int32_t predict(const float *input, size_t input_count, float *output, size_t output_capacity)
{
    return ai_model_run(input, input_count, output, output_capacity, &workspace);
}
```

**注意单位。** `ai_model_init` 接收的容量是**字节数**。所有推理入口的输入长度和输出容量都是**元素数**。上面的 RGB 示例需要 1,152 个输入元素和 4 个输出元素。输出始终是 `float`，按清单中的输出形状解读，分类分数不一定是概率。

| 调用入口 | 输入指针类型 | 哪些包提供 | 计算路径 |
|---|---|---|---|
| `ai_model_run` | `const float *` | 全部 | 单版本走所选精度，**双版本默认走 FP32** |
| `ai_model_run_fp32` | `const float *` | `fp32`、`both` | 显式浮点推理 |
| `ai_model_run_quantized` | `const float *` | `int8`、`int16`、`both` | 显式量化推理，可直接接收预处理后的浮点数据 |
| `ai_model_run_int8` | `const uint8_t *` | `int8`、`int16`、`both` | 显式量化推理，函数名中的 `int8` 指入口接收**无符号**字节，内部位宽由导出选项决定 |

**字节输入如何解释？** `--input-scale` 和 `--input-zero-point` 决定实数 $x=(q-z)s$，默认 $s=1/255$、$z=0$，对应范围 $[0,1]$。如果输入为标准化后的有符号浮点值，通用图建议直接用 `ai_model_run_quantized`。专用时序分类器的量化入口还会把浮点输入编码为字节，超出范围会被截断，需要按训练范围设置这两个参数。

**已经是 UINT8，为什么还要换算？** 通用图动态 INT8 的首层使用 $[-127,127]$ 的有符号编码。设输入字节为 $u_i$，令 $m=\max_i|u_i-z|$。卷积和全连接通常对一个输入张量求峰值，循环层对每个时间步单独求峰值。首层步长和编码按下式定义。

$$
s_0=\max(m\,s/127,10^{-12}),\qquad
q_i=\operatorname{clip}\!\left(R\!\left(\frac{(u_i-z)s}{s_0}\right),-127,127\right).
$$

零点为 0 时，同一个字节 128 在峰值为 255 的帧内编码为 64，在峰值为 128 的帧内编码为 127。直接传入其他规则编码的有符号 INT8 会改变输入的含义。

如果首个计算节点独占输入，中间只有保持连续顺序的视图，转换器可以省去整块 FP32 输入副本。查看清单的 `graph_optimizations.direct_input` 和 `input_consumer` 即可确认实际路径。动态 INT8 入口在找到最大可能码距时停止扫描。零点为 0、峰值为 255 且步长未触及下限时，每个字节右移一位即可。一般情况只在每组开始时计算步长和舍入参数，后续逐项用整数乘法和移位编码。码距为 254 时可能出现多个半码，步长太小时还会触发保护下限。这两种情形和 INT16 保留逐项浮点换算，保证舍入规则一致。

**内存如何分配？** 每个并发调用者使用独立工作区，输入、输出、工作区不能重叠。若从内存池分配，查询 `ai_model_workspace_size()` 和 `ai_model_workspace_alignment()`，两者单位均为字节。只读权重可共享。普通 `run` 系列入口每次从零状态开始。

调试时从 `model.c` 末尾的默认入口跟进。通用图的节点注释标明输出的实际类型、形状和相对工作区 `arena` 的字节偏移。读取中间结果前，先确认该地址尚未被后续层复用。详见[调用流程与调试示例](../CONTRIBUTING.md#runtime-flow)。

<a id="recurrent-projection"></a>
### RNN、GRU 和 LSTM 怎样选投影步数与量化方式

在 Studio 中打开**量化与导出 → 内存与算子设置**。含循环层的通用图选择 INT8 或 FP32 + INT8 时，可以设置输入投影和隐藏状态。首次使用建议保留**自动**和**逐时间步动态量化**。双版本包中的 FP32 分支仍可做参考。

**输入投影**是当前输入与权重矩阵相乘。相邻两步的输入都已到达时，可以让同一行权重连续服务两步。每步仍有自己的量化步长。反馈投影要等前一步的隐藏状态更新完，始终按各方向的时间顺序执行。双向网络按各自方向配对。短块的最后一步落单时直接计算，不等待下一块。

| 使用情况 | 选择 |
|---|---|
| 只知道可用内存 | 省略 `--recurrent-block`，传入 RAM 和 Flash 预算。自动规划会核对工作区，比较节省的权重读取与新增的暂存读写 |
| 每次只送一步，或希望尽量减少暂存 | `--recurrent-block 1` |
| 输入特征多且一次已拿到多步 | 可试 `--recurrent-block 2`。至少一个循环层的序列长度须达到 2。用同样的输入在目标平台比较两个版本 |

例如，先检查 8 KiB 工作区能否容纳模型，再按同一预算导出。

```sh
python ai_baseon_c/tools/convert_model.py sequence.pth --plan --precision int8 --ram-budget-bytes 8192
python ai_baseon_c/tools/convert_model.py sequence.pth --output-dir out/sequence --precision int8 --ram-budget-bytes 8192
```

规划结果看 `memory.recurrent`，导出后看 `manifest.json` 的 `recurrent`。其中 `block` 是一次处理的最大步数，`input_projection_groups` 是完整输入的投影组数，`weight_reads_saved_bytes` 和 `projection_io_bytes` 分别估计节省的权重读取和新增的读写。它们不计缓存命中，也不代表实际耗时。用 `budget.workspace_bytes_aligned` 核对普通工作区，用 `streaming.total_bytes` 核对单个流的完整上下文。

**如何选择反馈精度**　输入投影读取当前样本，反馈投影读取上一步的隐藏状态。两路可能采用不同步长，合并前需要换算到相同单位。门函数的实现可以[单独选择](#fixed-gates)。

| 选项 | 适用场景与代价 |
|---|---|
| `dynamic`，默认 | 输入和隐藏向量每步独立定标，适合幅值随时间变化的序列。无需校准数据 |
| `mixed`，混合精度反馈 | 当长期反馈误差较大时，尝试把隐藏向量临时编码为 INT16。输入编码和两路权重仍为 INT8，每层要求 `hidden_size <= 512` |
| `bounded`，固定量程 | 已确认状态有界且希望省去峰值扫描时，用 $1/127$ 编码隐藏向量。仅适用于 tanh RNN、GRU 和标准 LSTM。ReLU 正值无上界，不能选此项 |

[连续流权重优选](#stream-data)适合有代表性训练序列的场景。若要同时评估多个矩阵，参见[自动混合精度](#matrix-sensitivity)。

若要核对 GRU 重置门、两路偏置或 LSTM 状态更新，参阅[单个时间步的公式和执行顺序](algorithms.md#cell)。

所有选项都保留 FP32 隐藏状态和 LSTM 细胞状态。混合精度反馈用较细的步长保留接近零的分量，暂存一个隐藏向量时每个元素多用 1 B。工作区峰值由缓冲区复用和对齐决定。前馈图的 `--normalize-multiplier` 不改变循环投影。

固定步长只影响下一步投影所读的临时编码。隐藏值接近零时，固定步长可能抹去细小差异。连续流里这些差异会反复进入下一步。评估反馈策略时，同时验证独立样本和接近真实运行时长的连续输入，按业务规则重置状态，分别比较分数、类别和关键类别召回率。

**程序空间紧张时**，请同时检查链接后的装载段。通用图若恰好有两个不同规格的循环方向调用，纯 INT8 两步方案在 Arm DSP 和 GCC 的速度优化配置下会内联投影，让编译器看到各层宽度。可给 `model.c` 添加 `-DNN_GRAPH_INLINE_RECURRENT=0` 关闭这项内联提示，或用 `-Os` 以体积优先。改变编译选项后重新核对栈用量和速度。

<a id="streaming"></a>
### RNN、GRU 和 LSTM 如何连续接收新数据

通用图的首个节点直接读取模型输入，整张图仅有一个单向 RNN、GRU 或 LSTM，且没有其他分支再次读取原始输入时，导出包会自动提供流式接口。该循环模块可以有多层。以 `model.h` 的 `AI_MODEL_STREAM_FEATURES` 和清单的 `streaming` 字段为准。双向网络需要未来数据，仍按完整序列推理。

**先确认分类头读取了哪些时间步。** 清单中的 `graph_optimizations.sequence_input` 表示在调用期间按行读取输入，函数返回后即可复用输入缓冲。若 `state_only` 为真、`streaming.materialized_output_steps` 为 0，分类头只需要末步或最终状态，末层无需存储整段输出。多层网络仍需为中间层预留序列空间。如果后续节点还读取早期时间步，转换器会保留完整输出。更换模型后，请从新生成的头文件或接口重新获取工作区大小。

<a id="fixed-gates"></a>
#### 选择循环门函数

在 Studio 的**内存与算子设置**中，选 **自动 · 按资源预算**、**整数查表** 或 **浮点计算**。自动模式为含 tanh RNN、GRU 或 LSTM 的 INT8 通用图选择共享表，`both` 仅改变其量化分支。优先节省 Flash、手动规划、INT16 或常量预算不足时默认使用浮点门函数。用 `--fixed-gates` 要求采用查表，包括 INT16 量化分支，或用 `--no-fixed-gates` 指定浮点。Python 接口的 `fixed_gates` 可取 `None`、`True`、`False`。FP32 分支保持原有数学路径。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/stream --precision int8 --usage stream --fixed-gates
```

只有满足流式条件时才使用 `--usage stream`。普通独立样本或双向模型请省略它。自动规划的 `manifest.json` 在 `optimization.gates` 中给出请求、实际选择与是否因预算回退。选中整数查表时，`fixed_gates` 记录 516 B 表的开销。主机校准和验证沿用该选择。建议在导出时选择，避免编译时改宏使预算和验证失效。

整数查表会占用常量空间。请在相同的编译和链接选项下比较两份镜像。表格与插值的计算过程见[循环门实现](algorithms.md#cell)。

**验证门函数误差。** 循环层会把当前状态送回下一步，门函数的微小舍入差异可能在多次反馈后改变分类。决定是否启用整数查表时，建议分开检查两个问题。

| 要确认的问题 | 怎样对照 |
|---|---|
| PC 与设备能否复现相同结果 | 两端用同一份启用 `--fixed-gates` 的 C 包，保持输入、初始状态、分块和浮点编译选项一致。逐步对比分数和类别。共享表能减少数学库差异，其余浮点运算仍可能有差别 |
| 量化模型是否足够准确 | 将浮点门函数和整数查表两组输出分别对照原模型 FP32。检查任务指标、最大分数误差以及阈值附近的判定变化 |

独立样本之间要重置状态。连续信号按训练时的状态边界处理，两种检查都要覆盖实际最长的不重置时段。若同时开启 `NN_FAST_ACTIVATIONS`，量化循环层优先使用定点门函数，其余适用算子沿用快速数学。

<a id="stream-data"></a>
#### 按真实序列验证和优选权重

在桌面端的资源预算中勾选**连续流（包含状态）**，或在命令行选择 `--usage stream`。用下面的格式分别准备训练和验证文件。一个输入块对应一行。块内时间步按原序排列，来自同一条录音或同一次测量的块连续存放。

| NPZ 数组 | 形状与用途 |
|---|---|
| `inputs` | 每行存放原模型一个完整输入块，使用预处理后的浮点数据或与输入量化参数匹配的 UINT8 数据。短块右侧补零 |
| `stream_start` | 必填，长度等于块数，布尔值或整数 0、1。首块为 1。每条新序列的第一个块填 1，延续状态时填 0 |
| `stream_steps` | 可选，每块的有效步数，整数，范围见 `manifest.json` 的 `streaming.min_steps` 和 `max_steps`。省略时每块均取完整长度。只有支持短块的模型才允许少于完整长度 |
| `reference` | 可选，用于验证。每块对应一行原模型 FP32 输出，形状为 `[块数, 输出数]`。按实际重置和有效步数生成 |
| `labels` | 分类任务可选，形状为 `[块数]` 的整数类别编号。连续流优选会检查分类错误率，验证时可计算准确率 |
| `task_targets` | 回归任务可选，每块对应一行真实目标，形状为 `[块数, 输出数]`，类型为 `float32`。使用与模型输出相同的单位和归一化方式。与 `labels` 二选一，可与 `reference` 共存 |

例如，单条输入形状为 `[1,8,8]`，两段信号分别有 11 步和 8 步。第一段分为 8 步和 3 步两个块，第二段另起一个块。下面的 `first` 和 `second` 是已完成预处理的二维特征数组。

```python
import numpy as np

blocks = np.zeros((3, 8, 8), dtype=np.float32)
blocks[0] = first[:8]
blocks[1, :3] = first[8:11]
blocks[2] = second[:8]
np.savez("eval_stream.npz", inputs=blocks.reshape(3, -1),
         stream_start=[1, 0, 1], stream_steps=[8, 3, 8])
```

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/checked --precision int8 --usage stream --fixed-gates --verify-data eval_stream.npz
```

查看 `host_check.stream` 核对序列数、总步数和最长连续步数。每个输入块在统计中占相同权重。`vs_fp32_c` 是所选配置相对浮点 C 的总误差。开启整数查表后，`q20_vs_default_gates` 比较同一套量化参数下的整数查表和浮点门函数，给出首块、整段和每条序列最后四分之一输入块的 RMSE。末段块数向上取整，最坏块和序列编号从 0 开始。比较结果包含状态反馈的影响，不能直接当作单次查表误差。

**如何用训练数据改善长期反馈**

在 Studio 中勾选**用训练样本优化量化**。要复现下方的 `match`，关闭动态量化参数搜索和逐矩阵实测选项，并另选独立验证文件。以下命令使用动态 INT8 和整数查表。将 4096 改为不小于训练文件块数的值。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/fitted --precision int8 --usage stream --fixed-gates --calibration-method match --calibration-data train_stream.npz --calibration-samples 4096 --verify-data eval_stream.npz
```

1. 至少准备 16 个块和 4 条完整训练序列。第 4、8、12 等整条序列留作复核，其余用于拟合。两组都要有延续状态的块。文件里的顺序决定分组，建议两组都覆盖实际工作范围。
2. 转换器在电脑上记录浮点 C 的块末隐藏状态，分层拟合输入和反馈投影。能确认全连接直接读取末步隐藏向量时也会拟合该层。循环状态的存储格式不变。使用 `bounded`、样本不足或超出主机拟合预算时，仍可进行普通权重优选。
3. 每步的反馈步长为 $s_t=\max(\max_j |h_{t-1,j}|/L,10^{-12})$。反馈向量使用 INT8 动态编码时，电脑比较 $L=127,126,124$，导出时只保留一个常数。这个常数指定峰值对应的编码，普通 INT8 输入投影仍动态使用 127。微调量程会改变舍入分界，有时能减小多个通道合并后的误差。直接固定到 124 或 126 可能降低精度。被选为 INT16 的向量使用 32767 作为峰值编码。
4. 只有复核集整体输出 RMSE 严格下降、末段输出 RMSE 没有增大，且可测的隐藏状态在复核全程和末段均未变差，才替换基准。提供 `labels` 或 `task_targets` 时，拟合集、复核集和复核末段的任务误差也都不能增加。选中的候选未通过时直接保留基准。
5. 在独立验证数据上检查实际分类或回归结果。若只提供输入，拟合目标是接近浮点模型，无法判断真实任务效果。验证文件中的标签和目标不参与拟合。

**如何看导出结果**

- `weight_matching.feedback_fit` 给出每层参与拟合的状态数量、峰值和通道均方根范围，跳过时说明原因。`weight_matching.selected` 为 0 代表保留基准。`veto` 以 `task_` 开头表示候选使任务误差增加。
- `recurrent.hidden_code_limit` 标明 INT8 反馈向量的动态峰值编码，缺省为 127。单独优选权重和步长不增加设备工作区。启用混合精度时，请检查最终导出清单。
- `host_check.hidden_vs_fp32_c` 比较各层隐藏状态，排除 LSTM 细胞状态。超过主机跟踪预算时查看 `hidden_check_skipped`。`task_regression` 用真实目标比较浮点和候选模型，`vs_reference` 用参考预测检查转换一致性。

<a id="matrix-sensitivity"></a>
#### 选择需要提高精度的矩阵

动态 INT8 有时会把很小的状态分量舍入成零。若后面的投影对这些分量很敏感，误差会随反馈累积。自动混合精度会实际编译并运行不同的 C 包，比较增加临时空间后，误差能降低多少。芯片只执行导出时选中的组合，权重仍按 INT8 存储。搜索目标是减小误差，不预测芯片延迟。

1. 使用含 RNN、GRU 或 LSTM 的单输出通用图，选择动态 INT8 或 `both`。循环策略选**逐时间步动态量化**。若需要跨块维持状态，在部署预算中选连续运行。电脑的 PATH 中需有 GCC。
2. 在 Studio 勾选**用训练样本优化量化**。动态量化参数搜索已包含适用的混合精度搜索。要单独使用 `sensitivity`，关闭动态量化参数搜索，勾选**按矩阵评估混合精度**。手动选**混合精度反馈**时，所有反馈投影已指定升位，不能同时自动搜索。
3. 连续流按[训练序列格式](#stream-data)准备 `inputs`、`stream_start`，必要时加 `stream_steps`。至少 16 个块、4 条序列，校准上限要覆盖完整文件。独立样本使用 `--usage once`，至少 16 个样本，不传流式字段。两种输入都可以提供分类 `labels` 或回归 `task_targets`。只有输入时，程序只能判断是否更接近浮点输出。
4. 命令行使用下例，Python 接口对应 `calibration_method="sensitivity"`。对连续输入，建议同时检查长序列末段和实际任务指标。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/mixed --precision int8 --usage stream --fixed-gates --calibration-method sensitivity --calibration-data train_stream.npz --calibration-samples 10000 --verify-data eval_stream.npz
```

**导出时如何选择**

1. 先比较权重步长。有连续流状态可供拟合时，电脑会额外尝试微调每行权重的整数值。即使某个权重单独四舍五入最准确，多个通道的误差也可能相互叠加。程序按训练样本检查通道相加后的误差，每次最多把一个权重向上或向下移动一格，共检查两轮。按设备实际保存的 FP32 步长重算后，只有误差更小的行才保留改动。
2. 再比较循环输入、反馈和普通全连接的输入编码。最多 3 处时遍历所有组合。4 至 8 处时比较单处、同类分组及全部升位，超过 8 处只比较分组和全部升位。每个候选重新规划工作区，超过预算就跳过。共享参数、需要共享编码或已经融合的全连接、点积宽度超过 512 的矩阵沿用原路径。
3. 当输入编码改为 INT16，舍入误差也会改变。若允许状态拟合，程序会在拟合输出误差最小的一种升位组合上再拟合一次权重。两轮权重微调各新增至多 3 个候选。独立样本模式或无法跟踪状态时，仍可比较不同的临时向量精度，跳过依赖状态的微调。
4. 若有 `labels` 或 `task_targets`，优先排除拟合任务误差超过该阶段基准的候选。分类用错误率，回归用均方根误差。在合格候选中优先选浮点输出偏差小的方案，偏差相同再选工作区小的方案。

权重、混合精度和[输出层校准](#output-calibration)各阶段的候选均由拟合集决定。预留数据只负责验收，独立样本每四个留一个，连续流每四条留一整条。最终候选还要优于已通过复核的方案。未通过时保留先前可用的结果，若均未通过则保留原始配置。程序不会按独立验证文件重新选参。

**设备成本**　搜索、拟合只在电脑上进行。设备端按选中的矩阵编码临时向量。支持 Arm DSP 的小端目标可把每行临时向量按四个元素一组排列，一次准备供多个输出通道使用。剩余元素和不支持该路径的平台用普通整数乘加。无需调整模型权重顺序或额外申请打包区。升位本身可能增加工作区，也可能变慢，请用最终导出的包在目标处理器上计时。

**核对 `manifest.json`**　`--plan` 只给出校准前的预算。部署请读取最终的 `model.h` 和清单。

| 字段 | 如何使用 |
|---|---|
| `weight_matching.sensitivity.matrices` | 按矩阵名称查节点、权重角色和宽度。单处试验的 `holdout_rmse_reduction` 为正表示复核误差减小，`extra_workspace_bytes` 是对应的工作区增量。跳过时查看 `skip` |
| `weight_matching.sensitivity.excluded` | 查哪些组合超过预算，以及重新规划后需要的工作区 |
| `weight_matching.sensitivity.task_constrained` | 为真表示用训练目标筛选过候选。独立验证文件里有标签并不会自动开启这项筛选 |
| `weight_matching.sensitivity.weight_trial` 与 `approved_weight_trial` | 分别指向拟合阶段优选的权重方案和复核后可用的权重方案。索引从 0 开始，最终选择见 `weight_matching.selected` |
| `weight_matching.trials[i].coordinate_refinement` | 为真表示候选使用了逐个权重调整的拟合方法。比较 `fit_rmse`、`holdout_rmse` 和有真值时的 `task`，判断是否适合自己的数据 |
| `weight_matching.sensitivity.selected_matrices` | 实际采用 INT16 输入编码的矩阵列表，与 `recurrent.int16_activations` 对应。空列表表示没有升位，仍可能选用了更合适的 INT8 权重 |
| `weight_matching.sensitivity.selected_workspace_bytes` | 最终工作区字节数。连续运行还需要为持久状态留空间，单流总量见 `streaming.total_bytes` |

<a id="device-profile"></a>
#### 使用目标设备实测数据

适合已用 `dynamic_fit`、`joint` 或 `sensitivity` 优化过的模型。转换器负责生成一组可比较的程序，用户在目标设备上计时。Studio 不会连接或写入开发板。若只关心输出精度，无需执行这一步。

`dynamic_fit` 会为符合条件的动态 INT8 卷积图额外尝试最多两种较小的工作区。它们按可用空间重算部分点积。转换器会比较每个校准样本的全部 C 输出，结果必须逐位相同。内存较少时可在测量表中填写上限，实际延迟由目标设备计时决定。

1. 展开 Studio 中的**使用目标设备实测数据**，勾选**导出性能测试包**。指定尚未创建的输出目录。解压后，每个编号目录是一份完整的 C 程序，根目录的 `profile.json` 是待填表格。外层正常导出包仍是按精度选出的方案。
2. 在同一台设备上使用相同的编译参数、代码存放位置、时钟、预热和输入序列。先核对推理结果，再逐个测量。对流式模型，固定每次输入的步数和复位规则。推荐用代表性的训练序列计时，留出独立样本做最后验收。
3. 填写下表，保留原编号、摘要和 `signature`。第二次导出取消勾选，选择填写好的实测 JSON，保持模型、校准文件及导出设置一致。Python 接口分别用 `profile_candidates=True` 和 `device_profile="measured.json"`，两项互斥。

| 表格字段 | 填写要求 |
|---|---|
| `device`、`build`、`clock_hz` | 芯片和编译配置填非空说明，时钟填正整数 Hz。换设备、链接布局或编译选项后应重测 |
| `measurements` 的每一行 | `p95_cycles` 填推理周期数的第 95 百分位，向上取整。`image_bytes` 填相同链接口径下的固件占用，`stack_bytes` 填实测栈高水位。三项均为正整数，所有候选都要填 |
| `limits` | 周期、固件、栈可各设上限。动态优选和联合优选还提供 `context_plus_stack_bytes`，约束模型各实例的合计上下文加本次实测栈高水位。`null` 表示不限。请另计外部输入输出、系统和中断等预留 |
| `max_rmse_ratio` | 默认 `1.0`。限制相对原选中方案的校准误差倍数，涉及输出、可用的隐藏状态、序列末段及最差组（联合优选逐组检查）。大于 1 表示允许误差变大，建议先保留默认值。联合优选仍要求相对初始基准满足误差与任务保护条件。提高倍数不能保证未见样本的误差不增加 |
| `min_speedup_percent` | 速度优先时默认 `0.5`。原方案满足硬上限时，只有 P95 周期数至少减少 0.5% 才考虑切换 |
| `min_cost_reduction_percent` | 动态优选和联合优选采用均衡、RAM 或 Flash 优先时使用此项，默认 `0.5`。约束对应成本的最小降幅。以导出模板中的字段为准 |

```powershell
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/candidates --precision int8 --usage stream --fixed-gates --calibration-method sensitivity --calibration-data train_stream.npz --calibration-samples 10000 --profile-candidates
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/device --precision int8 --usage stream --fixed-gates --calibration-method sensitivity --calibration-data train_stream.npz --calibration-samples 10000 --device-profile measured.json --verify-data eval_stream.npz
```

`weight_matching.device_profile` 记录原方案、提议、测量值及回退原因。`sensitivity` 优先比较 P95 周期数。`dynamic_fit` 和 `joint` 按部署目标选择。均衡模式比较 P95 周期数的平方乘以含栈 RAM 和固件字节数，且原方案满足上限时不接受更慢的候选。RAM、Flash 和速度优先分别比较含栈 RAM、镜像大小和 P95 周期数。只复核一个挑战者，失败后若原方案也超限会停止导出。JSON 最大 64 KiB，摘要用于防止混用模型、数据或程序。工具无法核实填入的硬件读数，请在最终固件中复测速度与任务指标。

**调用流式接口**

1. 每条独立数据流准备一个 `ai_model_stream_t`。首次使用、切换对象、切换 FP32 与量化模式或需要遗忘历史时调用 `ai_model_stream_reset`。
2. 每次仅送入新增连续特征。元素数为时间步数乘以 `AI_MODEL_STREAM_FEATURES`。若分类头只取末步或最终状态，最短可以只有一步。读取整段序列的模型通常要求每块恰好为导出的序列长度。请遵循头文件给出的最小和最大步数。
3. FP32 用 `ai_model_stream_run_fp32`。量化模型用 `ai_model_stream_run_quantized` 接收浮点输入，或用 `ai_model_stream_run_int8` 接收符合清单约定的无符号字节。传入 `NULL, 0` 可以只更新状态，省去分类头计算。调用失败时保留上一次成功的状态。

以下示例用于导出了量化路径的模型。调用方在新序列开始时调用一次 `start_sequence`，之后按顺序调用 `push_block`。

```c
#include "model.h"

static ai_model_stream_t stream;

int32_t start_sequence(void)
{
    return ai_model_stream_reset(&stream, sizeof(stream));
}

int32_t push_block(const float *features, size_t elements, float *scores, size_t capacity)
{
    return ai_model_stream_run_quantized(features, elements, scores, capacity, &stream);
}
```

`ai_model_stream_size()` 返回一个上下文的总字节数，已包含工作区和两组状态。RNN 和 GRU 保存每层隐藏状态，LSTM 还保存细胞状态。两组状态用于失败时继续使用上次结果。部署预算默认核算单次工作区。使用流式接口时把 `streaming.additional_bytes` 计入额外预留，或直接按 `streaming.total_bytes` 核算每条流。

连续状态保留了更早的历史。若训练时每个窗口都从零状态开始，先用连续数据验证识别效果。请勿把重叠窗口反复送入同一条流，重复的时间步会被重复计算。

<a id="validation"></a>
## 10. 检查结果与排错

<a id="host-check"></a>
### 导出前用主机验证生成的 C

在 **输入预处理与 C 接口 → 输入输出约定** 编辑或导入 JSON，命令行用 `--io-contract io.json`。文件上限 64 KiB，下面是单通道二分类示例。

```json
{"layout":"NCHW","channels":["gray"],"unit":"gray level","mean":[0],"std":[255],"labels":["horizontal","vertical"],"state_reset":"each_call"}
```

只填已确认的字段。布局可选 `NC`、`NT`、`NCL`、`NLC`、`NTC`、`TNC`、`NCT`、`NCHW`、`NHWC`、`NCTHW`、`NTHWC`。通道名按 C 轴排列，标签按输出索引从 0 开始。归一化由调用方执行 `(原值 − mean) / std`，两数组长度相同，均为 1 或通道数。输入输出形状来自计算图，独立调用按 `each_call` 重置，连续流按 `stream_start` 重置。工具检查形状和声明能否相容，无法仅从数值判断 RGB 与 BGR 或等长轴是否写反。`manifest.json → io_contract` 记录约定，不会向模型添加预处理。

桌面端可分别设置最大绝对误差和最低准确率，留空只测量。导出后点 **验收详情与错例**。`acceptance.numerical` 记录对照来源和数值结论，`acceptance.task` 单独记录任务质量。没有标签不能判为分类准确率通过。错例列表只保留前 20 条，`index` 对应验证文件中从 0 开始的样本，可用 `data["inputs"][index]` 回看。失败时不写入目标目录，命令行和 MCP 可从失败结果中读取门槛证据。

安装可在本机运行的 GCC 并加入 PATH。在 **量化与导出 → 导出前验证 C 代码** 中勾选 **使用本机 GCC 运行验证**，再选择独立验证文件。也可在命令行设置发布条件。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/checked --precision int8 --verify-data eval.npz --verify-min-accuracy 0.90 --verify-protect 0
```

使用[校准与验证数据格式](#static-calibration)中的 `.npy`、`.npz` 或项目的 `manifest.csv`。校准集和验证集应为不同样本。推荐在训练环境用 `np.savez("eval.npz", inputs=x, labels=y, reference=scores)` 保存 NumPy 数组。可选的 `reference` 是形状为 `[N, 输出元素数]` 的 FP32 参考分数，须与生成 C 的输出处于相同处理阶段。没有类别标签时省略 `labels`。多输出头只接受数值对照。

| 选项或字段 | 如何解读 |
|---|---|
| `--verify-max-abs` | 任一输出的绝对误差超过上限即停止。优先与 `reference` 比较，量化模型无参考时与同一模型的浮点 C 比较 |
| `--verify-min-accuracy` | 分类正确率下限，范围为 0 到 1，需要真实标签 |
| `--verify-protect 0` | 第 0 类的召回率不得低于参考结果。可重复指定，缺少对应样本时取消发布 |
| `manifest.json → host_check` | 查看实际运行入口、样本数、各类召回和与参考的差异。`first_lost`、`first_recovered` 分别列出前 32 个由对变错、由错变对的样本下标，起点为 0 |

仅测量时状态为 `measured`，满足显式门槛才是 `passed`。验证失败不会替换原导出包。双版本会检查量化入口。默认按独立样本检查。选择连续流后，验证器通过 C 流式接口读取[显式序列边界](#stream-data)，按真实重置规则推进状态。主机运行不能证明目标芯片的时延或指令兼容性。

### 用已有的实测记录比较部署包

源码环境可运行 `python -m model_converter.measurements measurements.json --case fast --case compact --ram-budget 65536`。这是单次推理方案的离线选择，不会改写模型。JSON 顶层的 `runs` 是记录数组，每个记录包含以下字段。

- `id` 唯一标识方案。`device`、`clock_hz`、`compiler`、`flags`、`memory`、`weights_memory`、`timing_protocol` 记录处理器、时钟、编译和存储条件。
- `precision`、`policy` 标明数值方案。`checkpoint_sha256`、`input_sha256`、`model_c_sha256`、`elf_sha256`、`host_sha256`、`board_sha256` 分别对应检查点、输入、生成源码、链接文件、主机分数和目标分数。使用 64 位小写十六进制字符串。
- `workspace_bytes`、`parameter_bytes` 是工作区和参数字节数。`cycles` 至少包含五次正整数周期，候选重复数相同。`repeat_verified` 和 `guards_verified` 分别表示已验证重复结果和缓冲区边界。

只比较测量条件、数值方案与主机输出摘要完全一致的记录。主机和目标输出摘要必须匹配。工具信任采集端提供的记录，请自行保存原始分数。超出预算的候选先排除。中位周期差距在最优值 1% 以内时，优先工作区较小、P95 较低的方案。该规则没有跨模型预测能力。

### 人工核对顺序

1. **检查输入。** 保存训练程序送入 `forward` 的一份真实张量。让 C 读取同样的值和顺序，先排除预处理差异。
2. **检查浮点。** 用模型的 `eval()` 输出与 `ai_model_run_fp32` 比较。核对输出形状和各分量误差，不能只看最终类别。
3. **检查量化。** 对同一批样本调用 `ai_model_run_quantized`。分类任务看准确率和各类召回率，宏召回是各类召回率的算术平均，每类权重相同。回归任务可看平均绝对误差和最大误差。
4. **检查部署预算。** `parameter_bytes` 是参数数组字节数，`workspace_bytes_lower_bound` 是未计填充的工作区下限。按[部署预算](#deployment-budget)核对目标编译结果。

| 遇到的现象 | 优先检查 |
|---|---|
| 文件能打开但只能查看张量 | 是否缺少原模型结构。选择[从训练权重准备计算图](#custom-checkpoint) |
| 提示 `Unsupported PyTorch operation` 或 `module` | 在**工具 → 操作记录与诊断**中找出报错节点，按[精确写法](operators.md)核对，不要仅凭层名判断 |
| 提示 `no INT8 operators` | 图中没有可量化节点，请改用 `--precision fp32` |
| 输出全相同或偏差很大 | 核对 CHW 与 HWC、RGB 与 BGR、序列轴、输入步长和零点。确认实际调用了预期的精度入口 |
| 编译提示重复符号或未定义引用 | 检查是否重复编译 `example.c` 或运行库，是否漏加清单中的源文件或数学库 |
| 推理返回非零 | 先检查初始化状态、空指针、元素数、对齐、缓冲区重叠、NaN 和无穷值。失败时不要使用输出 |
