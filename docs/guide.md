# AI4C Tool 使用手册

用 AI4C Tool 可以把训练好的 PyTorch 模型导出为 C 源码、头文件和资源清单。电脑完成模型解析与量化，目标程序只需准备输入、输出和一块可复用的内存。图像、时序和回归模型使用相同的转换流程。

| 你想做什么 | 直接阅读 |
|---|---|
| 确认自己的模型能否导出 | [文件和输入要求](#supported-models) · [逐项查 PyTorch 函数](operators.md) |
| 第一次使用 | [安装或启动](#installation) · [桌面操作](#gui) · [命令行示例](#conversion) |
| 把训练结果交给转换器 | [只有权重文件](#custom-checkpoint) · [已有模型实例](#save-graph) |
| 减少存储和计算量 | [选择精度](#quantization) · [深度卷积](#depthwise-quantization) · [校准与剪枝](#compression) |
| 在设备上运行 | [编译部署包](#platforms) · [调用 C 接口](#c-api) · [检查结果与排错](#validation) |

<a id="supported-models"></a>
## 1. 先确定需要提供什么

**自定义模型优先使用通用计算图。** 转换器跟踪 `forward` 的实际运算和连接。模型名称、层数和训练任务可以不同。先对照[算子速查](operators.md)检查每个模块、函数和张量操作。

| 手上的内容 | 可以直接打开吗 | 如何处理 |
|---|---|---|
| 含 `torch_graph_v1` 计算图的 `.pth` 或 `.pt` | 可以 | 用工作台打开或直接传给 `convert_model.py`。接收方无需训练代码 |
| 普通 `state_dict` 或含 `state_dict` / `model_state_dict` 的字典 | 通常需要补充模型定义 | [提供构造函数和输入](#custom-checkpoint)。权重没有记录池化位置、分支连接和无参数激活 |
| 训练环境中可运行的 `nn.Module` | 先保存计算图 | [调用 Python 接口](#save-graph)。任意完整模型的 pickle 文件不能直接通用导入 |
| 含内置时序分类器结构声明的检查点 | 可以 | 导入时检查尺寸和连接。可使用[专用校准与剪枝](#compression) |
| ONNX、TFLite、TorchScript 或已量化的 QAT 计算图 | 不支持直接导入 | 从原训练工程取回受支持的浮点模型再捕获 |

**输入约定**　每个通用图使用一个固定形状的 FP32 输入和一个 FP32 输出，批量为 1。模型须处于 `eval()` 模式。更换分辨率或序列长度时，检查后续层的尺寸并重新捕获。

| 数据 | 形状示例 | 连续存放顺序 |
|---|---|---|
| RGB 图像 | `[1,3,16,24]` | 整个 R 平面，再 G 和 B，每个平面按行存放 |
| 一维卷积特征 | `[1,8,64]` | 每个通道连续存放 64 个位置 |
| RNN / LSTM | `[1,64,8]` 或 `[64,1,8]` | 每个时间步连续存放 8 个特征，批次轴由 `batch_first` 决定 |

尺寸相同也可能输入错误。例如摄像头的交错 RGB 像素需要先重排，BGR 还要交换通道。裁剪、缩放、均值、标准差和频域特征提取都应与训练时一致。已包含在计算图中的步骤不要重复执行。

<a id="installation"></a>
## 2. 安装或启动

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

1. **打开模型。** 按 `Ctrl+O` 选择文件。只有权重时选择首页的**从训练权重准备计算图**，填写方法见下节。
2. **核对结构。** 在**导入与分析**中检查输入形状、输出节点和分支。按 `Ctrl+F` 搜索层名或算子名。MAC 表示理论乘加次数，转置或激活即使显示为 0 也需要运行时间。
3. **选择精度。** 在**量化与导出**中先选 FP32，或选双版本以便对照。只想导出通用图时可以跳过**压缩与验证**。
4. **核对资源。** 更改目标或精度后点击**更新资源估算**。在**工具 → 检查部署预算**中填写容量和预留量。只想查看估算时点**检查预算**。需要阻止超限导出时点**应用到导出**，详见[设置预算](#deployment-budget)。
5. **导出。** 点击**导出 C 模型**或按 `Ctrl+E`，选择父目录。工具会创建独立子目录。打开其中的 `README.txt` 查看当前模型的编译命令。

<a id="custom-checkpoint"></a>
## 4. 把自己的模型交给转换器

### 只有训练权重

假设训练工程 `training/` 中有 `network.py`，其中的 `build_model()` 无需参数即可构造与训练时相同的模型。若原构造函数需要参数，在训练工程里编写一个无参函数，填入训练时的类别数、通道数和其他配置，返回 `nn.Module`。

打开**工具 → 从训练权重准备计算图**，按以下示例填写。路径和尺寸请换成自己的值。

| 字段 | 填写示例 | 注意事项 |
|---|---|---|
| PyTorch 权重 | `training/weights.pth` | 参数名称、形状和数据类型必须匹配 |
| 训练工程目录 | `training` | 填写可以导入 `network` 的目录，模块已安装时可省略 |
| 构造函数 | `network:build_model` | 使用模块名和函数名，不写 `.py` 或括号。只运行自己信任的训练代码 |
| 输入样例 | `1 3 16 24` 或 `sample.npy` | 二选一。填写形状时用全零输入检查，真实样例须为预处理后的 FP32，包含批次维 |
| 保存为新图文件 | `build/network_graph.pth` | 使用新名称，保留原始权重 |

命令行可完成同一操作。要使用真实样例，把 `--input-shape 1 3 16 24` 换为 `--example-input sample.npy`。

```sh
python ai_baseon_c/tools/prepare_graph.py training/weights.pth --project-dir training --factory network:build_model --input-shape 1 3 16 24 --output build/network_graph.pth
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

<a id="conversion"></a>
## 5. 从命令行生成第一个 C 模型

下面的命令不需要训练数据。生成器会创建未训练的 `image.pth`、`cnn.pth`、`rnn.pth` 和 `lstm.pth`。请为 `build/examples` 选择尚不存在的目录。

```sh
python ai_baseon_c/tools/generate_example_models.py --image-graph --output-dir build/examples
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --output-dir build/image --precision both
gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math build/image/model.c build/image/example.c -lm -o build/image_example
```

Linux 或 macOS 运行 `./build/image_example`，Windows 运行 `.\build\image_example.exe`。程序用全零输入打印四个浮点分数，供确认编译与调用流程。示例权重没有实际分类能力。

| 常用参数 | 用途 |
|---|---|
| `--output-dir` | 指定部署包目录。不同模型和候选精度建议各用独立目录 |
| `--precision fp32` / `int8` / `int16` / `both` | 浮点、8 位量化、16 位量化或 FP32 和 INT8 双版本。命令行默认为 `int8`，纯浮点算子图要显式选 `fp32` |
| `--weight-scaling maxabs` / `mse` | 指定逐输出行的权重量化方法，默认 `maxabs` |
| `--prefix sensor_a` | 更改默认 C 符号前缀 `ai_model`。同一程序链接多个模型时使用不同前缀，并分目录管理同名文件 |
| `--runtime-target` | 选择[目标实现](#platforms)，默认 `auto` |
| `--bundle-runtime` | 为内置时序分类器附带所需的 C 算子源码。通用图已包含所需实现 |

更多选项见 `python ai_baseon_c/tools/convert_model.py --help`。命令行允许更新已有部署包，手工修改的运行库文件可能与清单冲突。将应用代码放在导出目录之外。

<a id="quantization"></a>
## 6. 如何选择精度

| 目标 | 先选 | 下一步 |
|---|---|---|
| 确认导出的图和训练模型一致 | `fp32` | 对同一份预处理输入比较 PyTorch 和 C 输出 |
| 希望减少权重占用 | `int8` 和 MaxAbs | 在独立验证集上比较任务指标、参数字节和工作区 |
| 少量大权重使精度下降 | `int8` 和 MSE | 搜索使各行重建误差较小的步长。可能裁剪极端值，需要重新检查预测 |
| INT8 的分数偏移较大 | 通用图选 `int16` | 比较分数误差、任务指标与运行开销，核对 [INT16 使用条件](#int16) |
| 想在同一个程序中比较浮点和量化结果 | `both` | 包含两套入口和参数。确定方案后再导出所需的单一精度 |

**定标和位宽分开选。** W 表示权重，A 表示参加点积的输入激活。先选数字格式，再决定激活步长由谁计算，最后决定相邻算子之间如何换算单位。

| 通用图的选择 | 单个权重 | 点积输入 → 累加器 | 层间处理 |
|---|---:|---|---|
| FP32 | 4 B | FP32 → FP32 | 浮点 |
| INT8，浮点重定标 | 1 B | INT8 → INT32 | 按步长恢复 FP32，计算偏置、分支或激活，再按需编码 |
| INT8，定点重定标 Q28 | 1 B | INT8 → INT32 | 符合条件的连接用定点系数直接产生下一层的 INT8 码。其余连接仍使用浮点 |
| INT16，浮点重定标 | 2 B | INT16 → INT64 | 参与点积的输入和权重用 16 位。非线性函数、偏置和循环状态保留 FP32 |

例如“静态 INT8 + 浮点重定标”和“静态 INT8 + 定点重定标 Q28”都用 8 位权重和 8 位点积输入。**28 指重定标系数的小数位数**。若换算比例为 0.25，带 28 位小数的整数系数就是 $0.25\times2^{28}=67\,108\,864$。累加值为 120 且偏置为零时，转换后的编码是 30。两条路径可能因为舍入顺序、激活近似或中间饱和而得到不同结果。

<a id="int16"></a>
### 何时使用 INT16

选择 **INT16 · 高精度量化**，或运行下列命令。输入必须是含卷积、全连接或循环投影的 `torch_graph_v1` 通用图。只有训练权重时，先[准备计算图](#custom-checkpoint)。仅含激活的图或内置分类器入口没有此选项。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/w16 --precision int16
```

默认无需样本。前馈图可加 `--activation-policy static --calibration-data train_inputs.npy`。RNN 和 LSTM 逐时间步分别给输入和上一步隐藏状态定标，两次投影分别恢复单位，再相加计算门和新状态。INT16 不与 `--q28` 组合。`both` 始终指 FP32 与 INT8。

INT16 单项乘积最多为 $32767^2$，三个同号满幅项就能超过 INT32 上限，所以点积使用 INT64。最终分数仍是浮点数。权重数组通常接近 FP32 的一半，模型参数个数不变。步长、偏置、代码和工作区需要另算。半字编码使用独立的对齐缓冲区，因此 RAM 可能比 FP32 更多，64 位累加在 32 位 MCU 上也可能更慢。优先用独立验证集比较任务指标，再测目标设备的延时和内存。

### 没有校准数据时，非线性函数怎样计算

令当前张量的步长为 $s_x$，编码为 $q_x$。同一个编码 20 在步长 0.1 和 0.01 时分别表示 2 和 0.2。非线性函数收到的实际输入差了十倍，固定查表时不能忽略步长。若输出也要量化，目标是

$$
q_y=\operatorname{clip}\left(R\left(\frac{f(s_x q_x)}{s_y}\right),-L,L\right).
$$

动态定标在推理时扫描当前输入，取 $s_x=\max(\max|x|/L,10^{-12})$。INT8 的 $L=127$，INT16 的 $L=32767$。选择输出步长有三种常见情况。

- **保持同一单位。** 零点为 0 且 $s_y=s_x$ 时，绝对值可直接取 $|q_x|$，ReLU 可直接取 $\max(0,q_x)$。通用图的 INT8 Abs 使用前一种方式，符合条件的 Q28 连接可合并 ReLU 和最大池化。
- **根据本次步长计算编码。** INT8 SiLU 保持 $s_y=s_x$，目标是 $R(q_x/(1+\exp(-s_xq_x)))$。常规路径对短张量逐值计算，达到 64 个元素后按本次步长生成 256 项表，再将结果还原到浮点工作区。并入动态 Q28 时直接用整数阈值决定输出编码，无需这张临时表。
- **先计算浮点非线性，再让下一个投影定标。** 这适用于动态模式中的 GELU、Sigmoid、Tanh 和 INT16 路径。若下一层需要整数输入，会根据它实际收到的张量确定步长。可选的快速数学实现同样不需要训练集。若已有代表性训练输入，也可以让静态 INT8 的 Q28 路径为合适的激活生成离线查找表。

切换位宽前，先确保传入的数据保留了需要的细节。把已经舍入到 8 位的输入送进 INT16 无法恢复丢失的信息。有原始浮点特征时，优先使用 `ai_model_run_quantized`。

<a id="q28"></a>
### 让算子和分支直接传递整数

**动态或静态**决定何时求激活步长，**层间重定标**决定如何把一个算子的整数累加值转换成下一层的输入。这两个选项可以独立选择。建议先保留一份默认结果，再用相同的验证输入比较分数、类别和工作区。

1. 在**量化与导出**选择 INT8 或双版本。通用图有合适的连接时，会出现**层间重定标**。
2. 选择 **定点重定标 · Q28**。没有校准数据时保持动态。需要提前计算系数时，选择[静态校准](#static-calibration)并提供训练样本。
3. 更新资源估算后导出。查看 `manifest.json` 的 `q28.paths` 和 `q28.integer_operators`，确认哪些节点直接传递整数。路径可共享节点，不能用路径数推算速度。`q28.fused_residuals` 列出一次舍入的残差加法，`q28.lookup_entries` 给出各激活表的长度。`q28.float_boundaries` 标明哪些卷积或全连接保留浮点输出。模型最终仍返回 FP32 分数。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/dynamic-q28 --precision int8 --q28
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/limited-q28 --precision int8 --q28 --ram-budget-bytes 8192
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/static-q28 --precision int8 --q28 --activation-policy static --calibration-data train.npz
```

| 条件 | 可以直接传递整数的情况 |
|---|---|
| 动态和静态 | Conv1d、Conv2d、Linear 之间可传递整数。允许紧邻卷积的推理态 BN、ReLU、保持顺序的视图。支持分组卷积 |
| 最大池化 | 窗口与步幅同为 2 或 2×2，无填充，膨胀为 1，关闭向上取整。动态模式只接卷积，可带 BN 和一个单调激活（ReLU、ReLU6、Hardsigmoid）。空间轴须保持不变。动态定标只统计完整窗口的输出 |
| 动态激活 | 单个 ReLU6、Hardsigmoid、abs、SiLU 或 Hardswish 可以并入前面的卷积或 Linear。abs、SiLU 和 Hardswish 后接最大池化时保留浮点交接 |
| 静态平均池化 | AvgPool1d/2d 的步幅等于窗口，无补零、无指定除数、向下取整。AdaptiveAvgPool1d/2d 的每个空间输出维度为 1 |
| 静态激活 | 紧接卷积、卷积加 BN 或 Linear 的单个激活可合并。ReLU6、Hardsigmoid 可用定点限幅。SiLU、Hardswish、GELU、Sigmoid、Tanh、Softplus、LeakyReLU 和 Abs 可查表 |
| 静态分支 | 两个整数张量相加或相乘，支持同形状或逐通道广播，如 `[1,C,H,W] × [1,C,1,1]`。一个张量可交给多个读取者，前提是所有读取者都能使用相同编码 |
| 静态逐通道深度卷积 | 单一上游卷积可按输出通道定标，直接交给保持原形状的深度卷积。要求该深度卷积也能输出整数。上游查表激活或共享分支不满足条件时，先走浮点交接，再按通道编码 |
| 其他情况 | 拼接、一般广播、固定浮点常量参与的加乘、显式保留 FP32 的层和不满足条件的连接仍可使用浮点。后续符合条件的部分可以继续用 Q28 |

例如 `Conv2d → BatchNorm2d → ReLU → MaxPool2d → Flatten → Linear` 只需一份通用计算图。输入尺寸和连接满足条件时，工具会按结构选中这段路径。只有孤立的单层卷积时，没有下一层整数输入可供复用，命令行显式请求 `--q28` 会报错，请省略该选项。

#### 动态 Q28 怎样使用工作区

没有校准数据时，先按第一条命令导出。每次推理都用当前样本定标。卷积边计算边记录每个输出通道的整数最小值和最大值，再用该通道的权重步长、偏置和 BN 参数把端点换算到同一实数单位。这样可以比较不同通道的幅度。只比较裸整数会选错步长。全连接的单行输出每通道只有一个点积，定标开销占比可能更高。

| 导出时的选择 | 首遍做什么 | 得到步长后做什么 |
|---|---|---|
| 保留累加值（默认） | 求范围，同时存下 INT32 点积。融合最大池化时只存每个完整窗口的胜出值 | 逐个读出 4 字节累加值，在同一缓冲区前部顺序写入 1 字节编码。点积只算一次 |
| 按预算重算 | 只求范围，不存整层的点积 | 用同一份输入和权重再算一遍，直接写出 INT8。舍入规则不变，耗时可能增加 |

例如有 128 个输出，保留模式在该层写入期间占 512 B。压缩完只需让前 128 B 保持有效，余下的 384 B 可供后续算子使用。重算模式只需放下 128 B 输出。**整网工作区不能简单相加**，还要考虑每层输入、跳连、临时编码、步长、对齐及它们的存活时间。

需要限制工作区时，在**检查部署预算**中填写 SRAM 总容量和预留量，点击**检查预算**查看策略，再点**应用到导出**。命令行第二条示例限制单份工作区为 8 KiB。仅单独导出动态 INT8 时启用分层选择。能放下就全部保留，否则优先尝试保留乘加量大的层。转换器按完整工作区重新排布和校验。这是启发式选择，实际速度受目标芯片影响。预算仍不够时会报告超限。双版本共用的工作区还要容纳 FP32 张量。

在 `manifest.json` 的 `q28.dynamic_buffers` 中逐层核对 `mode`（`retain` 或 `recompute`）、`dot_passes`、`accumulator_bytes` 和 `output_bytes`。`extra_macs` 给出重算额外增加的稠密乘加估算，包含补零位置，实际内核可能跳过。策略在导出时确定，设备不会在运行中申请额外堆内存或临时改变算法。

#### 静态 Q28 怎样减少重定标和临时存储

静态 Q28 使用代表性训练样本提前求出步长，符合条件的层直接写入 INT8。每个定点输出通道需要两个 64 位系数，每个查表激活需要 1,023 B 常量，直接接收字节的首层还会使用 256 B 输入表。

例如，卷积产生 `[1, 8, 8, 8]`，经过步幅为 2 的 2×2 最大池化后变为 `[1, 8, 4, 4]`。合并后每个窗口先比较 4 个 INT32 点积，只对选中的值做定点乘加、舍入和限幅。整层只需 128 次重定标，单独导出 INT8 时也只需为这份输出安排 128 B。卷积点积仍要计算，整个模型的工作区还要容纳同时存活的输入和其他张量。

在静态导出包的 `manifest.json` 中查找 `q28.fused_max_pools`。键是池化节点名，值是执行该池化的卷积节点名。空对象表示没有合并。遇到以下情况时可据此排查。

- 卷积和最大池化之间可有推理态 BN、ReLU、ReLU6 或 Hardsigmoid。池化必须符合上表条件，卷积结果只供这条链使用，空间布局保持不变。
- 若有其他分支需要池化前的张量，或中间要查激活表，工具会保留独立处理步骤。此时最大池化仍可能在 INT8 域执行。
- 静态合并沿用原校准步长。双版本包还要为 FP32 保留完整张量，比较工作区时请使用相同的导出精度。

静态模式省去了运行时求范围的工作。实际耗时还取决于能合并的算子、张量形状和目标平台。选型时请用同一批输入、同一入口函数和相同的编译选项测量。

**如何控制损失**　先用相同权重、相同定标方式比较开启和关闭 Q28 的结果。再和 PyTorch FP32 比较。校准数据仅来自训练集，测试集应独立。除正确率外，还要核对两版预测不同的样本、关键类别漏检率和分数变化。若模型含深度卷积，优先比较 `--depthwise-per-channel`。量程差异很大时，多保留一次浮点交接可能更合适。

<details>
<summary>Q28 公式、舍入误差和整数范围保护</summary>

通用图在整数连接上使用零点为 0 的有符号编码，范围为 $[-127,127]$。即便接 ReLU，也仍按下一层的有符号编码规则传递。设整数点积为 $a_c$，输入和权重步长分别为 $s_x$ 与 $s_{w,c}$，下一层输入步长为 $s_y$。令 $g_c$ 和 $d_c$ 表示推理态 BN 的缩放与平移。无 BN 时取 1 和 0。

先求输出量程。对通道 $c$，令 $u_c(a)=g_c(s_x s_{w,c}a+b_c)+d_c$。设 $l_c,h_c$ 是该通道参与定标的整数点积两端。动态模式按本次输入计算

$$
p=\max_c\max\left(|f(u_c(l_c))|,\;|f(u_c(h_c))|\right),\qquad
s_y=\max\left(\frac{p}{127},10^{-12}\right).
$$

这里 $f$ 可以是恒等、ReLU、ReLU6、Hardsigmoid 或绝对值。SiLU 和 Hardswish 在负半轴不单调，不能从两个端点推断其输出峰值。实现中对这两者取 $f(u)=u$，先把激活前的值编码成 INT8，再用同一步长做整数门控。这样无需校准样本，代价是较小的输出可能用不满编码范围。SiLU 用预计算对数阈值比较来确定最近的整数码。Hardswish 用定点计算 $\operatorname{clip}(1/2+q s_y/6,0,1)$，再乘回 $q$。

以恒等或 ReLU 为例，步长确定后可按下式将**比例和偏移**换算成 Q28。

$$
A_c=R\left(2^{28}\frac{s_xs_{w,c}g_c}{s_y}\right),\quad
B_c=R\left(2^{28}\frac{b_cg_c+d_c}{s_y}\right).
$$

$$
q_{y,c}=\operatorname{clip}\left(R\left(\frac{A_ca_c+B_c}{2^{28}}\right),q_{\min},127\right).
$$

$R$ 表示最近偶数舍入。经过 ReLU 时 $q_{\min}=0$，否则为 $-127$。BN 缩放为负时，输出最大值对应整数累加的最小值。动态模式会检查两个端点。系数取整可能让临近半整数的结果相差一个编码，后续层可能放大差异。

静态最大池化在同一通道内使用相同的乘数和偏置。记上式的完整编码为 $Q_c(a)$。舍入和限幅保持顺序，因此窗口 $W$ 的最大输出码满足

$$
\max_{i\in W} Q_c(a_i)=
\begin{cases}
Q_c(\max_{i\in W}a_i), & A_c\ge 0,\\
Q_c(\min_{i\in W}a_i), & A_c<0.
\end{cases}
$$

乘数为零时所有输入都映射为同一个码。这里使用量化后实际写入 C 数组的乘数符号。该等式只改变计算顺序，不引入新的舍入误差。

对于 ReLU6，动态量程上限取 6。Hardsigmoid 把上式的增益除以 6，偏移在除以 6 后再加 0.5，并按 $[0,1]$ 的实际输出范围定标。绝对值直接取有符号编码的幅度。保留模式和重算模式共用定标、舍入及饱和逻辑。

**静态残差只做一次舍入**　若卷积或全连接的输出只用于紧邻的同形状加法，另一条支路的步长为 $s_r$，编码为 $q_r$，则把 $C=R(2^{28}s_r/s_y)$ 也提前算好。将前式中的 $A_ca_c+B_c$ 换成 $A_ca_c+B_c+Cq_r$，两路求和后统一舍入，省去投影结果先转成 INT8 的误差。导出时一并检查这项的范围。对于普通逐元素乘法，系数为 $R(2^{28}s_1s_2/s_y)$，乘以两路输入编码之积。平均池化先做整数求和，除数折进倍率。

**静态非线性查表**　以 SiLU 为例，先在 PC 上求 $f(x)=x/(1+e^{-x})$。设查表步长为 $h$，对 $k=-511,\ldots,511$ 生成

$$
T[k+511]=\operatorname{clip}\bigl(R(f(kh)/s_y),-127,127\bigr).
$$

运行时，上一层将累加值按 $h$ 换算成有符号索引，限制到表内，再直接读取下一层的 INT8 编码。这一步保留比 INT8 更细的输入网格，无需先把激活前的值压成 8 位。表格离线生成，MCU 不需要为这段逐点调用指数函数。转换器用校准样本比较多个候选步长，选择输出均方误差较低的网格。实际步长记录在 `activation_calibration.lookup_steps`。超过标定范围的输入会被限幅。

设每个输出的点积长度为 $L$，则 $|a_c|\leq L\times127^2$。工具还检查 $|A_c|L\times127^2+|B_c|$ 能否安全地用 INT64 表示。动态模式可对超界通道使用浮点重定标。静态模式在必要时增大下一层的步长，并把原值和实际值记录到 `activation_calibration.q28_step_adjustments`。出现调整时先检查样本是否让整条通道始终输出零。无法安全表示的情况会在导出时报告。

</details>

<a id="depthwise-quantization"></a>
### 深度卷积怎么选

在**量化与导出 → 深度卷积**中选择。以下选项仅针对含深度卷积的通用图，作用于量化路径，与 MaxAbs / MSE 权重量化设置相互独立。

| 选项 | 适用情况 | 命令行 |
|---|---|---|
| 整张量定标 | 各输入通道幅度相近，先用默认值 | 无需附加选项 |
| 逐通道定标 | 强通道掩盖弱通道时，每个输入通道使用自己的步长 | `--depthwise-per-channel` |
| 保留 FP32 | 判断误差是否集中在深度卷积，允许该层多用存储 | `--fp32-depthwise` |

以 INT8 为例，两个通道的峰值为 12.7 和 0.0127。共用步长 0.1 时，弱通道全部舍入为零。逐通道定标后，它的步长约为 0.0001，可以保留细节。后两种选择互斥。若保留深度卷积为 FP32 后图中没有其他可量化算子，请直接选 `fp32`。

<details>
<summary>展开查看通用图的训练后量化公式</summary>

通用图在训练结束后量化权重。默认的动态量化在运行时根据当前输入确定激活步长，无需校准集。前馈图也可用[代表性样本固定激活步长](#static-calibration)。令 $R$ 表示舍入到最近整数，恰在中间取偶数。设幅值上限 $L=2^{N-1}-1$，其中 $N$ 为 8 或 16。MaxAbs 对第 $c$ 个输出通道的权重取

$$
s_{w,c}=\max\left(\frac{\max_j |w_{c,j}|}{L},10^{-12}\right),\qquad
q_{w,c,j}=\operatorname{clip}\left(R(w_{c,j}/s_{w,c}),-L,L\right).
$$

进入整数点积前，输入 $x$ 按相同规则编码为所选位宽的有符号整数。权重和内部激活的零点均为 0。即使从外部传入无符号字节，也会先根据入口的步长和零点解释实数值。使用浮点重定标时，卷积和全连接先在整数域累加，再按两个步长还原并加上浮点偏置 $b_c$。

$$
y_c\approx s_xs_{w,c}\sum_j q_{x,j}q_{w,c,j}+b_c.
$$

**为什么有时还原为浮点？** 各输出通道的整数和可能使用不同单位。例如两路的整数和都是 100，步长乘积分别为 0.01 和 0.02，忽略偏置后对应的实数分别是 1 和 2。残差相加前必须统一单位。默认路径用 FP32 交接，便于分支、拼接和浮点算子读取。启用 [Q28](#q28) 后，满足条件的连接直接换算到下一层的整数单位。

**哪些运算能共用这条公式？** 只要同一个点积中的乘积具有相同的步长，就能先累加，再按输出通道乘一个常数、加一个常数。输入是一维波形还是二维图像都不影响这个条件。如果不同输入通道的步长各异，普通卷积需要先统一步长或分组累加。深度卷积每个输出只读一个输入通道，可以分别处理。

MSE 方法为每行尝试多种步长，选择原权重和还原权重之间均方误差最小的候选。搜索只在导出时进行。循环层对输入与隐藏态的投影逐时间步处理，门函数和状态保留 FP32。

</details>

<a id="compression"></a>
## 7. 校准与剪枝何时可用

**先看文件类型。** 通用图可直接量化。若要实际删减自定义图的通道或隐藏单元，请在原训练工程中完成剪枝和微调，再重新捕获。工作台内的结构化剪枝需要已知层间依赖，仅对下表的时序分类器开放。一个用 `save_graph_checkpoint` 保存的 Conv1d 网络仍属于通用图。

<a id="cnn-features"></a>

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

在**量化与导出**选择 `int8` 或 `both`，通用前馈图还可选 `int16`。把**激活量化**设为**静态 · 训练样本校准**，选择数据文件。默认读取前 256 个样本。样本按类别排序时，请先打散或自行选取代表性子集。没有代表性数据，或输入范围随场景变化很大时，优先用动态量化。

| 模型 | 可选方法 | 运行时行为 |
|---|---|---|
| 通用前馈图 | MinMax，选择 `.npy` 或 `.npz` | 固定卷积、Linear 的输入步长，逐通道深度卷积按输入通道定标。INT8 还会固定 Abs、SiLU 的输入步长，可配合 Q28 |
| 内置时序 CNN | MinMax 或均衡校准 | 可为卷积和第一层全连接生成 Q28 整数系数 |
| 含 RNN 或 LSTM 的图、内置循环分类器 | 保持动态 | 隐藏状态随时间变化，输入和隐藏态逐步定标 |

```sh
python ai_baseon_c/tools/convert_model.py cnn.pth --output-dir build/static --precision int8 --activation-policy static --calibration-data train.npz --calibration-samples 256 --bundle-runtime
```

**通用图如何定标？** 工具在 CPU 上逐个样本执行已解析的 FP32 图。对每个待量化节点，观察其输入绝对值在所有校准样本上的最大值 $M$，写入步长 $s_x=\max(M/127,10^{-12})$。校准不需要标签。可在 `manifest.json` 的 `activation_calibration` 中检查实际使用的样本数、输入摘要、`input_scales` 和 `zero_range_channels`。若有通道始终为零，应检查样本覆盖面。遇到计算量上限时，可减少样本数或先筛选子集。

**怎样检查饱和？** 例如校准峰值为 2.54，步长为 0.02。部署时 +3.0 会被截到编码 127，还原后仅为 2.54。请用包含强信号、弱信号和异常幅值的独立数据比较动态和静态结果。若关键类别召回下降，补充相应训练样本重新校准，或改回动态量化。

**内置 CNN 的均衡校准**需追加 `--calibration-method balanced` 和标签，每个输出类别至少包含 4 个选中的训练样本。工具均衡抽样、搜索激活范围并调整分类偏置。可用 `--calibration-protected-classes` 指定优先保护的类别。每个受保护类至少需要 4 个动态模型预测正确的校准样本，且至少保留一个非保护类。提高召回可能增加误报。

<a id="static-head-profile"></a>

若已有离线拟合的分类头，可在均衡校准中展开**使用已拟合的分类头**，或传入 `--static-head-profile head.json`。该文件必须与模型、权重量化和校准条件匹配。没有配套文件时保持空白。

<details>
<summary>内置时序 CNN 如何使用无符号激活和 Q28 重定标</summary>

内置时序 CNN 由检查点中的结构声明识别，转换器已知各层的连接方式，直接调用 C 运行库。它使用无符号字节，实数近似为 $x=s_x(q_x-z_x)$。同一个网络若通过 `save_graph_checkpoint` 捕获，则按前文的通用图规则导出。内置时序 CNN 无需附加 `--q28`。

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
| L1 结构化、FPGM | 分别依据权重大小、滤波器冗余删减通道或隐藏单元，无需校准数据 |
| 剪枝后蒸馏 | 用原模型输出指导小模型，至少提供 8 个代表性训练输入 |
| Taylor + 重建、重建引导通道剪枝 | 用校准数据评估敏感度或补偿误差，后者仅用于内置 CNN |
| 线性头 SVD | 内置 CNN 的相邻线性层之间没有非线性时，尝试降低矩阵秩 |
| 非结构化置零 | 适合研究权重敏感性，稠密存储和运算量一般不会减少 |

<a id="platforms"></a>
## 8. 编译部署包

先看导出目录里的 `README.txt`。通用图只需编译 `model.c` 并包含 `model.h`。若包内有 `runtime/`，请一并添加 `manifest.json` 中 `bundled_runtime.sources` 列出的源文件，并把 `runtime/` 加入头文件搜索路径。没有附带运行库的专用模型需链接 [C 算子库](../ai_baseon_c/README.md)。

| 文件 | 在应用中的用途 |
|---|---|
| `model.c`、`model.h` | 模型参数、推理实现、输入输出常量、工作区类型和调用接口 |
| `manifest.json` | 核对模型来源、数据布局、量化设置、参数字节和工作区估算，无需嵌入固件 |
| `example.c` | 独立运行示例。已有 `main` 的项目中不要重复编译 |
| `README.txt` | 当前部署包使用的源文件和编译选项 |

**目标设置**　默认 `auto` 根据编译目标选择可用的内核，例如 Arm DSP 或 NEON。`portable` 使用通用 C 路径。要求严格禁用 DSP 和硬件浮点的目标可选择 `stm32f407-no-dsp`，此配置面向 Armv7-M 软浮点 ABI。使用 Arm GCC 时，应用、模型和链接步骤应统一使用 `-mthumb -march=armv7-m -mtune=cortex-m4 -mfloat-abi=soft`。仅选择通用 C 并不能禁止编译器自行生成扩展指令。

**浮点设置**　目标需要 IEEE 754 单精度浮点及数学库。GCC 使用 `-ffp-contract=off -fno-fast-math`，链接时保留 `-lm`。运行环境采用最近偶数舍入，保留次正规数。需加速部分激活时可统一添加 `-DNN_FAST_ACTIVATIONS=1`。快速模式为 Sigmoid、SiLU、Tanh、Softplus 等提供近似实现。标准 GELU 在 $|x|<6$ 时用六段七次多项式近似正态分布尾概率，在区间外使用饱和值。默认使用标准数学路径。对比时，主机和目标都使用相同的宏、舍入模式和编译选项，比较最终分数与分类结果。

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

**内存如何分配？** 每个并发调用者使用独立工作区，输入、输出、工作区不能重叠。若从内存池分配，查询 `ai_model_workspace_size()` 和 `ai_model_workspace_alignment()`，两者单位均为字节。只读权重可共享。每次循环模型推理从零状态开始，复用工作区不会延续上一段序列的隐藏状态。

<a id="deployment-budget"></a>
### 设置部署预算

工作台用 KiB 填写 Flash、SRAM 容量和各自的预留量，1 KiB 等于 1,024 字节。**应用到导出**后，本次工作台会话的后续导出都要满足剩余容量。重新打开预算窗口可修改或**解除限制**。仅点击**检查预算**不会改变已启用的限制。单独导出[动态 INT8 Q28](#q28) 时，预览和导出都按可用 SRAM 选择保留或重算点积。

命令行直接传入扣除预留量后的**可用字节数**。两个选项可单独使用。下例允许参数数组使用 256 KiB，单份工作区使用 64 KiB。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/limited --precision int8 --flash-budget-bytes 262144 --ram-budget-bytes 65536
```

超限会报告所需量和超出字节数，并取消本次导出。成功时可在 `manifest.json` 的 `deployment_budget` 中核对结果。

- **Flash** 只统计部署参数数组，含权重、偏置、步长等。还要为推理代码、只读配置、对齐和应用程序预留空间。
- **RAM** 按常见 Arm 对齐规则估算一份工作区，并在指定上限后用 C11 静态断言核对目标编译器的 `sizeof`。栈、输入输出、并发实例和其他任务需另计。最终以链接映射和运行时栈峰值为准。

<details>
<summary>如何降低 RAM 使用或用 RAM 换取速度？</summary>

- 通用图在导出时自动安排内存。一个张量的最后一次读取结束后，空出的区域可用来存放其他张量、INT8 编码、SiLU 表或循环层临时数据。分支共享的输入要等到最后一个分支读完。INT16 编码放在独立的 `int16_t` 数组中，各投影按生命周期复用。空间不足或无法节省时保留独立缓冲，设备端无需运行分配器。
- 查看 `workspace_peak_node` 和 `quant_scratch_node` 定位峰值来源。`scratch_offsets_bytes` 记录复用区域相对 `arena` 起点的字节偏移。`scratch_reuse_bytes` 是与单独分配临时数组相比减少的成员字节，结构体末尾对齐可能使实际差值不同。
- 内置 INT8 CNN 默认直接读取常量。`--cache-policy copy --cache-budget-bytes 1024` 最多为完整卷积层的权重副本预留 1,024 字节，另有初始化标记和对齐开销。`packed` 在自动目标下为适用的 Arm DSP 内核预展开权重，通常需要更多 RAM。
- 内置 INT8 RNN / LSTM 可设 `--recurrent-block 2` 复用两个时间步的输入权重。若隐藏宽度为 $H$，分别增加 $2H$ 或 $8H$ 个 `int32_t` 的投影暂存。内存紧张时用默认的单步方式。

</details>

<a id="validation"></a>
## 10. 检查结果与排错

1. **检查输入。** 保存训练程序送入 `forward` 的一份真实张量。让 C 读取同样的值和顺序，先排除预处理差异。
2. **检查浮点。** 用模型的 `eval()` 输出与 `ai_model_run_fp32` 比较。核对输出形状和各分量误差，不能只看最终类别。
3. **检查量化。** 对同一批样本调用 `ai_model_run_quantized`。分类任务看准确率和各类召回率，宏召回是各类召回率的算术平均，每类权重相同。回归任务可看平均绝对误差和最大误差。
4. **检查部署预算。** `parameter_bytes` 是参数数组字节数，`workspace_bytes_lower_bound` 是未计填充的工作区下界。按[部署预算](#deployment-budget)核对目标编译结果。

| 遇到的现象 | 优先检查 |
|---|---|
| 文件能打开但只能查看张量 | 是否缺少原模型结构。选择[从训练权重准备计算图](#custom-checkpoint) |
| 提示 `Unsupported PyTorch operation` 或 `module` | 在**工具 → 操作记录与诊断**中找出报错节点，按[精确写法](operators.md)核对，不要仅凭层名判断 |
| 提示 `no INT8 operators` | 图中没有可量化节点，请改用 `--precision fp32` |
| 输出全相同或偏差很大 | 核对 CHW 与 HWC、RGB 与 BGR、序列轴、输入步长和零点。确认实际调用了预期的精度入口 |
| 编译提示重复符号或未定义引用 | 检查是否重复编译 `example.c` 或运行库，是否漏加清单中的源文件或数学库 |
| 推理返回非零 | 先检查初始化状态、空指针、元素数、对齐、缓冲区重叠、NaN 和无穷值。失败时不要使用输出 |
