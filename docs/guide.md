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

**输入约定**　批量为 1，形状固定，模型须处于 `eval()` 模式。可直接使用单张量接口，也可将[多路输入和字典输出](#named-ports)打包为一份输入和一份输出。更换分辨率或序列长度时，检查后续层的尺寸并重新捕获。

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
gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math build/image/model.c build/image/example.c -lm -o build/image_example
```

Linux 或 macOS 运行 `./build/image_example`，Windows 运行 `.\build\image_example.exe`。程序用全零输入打印四个浮点分数，供确认编译与调用流程。示例权重没有实际分类能力。

| 常用参数 | 用途 |
|---|---|
| `--plan` | [只读检查](#plan)并输出一份 JSON，与 `--output-dir` 二选一 |
| `--output-dir` | 指定部署包目录。不同模型和候选精度建议各用独立目录 |
| `--precision fp32` / `int8` / `int16` / `both` | 浮点、8 位量化、16 位量化或 FP32 和 INT8 双版本。命令行默认为 `int8`，纯浮点算子图要显式选 `fp32` |
| `--optimize manual` / `balanced` / `ram` / `flash` | 选择[自动规划目标](#auto-plan)，默认按指定配置部署 |
| `--weight-scaling maxabs` / `mse` / `refine` | 为每行权重选择步长，默认 `maxabs`。[比较三种方法](#refine) |
| `--q28` / `--adaptive-q28` | 启用整数重定标。后者只用于有校准数据的通用图，自动选择[投影系数小数位](#adaptive-q28) |
| `--prefix sensor_a` | 更改默认 C 符号前缀 `ai_model`。同一程序链接多个模型时使用不同前缀，并分目录管理同名文件 |
| `--runtime-target` | 选择[目标实现](#platforms)，默认 `auto` |
| `--bundle-runtime` | 为内置时序分类器附带所需的 C 算子源码。通用图已包含所需实现 |

更多选项见 `python ai_baseon_c/tools/convert_model.py --help`。命令行允许更新已有部署包，手工修改的运行库文件可能与清单冲突。将应用代码放在导出目录之外。

<a id="plan"></a>
### 批量转换前先检查模型

脚本或 AI 助手可以先读取模型、检查算子连接并计算内存布局。下面用同一份图像模型试算 INT8 和 Q28，给一份工作区留 64 KiB。命令会把结果写到标准输出，不会创建部署目录。

```sh
python ai_baseon_c/tools/convert_model.py build/examples/image.pth --plan --precision int8 --q28 --ram-budget-bytes 65536
```

使用 Windows 单文件版时，把命令开头的 `python ai_baseon_c/tools/convert_model.py` 换成 `AI4C-Model-Studio.exe --convert`。自动化程序应捕获标准输出，按 UTF-8 解析 JSON，并先检查 `format` 是否为 `ai4c_plan_v1`。

| 退出码 | 含义 | 下一步 |
|---|---|---|
| `0` | `ok=true`，满足已指定的预算 | 把 `--plan` 换成 `--output-dir build/image-int8`，其余选项保持一致 |
| `3` | 模型可以规划，`fits_budget=false` | 读 `budget.ram_shortfall_bytes` 和 `budget.flash_shortfall_bytes`，按缺口调整方案，重新检查 |
| `2` | 模型读取、选项或图校验失败，`ok=false` | 读 `error`。例如先补齐输入尺寸，或更换该图支持的精度 |

在可规划的结果中，`budget.parameter_bytes` 是常量数组字节数，`budget.workspace_bytes_aligned` 是含预计对齐填充的一份工作区。实际使用多份或流式上下文时，查看 `budget.ram_required_bytes`。代码、栈和输入输出需[另计](#deployment-budget)。通用图的 `nodes` 按执行依赖排列，`inputs` 中的 `-1` 代表模型输入，其他数字是从 0 开始的节点索引。融合见 `graph_optimizations`，定点路径和上采样策略可分别查看 `memory.q28`、`memory.resize`。

**检查的边界。** 规划会读取权重文件，跳过校准、生成 C 和推理。选择 `--activation-policy static` 可以先估算用量，看到 `calibration_required=true` 后在正式导出时提供校准数据。若 `inferred_from_weights=true`，还需核对训练程序的 `forward`。导出后比较清单和规划中的 `checkpoint_sha256`，再用同一批输入[验证数值](#validation)。

<a id="auto-plan"></a>
### 让工具按预算选择方案

先给应用代码、输入输出、栈、其他任务和必要的流式状态留出空间。剩余的 RAM 才是可给模型工作区的上限。如果暂时不知道设备上限，先不设预算，比较候选方案的开销。

在 Studio 的**量化与导出 → 层间计算与自动规划**里选择目标，点击**更新资源估算**。需要限制内存时，再打开**检查部署预算**并应用。内置 RNN、LSTM 在**INT8 循环层的输入投影**中选“自动 · 按预算复用”。只有能使用对应功能的模型才会出现这些选项。

| 我的目标 | 命令行选项 | 转换器会如何选择 |
|---|---|---|
| 明确指定计算方式 | `--optimize manual`，默认 | 保留指定的重定标和投影方式。仍会安排缓冲区复用，按已设预算规划重算与上采样 |
| 先试一版，尽量减少重复计算 | `--optimize balanced` | 优先减少重算的乘加次数，计入提前做 1×1 卷积节省的乘加。随后比较输入投影组数、整数覆盖和临时窗口 |
| 尽量缩小工作区 | `--optimize ram` | 优先选择对齐后工作区最小的候选。动态 INT8 还会尝试只保存部分累加结果，空间相同时尽量少重算 |
| 尽量减小模型常量 | `--optimize flash` | 优先选择参数、步长、查找表等常量数组总字节数较小的候选。代码大小请查最终固件的链接映射 |

例如为单个模型留 16 KiB 工作区和 160 KiB 模型常量，先尝试均衡方案。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --plan --optimize balanced --ram-budget-bytes 16384 --flash-budget-bytes 163840
```

1. **检查是否放得下。** 自动模式优先选择同时满足两项预算的候选。全部超限时，规划只展示两项缺口之和最小的方案，正式导出会停止。可调整预留量、重新选精度或缩小模型。
2. **看选中了什么。** 在规划 JSON 中取 `memory.optimization.candidates[memory.optimization.selected]`。下标从 0 开始。`workspace_bytes` 含对齐填充，`replay_macs` 是每次推理额外重算的乘加数。`saved_resize_macs` 是提前卷积节省的乘加数。导出后的清单将同一记录放在顶层 `optimization`。
3. **看内存为何够用。** 通用图的 `memory.arena` 只描述复用区。`capacity_bytes` 是该区的容量，`peak_live_bytes` 是同一时刻需保留的最大字节数，`peak_live_index` 是首次达到该值的节点。两者之差可能来自连续空间要求。放在区外的步长等数组另占工作区，判断能否部署请用完整的 `budget.workspace_bytes_aligned`。
4. **按相同选项导出并验证。** 通用图可比较浮点与定点重定标、上采样窗口和动态重算。显式指定 `--q28` 会保留定点路径。内置 RNN、LSTM 可比较单步和两步输入投影。没有可替换路径时仅评估一个方案。

自动模式保持精度、权重步长选择方法、激活校准方式和深度卷积粒度。它不读取验证集挑选方案。改变重定标路径可能改变分数。候选比较只覆盖当前实现的合法组合，实际耗时还受访存、缓存和编译目标影响。需要比较精度时，固定输入和预处理，逐项检查分数、类别和关键类别召回率。

<a id="quantization"></a>
## 6. 如何选择精度

| 目标 | 先选 | 下一步 |
|---|---|---|
| 确认导出的图和训练模型一致 | `fp32` | 对同一份预处理输入比较 PyTorch 和 C 输出 |
| 希望减少权重占用 | `int8` 和 MaxAbs | 在独立验证集上比较任务指标、参数字节和工作区 |
| 少量大权重使精度下降 | `int8` 和 MSE 或 Refine | 搜索使各行重建误差较小的步长。可能裁剪极端值，需要重新检查预测 |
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

1. 在**量化与导出**选择 INT8 或双版本。通用图有合适的连接时，会出现**层间计算与自动规划**。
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
| 动态和静态平均池化 | AvgPool1d/2d 的步幅等于窗口，无补零、无指定除数、向下取整。AdaptiveAvgPool1d/2d 的每个空间输出维度为 1。窗口元素数乘以 127 不能超过 INT32 上限 |
| 静态激活 | 紧接卷积、卷积加 BN 或 Linear 的单个激活可合并。ReLU6、Hardsigmoid 可用定点限幅。SiLU、Hardswish、GELU、Sigmoid、Tanh、Softplus、LeakyReLU 和 Abs 可查表 |
| 动态和静态分支 | 两个整数张量相加或相乘，支持同形状或逐通道广播，如 `[1,C,H,W] × [1,C,1,1]`。一个张量可交给多个读取者，前提是所有读取者都能使用相同编码。动态分支也可接 ReLU |
| 动态逐通道深度卷积 | 上游卷积及其融合操作保持输出形状，只有紧接的一个深度卷积读取结果，且深度卷积可输出整数时，直接传递 INT8 编码和各通道的步长。上游本身也可为深度卷积。深度卷积作为首层时可从输入逐通道编码 |
| 静态逐通道深度卷积 | 单一上游卷积可按输出通道定标，直接交给保持原形状的深度卷积。要求该深度卷积也能输出整数。上游查表激活或共享分支不满足条件时，先走浮点交接，再按通道编码 |
| 其他情况 | 拼接、一般广播、固定浮点常量参与的加乘、显式保留 FP32 的层和不满足条件的连接仍可使用浮点。后续符合条件的部分可以继续用 Q28 |

例如 `Conv2d → BatchNorm2d → ReLU → MaxPool2d → Flatten → Linear` 只需一份通用计算图。输入尺寸和连接满足条件时，工具会按结构选中这段路径。只有孤立的单层卷积时，没有下一层整数输入可供复用，命令行显式请求 `--q28` 会报错，请省略该选项。

#### 动态分支怎样保持各自的量程

设两路整数码为 $q_a,q_b$，各自的步长为 $s_a,s_b$。直接相加只在两个步长相同时才有意义。动态加法先用 $u=\max(s_a,s_b)/2^{22}$ 对齐两个分支。记 $R$ 为就近舍入，中点取偶数。合并后的整数为

$$
r=q_a R(s_a/u)+q_b R(s_b/u).
$$

两路的幅度之和至多是 $2\times127\times 2^{22}$，可以用 INT32 存放。乘法更简单，直接计算 $r=q_a q_b$，单位为 $u=s_a s_b$。平均池化时把窗口的编码相加，单位为输入步长除以窗口元素数。

若紧接 ReLU，先将负值截到零。首遍求 $\max |r|$，得到 $s_y=\max(u\max|r|/127,10^{-12})$。第二遍使用 $R(2^{28}u/s_y)$ 做定点重定标。步长只按节点计算，逐元素运算在整数域完成。22 位用于加法前对齐，28 位用于最后的重定标。动态分支已经对各自输入做过舍入，和静态融合残差的舍入次数可能不同。

转换器跟踪每个步长的最后一次读取。若某个分支还需要原步长，另一个分支会写到独立的位置。若某个读取者只接受浮点值，或不同分支需要不同粒度的步长，相关连接会退回浮点交接，随后按各自需要重新编码。不会把一组通道步长误用为一个共享步长。

#### 动态 Q28 怎样使用工作区

没有校准数据时，先按第一条命令导出。每次推理都用当前样本定标。卷积边计算边记录每个输出通道的整数最小值和最大值，再用该通道的权重步长、偏置和 BN 参数把端点换算到同一实数单位。这样可以比较不同通道的幅度。只比较裸整数会选错步长。全连接的单行输出每通道只有一个点积，定标开销占比可能更高。

| 导出时的选择 | 首遍做什么 | 得到步长后做什么 |
|---|---|---|
| 保留累加值（默认） | 求范围，同时存下 INT32 点积。融合最大池化时只存每个完整窗口的胜出值 | 逐个读出 4 字节累加值，在同一缓冲区前部顺序写入 1 字节编码。点积只算一次 |
| 部分重算 | 照常求范围，保留前若干输出通道的点积，独立定标的通道可立即压缩 | 先压缩已保存的点积，再对剩余通道重算并直接追加 INT8。适用于单批次卷积 |
| 全部重算 | 只求范围，不存点积 | 用同一份输入和权重再算一遍，直接写出 INT8。舍入规则不变，耗时可能增加 |

例如，卷积输出有 8 个通道，每通道 16 个位置。最终 INT8 输出占 128 B。若整层共享输出步长，保留全部 INT32 点积需要 512 B。即使只分到 128 B，也能先存下前两个通道的 32 个点积。首遍结束后将它们压缩到开头的 32 B，剩下 96 B 刚好写入另 6 个通道的 INT8 编码。这样比整层重算少做四分之一的重复乘加。

规划器区分写入点积的时刻和压缩后的存活时间。写满 512 B 的缓冲区在压缩后只需保留前 128 B，余下的 384 B 可以交给后续算子。若有跳连，前 128 B 会保留到最后一次读取。**整网工作区不能简单相加**，还要考虑各层输入、临时编码、步长和对齐。应用程序的栈、外部输入输出和其他任务占用需另外预留。

需要限制工作区时，在**检查部署预算**中填写 SRAM 总容量和预留量，点击**检查预算**查看策略，再点**应用到导出**。命令行第二条示例限制单份工作区为 8 KiB。仅单独导出动态 INT8 时启用分层选择。双版本共用的工作区还要容纳 FP32 张量。

转换器在电脑上先检查单遍方案。超出预算时，先比较各层全部保留与仅使用输出空间的组合。候选不超过 7 层时枚举这两种选择，更大的图使用有次数上限的搜索。然后利用剩余空间，优先尝试保留每多占一个字节能节省更多乘加的通道。每次试放都会重新核算实际布局和对齐。通道搜索采用有上限的试探，无法保证任意复杂图都能找到全局最优方案。

指定预算后，`q28.planning` 中的 `layouts_evaluated` 是评估次数，`workspace_bytes` 是选定方案的对齐后字节数。`optimal_for_fixed_allocator` 仅说明在当前分配规则和固定计算图下是否能确定重算量最少。实际速度还受访存和处理器影响。

在 `manifest.json` 的 `q28.dynamic_buffers` 中逐层核对以下字段。策略在导出时确定，设备无需在运行时搜索或申请堆内存。

| 字段 | 读法 |
|---|---|
| `mode` | `retain` 全部保留，`partial` 部分重算，`recompute` 全部重算 |
| `retained_channels`、`recomputed_channels` | 首遍完成后无需重算、需要重算的输出通道数。两者之和是该层输出通道数 |
| `dot_passes`、`extra_macs` | 最多计算几遍，以及额外的稠密乘加估算。两遍可能只涉及末尾几个通道。估算含实际内核可跳过的补零位置 |
| `accumulator_bytes`、`output_bytes` | 同时保存的 INT32 点积字节数和最终 INT8 输出字节数。两者可共用空间 |
| `peak_write_bytes` | 该层输出写入期间的峰值，按 4 字节对齐。整网大小以 `ai_model_workspace_size()` 为准 |

#### 量化算子如何选择处理器指令

通用图导出时保留默认目标 `auto`，在编译 `model.c` 时指定实际处理器。转换器先根据卷积核、步幅和张量大小筛选可用路径，编译器再根据目标指令集选择实现。同一个部署包可以为不同处理器分别编译。设备端无需探测 CPU、重排整个输入或分配堆内存。

| 实际编译目标 | 可使用的加速方式 |
|---|---|
| 小端 Cortex-M，编译器声明 DSP 和 SIMD32 | INT8 输入在寄存器内扩展为半字，用 `SMLAD` 一次累加两个乘积。INT16 路径用 `SMLALD` 保留 64 位累加范围。整数 DSP 可与软浮点 ABI 一起使用。 |
| Cortex-A7、A9、A35、A53 等启用 NEON 的目标 | 连续卷积窗口一次处理 8 个 INT8 或 4 个 INT16 输出位置。全连接及循环层的输入、状态投影按向量做点积。 |
| NEON 且编译器声明 Dot Product 扩展 | 有符号 INT8 点积每次用 `SDOT` 处理 16 对元素。普通 NEON 目标沿用扩宽乘法，部署时无需为它们开启点积扩展。 |
| 芯来 RV32，启用 Xxldsp | `SMAQA` 每次累加 4 对有符号字节，`SMAQA.SU` 处理有符号权重和无符号输入。适合连续点积，尾部逐项计算。 |
| RISC-V Zve32x 或标准 V 向量扩展 | INT8 点积先扩宽乘法，再以 32 位精度归约。通用图中的连续卷积窗口、部分步幅为 2 的卷积、1×1 卷积也可向量化。具备 64 位向量元素时，INT16 点积可扩大到 64 位累加。 |
| 无匹配扩展、主动禁用加速，或导出时选择 `portable` | 使用通用 C。边界、尾部和不连续窗口也有对应的通用实现。 |

**编译示例**　使用 GCC 编译 Cortex-M4 软浮点工程时，可给整个工程设置 `-mcpu=cortex-m4 -mthumb -mfloat-abi=soft`，给 `model.c` 补充 `-DNN_GRAPH_M_CORE=4`。硬浮点工程沿用项目已有的 FPU 和 ABI 选项。AArch32 工程需确认所用芯片、工具链和系统都已启用 NEON。不要为不具备相应指令的芯片添加扩展选项。严格限制指令集时，参见下文的目标设置。

**区分 M4 与 M7**　用 `-DNN_GRAPH_M_CORE=4` 或 `=7` 指明调度策略。若不指定，优先读取编译 `model.c` 时可见的 CMSIS 宏 `__CORTEX_M`，再按编译器提供的浮点能力估计。部分 M7 只启用单精度，建议明确指定。没有足够信息时默认单行。型号提示不会启用硬件本身缺少的指令。

**卷积窗口怎样复用**

- 普通卷积按输入平面连续读取。M 系列 DSP 的 INT8 四列窗口优先用于核宽 3，或输出至少 16 列的 1×5 卷积。1×1 卷积可跨相邻输入通道配对。分组卷积遵守组边界，深度卷积不混合不同通道。
- 动态和静态 Q28 支持核宽为 3 或 5、横向膨胀为 1 的专用分块。深度卷积可用横向步幅 1 或 2，普通或分组卷积可用横向步幅 2。DSP 每次处理 4 个输出，NEON 每次处理 8 个。无需展开整张输入，边界和尾列走常规路径。清单中的 `q28.depthwise_tile_candidates` 与 `q28.stride2_tile_candidates` 分别列出有机会分块的深度卷积和其他降采样卷积。实际采用的路径还取决于指令集、完整列数和编译选项。
- 动态 INT8 Q28 还能借用工作区，对部分卷积一次整理 8 列、最多 16 个输出通道。适用于单批次、无填充、步幅和膨胀为 1、核宽 3/5/7、输出宽度至少 16、每组至少 2 个输入和 4 个输出通道的保留模式。支持融合两点 MaxPool1d。以宽度 5 为例，8 个相邻窗口只需要 12 个连续输入位置。清单中的 `packed_offset_bytes` 和 `packed_capacity_bytes` 已计入工作区，空间不足时改走常规窗口。

**如何在自己的设备上比较**　每次只修改一个编译选项，保持时钟、缓存、权重位置、输入和编译优化级别相同。分别比较输出、推理耗时和镜像大小。使用 `-Os` 时，常规卷积优先缩小代码体积。

| 编译 `model.c` 时添加 | 作用 |
|---|---|
| `-DNN_GRAPH_USE_Q28_TILES=0` | 仅关闭 Q28 的深度卷积和步幅 2 专用窗口，回到通用窗口。便于在同一编译目标上对照。 |
| `-DNN_GRAPH_USE_WINDOW=0` | 同时关闭常规卷积的显式向量窗口和上述 Q28 专用窗口。默认 `2` 按形状选择，`1` 允许在其他满足边界条件的形状上试用。该开关独立于 1×1 和借用工作区的八列分块。 |
| `-DNN_GRAPH_DSP_POINTWISE=0` | 关闭 M 系列的 1×1 INT8 通道配对。 |
| `-DNN_GRAPH_DSP_PANEL=0` | 关闭静态 Q28 的 1×1 输入复用。默认 `2` 仅在识别为 M7 且启用 DSP 时自动使用。设为 `1` 允许在其他满足条件的 M 系列 DSP 上试用。 |
| `-DNN_GRAPH_DUAL_ROW=0` | 全连接按单行读取权重。M4 与 NEON 默认允许较长的点积复用一份输入计算两行，M7 默认单行。`=1` 允许双行，过短的行仍按单行计算。 |
| `-DNN_GRAPH_USE_DOTPROD=0` | 停用显式 `SDOT`，保留基础 NEON。 |
| `-DNN_GRAPH_USE_ARM_DSP=0` 或 `-DNN_GRAPH_USE_NEON=0` | 禁用相应的显式图内核。编译器仍可能在允许的指令集内自动向量化。 |

#### 静态 Q28 怎样减少重定标和临时存储

**1×1 卷积的输入复用**　同一位置的输入会被多个输出通道反复读取。M7 的 DSP 内核每次取 4 个相邻位置，把最多 32 个通道的有符号字节扩展成配对半字，供最多 16 个输出通道共用。所有输入块累加完才进行一次定点舍入。尾列单独计算，无需给输入填充额外字节。

该路径适用于批量 1、非分组、无填充、步幅 1，且输入和输出均至少 8 通道、输入通道能被 4 整除、每个平面至少 4 个元素的静态 Q28 卷积。候选节点见 `manifest.json` 的 `q28.kernel_candidates.dsp_panel.nodes`。使用通用 C、关闭 DSP 或按代码体积优化时会保留普通实现。

临时数组共占 **512 B 栈空间**，不计入模型工作区。另需为寄存器保存、函数调用和中断预留栈空间。使用 GCC 时可加 `-fstack-usage` 检查各函数，再结合调用链和任务栈水位验证。栈紧张时使用 `-DNN_GRAPH_DSP_PANEL=0`。如果 M7 只使用单精度 FPU，工具链可能无法区分 M4 和 M7。核实处理器后可显式指定 `-DNN_GRAPH_M_CORE=7`。

静态 Q28 使用代表性训练样本提前求出步长，符合条件的层直接写入 INT8。每个定点输出通道需要两个 64 位系数，每个查表激活需要 1,023 B 常量，直接接收字节的首层还会使用 256 B 输入表。

例如，卷积产生 `[1, 8, 8, 8]`，经过步幅为 2 的 2×2 最大池化后变为 `[1, 8, 4, 4]`。合并后每个窗口先比较 4 个 INT32 点积，只对选中的值做定点乘加、舍入和限幅。整层只需 128 次重定标，单独导出 INT8 时也只需为这份输出安排 128 B。卷积点积仍要计算，整个模型的工作区还要容纳同时存活的输入和其他张量。

在静态导出包的 `manifest.json` 中查找 `q28.fused_max_pools`。键是池化节点名，值是执行该池化的卷积节点名。空对象表示没有合并。遇到以下情况时可据此排查。

- 卷积和最大池化之间可有推理态 BN、ReLU、ReLU6 或 Hardsigmoid。池化必须符合上表条件，卷积结果只供这条链使用，空间布局保持不变。
- 若有其他分支需要池化前的张量，或中间要查激活表，工具会保留独立处理步骤。此时最大池化仍可能在 INT8 域执行。
- 静态合并沿用原校准步长。双版本包还要为 FP32 保留完整张量，比较工作区时请使用相同的导出精度。

静态模式省去了运行时求范围的工作。实际耗时还取决于能合并的算子、张量形状和目标平台。选型时请用同一批输入、同一入口函数和相同的编译选项测量。

**如何控制损失**　先用相同权重、相同定标方式比较开启和关闭 Q28 的结果。再和 PyTorch FP32 比较。校准数据仅来自训练集，测试集应独立。除正确率外，还要核对两版预测不同的样本、关键类别漏检率和分数变化。若模型含深度卷积，可以用 `--fp32-depthwise` 排查误差是否集中在该层。

**通道分块**　单独导出静态 INT8 并开启 `--q28` 时，如果普通方案超出指定的 RAM 上限，转换器会尝试让扩张卷积每次生成少数通道，随后立即执行对应的深度卷积。它保留完整空间平面和校准步长，没有额外的点积。代价是多次调用卷积内核和更长的输入寿命。只有重新排布后总体占用确实下降才会选用。输入共享、通道倍率、融合、上采样等条件不符合时保留常规实现。

查看清单的 `q28.channel_tiles` 了解块宽和临时区大小。`direct_plane_outputs` 表示首层完成 Hardswish 后直接保存下一层的逐通道 INT8 编码，激活计算仍用浮点。`float_boundaries` 解释哪些节点仍需浮点处理。`kernel_candidates` 只表明形状满足哪些内核的条件，实际指令还取决于编译目标及编译选项。

<a id="adaptive-q28"></a>
#### 静态投影系数怎样保留更多有效位

如果一层累加的项数很多，而输出步长较大，换算乘数可能很小。此时把乘数舍入为 Q28 引入的一点误差，乘上较大的累加值后可能使结果跨过半个编码单位。可在**静态**模式下选择**静态 · 自适应小数位**，或运行下面的命令。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/adaptive --precision int8 --activation-policy static --calibration-data train.npz --adaptive-q28
```

该选项包含 `--q28`，适用于有合格定点连接的通用图 INT8 或双版本。转换器在校准后为所有已折叠的卷积、全连接及其合并残差选择一个共同的小数位数 $F$，范围为 28 到 48。每个输出通道仍有独立乘数和偏移。查看导出清单的 `q28.affine_fraction_bits` 可知实际值。只读规划不执行校准，因此只能预告已经启用该选项。

小数位数编译为常量，系数仍使用原有的 64 位存储，工作区大小保持不变。其余普通分支、平均池化和动态路径仍用 Q28。该选项只能降低系数近似误差，无法找回量化权重、激活裁剪或饱和丢掉的信息。建议在独立输入上与固定 Q28 对照，再决定是否使用。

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

**Q28 需要多少位？** 28 指小数位数。一个带 28 位小数的有符号 32 位数只能表示 $[-8,8)$，而编码 127 在移位前对应 $127\times 2^{28}$。因此即使点积和乘数分别能放入 INT32，乘积加偏置仍可能溢出。直接截成 32 位会改变高位，最终限幅也无法修复。

对保留累加值的 ReLU 卷积，支持的 M 系列内核会逐通道检查点积长度和系数范围。如果每个输出平面至少有 16 个值、点积不超过 128 项，且分段乘加不会溢出，可以用两个 INT32 部分计算同一结果。低位的进位和恰好半步时的奇偶判断都会保留。超界时使用宽乘积或通用路径。系数准备和范围检查仍保留宽位运算。

设每个输出的点积长度为 $L$，则 $|a_c|\leq L\times127^2$。工具还检查 $|A_c|L\times127^2+|B_c|$ 能否安全地用 INT64 表示。动态模式可对超界通道使用浮点重定标。静态模式在必要时增大下一层的步长，并把原值和实际值记录到 `activation_calibration.q28_step_adjustments`。出现调整时先检查样本是否让整条通道始终输出零。无法安全表示的情况会在导出时报告。

**如何确定自适应位数**　令 $N=127^2 L$，在每个投影上用已通过范围检查的 Q28 系数估计上界。没有合并残差时令 $C=0$。

$$
D=\max_c\left(|A_c|N+|B_c|\right)+127|C|+N+128.
$$

末项为两次不同精度的舍入预留余量。每个系数在各自精度下最多舍入半个单位，换算回 Q28 单位后，两次结果之差至多为一。乘数、偏移和残差三项相应的余量是 $N$、$1$ 和 $127$。所有投影共用最大的安全位数，在 $0\le k\le20$ 内选择满足 $2^k D\le 8\times10^{18}$ 的最大 $k$，再令 $F=28+k$。没有额外余量时沿用已验证的 Q28。

转换器从原始实数倍率重新舍入系数，并对实际生成的整数再检查一次上界。直接左移已舍入的 Q28 系数无法增加有效信息。只考虑乘数、偏移及可选残差系数的舍入，最终取整前的编码误差上界为 $(N+1+127)/2^{F+1}$。该上界不包含输入、权重和校准带来的误差。

</details>

<a id="resize"></a>
### 上采样怎样和卷积一起部署

上采样用于提高特征图的空间分辨率。例如分割网络的解码器需要把低分辨率特征放大，再与编码器同尺寸的特征拼接。若高宽都是奇数，建议沿用训练代码中的 `F.interpolate(x, size=skip.shape[-2:], ...)`。直接放大两倍可能与跳连相差一行或一列。尺寸在转换时确定，C 接口仍然只有一份输入和一份输出。

下面的例子把 `[1,3,12,16]` 变成 `[1,4,24,32]`。在已能导入 `model_converter` 的训练环境运行。示例权重用于展示接口，部署时请加载训练好的权重。

```python
import torch
from torch import nn
from model_converter import convert_checkpoint, save_graph_checkpoint

decoder = nn.Sequential(
    nn.Conv2d(3, 24, 1),
    nn.Upsample(scale_factor=2, mode="nearest"),
    nn.Conv2d(24, 8, 1),
    nn.Conv2d(8, 4, 1),
).eval()
save_graph_checkpoint(decoder, torch.zeros(1, 3, 12, 16), "decoder.pth")
info = convert_checkpoint("decoder.pth", "decoder_c", precision="int8",
                          q28=True, resize_policy="auto")
print(info["resize"])
```

**先核对插值模式**　最近邻逐点复制原值。`nearest` 和 `nearest-exact` 的取样位置可能不同。线性插值使用相邻两点，双线性插值使用相邻四点。`align_corners=True` 让首尾像素中心对齐，`False` 按像素边界对齐。非整数倍率下，`recompute_scale_factor=True` 先确定输出尺寸再计算采样间距。请保持这些参数与训练时一致。[可用写法和限制](operators.md#resize)

**再选择部署策略**　工作台采用自动策略，在层详情中说明执行方式。命令行可用 `--resize-policy` 指定下表中的选项，Python 使用同名下划线参数 `resize_policy`。

| 选项 | 执行方式 | 适用情形 |
|---|---|---|
| `auto` | 优先把安全的 1×1 卷积提前。设置 RAM 预算后，若超限或需要重算点积，再比较直接读取原图的方案 | 日常导出。先看预览，再按目标硬件设置部署预算 |
| `compact` | 还允许较大卷积核在原图上读取放大后的逻辑窗口 | RAM 紧张。省去中间大图，地址计算可能增加耗时 |
| `off` | 保留插值后再卷积的顺序，在工作区生成完整插值结果 | 与优化版逐元素对照。该选项不关闭 Q28 |

**为什么能提前计算**　最近邻把同一个位置的全部通道复制到多个输出位置。步幅为 1、无填充的 1×1 卷积只读取当前位置的通道，复制前计算一次即可。在上例中，这一层的乘加次数从 $24\times32\times24\times8=147456$ 降到 $12\times16\times24\times8=36864$。其余层的乘加次数不变。较大卷积核仍逐项计算原来的窗口，不能据此推算同样的加速比。

**如何检查结果**　查看 `manifest.json` 中的 `resize`。每项记录模式、输入输出尺寸、坐标表字节数 `table_bytes`、节省的乘加次数 `saved_macs`，以及量化分支是否传递整数编码 `integer_edge`。`strategy` 为 `pointwise_first` 表示卷积先算，`fused_window` 表示卷积直接读取原图，`materialize` 表示生成完整输出。两种优化都要求最近邻、各轴按 2 的整数次幂放大、下一层卷积独占该结果。共享分支、不能安全移动的池化或残差会保留原有计算顺序。线性或双线性插值也保留原有顺序。

动态和静态 Q28 都可以在符合条件的连接上传递 INT8。整数双线性插值使用 10 位小数表示每轴权重，两轴累加后只舍入一次。其余支持的插值可用 FP32。仅包含插值且没有量化算子的模型请选择 FP32。若要衡量量化损失，应在相同输入上比较原始 PyTorch、C FP32 和 C 量化输出。

<a id="depthwise-quantization"></a>
### 深度卷积怎么选

在**量化与导出 → 深度卷积**中选择。以下选项仅针对含深度卷积的通用图，作用于量化路径，与权重步长的选择方法相互独立。

这里选择的是**输入激活的步长**。以形状 `[1,32,28,28]` 的输入为例，整张量定标在 25,088 个值中找一个绝对峰值，得到一个步长。逐通道定标在每个通道的 784 个值中分别找峰值，得到 32 个步长。两种方法都用 1 字节存放一个 INT8 编码。通道间幅度相差很大时，优先验证逐通道，特别是 MobileNet 一类大量使用深度卷积的网络。

| 选项 | 适用情况 | 命令行 |
|---|---|---|
| 逐通道定标（默认） | 每个输入通道独立计算步长，保护幅度较小的特征 | 无需附加选项，也可写 `--depthwise-per-channel` |
| 整张量定标 | 仅在独立验证集上确认精度满足要求、且目标设备确有收益时选用 | `--depthwise-per-tensor` |
| 保留 FP32 | 判断误差是否集中在深度卷积，允许该层多用存储 | `--fp32-depthwise` |

以 INT8 为例，两个通道的峰值为 12.7 和 0.0127。共用步长 0.1 时，弱通道全部舍入为零。逐通道定标后，它的步长约为 0.0001，可以保留细节。三个命令行选项互斥。Python 接口省略 `depthwise_per_channel` 时按模型和精度自动选择，显式传 `False` 选择整张量。若保留深度卷积为 FP32 后图中没有其他可量化算子，请直接选 `fp32`。

**核对实际执行方式**　量化包的 `manifest.json` 用 `depthwise_activation` 标明 `per_channel` 或 `per_tensor`，保留浮点的层列在 `fp32_depthwise_nodes`。动态 Q28 的 `q28.channel_links` 列出直接传递步长的上游卷积和深度卷积。该字段缺省时没有这样的直连。工作区不足时，规划器可以重算点积，仍保留所选定标方式。

**如何判断能否改用整张量**　先导出默认版本，再用另一个目录导出整张量版本。固定模型、预处理、输入顺序、Q28 选项和目标设备，逐条比较两包与 FP32 的结果。分类任务应检查总正确数、逐类召回率以及原来正确而现在判错的样本。若要求预测不变，须逐条核对类别。没有标签时只能报告预测一致性。工具不会依据 RAM 上限自行切换粒度，也不会替用户认证精度。

**逐通道直连怎样节省内存**　上游卷积的每个输出通道有独立的权重步长。若下游深度卷积使用逐通道输入，当前通道完成后就知道它的量程。保留模式随即把这个通道的 INT32 累加值压缩成 INT8，再开始下一个通道。假设每个通道有 $P$ 个元素、共 $C$ 个通道，写入峰值从 $4CP$ 降为 $(C+3)P$ 字节，另有一组跨层复用的浮点步长。该计算只描述单个输出缓冲区，整网工作区还包含其他活跃张量和对齐开销。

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

此例使用随机初始化的权重演示转换。部署时应使用训练好的权重和与训练一致的预处理。第一层至深度卷积之间保留 16 份独立步长。最后的 1×1 卷积需要跨通道相加，深度卷积在输出时将各通道转换到共同的输入步长。每个输出通道的权重步长和 Q28 系数仍然可以不同。

**连续深度卷积怎样处理**　设每个输入对应 $m$ 个输出，输出通道 $o$ 使用输入通道 $c=\lfloor o/m\rfloor$。以没有 BN 的卷积为例，重定标乘数为 $R(2^{28}s_{x,c}s_{w,o}/s_{y,o})$。若下一层仍是可逐通道直连的深度卷积，$s_{y,o}$ 可以随通道变化。接普通逐点卷积时，使用共享的 $s_y$。偏置和 BN 的处理见下方公式。

连续深度卷积可能一边读取输入步长，一边记录输出峰值。转换器把这两段数据放在同一数组的两端。对于连续三层、输入通道数依次为 5、10、10 的情况，只需同时保留最多 20 个浮点数，共 80 B。即使需要重算，输入步长在本层结束前也不会被覆盖。`q28.channel_step_bytes` 是整张图复用的步长空间，`q28.channel_step_offsets_bytes` 给出各深度卷积相对于该数组起点的读取偏移。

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

循环层对输入与隐藏态分别投影，门函数和状态保留 FP32。

</details>

<a id="refine"></a>
#### 如何给每一行权重选择步长

Studio 的**权重量化方法**和命令行的 `--weight-scaling` 使用相同设置。三种方法都按输出行处理。卷积的一个输出通道对应一行，整行包含该通道所有输入和卷积核位置的权重。无需校准样本，额外计算全部发生在转换时。

| 选项 | 操作 | 何时尝试 |
|---|---|---|
| `maxabs` | 让最大绝对值对应编码上限，并对步长设下限 | 先建立基准，转换开销最低 |
| `mse` | 默认在基准步长的 50% 至 100% 之间试 101 个值，保留重建均方误差最小者 | 少量极端值让多数小权重难以表示时 |
| `refine` | 从 MSE 结果出发，交替优化步长和整数码，最多 8 次 | 允许增加转换时间，想在相同参数字节数下进一步降低权重误差时 |

对一行权重 $w_j$，固定整数码 $q_j$ 后，让 $\sum_j(w_j-sq_j)^2$ 最小的步长为

$$
s^*=\frac{\sum_j w_jq_j}{\sum_j q_j^2}.
$$

分母为零时保留原步长。否则将结果限制在搜索范围内，转成实际要写入模型的 FP32 步长，再按此步长重新舍入和裁剪编码。只有该行重建误差严格下降才接受更新。因此在相同的搜索设置下，Refine 的逐行权重误差不会高于 MSE。不同层的误差可能相互抵消或放大，最终分类精度需要单独验证。导出后可在 `weight_quantization_error` 中比较每个数组的 `grid_mse`、`mse` 和 `refined_rows`。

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
| 通用前馈图 | 默认 MinMax。INT8 或 both 还可选[范围搜索](#lp3)或[输出重建](#output-reconstruction)，使用 `.npy` 或 `.npz` | 固定卷积、Linear 的输入步长，逐通道深度卷积按输入通道定标。INT8 还会固定 Abs、SiLU 的输入步长，可配合 Q28 |
| 内置时序 CNN | MinMax 或均衡校准 | 可为卷积和第一层全连接生成 Q28 整数系数 |
| 含 RNN 或 LSTM 的图、内置循环分类器 | 保持动态 | 隐藏状态随时间变化，输入和隐藏态逐步定标 |

```sh
python ai_baseon_c/tools/convert_model.py cnn.pth --output-dir build/static --precision int8 --activation-policy static --calibration-data train.npz --calibration-samples 256 --bundle-runtime
```

**通用图如何定标？** 工具在 CPU 上逐个样本执行已解析的 FP32 图。对每个待量化节点，观察其输入绝对值在所有校准样本上的最大值 $M$，写入步长 $s_x=\max(M/L,10^{-12})$，其中 INT8 的 $L=127$，INT16 的 $L=32767$。校准不需要标签。可在 `manifest.json` 的 `activation_calibration` 中检查实际使用的样本数、输入摘要、`input_scales` 和 `zero_range_channels`。若有通道始终为零，应检查样本覆盖面。遇到计算量上限时，可减少样本数或先筛选子集。

**静态定点计算。** 对接入 Q28 的卷积和 Linear，导出器用完整的整数输入范围检查乘数和舍入结果能否分别放入 32 位。查看 `activation_calibration.affine_bounds` 的 `gain_int32` 与 `rounded_int32` 即可了解检查结果。通过检查时自动采用较短的计算路径，乘积和偏置相加仍用 64 位。没有通过的步骤继续使用宽整数。两种路径都采用中点取偶和饱和裁剪，无需设置额外开关。

**怎样检查饱和？** 例如校准峰值为 2.54，步长为 0.02。部署时 +3.0 会被截到编码 127，还原后仅为 2.54。请用包含强信号、弱信号和异常幅值的独立数据比较动态和静态结果。若关键类别召回下降，补充相应训练样本重新校准，或改回动态量化。

<a id="lp3"></a>
#### 用 LP3 平衡静态激活的舍入和截断误差

如果少数较大的激活值拉宽了量化范围，绝大多数小值会挤进少量整数编码。可在工作台选择 **静态 → 校准方法 → 范围搜索 · LP3**，提供与部署预处理一致、无需标签的校准样本。使用命令行时，可以同时给出一份独立的验收集。

```powershell
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/lp3 --precision int8 --q28 --activation-policy static --calibration-data train.npy --calibration-method lp3 --verify-data eval.npz
```

对共享一个步长的中间激活，转换器从观测绝对峰值的 100% 到 50% 每次降低 1 个百分点。每个候选范围 $T$ 对应步长 $s=T/127$。设直方图第 $j$ 桶的绝对值中心为 $x_j$，样本数为 $n_j$，则选取下式最小的范围。相同时保留较大的范围。

$$
L(T)=\sum_j n_j\left|s\min(127,\operatorname{RNE}(x_j/s))-x_j\right|^3
$$

RNE 表示就近舍入，恰好在中点时取偶数。三次方使较大的截断误差获得更高权重。搜索在电脑端完成，使用有界抽样和 2,048 桶直方图。模型入口、逐通道深度卷积的独立步长和有界门函数保留原有定标规则。搜索不会增加推理时的参数或计算步骤。校准结果见 `manifest.json` 的 `activation_calibration.lp3`，其中 `range_before_after` 记录调整前后的范围。

LP3 与输出重建二选一。极端输入仍可能饱和。请用同一批独立样本和 MinMax 进行比较，核对任务指标和关键类别的召回，再选择部署包。

<a id="output-reconstruction"></a>
#### 让卷积和全连接层的输出更接近 FP32

如果静态 INT8 的误差较大，先保留一份 MinMax 导出包，再在**校准方法**选择**输出重建 · 免标签**。适用于含有可量化 Conv1d、Conv2d 或 Linear 的通用前馈图，精度选 `int8` 或 `both`。至少提供 16 个有代表性的训练样本。推荐先用 256 个，保持预处理、输入步长和零点与部署时一致。下面的命令假设输入是默认的 UINT8 编码，实数值为字节值除以 255。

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

例如，已有工程使用 RV32IMC，准备给模型工作区留 32 KiB。可以在**量化与导出 → 部署平台**中选择 **RISC-V · RV32IMC**，或使用以下命令。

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

<a id="streaming"></a>
### RNN 和 LSTM 如何连续接收新数据

通用图的首个节点直接读取模型输入，整张图仅有一个单向 RNN 或 LSTM，且没有其他分支再次读取原始输入时，导出包会自动提供流式接口。该循环模块可以有多层。以 `model.h` 的 `AI_MODEL_STREAM_FEATURES` 和清单的 `streaming` 字段为准。双向网络需要未来数据，仍按完整序列推理。

**先确认分类头读取了哪些时间步。** 清单中的 `graph_optimizations.sequence_input` 表示在调用期间按行读取输入，函数返回后即可复用输入缓冲。若 `state_only` 为真、`streaming.materialized_output_steps` 为 0，分类头只需要末步或最终状态，末层无需存储整段输出。多层网络仍需为中间层预留序列空间。如果后续节点还读取早期时间步，转换器会保留完整输出。更换模型后，请从新生成的头文件或接口重新获取工作区大小。

<a id="fixed-gates"></a>
**可选的定点门函数。** 先用默认设置验证任务精度。如果量化 RNN 的 Tanh 或 LSTM 的门函数占时明显，可在编译导出的 `model.c` 时添加 `-DNN_GRAPH_FIXED_GATES=1`。这项设置适用于通用图的 INT8 和 INT16 分支。它保持`both` 包中 FP32 分支的原有数学路径，无需重新训练或提供校准集。

转换器预先计算 257 个 Q20 采样值。运行时对 Tanh 的正半轴分段线性插值，用奇对称性处理负值，再利用 $\sigma(x)=(1+\tanh(x/2))/2$ 计算 Sigmoid。该表占 1,028 字节只读空间，无需额外工作区。投影重定标、隐藏状态和细胞状态仍为 FP32。Q20 只描述门函数表的小数位，与卷积、全连接的 Q28 重定标相互独立。

**独立样本和连续流要分别验证。** 此选项默认关闭，同时影响单次和流式量化入口。独立样本可直接调用普通入口，使用流式接口时在新样本开始前调用 `ai_model_stream_reset`。真实连续信号应按训练时的状态边界处理。即使单步误差很小，连续反馈也可能改变下一步的量化编码，最终改变分类结果。需要长期保留状态时，建议保持默认门函数。评估近似时请覆盖真实任务中最长的不重置时段，逐步对照分类与阈值附近的分数。

先单独评估该宏，再决定是否同时使用 `NN_FAST_ACTIVATIONS`。两者同时开启时，量化循环层优先使用定点门函数，其余适用算子沿用快速数学。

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

`ai_model_stream_size()` 返回一个上下文的总字节数，已包含工作区和两组状态。RNN 保存每层隐藏状态，LSTM 还保存细胞状态。两组状态用于失败时继续使用上次结果。部署预算默认核算单次工作区。使用流式接口时把 `streaming.additional_bytes` 计入额外预留，或直接按 `streaming.total_bytes` 核算每条流。

连续状态保留了更早的历史。若训练时每个窗口都从零状态开始，先用连续数据验证识别效果。请勿把重叠窗口反复送入同一条流，重复的时间步会被重复计算。

<a id="deployment-budget"></a>
### 设置部署预算

工作台用 KiB 填写 Flash、SRAM 容量和各自的预留量，1 KiB 等于 1,024 字节。**应用到导出**后，本次工作台会话的后续导出都要满足剩余容量。重新打开预算窗口可修改或**解除限制**。仅点击**检查预算**不会改变已启用的限制。单独导出[动态 INT8 Q28](#q28) 时，预览和导出都按可用 SRAM 选择保留或重算点积。

命令行直接传入扣除预留量后的**可用字节数**。两个选项可单独使用。下例允许参数数组使用 256 KiB，单份工作区使用 64 KiB。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/limited --precision int8 --flash-budget-bytes 262144 --ram-budget-bytes 65536
```

超限会报告所需量和超出字节数，并取消本次导出。成功时可在 `manifest.json` 的 `deployment_budget` 中核对结果。

- **Flash** 只统计部署参数数组，含权重、偏置、步长等。还要为推理代码、只读配置、对齐和应用程序预留空间。
- **RAM** 默认计算一份单次工作区。选择连续流后计算包含状态的完整上下文。每个并发实例独占一份上下文，常量由所有实例共享。指定上限后，C11 静态断言还会核对目标编译器的 `sizeof`。请单独预留输入输出、栈、堆和其他任务的空间。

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
- 内置 INT8 RNN / LSTM 可设 `--recurrent-block 2` 复用两个时间步的输入权重。若隐藏宽度为 $H$，分别增加 $2H$ 或 $8H$ 个 `int32_t` 的投影暂存。内存紧张时用默认的单步方式。

</details>

<a id="validation"></a>
## 10. 检查结果与排错

<a id="host-check"></a>
### 导出前用主机验证生成的 C

安装可在本机运行的 GCC 并加入 PATH。在工作台**压缩与验证**中选择独立验证文件，勾选**导出前用本机 GCC 验证生成的 C**。也可在命令行设置发布条件。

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

仅测量时状态为 `measured`，满足显式门槛才是 `passed`。验证失败不会替换原导出包。双版本会检查量化入口。每个样本独立推理，验证连续会话还需使用流式接口按真实重置规则复测。主机运行不能证明目标芯片的时延或指令兼容性。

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
4. **检查部署预算。** `parameter_bytes` 是参数数组字节数，`workspace_bytes_lower_bound` 是未计填充的工作区下界。按[部署预算](#deployment-budget)核对目标编译结果。

| 遇到的现象 | 优先检查 |
|---|---|
| 文件能打开但只能查看张量 | 是否缺少原模型结构。选择[从训练权重准备计算图](#custom-checkpoint) |
| 提示 `Unsupported PyTorch operation` 或 `module` | 在**工具 → 操作记录与诊断**中找出报错节点，按[精确写法](operators.md)核对，不要仅凭层名判断 |
| 提示 `no INT8 operators` | 图中没有可量化节点，请改用 `--precision fp32` |
| 输出全相同或偏差很大 | 核对 CHW 与 HWC、RGB 与 BGR、序列轴、输入步长和零点。确认实际调用了预期的精度入口 |
| 编译提示重复符号或未定义引用 | 检查是否重复编译 `example.c` 或运行库，是否漏加清单中的源文件或数学库 |
| 推理返回非零 | 先检查初始化状态、空指针、元素数、对齐、缓冲区重叠、NaN 和无穷值。失败时不要使用输出 |
