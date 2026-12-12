# AI4C Tool 使用手册

本手册从打开 PyTorch 检查点开始，说明如何核对模型结构、选择量化方式、导出 C，并在目标设备上调用。示例使用可自行生成的合成模型。[实测结果](benchmark_report.md) · [工程目录](project_layout.md)

- [安装](#installation)
- [支持的模型](#supported-models)
- [生成示例并转换](#conversion)
- [GUI操作与压缩](#gui)
- [量化方法和误差](#quantization)
- [C调用和工作区](#c-api)
- [平台选择与编译](#platforms)
- [验证和问题定位](#validation)

<a id="installation"></a>
## 1. 安装

### C运行库

需要C11编译器。推荐CMake 3.21+，也提供GNU Make入口。运行库没有Python、MMU、RTOS或
动态堆分配依赖。开发测试中的Python辅助检查不属于目标设备运行时。

```sh
git clone https://github.com/ArchHang/AI4C_Tool.git
cd AI4C_Tool
cmake -S ai_baseon_c -B build/portable -DCMAKE_BUILD_TYPE=Release -DNN_BACKEND=portable -DNN_BUILD_TESTS=ON
cmake --build build/portable --config Release --parallel
ctest --test-dir build/portable -C Release --output-on-failure
```

<a id="windows-exe"></a>
### Windows x64 桌面版

取得 `AI4C-Model-Studio.exe` 后可以直接双击，电脑无需另装 Python 或 GPU 驱动。首页只加载界面，首次读取模型时工作台会在后台还原并加载随包附带的 CPU 计算库。单文件程序使用 Windows 临时目录，正常退出时清理本次解包文件。自己保存的模型与导出目录可以放在其他位置。[桌面版磁盘和内存实测](benchmark_report.md#studio-desktop)

1. 按 **Ctrl+O** 打开受支持的 `.pth`。如果文件只含自定义模型的权重，先按[自定义模型接入流程](#custom-checkpoint)准备结构与输入尺寸。
2. 在结构视图核对输入形状和输出节点，然后打开**量化与导出**，指定精度和输出目录。
3. 在输出目录查阅 `README.txt`，按对应的目标编译 `model.c`。电脑上的工具负责编写 C 文件，目标工程使用自己的 C 编译器。

**在 Windows 上重新打包。** 在 Windows 10/11 x64 的仓库根目录打开 PowerShell。构建机需要带 Tcl/Tk 的 64 位 Python 3.10 和 [Microsoft Visual C++ v14 x64 运行库](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)。打包配置从 Windows 系统目录取用所需的 MSVC DLL。以下命令在构建目录内创建独立环境，并从官方 CPU 软件源安装 PyTorch。

```powershell
py -3.10 -m venv ai_baseon_c/build/studio-venv
$py = (Resolve-Path 'ai_baseon_c/build/studio-venv/Scripts/python.exe').Path
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu'
& $py -m pip install 'numpy==2.2.6' 'pyinstaller==6.22.3' 'pyinstaller-hooks-contrib==2026.10' 'zstandard==0.25.0'
& $py -m PyInstaller --noconfirm --distpath ai_baseon_c/build/windows-x64 --workpath ai_baseon_c/build/studio-work ai_baseon_c/packaging/windows/model_studio.spec
```

成品为 `ai_baseon_c/build/windows-x64/AI4C-Model-Studio.exe`。通常直接双击即可。如自定义模型的 Python 工厂依赖额外的训练包，可在 EXE 所在目录运行 `.\AI4C-Model-Studio.exe --choose-python`，选中训练环境里的 `python.exe`。也可以先在原训练环境生成通用图检查点，再交给桌面版。

要复核成品，在有 GCC 的 Windows 测试机上运行以下命令。测试会把 EXE 复制到临时目录，使用隔离的用户目录和系统 PATH 启动它，验证窗口、模型准备、剪枝蒸馏和 C 导出。随后由测试机编译导出的 C，分别核对 FP32 和 INT8 的输出。

```powershell
& $py -B ai_baseon_c/tests/verify_windows_exe.py ai_baseon_c/build/windows-x64/AI4C-Model-Studio.exe
```

打包维护者还可运行 `& $py -B ai_baseon_c/tests/python/test_model_studio_windows_cpu_kernel.py`，用小型合成文件检查计算库校验、解包失败后的重试和多个进程同时启动。在 PowerShell 先设置 `$env:AI4C_SLOW_TESTS='1'`，该用例会让三个进程实际等待 12 秒，覆盖较慢磁盘上的文件锁竞争。

要比较两个版本的桌面性能，可以给同一命令追加下列参数。两个模式均从独立位置启动成品，可用 `--report <文件路径>` 保存逐次结果。

| 想测的操作 | 追加参数 | 记录内容 |
|---|---|---|
| 双击到首页出现 | `--startup-runs 5` | 记录可见窗口出现时间，等待两秒后采样进程树的工作集、专用内存和解包目录大小。测试机的 Python 需要安装 `psutil` |
| 从启动到导出可用的 C 包 | `--export-runs 5 --checkpoint build/example_models/image.pth` | 每次从新的临时用户目录导出同一模型的 FP32 和 INT8，计时到进程退出，检查多次生成的 `model.c` 是否逐字节相同。示例权重可由 README 中的命令生成 |

### 从源码运行 Python 转换器和 GUI

需要Python 3.10+、NumPy和PyTorch 2.6+。Tkinter是Python的标准接口，但图形库由Python发行版
或操作系统提供；不是执行`pip install tk`即可补齐。Linux通常需要系统的`python3-tk`；
没有桌面显示的机器可以使用CLI。

建议使用独立虚拟环境：

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r ai_baseon_c/requirements.txt
```

转换和示例只需要CPU版PyTorch。需要控制下载体积时，可以先按
[PyTorch官方安装选择器](https://pytorch.org/get-started/locally/)选择适合本机的CPU wheel，
再安装上述requirements。CUDA训练环境是可选项，不能把某台电脑的Conda环境名当作依赖规范。

开发验证和公开报告绘图使用额外依赖：

```sh
python -m pip install -r ai_baseon_c/requirements-dev.txt
python -c "import sys, torch, numpy, tkinter; print(sys.executable); print(torch.__version__); print(numpy.__version__)"
```

本项目实际研究环境使用过Python3.10.20、NumPy2.2.6和PyTorch2.12.1；最低版本声明不表示
所有版本组合均已穷举验证。GUI使用本机Tk，C数值测试还需要PATH中可用的GCC兼容编译器。

<a id="supported-models"></a>
## 2. 支持的模型与文件格式

打开 `.pth` 后，工作台自动读取文件中的计算图或结构说明，并列出输入形状、推理节点及可用的导出选项。对于缺少前向连接信息的自定义权重，使用“补充训练模型结构”提供构造函数和样例输入。仅凭卷积或循环层的参数名，无法确定激活、分支和池化顺序。

### 通用算子图

训练结束或暂停后，先切换至 `model.eval()` 并选一份完成实际预处理的 FP32 输入。捕获器在模型副本上比较原始前向和跟踪前向的形状及数值。自定义模块需能被 `deepcopy`，评估时的前向应当确定，权重和运行统计量应保持固定。给定样本通过后，仍可用多份真实输入验证导出的 C。FX 对动态控制流的限制见 [PyTorch FX 文档](https://docs.pytorch.org/docs/2.12/fx.html)。

对于新模型，使用训练环境中的 PyTorch `nn.Module` 和一个有代表性形状的输入，调用 `save_graph_checkpoint`。它通过 `torch.fx` 读取推理时的计算顺序、连接关系和算子设置，将这些信息与权重一起保存为 `torch_graph_v1`。此文件可交给另一台电脑上的 CLI 或工作台，接收方只需加载张量和元数据。图像分类、时序分类、回归或特征提取可以使用相同流程。

| 算子或输入形式 | 可以怎样组合 | 部署条件 |
|---|---|---|
| `nn.Conv1d`、`nn.Conv2d` | 自选层数、核宽、步长、数值填充、膨胀率与分组数，可做深度卷积和逐点卷积 | 一维使用 `[1,C,L]`，二维使用 `[1,C,H,W]`，卷积填充模式为零填充 |
| 最大池化、平均池化、自适应平均池化 | 一维或二维，输出尺寸随算子配置推导。自适应输出为 1 时可作全局平均池化 | 池化返回一个张量，索引输出需在模型侧另行处理 |
| `nn.Linear`、`nn.Flatten`、BN、常见激活 | 线性层作用于最后一个维度。BN 使用冻结统计量。支持 ReLU、ReLU6、sigmoid、tanh | 模型在 `eval()` 模式捕获。普通 Dropout 在推理中为恒等映射 |
| 绝对值、SiLU | 支持 `abs(x)`、`torch.abs(x)`、`torch.absolute(x)`、对应张量方法，以及 `nn.SiLU()`、`F.silu(x)`。也可单独导出只有这些算子的模型 | FP32 和 INT8 都可导出。原地写法仅用于独占的中间张量。对模型输入、共享分支或视图使用非原地写法 |
| 轻量激活 | `nn.Hardsigmoid` 可产生 0 到 1 的门值，`nn.Hardswish` 用分段函数调制输入，`nn.LeakyReLU` 可以给负半轴保留斜率 | 同时支持 `torch.nn.functional` 对应函数。原地写入需满足独占条件 |
| 平滑激活 | `nn.GELU`、`F.gelu` 接受 `approximate="none"` 和 `"tanh"`。`nn.Softplus`、`F.softplus` 支持设置 `beta` 和 `threshold` | `beta` 为有限正数，阈值和斜率为有限 FP32 常量。以上五种激活在混合 INT8 图中使用 FP32 |
| 逐元素加法和乘法 | 支持 `x + y`、`x * y`、`torch.add`、`torch.mul`、`torch.multiply` 和对应张量方法。可使用两个分支、一个张量和标量或模型中保存的 FP32 常量张量 | 从末轴对齐，维度相同或其中之一为 1 时可广播。加法要求 `alpha=1`。输出形状固定，最多四维 |
| 残差和分支 | 同一张量可供多个后继节点读取；支持残差和通道门控。`torch.cat`、`torch.concat`、`torch.concatenate` 可沿固定轴拼接一个或多个张量，例如将两路卷积输出沿通道轴 1 拼接 | 拼接要求输入秩相同、除拼接轴外的各维相等，支持负轴。生成的 C 将连续数据块复制到输出，工作区会同时保留尚待复制的分支。不支持空维度或写入指定的 `out` 张量 |
| 固定形状与轴顺序 | `reshape/view`、`squeeze/unsqueeze` 改变维度，`permute/transpose` 调整轴顺序。例如把卷积特征 `[1,C,T]` 转为循环层需要的 `[1,T,C]` | 节点记录固定形状或轴排列。转置可能需要搬运张量，即使理论 MAC 为 0 也会消耗时间 |
| `nn.RNN`、`nn.LSTM` | 可修改层数和隐藏宽度，支持双向、可选偏置、RNN 的 tanh 或 ReLU。可接分类头，也可返回一个序列张量 | 输入 `[1,T,F]` 或 `[T,1,F]`，每次从零状态开始。LSTM 采用标准未投影结构。多返回值需在 `forward` 中选定一个张量 |

每份图固定一种输入形状，批量为 1，接收和返回各一个张量。张量维数为 1 至 4，权重和输入样例使用 FP32。更改图像尺寸或序列长度时应使用新形状重新捕获，并确认 Linear 等层仍匹配。分支依赖输入数值的 Python 控制流、ONNX/TFLite 导入、QAT 图和未实现的算子会超出当前范围。捕获错误会指出相关节点或 FX 跟踪原因，可据此修改模型。模型类名、参数键名与训练任务名称由训练工程决定。

例如，特征张量 `x` 是 `[1,C,H,W]`，注意力分支输出的 `gate` 是 `[1,C,1,1]`。表达式 `x * gate + offset` 会让每个通道的所有像素共用相应的门值和偏移量。生成器根据固定形状计算索引，无需展开两份与输入同样大的张量。单独的 `[C]` 向量会从最后的宽度轴配对。需要通道偏置时，请在模型中将偏置存为 `[C,1,1]` 或 `[1,C,1,1]`。[PyTorch 广播规则](https://docs.pytorch.org/docs/2.12/notes/broadcasting.html)

<a id="custom-checkpoint"></a>

### 从 RGB 权重文件生成 C

可以先按[第 3 节](#conversion)运行完整的合成模型示例。已有训练权重时，下面的 Python 代码从仓库根目录运行，示范如何恢复一个输入为 RGB 的 `nn.Sequential`。示例使用仓库中的 `image_classifier()` 构造模型。用于自己的训练结果时，将这一行换成训练所用的模型类和构造参数，并将 `trained_rgb.pth` 指向自己的文件。若训练程序仍持有模型，可直接从 `model.eval()` 开始。

```python
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path("ai_baseon_c/tools").resolve()))
from generate_example_models import image_classifier
from model_converter import convert_checkpoint, save_graph_checkpoint

model = image_classifier()
checkpoint = torch.load("trained_rgb.pth", map_location="cpu", weights_only=True)
state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
model.load_state_dict(state, strict=True)
model.eval()

# 批量 1、RGB 三通道、高 16、宽 24。工具还用此样例核对原模型和 FX 跟踪输出。
example = torch.zeros(1, 3, 16, 24, dtype=torch.float32)
graph_path = save_graph_checkpoint(model, example, "build/trained_rgb_graph.pth")
manifest = convert_checkpoint(graph_path, "build/trained_rgb_c", precision="both")
print(manifest["dimensions"]["input_shape"], manifest["dimensions"]["output_shape"])
```

该例应显示 `[1, 3, 16, 24]` 与 `[1, 4]`。灰度模型使用其训练时的单通道卷积和 `[1,1,H,W]` 输入。温度预测等回归模型可返回 `[1,1]` 或其他受支持的张量形状。输出按 PyTorch 的连续顺序写入 C 缓冲区，元素数量取 `dimensions.output_elements`，按 `dimensions.output_shape` 还原。

只有权重时无法知道 ReLU 放在哪里、两个分支是相加还是顺序执行。工作台导入这类权重后可点击 **补充训练模型结构**，也可从 **工具 → 从训练权重准备计算图** 打开。填写你信任的训练模块和无参构造函数，例如 `my_training.models:build_model`。模块尚未安装时，选择包含该模块的训练工程目录。选择输入形状或经过训练预处理的 float32 `.npy` 样例，再指定一个新的图文件名。点击运行后，工作台在独立 Python 进程中执行你填写的构造函数，以 `weights_only=True` 读取参数并核对前向输出。成功后会打开新图供分析和导出；失败时可查看具体错误并在原会话重试。已经准备好的图文件可直接交给另一台电脑。

如果训练工程提供一个可导入的无参构造函数，例如 `my_training_module.build_model()`，也可以用以下命令完成同一步骤。先在自己的训练环境安装该模块，或传入 `--project-dir <训练工程目录>`。请按训练工程填写文件路径、模块名和输入形状。

```sh
python ai_baseon_c/tools/prepare_graph.py trained_rgb.pth --factory my_training_module:build_model --input-shape 1 3 16 24 --output build/trained_rgb_graph.pth
python ai_baseon_c/tools/convert_model.py build/trained_rgb_graph.pth --output-dir build/trained_rgb_c --precision both
```

可将 `--input-shape 1 3 16 24` 换为 `--example-input image_chw.npy`。该文件应是一个已按训练流程预处理、带批次维度的 float32 张量。这样准备工具会以真实样例运行 CPU 前向检查。

### 带结构声明的时序检查点

如果训练程序把 `schema` 和权重一起保存，转换器会按声明校验参数并生成调用 C 算子库的模型。这些文件支持物理剪枝和蒸馏；三段时域 CNN 还支持使用代表性训练数据做静态激活校准。可在导入后查看文件的实际 `schema`。

**只有权重时，界面能识别什么？** 工具可匹配三段时域 CNN 的参数布局，并核对卷积、池化后的宽度与分类头尺寸。该 CNN 未记录输入宽度时按 2048 试算，训练用其他宽度时应填写实际值。匹配单层 LSTM 的权重还需知道序列长度。普通 RNN 权重无法区分 tanh 和 ReLU，工作台需要结构声明或训练模型定义。仅匹配权重布局的模型，请核对界面提示和训练时的前向连接；其他自定义网络可从“工具 → 从训练权重准备计算图”捕获。无法识别结构的权重仍可查看张量。

<details>
<summary>查看可识别的结构声明、训练示例和部署约束</summary>

| schema | 计算图契约 | 主要限制 |
|---|---|---|
| `cnn_voice_v1` | 三段Conv1d→BN→ReLU→MaxPool2，再Flatten→FC1→eval Dropout→FC2 | 已知5抽头结构；FC1后没有额外ReLU；维度必须满足池化和flatten |
| `cnn_voice_gap_v1` | 同一卷积骨干，最后一次 MaxPool 后按通道求全序列均值，再接 FC1 和 FC2 | FC1 的输入宽度等于末层通道数，模型训练时须使用同样的池化 |
| `cnn_voice_rep_v1` | 训练时每段并联 5 点卷积和中心 1 点卷积，两支各自经过 BN，再相加、ReLU 和 MaxPool | 导入时按冻结的 BN 统计量折叠三个并联块，支持 Flatten 或全局均值分类头 |
| `cnn_voice_features_v1` | 三段时域卷积，逐段可选恒等残差，末段可选 ECA 通道注意力，然后接 Flatten 或全局均值分类头 | 捷径两端须通道相同、时间居中对齐。ECA 在最后一次 MaxPool 后执行，核宽可取 1、3、5、7、9 |
| `cnn_voice_rep_features_v1` | 三段卷积各自并联 5 点与 1 点卷积，各支带独立 BN，同时可启用恒等残差、ECA 和全局均值分类头 | 两个卷积分支及启用的恒等捷径在转换时合并。ECA 保留在末段池化与分类头之间。 |
| `rnn_tanh_v1` | 单层、单向tanh RNN，最终隐藏态接线性分类头 | 固定T/I/H，不能用relu RNN或堆叠/双向图替代 |
| `lstm_ifgo_v1` | 单层、单向LSTM，最终隐藏态接线性分类头 | PyTorch门序i/f/g/o；固定T/I/H；cell保留浮点 |

训练时保存 `state_dict + metadata`。CNN 记录 `schema` 和 `input_length`，循环模型记录 `schema` 和 `seq_length`。维度由参数形状校验，BN epsilon 和 RNN 激活类型等信息须与训练一致。
可运行示例由下一节生成器提供，不要求手工拼接所有键名。

**全局时域平均池化。** 末层某个通道有 $T$ 个特征，分类头接收其均值 $m_c=\sum_t x_{c,t}/T$。对于隐藏宽度 $H$ 和通道数 $C$，FC1 的矩阵从 $H\times CT$ 缩为 $H\times C$。代价是去掉了这 $T$ 个位置之间的区别。整数实现直接求每通道码值的平均，舍入到最近整数，恰好居中时取偶数，沿用输入比例因子与零点。C 的两个入口 `cnn_global_avgpool1d_f32` 和 `cnn_global_avgpool1d_u8` 就地把结果写回前 $C$ 个元素，`capacity` 传数组的**元素数**。训练已有三段骨干时，在 Flatten 前加 `nn.AdaptiveAvgPool1d(1)`，将 FC1 的输入改为 $C$，保存时声明 `cnn_voice_gap_v1`。

**训练并联、部署合并。** 每支 BN 在评估模式等效于常数斜率和偏置，先分别吸收到各支卷积中。在长为 5 的主卷积核中央加上 1 点支核，再相加两支偏置，即得到同尺寸的单卷积。短支在输入两端各裁去两个位置，与有效 5 点窗口中心对齐。合并发生在权重量化之前，所以推理时保持单支的数据流与工作区。浮点的求和顺序会改变末位，实际导出应对比合并前模型的分数。使用以下模板能确保参数键名、时间对齐和 BN epsilon 与导出器一致。[RepVGG 结构重参数化](https://arxiv.org/abs/2101.03697)

在 `ai_baseon_c/tools` 下运行 Python 时，可以直接使用训练模板。

```python
import torch
from model_converter.repconv import RepVoiceCNN

model = RepVoiceCNN(32, 64, (24, 32, 48), 48, 4, global_average=True)
# 在训练集上训练，完成验证后保存所选状态和图说明。
torch.save(model.eval().checkpoint(), "speaker_rep_gap.pth")
```

GUI 可直接导入该文件。CLI 与普通 CNN 使用相同的 `convert_model.py` 命令。导出清单的 `source_schema` 标识训练图，`schema` 标识合并后的部署图。全局平均池化的使用可参考 MobileNet 在分类器前汇聚空间位置的思路，此处沿语音特征的时间轴汇聚。[MobileNets](https://arxiv.org/abs/1704.04861)

<a id="cnn-features"></a>
#### 时域 CNN 的结构与计算

PyTorch 提供 `BatchNorm1d`、`Dropout` 等现成模块，也允许在 `forward()` 里组合运算。残差是张量相加构成的连接方式。这里的 ECA 由时间均值、沿通道的一维卷积、sigmoid 和逐元素乘法组成。转换器通过模型保存的结构信息识别这两种连接，再决定哪些运算可以折叠，哪些要在每次推理时执行。

| 特性 | 它解决什么问题 | 本库如何处理 |
|---|---|---|
| BatchNorm | 训练时规范化通道分布，评估时使用冻结均值、方差和可学习的缩放、偏置 | 卷积之后的评估态 BN 已在导入时折入权重和偏置，板端省去一次读写。[PyTorch BatchNorm1d](https://docs.pytorch.org/docs/2.12/generated/torch.nn.BatchNorm1d.html) |
| Dropout | 训练时随机屏蔽一部分特征，减少对特定单元的依赖 | 标准 Dropout 在评估模式直接返回输入，板端不需要随机数。[PyTorch Dropout](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Dropout.html) |
| 恒等残差 | 让卷积学习在输入上应加的修正，并给梯度提供直接路径 | 时域卷积块可逐段启用残差。符合下述条件时在 PC 折叠，每次推理少执行一次本应有的分支加法。[ResNet](https://arxiv.org/abs/1512.03385) |
| 通道注意力 | 让同一通道对不同输入使用不同强度的响应 | ECA 使用少量共享系数和相邻通道的统计量。常见 SE 则使用两个可学习映射建模通道关系。两种模型的权重和前向公式不同，当前导出实现覆盖 ECA。[ECA-Net](https://arxiv.org/abs/1910.03151) · [Squeeze-and-Excitation](https://arxiv.org/abs/1709.01507) |
| 多分支拼接 | 例如将不同卷积尺度的特征沿通道拼在一起，使下一层同时读取这些响应 | 通用图使用 `torch.cat` 保存各分支及拼接轴，支持 SqueezeNet 的 Fire 模块。时域并联卷积的分支按相加规则折叠。 |
| GroupNorm、LayerNorm | 在当前样本内进行归一化，适合某些小批量训练或与其他网络组合的场景 | 统计量依赖当前输入，要在 MCU 上做归约与归一化。现有 BN 折叠规则不能用于这两类模型。 |

**残差何时能折叠。** 当前块使用宽度 5、步长 1 的有效卷积，输出比输入少 4 个时间位置。训练模板在 BN 后、ReLU 前计算 $y_{c,t}=\mathrm{BN}(\mathrm{Conv}(x))_{c,t}+x_{c,t+2}$。导入器先折叠 BN，再给每个通道的中央对角权重 $W_{c,c,2}$ 加 1。这样保留整条捷径的贡献，部署时只需原有卷积和缓冲。跨两个非线性层的捷径、步长变化和投影捷径都需要单独的图语义。

**ECA 如何工作。** 末段池化输出为 $X\in\mathbb{R}^{C\times T}$。先求每个通道的均值 $m_c=T^{-1}\sum_t X_{c,t}$，再令 $g_c=\sigma(\sum_{j=0}^{K-1} w_jm_{c+j-\lfloor K/2\rfloor})$，通道范围外的均值取零。分类头读取 $g_cX_{c,t}$。因此核宽 3 只增加 3 个模型权重，门值仍随输入变化。C API 为 `cnn_eca1d_f32` 和 `cnn_eca1d_u8`。它们原地更新通道优先的特征，并接受可容纳 $C$ 个 float 的工作缓冲。导出器优先复用已经用完的缓冲，实际占用由生成模型的 `workspace_size()` 给出。

对于动态和静态 INT8，注意力权重、通道均值和 sigmoid 都使用 FP32。对码值 $q$ 和零点 $z$，输出为 $z+\mathrm{roundEven}((q-z)g_c)$，沿用输入比例和零点。三抽头注意力核在两种精度下都占 12 B 常量。无 FPU 设备也能用软浮点执行，浮点门值的实际时间要在目标设备测量。

**如何生成可导入的模型。** 将 `ai_baseon_c/tools` 加到 Python 模块搜索路径，或在该目录中启动 Python。下例使用 32 个频带、64 个时间位置，仅在后两段相同通道数的卷积上启用残差。保存训练后的参数时使用 `checkpoint()`，它一并写入捷径位置、核宽和分类头信息。裸权重字典缺少这些连接信息。

```python
import torch
from model_converter.cnn_features import FeatureVoiceCNN

model = FeatureVoiceCNN(32, 64, (24, 24, 24), 24, 4,
                        residual_blocks=(False, True, True), eca_kernel_size=3)
# 在训练、验证完成并载入选定权重后保存。
torch.save(model.eval().checkpoint(), "speaker_features.pth")
```

在 GUI 导入这个文件即可查看 ECA 所在层、参数、MAC 和缓冲占用，也可压缩并导出当前候选。在仓库根目录执行等价的 CLI 命令时，将第一个参数替换成刚保存的文件路径。

```sh
python ai_baseon_c/tools/convert_model.py ai_baseon_c/tools/speaker_features.pth --output-dir build/speaker_features --precision both --runtime-target portable --bundle-runtime
```

若只需要残差，将 `eca_kernel_size` 设为 0；若只需要 ECA，保留默认的无残差配置。导出的 `manifest.json` 用 `folded_residual_blocks` 记录源图的捷径，启用 ECA 时还会写出 `channel_attention`。实测识别率和资源数据见[四组特性对照](benchmark_report.md#cnn-feature-comparison)。

训练时也可同时启用并联卷积、残差和 ECA。导出后可在 `manifest.json` 核对 `source_schema`、`folded_residual_blocks` 和 `channel_attention`。[全特性 CNN 的 F446 实测](benchmark_report.md#f446-all-features)

对于以整模型保存的 `CNNVoiceClassifier`，工作台按允许的类和子模块清单加载，并核对层的顺序、类型、卷积和池化参数。如果训练时自定义了 `forward`，请用训练工程中的模型和样例输入捕获计算图。CLI 读取此种整模型文件时需指定 `--trusted-module`。普通权重文件使用 `weights_only=True` 读取。

</details>

<a id="conversion"></a>
## 3. 生成示例并转换

### 合成示例

```sh
python ai_baseon_c/tools/generate_example_models.py --image-graph --output-dir build/example_models
```

该命令在 CPU 上创建 RGB 图像分类模型 `image.pth` 、用于数值核对的 CNN、RNN、LSTM 示例，以及 `examples.json`。RGB 图采用普通卷积、池化、深度卷积、全局均值和线性分类头。所有权重均为固定种子初始化，供比较 C 和 PyTorch 的数值结果。生成器要求使用新目录。

### CLI导出

```sh
python ai_baseon_c/tools/convert_model.py build/example_models/image.pth --output-dir build/image_export --precision both
python ai_baseon_c/tools/convert_model.py build/example_models/cnn.pth --output-dir build/cnn_export --precision int8 --weight-scaling mse --bundle-runtime
python ai_baseon_c/tools/convert_model.py build/example_models/rnn.pth --output-dir build/rnn_export --precision int8 --bundle-runtime
python ai_baseon_c/tools/convert_model.py build/example_models/lstm.pth --output-dir build/lstm_export --precision both --bundle-runtime
```

| 参数 | 含义 |
|---|---|
| `--architecture auto/graph/cnn/rnn/lstm` | 默认自动识别。批处理可指定期望的类型以核对输入；仅在已确认训练模型的结构时显式指定 |
| `--input-length`、`--seq-length` | 补充时序检查点缺少的输入宽度或序列长度。通用图的尺寸在捕获时固定 |
| `--runtime-target auto/portable/stm32f407-no-dsp` | `auto` 按编译目标选择内核，`portable` 使用可移植 C，F407 严格模式另给出禁用 DSP 与硬浮点的编译参数。通用图自包含，无需再链接推理库 |
| `--precision fp32/int8/both` | 选择部署路径；both用于对拍，会同时保留两套参数和缓冲区 |
| `--input-scale`、`--input-zero-point` | 默认 1/255 和 0。通用图仅在 uint8 输入入口使用这个反量化契约 |
| `--weight-scaling maxabs/mse` | 每输出行的权重尺度选择 |
| `--depthwise-per-channel` 或 `--fp32-depthwise` | 仅用于带深度卷积的 INT8 或双版本通用图。两者互斥，均省略时使用整张量动态定标 |
| `--cache-policy none/copy/packed` | 通用图从常量直接读取。三段时域 CNN 的 `copy` 将完整 INT8 卷积权重复制到工作区，`packed` 将其展开供 Arm DSP 内核使用 |
| `--cache-budget-bytes` | 用于缓存权重的总字节数。`copy` 默认 4096。按计算顺序选择放得下的完整层，跳过超预算的层。预算 0 表示没有权重副本 |
| `--recurrent-block 1/2` | 单层 INT8 RNN/LSTM 分类器可用两步投影复用权重，增加暂存区。通用图固定逐步投影 |
| `--activation-policy dynamic/static` | 通用图采用动态激活定标。三段时域 INT8 CNN 还支持训练集静态校准，需要显式传入 `--calibration-data` |
| `--calibration-method minmax/balanced` | 静态 CNN 默认按训练激活极值定标。均衡校准需要带整数标签的代表性训练特征，会重新估计量程与分类头偏置 |
| `--calibration-protected-classes 2 3` | 可选。均衡校准时，按训练样本中动态和静态分类分数的差值，为指定类别保留判定余量。索引从 0 开始，按实际模型选取 |
| `--static-head-profile` | 可选。在含 INT8 的均衡静态 CNN 导出中，装入与模型和校准条件配套的分类头 JSON。[使用方法](#static-head-profile) |
| `--bundle-runtime` | 把模型调用的 C 算子源码一并导出。通用图的两个源文件已包含所需算子 |

通用图按清单的 `input_shape` 传入连续内存。RGB 图像的 `[1,3,H,W]` 对应整张红色平面、整张绿色平面、整张蓝色平面，每个平面按行存储。摄像头若提供交错的 HWC 像素，需要重排；通道顺序、缩放、均值和标准差应与训练一致。时域 CNN 读 `[通道][时间]`。循环模型读每步连续的输入特征，序列轴和批次轴以训练设置为准。

### 导出文件与独立编译

| 文件 | 用途 |
|---|---|
| `model.c`、`model.h` | 固定模型参数、图入口、workspace类型与容量常量 |
| `manifest.json` | 图维度、量化、参数字节、工作区成员、来源摘要 |
| `example.c` | 最小调用例子；默认输入只验证调用链 |
| `README.txt` | 与本次精度、组件相匹配的编译命令 |
| `runtime/` | 由需要外部算子的模型在启用 `--bundle-runtime` 时生成，清单列出具体文件 |

工作台将部署包写入新目录。CLI 也可刷新已有导出目录。例如从 LSTM 切换到 CNN 后，工具会根据已有清单核对文件哈希，移除上一模型独有的运行库文件。手工修改过的运行库或额外加入的运行库文件会触发冲突提示，可选择新的输出目录。多个程序需要同时使用一套部署包时，先导出到新目录，验证后再让下游切换目录。这样读取方始终使用同一次导出的参数和算子。

通用图只编译生成的模型源文件即可。在仓库根目录可先运行以下主机示例，输出四个浮点值。初始输入全为零，分类效果需用真实输入另行验证。

```sh
cc -std=c11 -O2 -ffp-contract=off -fno-fast-math build/image_export/model.c build/image_export/example.c -lm -o build/image_example
```

Linux/macOS 运行 `./build/image_example`，Windows 使用 `.\build\image_example.exe`。带 `runtime/` 的部署包按本次导出的 `README.txt` 编译。例如调用 CNN 算子库的包可用：

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math -Iruntime model.c example.c runtime/cnn.c runtime/platform.c -lm -o model_example
```

循环模型还需要相应的`runtime/rnn.c`或`runtime/lstm.c`。Windows可将输出名改为
`model_example.exe`。更新固件时，将同一导出目录的模型、运行库和清单一起更新。

<a id="gui"></a>
## 4. GUI操作与模型压缩

```sh
python ai_baseon_c/tools/model_studio_gui.py build/example_models/image.pth
```

Windows启动器依次使用`MODEL_STUDIO_PYTHON`指定的解释器、仓库根`.venv`、PATH中的Python，
不会要求某个私人Conda环境名。解释器需要具备前述依赖，启动器不自动安装包。

若电脑上有多个环境，在 PowerShell 运行 `ai_baseon_c\start_model_studio.cmd --choose-python`，
选中目标环境的 `python.exe`。选择窗口只需要初始解释器具有 Tk。启动器会先在所选环境
导入工作台并试算一个 CPU 张量，通过后再打开 GUI。已激活环境可直接运行
`python ai_baseon_c/tools/model_studio_gui.py --check-environment` 查看解释器路径、版本和 CPU 自检结果。
在“工具 → 操作记录与诊断”中可查看运行信息。PyTorch 原始模型与剪枝候选都在 CPU 上比较，机器可安装 CPU 版或 CUDA 版 PyTorch。

1. 在首页点击**打开模型文件**或按 **Ctrl+O**。工作台自动识别模型。只有自定义权重而缺少连接关系时，可从首页准备计算图。
2. 在**导入与分析**中核对输入、输出形状。按 **Ctrl+F** 输入节点名或算子名，用方向键和回车定位，**Esc** 清空搜索。右侧显示选中节点的连接、参数与理论乘加次数（MAC）。逐元素激活的 MAC 为零，执行它仍要花时间。
3. 打开**量化与导出**，选择平台和精度。图中有卷积、全连接、循环层、绝对值或 SiLU 时可选 INT8。其他图自动采用 FP32。MaxAbs 和 MSE 设置作用于需要量化的权重。
4. 核对部署预览中的接口、张量尺寸及生成文件。修改精度或平台后，点击**更新资源估算**核对占用，再点击**导出 C 模型**或按 **Ctrl+E**。通过“工具 → 操作记录与诊断”查看详细信息。

<a id="depthwise-quantization"></a>
#### 如何选择深度卷积的精度

当图中有每组恰好一个输入通道且组数大于 1 的 Conv1d 或 Conv2d 时，选择 INT8 或双版本导出，打开**量化与导出 → 深度卷积**。这里调整的是深度卷积输入的处理方法。权重设置中的 MaxAbs 与 MSE 决定每个输出通道的权重步长，两项可以分别比较。

| 选择 | 适用情况 | 主要代价 |
|---|---|---|
| INT8 · 整张量定标（默认） | 各输入通道幅度相近，先建立基准 | 所有通道共用一步长。个别通道的强峰值可能将弱通道压到零 |
| INT8 · 逐通道定标 | 默认 INT8 掉点明显，又希望保持 INT8 权重大小 | 每个输入通道独立计算步长，编码区只暂存一个平面。整网工作区由最大需求决定 |
| 保留 FP32 | 需要判断精度损失是否来自深度卷积 | 该层的输入和权重均用浮点。若已无其他可量化层，直接导出 FP32 |

例如两个通道的峰值为 12.7 和 0.0127。共用步长 0.1 时，第二个通道的所有值都会舍入成零。逐通道处理时，第二个通道的步长约为 0.0001。一个输入通道对应多个输出通道时，它们共用这次编码。整个过程使用当前输入，无需校准集。先用独立验证数据比较任务指标，确认后再检查目标平台的资源和耗时。

```sh
python ai_baseon_c/tools/convert_model.py graph.pth --output-dir build/channel --precision int8 --depthwise-per-channel
python ai_baseon_c/tools/convert_model.py graph.pth --output-dir build/mixed --precision int8 --fp32-depthwise
```

Python 调用 `convert_checkpoint` 时，对应参数为 `depthwise_per_channel=True` 或 `fp32_depthwise=True`。导出后检查 `manifest.json` 中的 `depthwise_per_channel_nodes` 或 `fp32_depthwise_nodes`。双版本的 FP32 入口始终计算浮点结果。

#### 如何估算板上空间

点击**更新资源估算**，再用**工具 → 检查部署预算**填写目标容量和其他用途的预留量。预留时考虑启动程序、应用代码、任务栈、外设和外部输入输出缓冲。常量数组与工作区分别给出 Flash 和 RAM 的最低需求。即使都低于预算，也要检查链接映射、栈深和目标 ABI 下的 `ai_model_workspace_size()`。

通用图清单的 `workspace_members` 列出各缓冲区。`workspace_peak_node` 指出哪个张量最先用到浮点缓冲区最高地址，`quant_scratch_node` 指出哪个算子需要最大的临时编码区。两者可以出现在不同层，残差分支还会延长早期张量的生命周期。[MobileNetV3 实测](benchmark_report.md#graph-optimizations)

**需要比较压缩方案时**，进入**压缩与验证**。下表七种方法适用于上文列出的固定结构时序检查点。对于 `torch_graph_v1`，可以分别导出 FP32、MaxAbs INT8 和 MSE INT8，再用同一份独立数据比较生成的 C。通用图若需物理减少通道或隐藏单元，可在原 PyTorch 工程剪枝后重新捕获。修改权重、输入预处理或压缩设置后，应重新核对目标设备上的结果。[不同模型的压缩验收](benchmark_report.md#studio-compression-compatibility)

| 方法 | 实现思路 | 必须注意 |
|---|---|---|
| L1结构化剪枝 | 按权重重要性物理移除通道/隐藏单元，切片依赖层 | 参数、MAC可减少；精度需要实际验证 |
| FPGM | 依据滤波器几何冗余选择候选，并物理缩维 | 不是对所有任务都优于L1 |
| 剪枝后蒸馏 | 先用 FPGM 缩小网络，再用原模型的类别评分训练小模型 | CNN、RNN、LSTM 均可使用；需要代表性训练输入与独立验证数据 |
| 重建引导通道剪枝 | 用校准输入估算下一层各通道的相关性，按预计的重建损失选通道，删除后重新拟合权重 | 适用于受支持的 CNN，需要代表性输入；用独立样本检查补偿后的分类效果 |
| Taylor＋重建 | 用校准数据估计敏感度并做局部重建 | 校准必须符合训练前端，不能用测试集反复选择 |
| 线性头SVD | 合并无中间非线性的FC链后做低秩分解 | 只在相应schema的线性链条件成立时适用 |
| 非结构化置零 | 将小权重置零 | 当前稠密内核不因零值自动获得稀疏加速 |

GUI中的验证是PyTorch比较，不等于已通过INT8 C或MCU验收；也没有自动GPU微调和GUI内一键烧录。
需要标签的识别准确率与无标签的预测一致性分别显示。有标签NPZ使用`inputs`和`labels`；
CNN形状为`[N,C,L]`，循环为`[N,T,I]`，输入预处理必须与checkpoint一致。

要重现带标签的 C 压缩评测，数字模型可使用本手册验证流程生成的循环模型回放目录，再通过以下前两条命令准备和测试 CNN。视觉命令使用 fastai 的 160px 官方归档与 torchvision 权重；第一次运行提取固定的 100 张验证图片，之后可复用 `--image-dir`。所有命令均在仓库根目录执行，结果使用新的文件名。[Imagenette 官方下载](https://github.com/fastai/imagenette)

```sh
python ai_baseon_c/tests/verify_image_digits.py --save-graph build/digits_graph.pth
python ai_baseon_c/tests/verify_compression_digits.py --cnn build/digits_graph.pth --replay build/sequence_replay --output build/compression-digits.json
python ai_baseon_c/tests/verify_compression_vision.py --archive build/imagenette2-160.tgz --image-dir build/imagenette-validation --weight-dir build/weights --download-weights --output build/compression-vision.json
```

复现时序分类器剪枝时，使用 `tests/verify_compression_templates.py`（相对 `ai_baseon_c/`）。`--models` 指向含 `cnn.pth`、`rnn.pth`、`lstm.pth` 的模型目录，`--train`、`--test` 分别指向录音来源互不重叠的特征 NPZ，`--output` 指定新的 JSON。该脚本按每个模型自己的未剪枝基线比较 FP32 和 INT8，记录逐类混淆矩阵、由对转错和由错转对的样本数。

### 对同一个模型比较 FPGM 和剪枝后蒸馏

1. **准备两份数据。** 从训练数据取 8～128 个代表性输入，覆盖常见类别、静音、噪声及容易混淆的情形。蒸馏只需要输入，可使用含 `inputs` 的 NPZ。另以独立录音生成含 `inputs` 和 `labels` 的验证 NPZ，供稍后比较准确率和各类召回。两份数据使用模型训练时的维度、通道顺序与前端归一化。若提供整型特征，还要填写配套的输入比例因子与零点。
2. **先取得同尺寸的对照。** 导入原模型，在压缩页选择「FPGM 冗余通道」，将「请求压缩比例 (%)」设为例如 25，点击「生成优化候选」。用独立验证文件比较原始与候选，记下正确数、逐类结果和部署参数字节，然后点击「恢复原始模型」。这样两种方法都从同一份权重出发，避免第二次操作继续剪掉已压缩的模型。
3. **在相同比例下蒸馏。** 选择「剪枝后蒸馏（需训练数据）」并选择上述校准文件，在「校准与输入预处理」里设置最多使用的帧数，点击「生成优化候选」。工作台在 CPU 上运行剪枝前的教师模型与小模型。每五个校准输入留出一个，其余输入用于拟合。最多训练 24 轮，实际轮数还受 CPU 计算预算限制。每轮根据留出输入上教师与小模型之间的差异选权重，初始剪枝权重也参与比较。
4. **先看识别，再导出。** 用步骤 2 的同一验证文件比较，既看正确率也看关心类别的漏识别。两种候选的通道数、数组字节及稠密 MAC 应相同，识别结果可能变好或变差。要保留当前候选，可在导出页点击「另存候选 .pth…」和「导出 C + 独立运行库…」。用相同输入对拍实际部署精度，再在目标板上测时。训练时的教师模型无需放入 MCU。[三个模型的 25% 和 50% 实测](benchmark_report.md#pruning-distillation)

<a id="quantization"></a>
## 5. PTQ、定点实现与量化损失

### 通用图的动态 INT8

通用包按 32 位 IEEE 单精度浮点运算。目标环境应使用默认的最近偶数舍入，并保留次正规数。导出清单记录所需的浮点环境和编译选项。使用不同平台的数学库时，应使用同一批输入检查实际数值误差。

对一个卷积或线性层，设输入为 $x$、某一输出行的权重为 $w_c$。在导出时对每行权重选择尺度 $s_{w,c}$，将权重保存为有符号 INT8。运行时为当前输入取 $s_x=\max(\max_j|x_j|/127,10^{-12})$，按最近整数舍入并裁剪到 $[-127,127]$，得到输入码 $q_x$。权重和输入零点均为 0。输出为

$$
y_c \approx s_x s_{w,c} \sum_j q_{x,j} q_{w,c,j}+b_c .
$$

乘积在 int32 中累加，按尺度恢复为 FP32 后再加偏置。输入每次变化都可重新定标，包括负值。循环层在各时间步量化投影的输入和隐藏态，门与状态保留 FP32。只有矩阵权重缩成一个字节，BN、偏置、尺度以及算子间浮点缓冲需要另计。MaxAbs 和 MSE 权重定标的取舍见下文。对于任意图，应在独立样本上比较各输出分量及任务指标。

**绝对值和 SiLU 如何量化？** 两者都是逐元素运算，输出与输入形状相同。FP32 绝对值直接取 $|x|$，SiLU 计算 $x/(1+e^{-x})$，能保留部分负响应。原来使用这两个运算的模型可以保留训练时的前向表达式。[PyTorch 绝对值](https://docs.pytorch.org/docs/2.12/generated/torch.abs.html) · [PyTorch SiLU](https://docs.pytorch.org/docs/2.12/generated/torch.nn.SiLU.html)

INT8 导出对每个算子的输入采用上面的动态步长 $s_x$ 和零点 0。输入码 $q$ 与输出码使用同一步长。绝对值的输出码为 $|q|$，SiLU 的输出码为

$$
q_y=\operatorname{round}\!\left(\frac{q}{1+e^{-s_x q}}\right), \qquad y_{\mathrm C}=s_x q_y .
$$

算子从整型输入码直接得到整型输出码，随后将 $y_{\mathrm C}$ 写回通用图的浮点工作区，供后继节点读取。例如 $s_x=0.1$、$q=-10$ 时，输入代表 $-1.0$，SiLU 的实数结果约为 $-0.269$，输出码为 $-3$，下一层接收 $-0.3$。验收时可分别检查输出码是否正确，以及最终任务能否接受这一步舍入。零点附近的浮点结果可能显示为恰好半码；在这种边界上，用高精度公式求最近整数可避免浮点二次舍入。

导出器按张量大小选择 SiLU 内核。少于 64 个元素时直接判断输出编码；从 64 个元素起，每次取得新步长后建立一张 256 B 的表，整张量查表，各层复用同一块工作区。这两条路径都使用 1024 B 的只读对数常量，逐元素计算无需调用指数函数。仅导出绝对值时用不到这组常量。直接调用 C 库时，`cnn_abs_f32`、`cnn_silu_f32` 和 `cnn_abs_s8` 原地处理数组；固定步长的 INT8 SiLU 可用 `cnn_prepare_silu_s8` 初始化一张表，随后调用 `cnn_silu_s8` 重复使用。底层绝对值接受整个有符号字节范围，$-128$ 的结果饱和到 $127$。[F446 周期、内存与误差](benchmark_report.md#abs-silu)

以下小节介绍时域分类器使用的非对称 uint8 激活、Q28 重定标和 CNN 静态校准。用清单的 `schema` 确认应采用哪一种数值契约。

### 5.1 基本表示

当前采用训练后量化PTQ，不修改训练图来模拟量化梯度。令实数值为x，尺度为s>0、整数零点为z：

$$
x\approx s_x(q_x-z_x),\qquad
q_x=\operatorname{clip}\bigl(\operatorname{RNE}(x/s_x)+z_x,0,255\bigr).
$$

RNE表示最近偶数舍入。对于非负输入或ReLU输出，常见特例为$z_x=0$、$s_x=x_{max}/255$。
负值激活需要仿射范围；本实现的CNN全连接量化会把实数零纳入普通范围，避免只截断零点造成
同号向量整体饱和。NaN、极值、常量向量和极小尺度由明确的校验/饱和/兜底规则处理。

权重逐输出行对称量化，8位有符号权重的常用范围为[-127,127]：

$$
s_{w,c}=\max\left(\frac{\max_j|w_{c,j}|}{127},10^{-12}\right),\qquad
q_{w,c,j}=\operatorname{clip}\bigl(\operatorname{RNE}(w_{c,j}/s_{w,c}),-127,127\bigr).
$$

127 是对称权重可用的正码值上限，255 是无符号激活的码值跨度。权重零点为 0。MaxAbs 的尺度下限保证全零或极小权重行也能定标，全零行会得到全零权重码。各行单独选择尺度，可以避免一个幅值特别大的输出行降低其他行的分辨率。

选择 MSE 时，转换器用若干候选比例缩小每行的 MaxAbs 尺度，把权重量化后再还原，选择平均平方误差最小的尺度。误差并列时保留先选的较大尺度。各行互不依赖，因此桌面端按整行分块，复用一块 FP32 舍入缓冲和一块 FP64 误差缓冲。默认一批约 65,536 个权重；单行更宽时至少容纳一整行。权重码和尺度会写入生成的 C，设备推理时无需重复进行这次搜索。[量化时间和临时内存实测](benchmark_report.md#studio-desktop)

### 5.2 BN融合与整数累加

推理BN可写为$y=\gamma(u-\mu)/\sqrt{\sigma^2+\epsilon}+\beta$。
若$u=Wx+b$，则在实数意义上：

$$
W'_c=\frac{\gamma_c}{\sqrt{\sigma_c^2+\epsilon}}W_c,\qquad
b'_c=\frac{\gamma_c(b_c-\mu_c)}{\sqrt{\sigma_c^2+\epsilon}}+\beta_c.
$$

先融合、再量化权重；BN epsilon必须与训练一致。浮点折叠改变计算顺序，不能把代数等价
直接当成逐位一致，应比较生成C与对应PyTorch定义。

对于权重零点0的卷积或线性输出：

$$
acc_c=\sum_j(q_{x,j}-z_x)q_{w,c,j},\qquad
y_c\approx s_xs_{w,c}\,acc_c+b_c.
$$

预计算权重行和可将零点修正移出热循环：

$$
acc_c=\sum_j q_{x,j}q_{w,c,j}-z_x\sum_jq_{w,c,j}.
$$

偏置的量纲必须明确。动态路径保留FP32 bias，并在相应输出/重定标路径中使用；不能未经推导
直接把$b/s_w$加入整数累加。若要使用accumulator域INT32 bias，通常应按$s_xs_w$缩放，
但这不是当前所有混合路径都采用的存储方式。

### 5.3 Q28重定标

本小节限定CNN动态ReLU输出、输出零点$z_y=0$。对输出尺度$s_y$，令
$a_c=s_xs_{w,c}/s_y$、$d_c=b_c/s_y$：

$$
q_{y,c}\approx a_c acc_c+d_c,\qquad
A_c=\operatorname{RNE}(a_c2^{28}),\quad D_c=\operatorname{RNE}(d_c2^{28}),
$$

$$
q_{y,c}=\operatorname{clip}\!\left(
\operatorname{RNE}\left(\frac{A_cacc_c+D_c}{2^{28}}\right),0,255\right).
$$

CNN动态ReLU输出在获取范围后准备这些系数。累加和系数乘法分别受INT32/INT64保守上界约束，
必须在转换/乘法前检查，而不是溢出后再检查；不满足定点安全界时使用既有安全路径。
Q28近似的是系数，仍存在权重、激活和系数误差，不能据此宣称任务准确率无损。
一般仿射输出还需计入输出零点$z_y$；循环状态和FC路径不能直接套用本节的ReLU特例。

**可选的离线激活校准。** 在 GUI 的“量化与导出”选择“静态 · 校准 INT8 CNN”，或使用下列命令。
把路径替换为训练时同一前端生成的特征。默认 MinMax 使用文件的前 256 个样本，可通过参数修改。
应覆盖各类、不同录音和噪声条件。均衡校准按类分配样本预算，再在每类中按文件顺序跨区间抽样。

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/cnn_static --precision int8 --activation-policy static --calibration-data training_subset.npz --calibration-samples 256 --bundle-runtime
```

对于类别不均衡的分类任务，可把输出类别及代表训练数据交给均衡校准。例如，四分类器把索引 2 和 3 作为更重视召回的类别，可以这样导出：

```sh
python ai_baseon_c/tools/convert_model.py model.pth --output-dir build/cnn_balanced --precision int8 --activation-policy static --calibration-method balanced --calibration-protected-classes 2 3 --calibration-data labeled_training.npz --calibration-samples 1024 --bundle-runtime
```

均衡校准需为每个输出类别提供至少四个带标签的训练样本。转换器对每层按类别均衡抽取激活值，搜索使重建均方误差较小的区间，再以按类别等权的交叉熵拟合分类头偏置。`--calibration-protected-classes` 可省略。指定后，转换器另运行动态量化参考，在校准集中每个受保护类别至少需要四个由动态模型正确识别的样本。转换器比较该类与最强非保护类的分数差，从动态到静态丢失的余量取单侧 99% 经验分位数，再把各保护类中最大的正偏差加到这些类别的偏置上。这个公共增量保持受保护类之间的相对分数。被测的是有限训练样本，经验分位数不提供线上召回保证。

以上修正写入 INT8 分类头已有的浮点偏置。仅导出 INT8 时，模型工作区和分类头的乘加数不变；同时导出 FP32 时，两条路径各用自己的偏置。训练范围、类别计数、逐类余量和偏置记录在 `manifest.json` 的 `activation_calibration` 中。提高目标召回可能增加其他类别被误认为目标的次数，部署前应同时检查混淆矩阵中的漏报和误报。

<a id="static-head-profile"></a>

**复用已经离线拟合的静态分类头。** 如果逐帧对照表明误差集中在最后一个全连接层 FC2，可以固定之前各层，让训练样本通过生成的静态 C，取出 FC1 的实际整数输出，用这些特征重新拟合 FC2。拟合后把标准化系数折回权重和偏置，再将每个输出类别的权重逐行量化。在验证集上应按最终的整数权重计算召回和误报。本工程全特性模型的拟合示例、公式和实板取舍见[基准报告 §18.4](benchmark_report.md#f446-static-target-a)。

有配套的分类头 JSON 时，在 Model Studio 的静态 INT8 均衡校准面板展开“使用已拟合的分类头”，选择该文件，也可以从工程根目录执行下面的命令。示例沿用本实验原始的 512 帧校准文件、输入尺度、权重量化方式和输出前缀。

```sh
python ai_baseon_c/tools/convert_model.py results/f446_all_features_20261124/all_features.pth --output-dir build/cnn_static_head --precision int8 --prefix ai_static --activation-policy static --calibration-method balanced --calibration-data results/f446_all_features_20261124/calibration.npz --calibration-samples 512 --weight-scaling maxabs --static-head-profile results/f446_all_features_ptq_20261124/static_head.json --bundle-runtime
```

该 JSON 保存拟合后的权重和**完整输出偏置**。导出器会核对检查点、折叠模型、量化系数和校准输入摘要，并检查形状、数值范围与输出安全界。文件不匹配时会报告原因。留空时使用普通均衡校准。选择同时导出 FP32 和 INT8 时，FP32 使用原模型分类头。设备照常调用同一个 C 接口，训练样本和 JSON 只在电脑上使用。该示例的私有检查点和特征保存在本地实验目录。

MaxAbs 沿用 v1 分类头文件。为 MSE 缩放创建分类头时，用 `make_static_head_profile(..., weight_scaling="mse")` 并传入拟合时的 MSE 搜索参数。生成的 v2 文件还记录最终 FC2 权重码与逐行尺度的摘要。导出程序会重新量化并核对该摘要。如果 MSE 改变了分类头的量化权重，需要用匹配的设置重新拟合文件。

- 单个 `.npy` 存输入，`.npz` 使用 `inputs` 和可选的整数 `labels`。CNN 形状是
  `[样本, 输入通道, 宽度]`，或按同样顺序展开为 `[样本, 元素数]`。也支持项目的
  `manifest.csv`，其中 `feat_bin` 指向清单目录下的 uint8 特征文件，`label_id` 是类别索引。
  浮点样本应已完成训练时的预处理，转换器再按指定的输入尺度与零点编码。
  已量化的 uint8 样本直接使用。张量形状能检查，通道顺序、频带的含义和前端一致性仍需由数据提供者确认。
- 转换器先用量化权重计算校准样本经过第一层的范围，选定尺度，再把按该尺度量化后的结果交给下一层。
  三个卷积块在 ReLU 后取非负范围。FC1 保留负值，其仿射范围包含零。最后的 FC2 仍输出浮点 logits。
- 令 $Q=2^{28}$，对每个输出通道保存 $A_c=\operatorname{RNE}(Q s_xs_{w,c}/s_y)$ 和
  $B_c=\operatorname{RNE}(Q b_c/s_y)+Qz_y$。设备直接计算
  $q_y=\operatorname{clip}(\operatorname{RNE}((A_c\,acc_c+B_c)/Q),0,255)$。
  固定系数省去运行时估范围和重新生成系数的工作。转换器检查整数累加与系数的安全范围，失败时给出原因。
- 导出的 `manifest.json` 在 `activation_calibration` 记录实际样本数、使用的输入摘要、类别计数
  （有标签时）、逐层尺度、零点和覆盖范围。在独立数据上比较动态和静态 C 输出，包括各类召回、
  极弱与极强信号。范围外的值会饱和到边界，单看全体准确率可能掩盖少数类退步。
  缺少适配的校准数据时使用默认动态策略。RNN/LSTM 保留逐步量化隐藏状态。

### 5.4 循环网络和混合精度

RNN/LSTM矩阵权重使用INT8，隐藏态按时间步动态量化。tanh、sigmoid、尺度计算以及LSTM cell
仍有FP32运算，最终logit也是浮点；INT8是混合推理路径，不等于每一步都是整数。

专用循环网络用 uint8 编码隐藏态。对于有明显变化的一行，令下限 $l=\min(0,h_{\min})$，上限 $u=\max(0,h_{\max})$，取 $s=(u-l)/255$，零点为 $-l/s$ 截断并限幅到字节范围。例如隐藏态是 $[0.45,0.50]$ 时，表示区间覆盖 $[0,0.50]$，两项可被区分。接近常量的行仍按绝对峰值定标。跨主机和 MCU 对照时，要使用相同的舍入和激活配置。需要复测历史固件时，可用 `NN_RECURRENT_INCLUDE_ZERO=0` 编译运行库，并在 `verify_models.py` 中传入 `--legacy-hidden-range`。

### 5.5 怎样减少损失

- 使用逐输出行尺度，先正确融合BN，再处理权重。
- 可选MSE尺度搜索比较若干裁剪阈值，减少权重重建误差；它不保证分类分数优于MaxAbs。
- 校准与验证覆盖真实输入范围、常量、同号、极值和序列变化，避免前端/布局不匹配。
- 比较FP32→INT8的分类变化、逐类召回和logit差异，不能只看平均MSE。
- 压缩、训练和量化政策只在训练/validation上选择，固定后再评价独立测试。

参数个数不会因INT8而减少；矩阵字节通常降至1/4，但bias、scale、行和及算子代码另计。
完整固件Flash、workspace RAM和初始化成本需要分别测量，见基准报告。

<a id="c-api"></a>
## 6. C调用与内存契约

直接使用算子时，将仓库的 `ai_baseon_c/` 放入应用工程，在创建应用目标后链接 CMake 库。公共头文件按需包含 `<ai_baseon_c/cnn.h>`、`<ai_baseon_c/rnn.h>` 或 `<ai_baseon_c/lstm.h>`，也可以包含汇总头 `<ai_baseon_c/nn.h>`。

```cmake
add_subdirectory(ai_baseon_c)
target_link_libraries(my_app PRIVATE ai_baseon_c::ai_baseon_c)
```

使用转换器导出的完整模型时，按包内 `README.txt` 编译，再通过 `model.h` 调用。把 RGB 示例部署到 MCU 时，将 `build/image_export/model.c` 加入固件源文件，将同目录加入头文件搜索路径，并链接工具链的数学库。启动时初始化一次，每次填入连续的 RGB 各通道浮点数据后调用。下面使用 `--precision both` 或 `int8` 包中的量化浮点输入入口。

```c
#include "model.h"

static ai_model_workspace_t rgb_workspace;

int rgb_init(void)
{
    return ai_model_init(&rgb_workspace, sizeof rgb_workspace);
}

int rgb_predict(const float image_chw[AI_MODEL_INPUT_ELEMENTS],
                float scores[AI_MODEL_OUTPUT_ELEMENTS])
{
    return ai_model_run_quantized(image_chw, AI_MODEL_INPUT_ELEMENTS,
                                  scores, AI_MODEL_OUTPUT_ELEMENTS, &rgb_workspace);
}
```

对示例而言，调用方应提供 1,152 个已经完成训练预处理的 float 和 4 个 float 输出位置。返回 0 后才使用输出。对于 `both` 包，同一输入也可交给 `ai_model_run_fp32` 作数值对拍，通用入口 `ai_model_run` 默认走 FP32。若应用已经有 uint8 输入，可使用下面的入口，按导出指定的 $x=(q-z)s$ 还原。训练包含逐通道均值、标准差时，先在应用中完成这些步骤，普通相机裸字节不会自动执行归一化。

```c
#include "model.h"

static ai_model_workspace_t workspace;
static uint8_t input[AI_MODEL_INPUT_ELEMENTS];
static float logits[AI_MODEL_OUTPUT_ELEMENTS];

int prepare_model(void)
{
    return ai_model_init(&workspace, sizeof(workspace));
}

int infer_frame(void)
{
    /* Fill input with the preprocessing/layout used to train this model. */
    return ai_model_run_int8(input, AI_MODEL_INPUT_ELEMENTS,
                            logits, AI_MODEL_OUTPUT_ELEMENTS, &workspace);
}
```

检查每次返回值；0为成功。workspace由应用拥有，静态对象可满足该类型自然对齐；自定义
原始存储需查询`ai_model_workspace_size()`与`ai_model_workspace_alignment()`并满足目标ABI。
不允许以错误容量、未对齐指针或不支持的重叠缓冲区调用。

同一模型不同任务并行时使用独立workspace；只读权重可共享。循环模型的高层run以固定序列为
一次推理并重置初始状态，不是流式状态延续接口。输入、输出和workspace的生命周期由调用方
保证；DMA/中断/RTOS共享缓冲区的同步也由应用负责。

**通用图的 RAM。** 导出器按执行顺序确定每个中间张量的最后一个消费者。在同一块静态浮点工作区中复用生命周期不重叠的区域。残差两路会保留到相加，Flatten 等视图复用源张量，动态 INT8 另需量化暂存。工作区大小可由生成接口查询，固件预算还需计入输入、输出、其他任务及栈。

**时域分类器的 RAM。** 三段卷积 CNN 的第 1、3 个卷积块写 A，第 2 个写 B，各缓冲区取写入它的
最大池化输出。FP32 先在转换时把 BN 折叠进权重与偏置，运行时计算相邻位置的卷积、ReLU
与池化并直接输出池化值。动态 INT8 还需要整数累加暂存，以便确定当帧的输出范围。模型工作区
也可能包含浮点输入转 uint8 的空间、分类头和权重缓存，因此整机预算要看实际 ABI 的 workspace 查询。
另外给任务栈留出空间。以本次 GCC 11.3.1 的 M4/M7 优化构建为例，
FP32 融合算子的栈帧为 424 字节，调用 FIR 子函数时再加 56 字节。RTOS 任务的其他调用、异常和中断另计。

INT8 循环层在整步的浮点结果算完后覆盖上一份量化隐藏态，FP32 只轮换两行隐藏态。
LSTM 另存一行 cell。设隐藏宽度为 $H$，序列长为 $T$。高层分类接口的隐藏态空间从
$O(TH)$ 降至 $O(H)$；完整输入和可选的输入量化暂存仍随输入长度增加。已有需要全序列
隐藏态的低层 API 可以继续使用。`--recurrent-block 2` 同时计算两个时刻的输入投影，
隐藏态仍顺序递推，末尾单独处理奇数步。额外投影缓冲为 RNN 的 $2H$ 个 int32 或
LSTM 的 $8H$ 个 int32。它改变输入权重的读取次数与顺序，稠密矩阵的乘加次数保持相同。

直接调用循环算子时，使用 `rnn_classify_fp32_run`、`rnn_classify_int8_run`、
`lstm_classify_fp32_run` 或 `lstm_classify_int8_run`。三个参数依次是循环层参数、分类头和
缓冲区描述符。描述符中每个容量都按对应类型的**元素个数**填写。例如 RNN 的 INT8
隐藏态是 $H$ 个 `uint8_t`，两步投影是 $2H$ 个 `int32_t`。取 $H=32$ 时，
分别填写 32 和 64。输入与各可写缓冲区应各自独立。容量不足会返回 `CNN_DATA_EXCEPTION`。
生成的时序分类器已填写这些字段，通过 `model.h` 使用整网的程序直接调用 `ai_model_run` 即可。

使用 `copy` 时，把工作区放在应用希望使用的可写内存，调用一次 `ai_model_init` 后可以连续推理。
复制不需要链接段属性或芯片专用 API。额外 RAM 包括副本、存在副本时的 4 字节初始化标记和 ABI 对齐。
多个任务的独立工作区会各持一份副本。在内部 Flash 等待较多的 MCU 上可尝试，在缓存命中率高的平台上，
也可能仅增加 RAM。分别记录初始化耗时和稳定运行耗时，再决定是否开启。

F446 上分别测过权重复制、循环层两步投影和静态量化。比较同一模型的工作区和延迟时，可先参考[配对实测](benchmark_report.md#f446-paired)。导出器会为对应的紧凑 INT8 循环模型包启用已验证的 Arm DSP 内核，其他后端按目标特性选择实现。

以下两条命令针对不同目标。第一条给 CNN 的卷积权重副本预留最多 1024 字节。导出后，
在 `manifest.json` 的 `weight_cache.layers` 查看实际选中的层，在 `weight_cache.bytes` 查看实际权重字节。
第二条为含 INT8 的 LSTM 导出两步投影版本，同一 checkpoint 省略这个参数即可得到单步对照。

```sh
python ai_baseon_c/tools/convert_model.py cnn.pth --output-dir build/cnn_ram --cache-policy copy --cache-budget-bytes 1024 --bundle-runtime
python ai_baseon_c/tools/convert_model.py lstm.pth --output-dir build/lstm_pair --recurrent-block 2 --bundle-runtime
```

集成算子库时，把 `include/` 加入头文件搜索路径，编译 `src/` 的实现。使用独立模型包时，按 `README.txt` 编译生成文件。选择 `both` 会同时保留两种精度的参数与缓冲区；正式部署可只选所需精度。

<a id="platforms"></a>
## 7. 平台选择与编译

### 在 MCU 上加速 Sigmoid、Tanh、Softmax、SiLU 和 Softplus

默认构建沿用模型的原始激活计算，适合复现原有分数。需要降低推理延迟时，可以在同一份导出包上切换到快速模式。该模式使用 16 项只读系数计算 Softmax 的非正指数，并加速 FP32 SiLU、Softplus、Sigmoid、ECA 通道门控以及 RNN 和 LSTM 的状态更新。模型权重、输入编码、工作区大小和调用接口均可沿用。极负指数的回退和其他算子仍会用到平台数学库，使用 GCC 时保留链接参数 `-lm`。推理使用近似浮点值，INT8 循环状态在舍入边界处可能选中相邻编码。

GELU 的计算公式以训练模型的 `approximate` 为准。默认形式使用 `erff`，只有 `"tanh"` 形式会用到快速双曲正切。Softplus 在 $\beta x>\mathrm{threshold}$ 时直接返回 $x$，其余输入使用 $\max(x,0)+\ln(1+\exp(-|\beta x|))/\beta$，可避免直接求大正数的指数。快速模式只在所需区间近似对数。[GELU 定义](https://docs.pytorch.org/docs/2.12/generated/torch.nn.GELU.html) · [Softplus 定义](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Softplus.html)

- 从模型工具导出 C 后，在主机和板级工程中给 `model.c` 及其所有 `runtime/*.c` 一起添加编译定义 `NN_FAST_ACTIVATIONS=1`。独立通用图只需编译 `model.c`。保留 `-ffp-contract=off -fno-fast-math`，以便逐帧比较。将开关设为 0 或移除定义可恢复默认计算。
- 直接使用本仓库的 CMake 静态库时，可运行 `cmake -S ai_baseon_c -B build/fast -DNN_FAST_ACTIVATIONS=ON`。已显式使用 `AI_MODEL_PORTABLE_RNN_TANH=1` 的通用图继续使用指定的 RNN 隐状态公式，LSTM 的门和候选状态仍受快速模式控制。
- 在同一批输入上比较最终分数、分类或回归误差，再在目标芯片上测量整网耗时。对分数排序特别敏感、需要严格单调或逐位重放的应用可选默认模式。F446 的实测和采样误差见[数学函数基准](benchmark_report.md#activation-math)及 [Softplus 与有界舍入对照](benchmark_report.md#studio-ops)。

### STM32F407 使用普通 Thumb-2 指令

```sh
python ai_baseon_c/tools/convert_model.py build/example_models/image.pth --output-dir build/f407_model --precision int8 --runtime-target stm32f407-no-dsp
```

将上述通用图的 `model.c` 和 `model.h` 加入 F407 工程。导出清单的 `bundled_runtime.sources` 若有条目，将列出的运行库文件一并加入工程。在 CubeIDE 的编译和链接设置中统一使用 `-mthumb -march=armv7-m -mtune=cortex-m4 -mfloat-abi=soft`，并使用 F407 启动文件、链接脚本和软浮点 ABI 数学库。检查编译日志，确认指令集为 ARMv7-M、浮点 ABI 为 soft。固件调用方式见[第 6 节](#c-api)。

使用 C 算子库时，通过 `nn_get_backend()` 检查 F407 配置，期望值为 `NN_BACKEND_ID_PORTABLE`。通用图的 `bundled_runtime.sources` 为空。若要确保没有引入 DSP 或 FPU 指令，应使用随包编译参数并检查最终反汇编。[F407 标量导出验证](assets/f407-portable-verification.json)

**其他目标的通用图优化。** 选择 `auto` 后，编译器的目标宏决定能否使用 Arm 扩展。兼容的 M4/M7 可使用 DSP 点积，适用于全连接、循环层投影和仅有一个空间位置的 INT8 逐点卷积。启用 NEON 且满足 ABI 条件的 Cortex-A 可使用向量点积和八位置 INT8 逐点卷积。无扩展时使用可移植实现。没有运行时探测或额外动态分配。

- 对步长 1、无填充的 1×1 卷积，可移植快路径同时处理四个连续位置，尾部逐个计算。定义 `NN_GRAPH_USE_POINTWISE=0` 可做对照。编译器定义 `__OPTIMIZE_SIZE__` 时跳过专用路径。
- 在带双精度 FPU 的 Armv7E‑M 编译目标上，`auto` 默认启用宽块读取。每组输入至少 16 通道、空间平面至少 32 个位置时，每次处理 16 个 FP32 或 8 个 INT8 位置，先复用同一段输入来计算各输出通道。尾部仍走四列和单列路径。定义 `NN_GRAPH_WIDE_POINTWISE=0` 可关闭宽块，定义为 1 可在其他目标上测试。FPU 能力只用于选择编译路径，计算精度仍是 FP32 或 INT8。
- 定义 `NN_GRAPH_USE_ARM_DSP=0` 或 `NN_GRAPH_USE_NEON=0` 仅关闭对应的手写内核。编译器自身仍可能自动向量化。
- 清单中的 `graph_optimizations` 记录首层直读、融合写回、连续后处理、共享输入编码和复用峰值扫描的具体节点。导出器自动按图选择，无需改 PyTorch 模型。

下表列出独立 C 算子库支持的后端。

选择默认的 `auto` 时，同一份 C 模型可以重新编译给其他 CPU。静态激活的 GAP CNN 已在主机标量、AVX2 和十种 Arm 编译配置下分别运行，每种都检查实际后端编号。三个真实输入帧的 INT8 和 FP32 输出各有四个分数，全部与主机标量参考逐位匹配。Arm 配置覆盖 M4 的标量与 DSP、M7 DSP、A7/A9 NEON、A9 标量，以及 A35/A53 的 AArch32 和 AArch64。A35/A53 的 AArch32 程序使用 Unicorn 的通用 ARM32 模型，A35 的 AArch64 程序使用 A53 模型执行。计时与能耗仍需在目标板上测量。[各 CPU 的编译参数、模拟器和输出误差](assets/modern-cnn-platforms.json)

| 目标 | 编译时可能选择的后端 | 声明范围 |
|---|---|---|
| 不具备已支持SIMD特征的目标 | portable C | 提供回退，不自动推断板级资源 |
| Cortex-M4/M7且启用相应DSP目标特征 | Arm DSP | 实际FPU/ABI仍需编译器与芯片匹配 |
| Cortex-A7/A9/A35/A53的合适NEON编译目标 | NEON | CPU名本身不等于启用NEON或完成实板认证 |
| 支持AVX2的桌面目标 | AVX2 | 需要宿主CPU/OS支持；不能在未知CPU上强制执行 |

```sh
cmake -S ai_baseon_c -B build/auto -DNN_BACKEND=auto
cmake -S ai_baseon_c -B build/m4 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/cortex-m4.cmake
```

交叉编译需要工具链可用，并设置实际CPU/FPU/ABI；各toolchain文件提供默认值。设备端不必有
MMU。DMA/cache/DTCM放置、时钟与链接地址由板级工程负责，库不会自动检测外设或移动链接段。

自动分派由编译目标特征决定。需要用标量 C 对拍时，可显式选择 `portable`。在 Arm DSP 后端，满足形状条件的一维卷积会把相邻窗口中的数据暂存在任务栈上，各输出通道复用这份数据。`NN_M4_PATCH_MAX` 控制可进入此路径的最大核元素数。减小它可以降低临时窗口的栈预算，超出上限的卷积走通用路径。权重复制和预展开另占模型工作区，由导出选项控制。

Armv7E-M 的 DSP 构建使用 GCC 8 及以上版本、启用速度优化且目标允许非对齐字访问时，小卷积的双通道点积采用四倍循环展开，循环网络的四行整数点积采用两倍展开。使用 `-Os`、严格对齐或其他编译器时，源码保留普通循环。FP32 LSTM 在一次序列前向中复用同一份状态结构体。这些选择均由运行库处理，调用者使用导出的 `model.h` 即可。F407 可按上方无 DSP 配置选择标量实现。M4/M7 的硬浮点配置还可用 `NN_USE_ARM_HW_RNE=0` 关闭硬件舍入。[F446 循环展开与边界实测](benchmark_report.md#f446-retained-features) · [硬件舍入对照](benchmark_report.md#studio-ops)

本项目F446有实际整网测量；其他ARM目标的交叉编译/指令语义覆盖不等于对应设备的吞吐、功耗
或长期可靠性验证。不要将架构理论向量宽度直接当成端到端加速倍数。

可从仓库根运行 `python ai_baseon_c/tools/test_platform_matrix.py` 检查本机可用编译器及后端。每次运行的报告会区分实际执行、仅编译及因工具缺失跳过的目标。[开发工具的输出目录](project_layout.md#tool-outputs) · [QEMU 验证流程](#qemu-validation)

<a id="validation"></a>
## 8. 验证与问题定位

安装开发依赖后，从仓库根执行：

```sh
python ai_baseon_c/tools/check_repository.py --build-system cmake
python ai_baseon_c/tools/check_repository.py --build-system make --require-gui
```

可通过`--compiler`、`--cmake`、`--make`指定工具。CMake检查默认使用Ninja，需要Ninja位于PATH；
也可用`--generator "Unix Makefiles"`（Linux）或`--generator "MinGW Makefiles"`（对应Windows工具链）
指定实际可用的生成器，或直接选择`--build-system make`。
检查为每次运行分配独立临时目录，构建 C 测试，生成一个 RGB 算子图及 CNN、RNN、LSTM 三个时序检查点，逐一导出并编译运行独立 C 示例，再执行可移植 Python 测试。本次生成的合成准确率报告随临时目录清理。需要保留验收记录时，可传入 `--output <新的JSON路径>`。真实录音和板测使用报告中列出的独立流程。

开发检查需要可导入 Tk 模块。`--require-gui` 还会打开实际窗口并运行 GUI 控制器回归，Linux CI 使用 Xvfb 提供显示环境。公开检查使用合成输入，报告单列测试数、错误、跳过项，以及需要其他资源的用例。其中两项实测依赖私有语音或检查点，另两项须另备 Arm 工具链或指令模拟器。真实识别率和板上耗时以对应实板记录为准。

需要独立验收自己的转换环境时，可在仓库根目录运行下列脚本。视觉用例还需要与 PyTorch 匹配的 torchvision、Pillow、Matplotlib 和 scikit-learn。数字数据与示例照片随相应 Python 包提供。视觉脚本使用固定哈希的 torchvision 官方预训练权重，优先复用 `--weight-dir` 或 Torch Hub 缓存。首次缺少权重时可显式加 `--download`。输出路径请选择新文件。

```sh
python ai_baseon_c/tests/verify_vision_compatibility.py --weight-dir build/weights --download --output build/vision.json
python ai_baseon_c/tests/verify_sequence_compatibility.py --save-replay build/sequence_replay --output build/sequence.json
python ai_baseon_c/tests/verify_operator_boundaries.py --output build/operator-boundaries.json
```

第一项比较真实预训练模型与生成的 C，第二项训练并测试 RNN、LSTM 和时序回归模型，第三项覆盖非正常输入、边界形状及不同编译优化级别。完整样本、误差和失败条件见[兼容性实验](benchmark_report.md#compatibility-matrix)。

部署新模型时再分层检查：

1. 验证图、维度、权重、布局及输入scale，确认与训练前端相同。
2. 在主机比较PyTorch与FP32 C，再比较INT8与独立整数/状态参考；检查边界和重复调用。
3. 固定模型与政策，在目标设备比较对应主机C输出并测完整forward。
4. 记录编译器、时钟、cache、计时边界、P95、workspace、实际栈和固件Flash。
5. 按任务验收效果。分类可记录准确率、逐类召回和宏召回；回归可记录 MAE、RMSE 和最大绝对误差。注明独立测试样本的数量与来源，图像可按场景或采集设备分组，语音可按录音分组。

出现误差时先定位第一层/第一时间步的分歧，区分浮点归约/非线性、量化参数与状态传播。
不为让测试通过而单独放宽容差或静默替换参考。没有标签时，只能报告数值差异和预测一致性。

<a id="f446-edge-suite"></a>

### 在 NUCLEO-F446RE 上验证转换边界

模型测试夹具通过转换器导出小型 CNN、RNN 和 LSTM，在同一份裸机 ELF 中执行。主机需安装本手册所列的 PyTorch、NumPy、原生 GCC，以及带 newlib 的 Cortex-M GCC。在仓库根目录运行下列命令，把编译器路径改为本机实际位置。构建、结果、检查点使用三个独立目录。前两者使用新的空目录，检查点可供下一组对照复用。

```sh
python ai_baseon_c/tests/f446/check_models.py build --gcc "<arm-none-eabi-gcc 路径>" --work build/f446-work --out build/f446-results --checkpoints build/f446-inputs
```

默认使用 F446 的 16 MHz 复位时钟。复测生产时钟可加 `--clock-project "<f446_rtos 工程目录>"`，用新的构建及结果目录。先保存板上现用固件，再用 CubeProgrammer 烧写并校验结果目录中的 `models.elf`。复位运行后，通过 SWD 热连接从 `0x20000000` 读回 16 KiB SRAM，保存为 `mail.bin`。此步骤用热连接读取运行结果，读取前再次复位会重新开始测试。

```sh
python ai_baseon_c/tests/f446/check_models.py audit --cases build/f446-results/models.json --capture build/mail.bin --out build/f446-audit.json
```

`audit` 会核对测试固件标记、完成状态、时钟寄存器、各模型的分数及参考值。结果包括工作区字节数和每次前向的平均 DWT 周期数。裸机模型测试完成后可写回原固件，读回核对备份。带 RTOS 的真实语音模型使用串口回放，报告单帧 P50 和 P95，两种实验各有独立的计时边界。[板上模型、数据与实测结果](benchmark_report.md#f446-retained-features)

<a id="h743-ram"></a>
### 在 STM32H743 上从 RAM 运行测试

测试程序针对 H743 Rev V 相机板，使用 25 MHz HSE、LDO 供电、480 MHz 内核和 FMC Bank 2 的 64 MiB SDRAM。板级初始化会改变时钟和 FMC 引脚，复位会中断原程序。只有硬件匹配时才能直接使用。换板请先检查 `board_init.c`、`board_build.py` 和 `ram.ld`。普通模型部署无需这些测试文件。

**准备。** 使用带 PyTorch 和 NumPy 的 Python、主机 GCC、CubeIDE 的 Arm GNU 工具链，以及与所测硬件对应的 Cube 工程。工程应包含 `Core/Src/fmc.c`、`system_stm32h7xx.c`、CMSIS 和 STM32H7 HAL，`MX_FMC_Init()` 必须完成 SDRAM 命令序列和刷新配置。将下面的变量替换为本机路径。每轮用新目录，保留导出的主机参考到验收结束。

```powershell
$test = "ai_baseon_c/tests/h743"
$gcc = "<arm-none-eabi-gcc.exe>"
$project = "<含 Core 和 Drivers 的 Cube 工程根目录>"
$oc = "<openocd.exe>"
$scripts = "<含 target/stm32h7x.cfg 的 st_scripts 目录>"
$serial = "<目标 V3MINIE 的 24 位十六进制序列号>"
$uid = "<按地址从低到高拼接 0x1FF1E800 起三个 32 位十六进制字>"
python "$test/export_cases.py" operators --out build/graphs
python "$test/build.py" --gcc $gcc --project $project --exports build/graphs --work build/h7-work --out build/h7-results
```

**运行。** 先独立确认探针序列号和芯片 UID，确认原程序可安全中断并备份 Flash。下面以第 0 组为例。构建日志每行首列是组号，对每组各执行一次 `run_ram.py`。脚本限定探针 USB PID、序列号、芯片 UID 和修订版。目标通过核对后才会复位，执行 AXI SRAM 中的测试程序，最后复位回 Flash 中的应用。不要把测试 ELF 当作上电固件烧录。传输中断或电缆脱落时需重新检查目标状态。

```powershell
$n = 0
python "$test/run_ram.py" --openocd $oc --scripts $scripts --serial $serial --uid $uid --part "build/h7-work/part_$n" --out "build/h7-results/$n" --inspect
```

**核对。** 各组完成后运行 `python "$test/audit.py" --exports build/graphs --out build/h7-results`。每组保留 `models.elf`、`models.json`、`capture.bin` 和传输日志。总表 `summary.json` 的 P50、P95 以周期为单位，除以 480 得到微秒。设备在推理前后校验 SDRAM 中的只读载荷，`--inspect` 还会把写入的数据完整读回核对 SHA‑256。

**离线复核。** 保留各模型的 `reference.npz` 和上述文件，断开开发板后也可以重复执行同一条核对命令。脚本会从原始读数重新计算结果。若与已存报告不同，脚本会报错并保留原报告。重新测量请使用新的输出目录。

**换用其他用例。**

- 将 `operators` 换为 `mobile` 可测真实子图及窄通道小网，换为 `full` 可测完整的官方 MobileNetV3‑Small。两者都需增加 `--weights "<mobilenet_v3_small-047dcff4.pth>" --image "<RGB 图片>"` 并安装 torchvision 和 Pillow。可加 `--exe "<AI4C-Model-Studio.exe>"` 直接调用打包版导出。整网构建时使用 `--repeats 7`，避免误将完整模型和小图的测试次数混用。
- 快速激活需在导出主机参考时加 `--fast-activations`，构建时加 `--define=-DNN_FAST_ACTIVATIONS=1`。对照实验可用 `--define=-DNN_GRAPH_USE_ARM_DSP=0` 关闭手写 DSP 点积。用 `--case` 选择指定图，可重复使用。
- 对前一节 F446 `build` 命令生成的 16 个边界模型，在 H743 构建时指定 `--exports build/f446-work --edge build/f446-results/models.json`。构建工具重新交叉编译每个部署包，H743 的工作和结果目录要与 F446 分开。运行与核对方式相同。[实板结果与限制](benchmark_report.md#h743-physical)

<a id="qemu-validation"></a>
### 用 Vitis QEMU 验证导出的 C 部署包

以下两条命令生成四个小图并用模拟器回放，不访问板子。默认矩阵为 M4、M7、F407 无 DSP、A7、A9、A53。第二轮使用新的构建、结果目录和输出文件，保留相同的检查点目录。第一条只选 `--case depthwise_x2 --case mobile_block` 并加上 `--depthwise-per-channel`，第二条的 `--cases` 指向第二轮的 `models.json`。模拟器用于指令兼容性和数值核对，无法据此计算真实延迟。

```sh
python ai_baseon_c/tests/f446/check_models.py build --gcc "<arm-none-eabi-gcc路径>" --work build/graph-work --out build/graph-results --checkpoints build/graph-inputs --case project_1x1 --case branch_1x1 --case depthwise_x2 --case mobile_block
python ai_baseon_c/tests/f446/check_models.py emulate --cases build/graph-results/models.json --checkpoints build/graph-inputs --vitis "<Vitis-2022.2目录>" --gcc "<arm-none-eabi-gcc路径>" --out build/graph-qemu.json
```

另有一个无 DSP Cortex-M 裸机回归，涵盖带残差的二维 CNN、两层双向 RNN 和 LSTM。

```sh
python ai_baseon_c/tests/qemu/check_operator_graph.py --vitis "<Vitis-2022.2目录>" --m-compiler "<arm-none-eabi-gcc路径>"
```

使用前述 `--save-replay` 得到的训练权重和 360 个数字样本后，可把同一份 C 交叉编译到多个 CPU，逐元素核对模拟设备与主机的输出。命令中的输入量化参数必须与训练预处理对应。将 `rnn.pth` 换为 `lstm.pth` 可测 LSTM，并为结果另取文件名。若只想先冒烟测试，可加 `--per-class 3`；省略时会逐一回放所有样本。

```sh
python ai_baseon_c/tests/qemu/replay_graph.py build/sequence_replay/rnn.pth build/sequence_replay/digits.npz --input-scale 0.125 --zero-point 8 --vitis "<Vitis-2022.2目录>" --m-compiler "<arm-none-eabi-gcc路径>" --output build/qemu/rnn.json
```

默认构建使用平台的 `tanhf`。同一输入在两套数学库上可能只差一个可表示浮点数，下一步动态量化却可能将它们舍入为不同整数。上述 360 张样本中有一张会使默认 RNN 的逐分数验收返回失败，并在 JSON 中列出所在行。需要跨平台复现该 RNN 时，用新的输出路径再加 `--portable-rnn-tanh`。实际部署时在编译主机和设备的 `model.c` 时均加 `-DAI_MODEL_PORTABLE_RNN_TANH=1 -fno-fast-math -ffp-contract=off`，使用 IEEE binary32 最近偶数舍入。这个开关控制普通 tanh RNN 的隐藏状态更新，在选择精度模式时仍应复核模型的分类或回归结果。实测见[报告 §20](benchmark_report.md#compatibility-matrix)。

可在装有 Vitis 2022.2 的电脑上运行以下检查。主机需要本手册中的 Python、PyTorch、NumPy 和本机 GCC。Arm 应用处理器与 MicroBlaze 使用 Vitis 内的交叉编译器。Cortex-M 建议指定 STM32CubeIDE 附带、支持 Thumb 和所需浮点 ABI 的 `arm-none-eabi-gcc`。下面的尖括号内容替换为本机路径，输出 JSON 使用新的文件名。

```sh
python ai_baseon_c/tests/qemu/run_matrix.py --vitis "<Vitis-2022.2目录>" --m-compiler "<STM32工具链中的arm-none-eabi-gcc>" --output build/qemu/matrix.json
```

只验证 Zynq-7000 和 Zynq UltraScale+ 时，在命令末尾加 `--targets zynq-a9 zynqmp-a53`。只验证无 DSP 导出包时用 `--targets f407-no-dsp`。需要指定主机 GCC 时加 `--host-cc "<本机gcc的路径>"`。用 `--help` 查看其余机型。脚本调用转换 CLI 生成合成 checkpoint 的部署包，按清单编译每个模型，启动虚拟机，读取每帧的原始分数并核对。JSON 保存模型和固件哈希、编译设置、原始输出及差异，临时构建目录在运行结束后清理。

若 Cortex-M 固件能链接却在第一次浮点运算处进入 HardFault，先检查链接进来的 `libgcc`、`libm` 和 `libc`。同一工具链可能给不同指令集提供多套预编译库。即使应用用 `-mthumb` 编译，这些库仍必须与目标处理器兼容。本次遇到的案例和机型覆盖范围见[基准报告第 14 节](benchmark_report.md#vitis-qemu)。

提交问题时附模型schema、输入shape、工具版本、最小合成反例和错误信息；不要上传秘密、
未经授权的真实录音或本机凭据。公开实验的可复算聚合结果见[基准报告](benchmark_report.md)。
