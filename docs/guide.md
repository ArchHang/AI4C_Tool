# AI4C Tool 使用手册

本手册说明公开源码的安装、转换、量化、调用和验证。实验结果集中在
[基准报告](benchmark_report.md)，目录与本地研究资料的边界集中在
[工程管理](project_layout.md)。不需要原作者的磁盘路径、语音数据或STM32工程也可以运行
下面的合成模型示例。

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

### Python转换器和GUI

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

| schema | 计算图契约 | 主要限制 |
|---|---|---|
| `cnn_voice_v1` | 三段Conv1d→BN→ReLU→MaxPool2，再Flatten→FC1→eval Dropout→FC2 | 已知5抽头结构；FC1后没有额外ReLU；维度必须满足池化和flatten |
| `cnn_voice_gap_v1` | 同一卷积骨干，最后一次 MaxPool 后按通道求全序列均值，再接 FC1 和 FC2 | FC1 的输入宽度等于末层通道数，模型训练时须使用同样的池化 |
| `cnn_voice_rep_v1` | 训练时每段并联 5 点卷积和中心 1 点卷积，两支各自经过 BN，再相加、ReLU 和 MaxPool | 导入时按冻结的 BN 统计量折叠三个并联块，支持 Flatten 或全局均值分类头 |
| `cnn_voice_features_v1` | 三段时域卷积，逐段可选恒等残差，末段可选 ECA 通道注意力，然后接 Flatten 或全局均值分类头 | 捷径两端须通道相同、时间居中对齐。ECA 在最后一次 MaxPool 后执行，核宽可取 1、3、5、7、9 |
| `cnn_voice_rep_features_v1` | 三段卷积各自并联 5 点与 1 点卷积，各支带独立 BN，同时可启用恒等残差、ECA 和全局均值分类头 | 两个卷积分支及启用的恒等捷径在转换时合并。ECA 保留在末段池化与分类头之间。 |
| `rnn_tanh_v1` | 单层、单向tanh RNN，最终隐藏态接线性分类头 | 固定T/I/H，不能用relu RNN或堆叠/双向图替代 |
| `lstm_ifgo_v1` | 单层、单向LSTM，最终隐藏态接线性分类头 | PyTorch门序i/f/g/o；固定T/I/H；cell保留浮点 |

`.pth`可能是裸`state_dict`、含`state_dict`与metadata的checkpoint，或已知旧CNN整模型。
裸参数通常不包含完整前向语义，例如RNN的非线性类型、序列长度或额外激活函数；必须由
正确的schema声明和输入尺寸补齐。工具不会从张量名称推断任意Python控制流。

建议保存`state_dict + metadata`。CNN记录`schema`和`input_length`；循环模型记录
`schema`和`seq_length`。维度从参数形状校验，BN epsilon等非权重语义也应准确保存。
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
### 如何选择 CNN 的附加特性

PyTorch 提供 `BatchNorm1d`、`Dropout` 等现成模块，也允许在 `forward()` 里组合运算。残差是张量相加构成的连接方式。这里的 ECA 由时间均值、沿通道的一维卷积、sigmoid 和逐元素乘法组成。转换器通过模型保存的结构信息识别这两种连接，再决定哪些运算可以折叠，哪些要在每次推理时执行。

| 特性 | 它解决什么问题 | 本库如何处理 |
|---|---|---|
| BatchNorm | 训练时规范化通道分布，评估时使用冻结均值、方差和可学习的缩放、偏置 | 卷积之后的评估态 BN 已在导入时折入权重和偏置，板端省去一次读写。[PyTorch BatchNorm1d](https://docs.pytorch.org/docs/2.12/generated/torch.nn.BatchNorm1d.html) |
| Dropout | 训练时随机屏蔽一部分特征，减少对特定单元的依赖 | 原分类头已支持。标准 Dropout 在评估模式直接返回输入，板端不需要随机数。[PyTorch Dropout](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Dropout.html) |
| 恒等残差 | 让卷积学习在输入上应加的修正，并给梯度提供直接路径 | 新模板可针对每一段启用。符合下述条件时在 PC 折叠，每次推理少执行一次本应有的分支加法。[ResNet](https://arxiv.org/abs/1512.03385) |
| 通道注意力 | 让同一通道对不同输入使用不同强度的响应 | 新增 ECA，使用少量共享系数和相邻通道的统计量。常见 SE 则使用两个可学习映射建模通道关系。两种模型的权重和前向公式不同，当前导出实现覆盖 ECA。[ECA-Net](https://arxiv.org/abs/1910.03151) · [Squeeze-and-Excitation](https://arxiv.org/abs/1709.01507) |
| 多分支拼接 | 例如将不同卷积尺度的特征沿通道拼在一起，使下一层同时读取这些响应 | 现有并联卷积支持相加后折叠。通用拼接图还需描述每条支路的形状、保活缓冲和量化尺度，当前转换器未开放。 |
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

同一模型也可以同时启用训练并联分支、恒等残差和 ECA。以下配置用于 F446 实板验证。输入为 32 个 Mel 频带，每个频带有 64 个时间点。各块保持 32 个通道，所以三条捷径都可用。每块将 5 点主支、居中的 1 点支和恒等捷径相加，再运行 ReLU 和最大池化。末段的 ECA 在全局平均池化前按输入调整通道，均值向量展平后进入分类头。Dropout 在训练时启用，验证与部署时关闭。

```python
from model_converter.repconv import RepVoiceCNN
import torch

model = RepVoiceCNN(32, 64, (32, 32, 32), 32, 4, global_average=True,
                    residual_blocks=(True, True, True), eca_kernel_size=3)
# 完成训练并载入选定权重后，保存可由 GUI 或 CLI 直接识别的检查点。
torch.save(model.eval().checkpoint(), "all_features.pth")
```

在 `manifest.json` 中核对 `source_schema=cnn_voice_rep_features_v1`、`schema=cnn_voice_gap_v1`、`branch_folding`、三个 `folded_residual_blocks` 标记以及 `channel_attention`。同一检查点可以导出 FP32、动态 INT8 和静态 INT8。静态路径要提供与训练预处理一致的代表性训练帧。推理代码在导出阶段已完成权重折叠，板端直接调用生成的接口即可。[F446 同模型验证](benchmark_report.md#f446-all-features)

未知图在GUI中可以进入张量清单分析，但不能因此宣称已支持C导出。分组、深度、膨胀专用卷积、
任意二维网络、ONNX/TFLite、动态控制流和QAT模型自动导出尚不属于现有转换范围。

转换器和工作台都用 PyTorch 的 `weights_only=True`。Model Studio 默认可自动识别本项目已知的旧 `CNNVoiceClassifier` 整模型，并在核对类名后按白名单重试。使用命令行转换同一类已知旧文件时，需显式传入 `--trusted-module`；普通 `state_dict` 无需此选项。两种入口随后都检查各个模块的类型、卷积参数和图结构。

<a id="conversion"></a>
## 3. 生成示例并转换

### 合成示例

```sh
python ai_baseon_c/tools/generate_example_models.py --output-dir build/example_models
```

该命令在CPU上用固定随机种子创建`cnn.pth`、`rnn.pth`、`lstm.pth`和examples.json。
模型未经训练，不包含语音，也不评估识别准确率。已有目录会被拒绝，避免覆盖重要checkpoint。

### CLI导出

```sh
python ai_baseon_c/tools/convert_model.py build/example_models/cnn.pth --output-dir build/cnn_export --precision int8 --weight-scaling mse --bundle-runtime
python ai_baseon_c/tools/convert_model.py build/example_models/rnn.pth --output-dir build/rnn_export --precision int8 --bundle-runtime
python ai_baseon_c/tools/convert_model.py build/example_models/lstm.pth --output-dir build/lstm_export --precision both --bundle-runtime
```

| 参数 | 含义 |
|---|---|
| `--architecture auto/cnn/rnn/lstm` | 自动识别已支持metadata，或显式声明受支持语义 |
| `--input-length` | CNN输入宽度；应与训练及flatten一致 |
| `--runtime-target auto/portable/stm32f407-no-dsp` | 默认按编译目标选择后端；后两个选项导出自包含标量 C 运行库。F407 选项同时记录禁用 DSP 和硬浮点的 Arm GCC 目标参数 |
| `--seq-length` | 循环序列长度；裸state_dict通常需要补充 |
| `--precision fp32/int8/both` | 选择部署路径；both用于对拍，会同时保留两套参数和缓冲区 |
| `--input-scale`、`--input-zero-point` | 输入反量化契约，默认1/255和0 |
| `--weight-scaling maxabs/mse` | 每输出行的权重尺度选择 |
| `--cache-policy none/copy/packed` | `none` 从常量直接读取。`copy` 在初始化时把选中的完整 INT8 卷积权重原样复制到可写工作区。`packed` 保留原有的 Arm DSP 权重展开路径 |
| `--cache-budget-bytes` | 用于缓存权重的总字节数。`copy` 默认 4096。按计算顺序选择放得下的完整层，跳过超预算的层。预算 0 表示没有权重副本 |
| `--recurrent-block 1/2` | INT8 RNN/LSTM 默认逐步投影。选 2 时复用输入权重，增加暂存区。可在同一芯片上比较两种选择 |
| `--activation-policy dynamic/static` | 默认动态。静态只用于含 INT8 的受支持 CNN，需要显式传入 `--calibration-data`，`--calibration-samples` 默认 256 |
| `--calibration-method minmax/balanced` | 静态 CNN 默认按训练激活极值定标。均衡校准需要带整数标签的代表性训练特征，会重新估计量程与分类头偏置 |
| `--calibration-protected-classes 2 3` | 可选。均衡校准时，按训练样本中动态和静态分类分数的差值，为指定类别保留判定余量。索引从 0 开始，按实际模型选取 |
| `--static-head-profile` | 可选。在含 INT8 的均衡静态 CNN 导出中，装入与模型和校准条件配套的分类头 JSON。[使用方法](#static-head-profile) |
| `--bundle-runtime` | 把需要的C运行库一起导出，便于独立编译 |

CNN 每次读取一个连续存储的 `[通道][时间]` 片段，同一通道内的相邻时间点连续。PyTorch 批输入为 `[N,C,L]`。例如，全特性语音 CNN 的一个片段有 32 个频带，每个频带连续存放 64 个码值；合成示例只有 1 个通道、64 个时间点。循环模型按 `[时间][输入特征]` 排列，批输入为 `[N,T,I]`。即使元素总数相同，互换通道和时间轴也会改变预测。

### 导出文件与独立编译

| 文件 | 用途 |
|---|---|
| `model.c`、`model.h` | 固定模型参数、图入口、workspace类型与容量常量 |
| `manifest.json` | 图维度、量化、参数字节、工作区成员、来源摘要 |
| `example.c` | 最小调用例子；默认输入只验证调用链 |
| `README.txt` | 与本次精度、组件相匹配的编译命令 |
| `runtime/` | `--bundle-runtime`导出的必要算子和头文件 |

工作台将部署包写入新目录。CLI 也可刷新已有导出目录。例如从 LSTM 切换到 CNN 后，工具会根据旧清单核对文件哈希，移除上一模型独有的运行库文件。手工修改过的运行库或额外加入的运行库文件会触发冲突提示，可选择新的输出目录。多个程序需要同时使用一套部署包时，先导出到新目录，验证后再让下游切换目录。这样读取方始终使用同一次导出的参数和算子。

在对应导出目录执行 README.txt 中的命令。例如 CNN 包可用：

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-fast-math -Iruntime model.c example.c runtime/cnn.c runtime/platform.c -lm -o model_example
```

循环模型还需要相应的`runtime/rnn.c`或`runtime/lstm.c`。Windows可将输出名改为
`model_example.exe`。不要只换model.c而留下旧版本runtime；manifest与参数包共同构成部署对象。

<a id="gui"></a>
## 4. GUI操作与模型压缩

```sh
python ai_baseon_c/tools/model_studio_gui.py build/example_models/cnn.pth
```

Windows启动器依次使用`MODEL_STUDIO_PYTHON`指定的解释器、仓库根`.venv`、PATH中的Python，
不会要求某个私人Conda环境名。解释器需要具备前述依赖，启动器不自动安装包。

若电脑上有多个环境，在 PowerShell 运行 `ai_baseon_c\start_model_studio.cmd --choose-python`，
选中目标环境的 `python.exe`。选择窗口只需要初始解释器具有 Tk。启动器会先在所选环境
导入工作台并试算一个 CPU 张量，通过后再打开 GUI。已激活环境可直接运行
`python ai_baseon_c/tools/model_studio_gui.py --check-environment` 查看解释器路径、版本和 CPU 自检结果。
验证页会显示实际解释器。PyTorch 原始模型与剪枝候选都在 CPU 上比较，机器可安装 CPU 版或 CUDA 版 PyTorch。

1. 按 **Ctrl+O** 或点击“选择 .pth / .pt 文件”导入并分析模型，再核对 schema 与输入尺寸。未知图可查看张量；导出 C 需要已支持的计算图。
2. 在结构与逐层分析中查看shape、参数、MAC及逻辑图。BN running statistics是buffer，
   不计入可训练参数；MAC不包含全部非线性和量化成本。
3. 选择FP32/INT8及MaxAbs/MSE，更新存储估计。参数个数、参数字节、workspace下界和芯片
   ELF实测是不同指标。
4. 根据目标选择压缩方法；涉及数据的方法使用独立校准集，保留原始模型作为本次基线。
5. 在“验证结果”用代表性验证集比较准确率、逐类结果与预测变化。前往“量化与导出”选择目标，在“部署预览”核对模型、精度和文件清单，再导出 C 或另存候选。导出后可复制目录路径，按包内 `README.txt` 编译。
6. 修改checkpoint、前端、输入scale或压缩政策后，重新执行数值与目标设备验证。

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

### 对同一个模型比较 FPGM 和剪枝后蒸馏

1. **准备两份数据。** 从训练数据取 8～128 个代表性输入，覆盖常见类别、静音、噪声及容易混淆的情形。蒸馏只需要输入，可使用含 `inputs` 的 NPZ。另以独立录音生成含 `inputs` 和 `labels` 的验证 NPZ，供稍后比较准确率和各类召回。两份数据使用模型训练时的维度、通道顺序与前端归一化。若提供整型特征，还要填写配套的输入比例因子与零点。
2. **先取得同尺寸的对照。** 导入原模型，在压缩页选择「FPGM 冗余通道」，将「请求压缩比例 (%)」设为例如 25，点击「生成优化候选」。用独立验证文件比较原始与候选，记下正确数、逐类结果和部署参数字节，然后点击「恢复原始模型」。这样两种方法都从同一份权重出发，避免第二次操作继续剪掉已压缩的模型。
3. **在相同比例下蒸馏。** 选择「剪枝后蒸馏（需训练数据）」并选择上述校准文件，在「校准与输入预处理」里设置最多使用的帧数，点击「生成优化候选」。工作台在 CPU 上运行剪枝前的教师模型与小模型。每五个校准输入留出一个，其余输入用于拟合。最多训练 24 轮，实际轮数还受 CPU 计算预算限制。每轮根据留出输入上教师与小模型之间的差异选权重，初始剪枝权重也参与比较。
4. **先看识别，再导出。** 用步骤 2 的同一验证文件比较，既看正确率也看关心类别的漏识别。两种候选的通道数、数组字节及稠密 MAC 应相同，识别结果可能变好或变差。要保留当前候选，可在导出页点击「另存候选 .pth…」和「导出 C + 独立运行库…」。用相同输入对拍实际部署精度，再在目标板上测时。训练时的教师模型无需放入 MCU。[三个模型的 25% 和 50% 实测](benchmark_report.md#pruning-distillation)

<a id="quantization"></a>
## 5. PTQ、定点实现与量化损失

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

MaxAbs 沿用 v1 分类头文件。为 MSE 缩放创建分类头时，用 `make_static_head_profile(..., weight_scaling="mse")` 并传入拟合时的 MSE 搜索参数。生成的 v2 文件还记录最终 FC2 权重码与逐行尺度的摘要。导出程序会重新量化并核对该摘要。若将旧版 v1 文件改用 MSE，而 MSE 会改变已拟合的分类头，导出器会提示重新生成匹配的文件。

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

循环隐藏态沿用确定的零点截断规则与常量状态幅值兜底，不能随意改成CNN的规则；跨主机和MCU
的非线性契约也需要一致。微小浮点误差在长递归和离散量化边界上可能改变后续状态。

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

使用转换器导出的完整模型时，按包内 `README.txt` 编译模型与所需的运行库，再通过 `model.h` 的接口调用。下面是默认前缀的纯 INT8 模型示例。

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

**一次推理需要哪些 RAM。** CNN 的第 1、3 个卷积块写 A，第 2 个写 B，各缓冲区取写入它的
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

只编译`src/`的canonical源码，或使用导出runtime。库根的兼容转发文件不能与canonical源码
同时编译，否则会产生重复定义。选择`both`会保留两精度参数与缓冲区；正式小体积部署选择
需要的单一精度。

<a id="platforms"></a>
## 7. 平台选择与编译

### STM32F407 使用普通 Thumb-2 指令

```sh
python ai_baseon_c/tools/convert_model.py speaker.pth --output-dir build/f407_model --precision int8 --runtime-target stm32f407-no-dsp
```

把导出的 `model.c`、`model.h` 和 `runtime/` 加入自己的 F407 工程。参与编译的运行库源文件列在 `manifest.json` 的 `bundled_runtime.sources` 中。在 CubeIDE 的编译和链接设置中统一使用 `-mthumb -march=armv7-m -mtune=cortex-m4 -mfloat-abi=soft`，并使用 F407 板级工程的启动文件、链接脚本和软浮点 ABI 的数学库。检查编译日志，确认工程其他参数没有把指令集改回 ARMv7E-M 或切换到硬浮点 ABI。此配置把指令集限制在 ARMv7-M，通过软件浮点执行仍需要的小数运算。项目如需比较性能，可另建 `auto` 目标，保持同一测试集和计时区间。

用 CLI 实际导出完整模型后，可通过 `nn_get_backend()` 检查后端，期望值为 `NN_BACKEND_ID_PORTABLE`。本地验证使用 Arm GCC 14.3 和 Unicorn，在 Cortex-M4、Cortex-M3 指令模拟器上运行同一二进制并对照主机 C。[F407 标量导出验证](assets/f407-portable-verification.json)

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

自动分派依据编译目标特征宏，不是运行时检测所有芯片。可显式选择portable用于对拍。
M4小卷积输入窗口复用和可选权重展开都有shape条件及额外栈/RAM代价；M4/M7硬浮点DSP配置下
有条件使用硬件RNE。`NN_M4_PATCH_MAX=64`和`NN_USE_ARM_HW_RNE=0`可恢复保守窗口/取整选择，
但任何改动都应针对自己的模型重新检查数值、栈和速度。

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
检查为每次运行分配独立临时目录，构建 C 测试、生成三种合成 checkpoint，导出并编译运行独立 C 示例，再执行可移植 Python 测试。每次检查自己的合成准确率报告都写入该目录，退出时随目录清理。需要保留完整验收记录时，可传入 `--output <新的JSON路径>`。真实录音和板测使用报告中列出的独立流程。

开发检查需要可导入 Tk 模块。`--require-gui` 还会打开实际窗口并运行 GUI 控制器回归，Linux CI 使用 Xvfb 提供显示环境。公开检查使用合成输入，报告单列测试数、错误、跳过项，以及需要其他资源的用例。其中两项实测依赖私有语音或检查点，另两项须另备 Arm 工具链或指令模拟器。真实识别率和板上耗时以对应实板记录为准。

部署新模型时再分层检查：

1. 验证图、维度、权重、布局及输入scale，确认与训练前端相同。
2. 在主机比较PyTorch与FP32 C，再比较INT8与独立整数/状态参考；检查边界和重复调用。
3. 固定模型与政策，在目标设备比较对应主机C输出并测完整forward。
4. 记录编译器、时钟、cache、计时边界、P95、workspace、实际栈和固件Flash。
5. 对真实标签统计总体准确率、逐类召回、宏召回、误接纳/误拒绝和独立录音数量。

出现误差时先定位第一层/第一时间步的分歧，区分浮点归约/非线性、量化参数与状态传播。
不为让测试通过而单独放宽容差或静默替换参考。没有标签时，只能报告数值差异和预测一致性。

<a id="qemu-validation"></a>
### 用 Vitis QEMU 验证导出的 C 部署包

可在装有 Vitis 2022.2 的电脑上运行以下检查。主机需要本手册中的 Python、PyTorch、NumPy 和本机 GCC。Arm 应用处理器与 MicroBlaze 使用 Vitis 内的交叉编译器。Cortex-M 建议指定 STM32CubeIDE 附带、支持 Thumb 和所需浮点 ABI 的 `arm-none-eabi-gcc`。下面的尖括号内容替换为本机路径，输出 JSON 使用新的文件名。

```sh
python ai_baseon_c/tests/qemu/run_matrix.py --vitis "<Vitis-2022.2目录>" --m-compiler "<STM32工具链中的arm-none-eabi-gcc>" --output build/qemu/matrix.json
```

只验证 Zynq-7000 和 Zynq UltraScale+ 时，在命令末尾加 `--targets zynq-a9 zynqmp-a53`。只验证无 DSP 导出包时用 `--targets f407-no-dsp`。需要指定主机 GCC 时加 `--host-cc "<本机gcc的路径>"`。用 `--help` 查看其余机型。脚本调用转换 CLI 生成合成 checkpoint 的部署包，按清单编译每个模型，启动虚拟机，读取每帧的原始分数并核对。JSON 保存模型和固件哈希、编译设置、原始输出及差异，临时构建目录在运行结束后清理。

若 Cortex-M 固件能链接却在第一次浮点运算处进入 HardFault，先检查链接进来的 `libgcc`、`libm` 和 `libc`。同一工具链可能给不同指令集提供多套预编译库。即使应用用 `-mthumb` 编译，这些库仍必须与目标处理器兼容。本次遇到的案例和机型覆盖范围见[基准报告第 14 节](benchmark_report.md#vitis-qemu)。

提交问题时附模型schema、输入shape、工具版本、最小合成反例和错误信息；不要上传秘密、
未经授权的真实录音或本机凭据。公开实验的可复算聚合结果见[基准报告](benchmark_report.md)。
