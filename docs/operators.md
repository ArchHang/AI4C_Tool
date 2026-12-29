# PyTorch 与 ONNX 算子速查

[使用手册](guide.md) · [英文速查](guide.en.md#operators) · [ONNX 节点](#onnx) · [PyTorch 整图条件](#pytorch)

**怎么查**　先选 [PyTorch](#pytorch) 或 [ONNX](#onnx)，再核对调用方式、参数、输入布局和输出形状。下表说明哪些操作能导出。要确认执行精度，请查[整数传递条件](guide.md#q28)和实际部署包的 `manifest.json`。是否能用 [Arm 优化内核](guide.md#arm-schedule)还取决于形状、目标指令集和编译选项。

[卷积与全连接](#layers) · [填充](#padding) · [池化](#pooling) · [统计](#reduce) · [上采样](#resize) · [激活与概率](#activations) · [分支与广播](#branches) · [形状与索引](#shapes) · [循环网络](#recurrent) · [不支持的写法](#unsupported)

<a id="onnx"></a>
## ONNX 直接导入范围

使用 **文件 → 打开模型** 选择 `.onnx`。源码环境另装 `python -m pip install -r ai_baseon_c/requirements-onnx.txt`。离线使用时预先备好相应 wheel。桌面候选版自带解析器。也可先运行 `python ai_baseon_c/tools/convert_model.py model.onnx --plan --precision fp32`。模型会在电脑上转为同一个计算图，设备端不链接 ONNX 或 ONNX Runtime。

只读取单文件，标准域 opset 13–21，1–4096 个节点，单输入单输出，FP32，固定形状，张量 1–4 维，首维批量为 1。文件和展开后的参数分别限制为 64 MiB。除形状和轴使用的 INT64 常量外，参数采用 FP32。外置权重、自定义域、控制流、动态形状、训练图、ONNX 循环节点和预量化图不在本入口范围内。

| ONNX 节点 | 检查要点 |
|---|---|
| `Conv`、`BatchNormalization` | 一维或二维卷积，通道在空间轴之前，权重固定，支持兼容的分组与深度卷积。归一化使用推理统计量 |
| `MaxPool`、`AveragePool`、`GlobalAveragePool`、`GlobalMaxPool` | 一维或二维，显式对称填充或无填充。最大池化仅取数值，平均池化不支持扩张 |
| `Gemm`、`MatMul` | 右侧为固定二维矩阵。Gemm 要求 `transA=0`，支持 `transB`、`alpha`、`beta` 和标量或逐输出偏置 |
| `Relu`、`LeakyRelu`、`Tanh`、`Sigmoid`、`HardSwish`、`Gelu`、`Abs`、`Neg`、`Clip` | 参数常量，按节点所在的 opset 校验。Clip 至少提供一个固定边界 |
| `HardSigmoid`、`Softplus` | 前者按 ONNX 的 `alpha` 和 `beta` 进行缩放、平移和限幅，默认值为 0.2 和 0.5。后者使用固定的标准参数 |
| `Elu`、`Softsign`、`Mish` | Elu 使用常量 `alpha`，默认 1。Mish 要求 opset 18 及以上。按输入形状逐元素计算 |
| `Squeeze`、`Unsqueeze` | 固定 INT64 轴向量，允许负轴，禁止重复。Squeeze 可省略轴，只能删除长度为 1 的轴 |
| `DepthToSpace`、`SpaceToDepth` | 四维 NCHW，正整数块边长。前者允许 DCR、CRD，通道数须能被块面积整除。后者两个空间轴均须能被块边长整除 |
| `Dropout` | 仅推理默认模式，可带常量比例，不接受训练标志和掩码输出 |
| `Softmax`、`LogSoftmax` | 按给定轴归一化，默认末轴 |
| `Add`、`Sub`、`Mul`、`Concat` | 两个张量或兼容的标量、常量广播。Concat 只拼接运行时张量 |
| `ReduceMean`、`ReduceSum`、`ReduceMax`、`ReduceMin` | 固定轴，输出至少保留一维 |
| `Identity`、`Constant`、`Flatten`、`Reshape`、`Transpose` | Constant 限张量形式。Reshape 要求固定的 INT64 形状，`allowzero=0` |

同名算子存在版本和参数差异。导入会进一步核对每个节点的参数与输出形状。请用原框架或 ONNX Runtime 生成 `reference` 验证原模型语义。参考 [Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html)、[AveragePool](https://onnx.ai/onnx/operators/onnx__AveragePool.html)、[Softmax](https://onnx.ai/onnx/operators/onnx__Softmax.html) 和 [外置权重定义](https://onnx.ai/onnx/repo-docs/ExternalData.html)。

<a id="pytorch"></a>
## 先检查整个 PyTorch 模型

本页适用于 `save_graph_checkpoint` 和“从训练权重准备计算图”生成的 `torch_graph_v1`。查找时可以直接搜索 `Conv2d`、`F.silu` 或 `x.permute`。下文用 `nn` 表示 `torch.nn`，`F` 表示 `torch.nn.functional`，`x` 和 `y` 表示张量。表中省略了构造参数和部分函数实参，**—** 表示该列没有对应写法。

- **接口**　`save_graph_checkpoint` 捕获单个 FP32 张量输入和输出。[命名端口接口](guide.md#named-ports)支持固定关键字输入、字典输出，打包成两个连续数组。批量固定为 1，形状在导出时确定。每个张量有 1～4 个维度，各维长度均为正数。
- **推理模式**　调用 `model.float().eval()`。权重和统计量固定，输入及结果须为有限值。模型要能深拷贝，移除前向钩子和推理时的随机操作。
- **组合方式**　可使用 `nn.Sequential` 或自定义模块，也可以重复调用同一层、将一个结果传给多个后续算子。转换器按 `torch.fx` 捕获到的运算判断兼容性。固定次数的 Python 循环会展开，依赖张量值的条件分支无法捕获。

**怎样读精度列**　下面列出的写法都能用于 FP32 图。精度列说明算子独立执行时的路径。导出 `int8` 或 `both` 时，图中须有至少一个标为 **INT8** 的算子。只有池化和 ReLU 的模型请选 `fp32`。

**激活步长**　默认按输入动态计算。对于不含循环层的图，可用[训练样本静态校准](guide.md#static-calibration)固定 Conv1d、Conv2d、Linear、Abs 和 SiLU 的输入步长。该选项不改变下表的算子精度，节点间仍可传递 FP32 张量。

**INT16 包**　`nn.Conv1d`、`nn.Conv2d`、`nn.Linear` 及各自的函数写法采用 INT16 点积。`nn.RNN`、`nn.GRU`、`nn.LSTM` 的输入投影和隐藏状态投影也支持 INT16。累加器为 INT64，Abs、SiLU 和循环状态保留 FP32。循环门函数可选定点插值。图中须至少保留一个量化投影。输入形状和算子参数限制与下表相同。[查看精度选择和动态定标](guide.md#int16)。

**INT8 的层间连接**　[自动规划](guide.md#auto-plan)会根据输入形状、分支和内存预算决定哪些连接采用 [整数重定标](guide.md#q28)。表中按独立执行列为 FP32 的操作也可能并入整数路径。请在导出清单的 `q28.paths` 和 `q28.lookup_entries` 中核对。静态模式下，`q28.fused_max_pools` 还会列出由卷积直接计算的最大池化节点。

| 可选模式 | 能并入整数路径的 PyTorch 操作 |
|---|---|
| 动态、静态 | `Conv1d`、`Conv2d`、`Linear`、紧邻卷积的 `BatchNorm1d/2d`、`ReLU`、指定窗口的 `MaxPool1d/2d` 和保持顺序的视图 |
| 动态定点计算 | `ReLU6`、`Hardsigmoid`、`abs`、`SiLU`、`Hardswish`。后两者使用激活前的有符号步长，逐点在整数域计算门控 |
| 动态查表 | 紧接卷积、卷积加 BN 或全连接的 `Sigmoid`、`Tanh` 可直接输出 INT8，下一层须能使用该编码。见 [适用条件与回退规则](guide.md#dynamic-gates)和清单中的 `q28.dynamic_gates` |
| 动态自适应最大池化 | `AdaptiveMaxPool1d/2d` 可在已融合的非负激活与下一个卷积或全连接之间比较 INT8 编码。支持重叠窗口和保持顺序的视图 |
| 动态、静态均支持 | `ReLU6`、`Hardsigmoid`、符合条件的非重叠 `AvgPool1d/2d`、输出空间为 1 的 `AdaptiveAvgPool1d/2d`、等形状或逐通道广播的张量加乘 |
| 动态、静态均支持 | [最近邻及符合条件的线性、双线性插值](#resize)，沿用上游的 INT8 步长 |
| 动态、静态均支持 | [零值或复制边界的填充](#padding)、[交换或重排轴](#shapes)、[取负](#branches)。要求整个张量共用对称步长，变换链末端由兼容的卷积或全连接读取 |
| 静态查表 | 紧接投影的 `SiLU`、`GELU`、`Sigmoid`、`Tanh`、`Hardswish`、`Softplus`、`LeakyReLU`、`abs`、`Mish`、`Softsign`、`LogSigmoid`、`ELU`、`SELU`。也支持下文列出的等价函数写法 |

<a id="layers"></a>
## 卷积、全连接和归一化

| 模块 | 函数 | INT8 包中 | 参数与形状 |
|---|---|---|---|
| `nn.Conv1d` | `F.conv1d`、`torch.conv1d` | **INT8** 点积 | `[1,C,L]`，权重 `[O,C/groups,K]` |
| `nn.Conv2d` | `F.conv2d`、`torch.conv2d` | **INT8** 点积 | `[1,C,H,W]`，权重 `[O,C/groups,Kh,Kw]` |
| `nn.Linear` | `F.linear` | **INT8** 点积 | 最后一维等于 `in_features`，前面的维度保持不变 |
| `nn.BatchNorm1d` | `F.batch_norm` | FP32 | 输入为二维或三维，通道在轴 1 |
| `nn.BatchNorm2d` | `F.batch_norm` | FP32 | 输入为四维，通道在轴 1 |
| `nn.InstanceNorm1d`、`nn.InstanceNorm2d` | `F.instance_norm` | FP32 | 分别使用 NCL、NCHW，按每个样本、每个通道归一化 |
| `nn.LayerNorm` | `F.layer_norm` | FP32 | `normalized_shape` 与连续末尾若干维一致。可省略仿射参数 |
| `nn.GroupNorm` | `F.group_norm` | FP32 | 轴 1 为通道，通道数可整除为 `num_groups` 组，每组在单样本中应有多个元素 |
| `nn.Identity` | — | 原样传递 | 不改变布局或数值 |
| `nn.Dropout` | `F.dropout` | 原样传递 | 函数必须用 `training=False` 或评估态的 `self.training` |
| `nn.Dropout1d` | `F.dropout1d` | 原样传递 | 同上 |
| `nn.Dropout2d` | `F.dropout2d` | 原样传递 | 同上 |

- **权重**　卷积和全连接的权重、可选偏置必须是固定张量。允许 `bias=False`，函数式写法可传 `bias=None`。
- **卷积**　支持 `stride`、`dilation`、`groups`。组数必须整除输入和输出通道数。`padding="valid"` 表示不填充，`padding="same"` 要求步长为 1。偶数核需要不对称填充时，工具会在右侧或下侧多补一个元素。详见[边界填充](#padding)。
- **深度卷积**　`groups=C` 且 `C>1`，允许 `O` 是 `C` 的正整数倍。输入默认[逐通道量化](guide.md#depthwise-quantization)，也可显式选择逐张量量化或保留 FP32。动态整数重定标可在相邻深度卷积间直接传递各通道的步长。实际连接见 `q28.channel_links`。
- **深度可分离卷积**　例如 `nn.Conv2d(16, 16, 3, padding=1, groups=16)` 后接 `nn.Conv2d(16, 32, 1)`。前者在各输入通道内提取空间特征，后者在同一位置混合通道。一维输入可用对应的 `nn.Conv1d`。转换时保留这两个操作，允许在它们之间使用支持的激活。内核的分块条件不会限制其他合法卷积的导入。
- **BatchNorm**　推理时必须提供固定的 `running_mean` 和 `running_var`，模块使用 `track_running_stats=True`，函数使用 `training=False`。可省略缩放和偏置。
- **InstanceNorm**　默认用当前输入统计量。每个通道至少有两个空间元素，`eps` 为正。导出图中显示为每通道一组的 `groupnorm`。若使用固定运行统计量，工具预先计算逐通道的缩放与偏置，图中显示为 `batchnorm`。函数使用输入统计量时，请省略运行统计量。

LayerNorm 和 GroupNorm 用当前输入计算总体方差，`eps` 必须为有限正数。INT8 和 INT16 图也保留这两个算子的浮点计算。它们需要扫描输入并计算平方根，不能折叠成使用固定统计量的 BatchNorm。

<a id="padding"></a>
## 边界填充

| 模块 | 函数 | 限制 |
|---|---|---|
| `nn.ZeroPad1d`、`nn.ZeroPad2d` | `F.pad` 默认模式 | 补零 |
| `nn.ConstantPad1d`、`nn.ConstantPad2d` | `F.pad(x, pad, "constant", value)` | 填充值为有限常数 |
| `nn.ReflectionPad1d`、`nn.ReflectionPad2d` | `F.pad(x, pad, "reflect")` | 镜像，不重复端点。每侧填充量必须小于该轴长度 |
| `nn.ReplicationPad1d`、`nn.ReplicationPad2d` | `F.pad(x, pad, "replicate")` | 重复端点 |
| `nn.CircularPad1d`、`nn.CircularPad2d` | `F.pad(x, pad, "circular")` | 从另一端取值。每侧填充量不能超过该轴长度 |

`pad` 按末轴优先给出固定非负整数，一维为 `(左, 右)`，二维为 `(左, 右, 上, 下)`。例如 `F.pad(x, (2, 1, 0, 3))` 在宽度轴左补 2、右补 1，在高度轴下补 3。非常量模式要求被填充的轴之前还有一到两个维度。裁剪可用[切片](#shapes)。

`nn.Conv1d` 和 `nn.Conv2d` 支持 `padding_mode="zeros"`、`"reflect"`、`"replicate"`、`"circular"`。卷积自带的对称零填充直接在内核处理。独立填充层仍需存放扩展后的张量。用零填充、反射、边缘复制或循环复制时，可在兼容的 INT8 连接中直接复制字节。非零常量、直接填充模型输入或结果需要浮点的分支使用 FP32。可在 `q28.scale_preserving_nodes` 中核对具体节点。

<a id="pooling"></a>
## 池化

| 模块 | 函数 | INT8 包中 | 可用参数与限制 |
|---|---|---|---|
| `nn.MaxPool1d` | `F.max_pool1d`、`torch.max_pool1d` | FP32 | 支持 `dilation`、`ceil_mode`，只保留数值 |
| `nn.MaxPool2d` | `F.max_pool2d`、`torch.max_pool2d` | FP32 | 同上，每个窗口至少命中一个有效输入 |
| `nn.AvgPool1d` | `F.avg_pool1d`、`torch.avg_pool1d` | FP32 | `ceil_mode`、`count_include_pad` |
| `nn.AvgPool2d` | `F.avg_pool2d` | FP32 | 同上，还可设非零整数 `divisor_override` |
| `nn.AdaptiveMaxPool1d` | `F.adaptive_max_pool1d` | FP32 | 指定输出长度，只保留数值 |
| `nn.AdaptiveMaxPool2d` | `F.adaptive_max_pool2d` | FP32 | 两轴可分别指定，`None` 保持该轴，不能返回索引 |
| `nn.AdaptiveAvgPool1d` | `F.adaptive_avg_pool1d`、`torch.adaptive_avg_pool1d` | FP32 | 指定输出长度，`1` 表示全局平均 |
| `nn.AdaptiveAvgPool2d` | `F.adaptive_avg_pool2d` | FP32 | 例如 `(1,1)`、`(None,4)`，`None` 保持该轴尺寸 |

一维和二维池化分别使用 `[1,C,L]`、`[1,C,H,W]`。固定窗口支持 `kernel_size`、`stride` 和 `padding`。省略步长时使用窗口大小，每侧填充不超过该轴核尺寸的一半。自适应池化直接指定输出尺寸。

**训练模型开启了索引输出时**，最大池化模块和对应的 `F` 函数仍可使用 `return_indices=True`。例如 `values, _ = F.max_pool2d(x, 2, return_indices=True)`。转换器还识别 `F.max_pool1d_with_indices`、`F.max_pool2d_with_indices`、`F.adaptive_max_pool1d_with_indices` 和 `F.adaptive_max_pool2d_with_indices`。只使用返回值的第 0 项时，生成的 C 无需存储索引。若要用索引做反池化或其他计算，转换会停止。

**窗口能否合并取决于尺寸。** 每条空间轴的输入长度都恰好为输出长度的两倍时，自适应最大池化等价于核宽和步长均为 2 的普通最大池化，有机会并入采用整数重定标的卷积。其他尺寸按实际窗口计算。非负激活的全局峰值在池化后仍存在，因此动态整数重定标可以复用原步长。带负值的输入可能丢失绝对值最大的负数，此时保留浮点交接。

**只压缩高度**　用 `nn.AdaptiveMaxPool2d((3, None))` 可把 `[1,C,H,W]` 变为 `[1,C,3,W]`。每列独立取最大值，导出的 C 代码会跳过横向窗口计算。自适应平均池化由转换器检查窗口坐标的乘积，必要时会使用 64 位索引，输入输出仍按原精度存储。

<a id="reduce"></a>
## 按轴统计

| 用途 | 写法 | 结果 |
|---|---|---|
| 求平均 | `torch.mean`、`x.mean(dim)` | 所选轴的平均值 |
| 求和 | `torch.sum`、`x.sum(dim)` | 所选轴的和 |
| 取最大值 | `torch.amax`、`x.amax(dim)` | 只返回数值 |
| 取最小值 | `torch.amin`、`x.amin(dim)` | 只返回数值 |
| 最大值和索引中仅取数值 | `torch.max`、`x.max(dim)` | 单个固定轴。取 `.values`、`[0]` 或解包后只用第一项 |
| 最小值和索引中仅取数值 | `torch.min`、`x.min(dim)` | 同上。支持负轴和 `keepdim=True` |

- `mean`、`sum`、`amax`、`amin` 的 `dim` 可用固定整数或不重复的轴列表、元组，允许负轴和不相邻的轴。`keepdim=True` 保留长度为 1 的轴。对所有轴统计时须保留维度，模型不接受零维标量。指定 `dtype` 时只允许 `torch.float32`。
- `x.max(dim=1).values` 与 `x.amax(dim=1)` 复用同一条计算路径。转换器检查所有使用位置。只要另一个分支读取了索引，即使主分支只取数值，仍会停止转换。直接返回整个结果、没有指定轴的 `x.max()` 和比较两个张量的 `torch.max(x, y)` 均超出此规则。`min` 的限制相同。
- 对 `[1,C,H,W]` 使用 `x.mean((2,3))` 得到 `[1,C]`。导出图显示为全局平均池化和形状视图，符合连接条件时可在整数域计算平均值。对应的一维写法为 `x.mean(-1)`。
- 一般按轴统计采用 FP32。可直接计算 `x - x.mean(dim=-1, keepdim=True)` 对每条序列的末轴做中心化。

<a id="resize"></a>
## 上采样与尺寸调整

| 模块 | 函数和模式 | 输入 | 参数要求 |
|---|---|---|---|
| `nn.Upsample` | `F.interpolate(..., mode="nearest")` | `[1,C,L]` 或 `[1,C,H,W]` | 默认模式，省略 `align_corners` |
| `nn.Upsample` | `F.interpolate(..., mode="nearest-exact")` | 同上 | 另一种最近邻取整规则，省略 `align_corners` |
| `nn.Upsample` | `F.interpolate(..., mode="linear")` | `[1,C,L]` | `align_corners` 可选 `True` 或 `False`，默认按 `False` 处理 |
| `nn.Upsample` | `F.interpolate(..., mode="bilinear")` | `[1,C,H,W]` | 同上 |
| `nn.UpsamplingNearest2d` | 等价于 `mode="nearest"` | `[1,C,H,W]` | 使用原模块的尺寸或倍率 |
| `nn.UpsamplingBilinear2d` | 等价于 `mode="bilinear", align_corners=True` | `[1,C,H,W]` | 保持角点对齐 |

- `size` 和 `scale_factor` 二选一。可以传单值或按空间轴传元组。二维顺序为 **高、宽**。支持固定的 `size=skip.shape[-2:]`，也支持非整数倍率和 `recompute_scale_factor`。每个空间轴的输入、输出长度均须为 1～1,048,576，并受整个张量的字节上限约束。
- 保留训练时的插值参数。将非整数倍率改为目标尺寸，或交换两种最近邻模式，即使形状相同也可能改变像素。仅支持 `antialias=False`，不支持 `area`、`bicubic`、`trilinear` 和运行时变化的尺寸。
- 单独执行用 FP32 插值。采用整数重定标且上下游共用兼容的 INT8 编码时，最近邻直接复制编码。线性和双线性要求 `align_corners=False`，每轴的实际放大倍数为 1、2、4、…、512 中的二次幂，才能全程使用整数。其余已支持的插值按 FP32 执行。仅含插值的模型请选择 `fp32`。

具体用法和内存策略见[上采样与卷积部署](guide.md#resize)。

<a id="activations"></a>
## 激活、限幅与概率

| 模块 | 函数或张量方法 | INT8 包中 | 要点 |
|---|---|---|---|
| `nn.ReLU` | `F.relu`、`torch.relu`、`x.relu()` | FP32 | 负值置零 |
| `nn.Hardtanh` | `F.hardtanh` | FP32 | 由固定上下界限幅 |
| — | `torch.clamp`、`torch.clip`、`x.clamp(...)`、`x.clip(...)` | FP32 | 至少一个有限标量边界。下界 0 且无上界或上界为 6 时复用 ReLU 或 ReLU6 |
| `nn.Softmax` | `F.softmax`、`torch.softmax`、`x.softmax(dim)` | FP32 | 显式给出一个轴。形状不变，每组概率之和接近 1 |
| `nn.Softmax2d` | — | FP32 | 在 CHW 或 NCHW 的通道轴计算概率 |
| `nn.LogSoftmax` | `F.log_softmax`、`torch.log_softmax`、`x.log_softmax(dim)` | FP32 | 显式给出一个轴，返回对数概率 |
| `nn.ReLU6` | `F.relu6` | FP32 | 限幅到 0～6 |
| `nn.LeakyReLU` | `F.leaky_relu` | FP32 | `negative_slope` 为固定有限数 |
| `nn.Sigmoid` | `torch.sigmoid`、`F.sigmoid`、`x.sigmoid()` | FP32 | 逐元素门控 |
| `nn.Tanh` | `torch.tanh`、`F.tanh`、`x.tanh()` | FP32 | 双曲正切 |
| `nn.Hardsigmoid` | `F.hardsigmoid` | FP32 | 分段线性门控 |
| `nn.Hardswish` | `F.hardswish` | FP32 | 输入乘以分段线性门值 |
| `nn.SiLU` | `F.silu` | 默认 **INT8** 编码，可选[局部 INT16](guide.md#mixed-activations) | 输入和输出共用当前步长，支持条件见手册 |
| `nn.GELU` | `F.gelu` | FP32 | `approximate="none"` 或 `"tanh"` |
| `nn.Softplus` | `F.softplus` | FP32 | `beta` 为正，`beta` 和 `threshold` 都是有限常数 |
| `nn.Mish` | `F.mish` | FP32 | 输入乘以 Softplus 的双曲正切 |
| `nn.Softsign` | `F.softsign` | FP32 | 输入除以自身绝对值加一，静态对称表可只存半边 |
| `nn.LogSigmoid` | `F.logsigmoid` | FP32 | 使用负 Softplus 形式，避免先对很小的概率取对数 |
| `nn.ELU` | `F.elu` | FP32 | `alpha` 是固定有限值，默认 1 |
| `nn.SELU` | `F.selu` | FP32 | 使用 PyTorch 的固定缩放系数 |
| — | `abs(x)`、`operator.abs`、`torch.abs`、`torch.absolute`、`x.abs()`、`x.absolute()` | **INT8** 编码 | 支持运行时张量绝对值 |

**分类输出**　对于 `[1,类别数]`，用 `dim=-1`。对于 `[1,类别数,H,W]` 的逐像素分类，用 `dim=1`。导出结果已包含模型中的概率计算，不要再计算一次 Softmax。若只比较最大分数的类别，且后续没有算子需要概率，可以直接导出分类分数。LogSoftmax 先减去组内最大值，再减去指数和的对数，避免对下溢为零的概率取对数。

**连续逐元素运算**　例如 `(1.25 - (-x).clamp(-1, 1.75)).clamp(-2, 1.5)`。当中间结果只有一个使用者、可安全共用缓冲区且不需要中途统计量化步长时，转换器可以在一次遍历中完成这些运算。中途发生浮点溢出仍会报错。若其他分支也读取限幅前的值，工具会保留该值。无需手动改成原位运算。

`x * torch.sigmoid(x)` 和 `F.silu(x)` 在浮点数学上等价。前者捕获为乘法与 Sigmoid 两个节点，后者能使用 SiLU 的 INT8 实现。选择写法时还要考虑量化误差。

<a id="branches"></a>
## 残差、广播和拼接

| 运算 | 支持的写法 | 条件 |
|---|---|---|
| 加法 | `x + y`、`operator.add`、`torch.add`、`x.add(y)` | `alpha=1`，支持广播 |
| 减法 | `x - y`、`operator.sub`、`torch.sub`、`torch.subtract`、`x.sub(y)`、`x.subtract(y)` | `alpha=1`，允许广播和 `1 - x` |
| 取负 | `-x`、`operator.neg`、`torch.neg`、`torch.negative`、`x.neg()`、`x.negative()` | 逐元素取反号 |
| 堆叠 | `torch.stack` | 输入形状完全相同，沿新轴堆叠，输出最多四维。可用负轴 |
| 乘法 | `x * y`、`operator.mul`、`torch.mul`、`torch.multiply`、`x.mul(y)`、`x.multiply(y)` | 支持广播 |
| 条件选择 | `torch.where(x >= 0, a, b)` | `x`、`a`、`b` 是相同形状的运行时张量。比较右侧为固定有限数，结果用 FP32 表示。两个分支都会执行 |
| 拼接 | `torch.cat`、`torch.concat`、`torch.concatenate` | 非空张量列表或元组，`dim` 固定，可为负。张量秩相同，其他轴长度一致 |

加减乘默认使用 FP32，拼接和堆叠复制数据。加减乘的另一侧可以是分支输出、有限标量或模型中保存的固定 FP32 张量。广播从末轴对齐，对应长度相同或其中一个为 1。以上操作均不接受写入调用方指定的 `out` 张量。

**例子**　`x` 为 `[1,C,H,W]` 时，`x * gate + bias` 的逐通道门值和偏置可用 `[1,C,1,1]`。单独的 `[C]` 会与宽度轴对齐，即使 `C=W` 恰好能运行，也会加到错误的方向。

<details>
<summary>已有模型使用原地操作时，哪些可以保留？</summary>

- `nn.ReLU`、`nn.ReLU6`、`nn.Hardtanh`、`nn.LeakyReLU`、`nn.SiLU`、`nn.Hardsigmoid`、`nn.Hardswish`、`nn.ELU`、`nn.SELU`、`nn.Mish` 及其 `F.*` 形式可设 `inplace=True`。
- 还可识别 `x.relu_()`、`torch.abs_`、`x.abs_()`、`x.absolute_()`、`x.add_`、`x.sub_`、`x.subtract_`、`x.mul_`、`x.multiply_`、`+=`、`-=` 和 `*=`。
- 目标须为新生成且只有这一处使用的中间张量。模型输入、共享分支、视图和索引结果均应改用非原地形式。原地广播不能扩大目标形状。建议直接返回或继续使用该操作的返回值。

</details>

条件可直接使用 `>`、`>=`、`<`、`<=`、`==`、`!=`，或 `torch.gt`、`torch.ge`、`torch.lt`、`torch.le`、`torch.eq`、`torch.ne` 及相应的张量方法。比较结果仅可作为 `torch.where` 的条件，不支持单独返回布尔张量、选择标量或广播掩码。

<a id="shapes"></a>
## 形状、布局和索引

这些操作保持数据精度。调整轴顺序或取切片可能产生数据复制。

| 用途 | 支持的写法 | 条件 |
|---|---|---|
| 展平 | `nn.Flatten`、`torch.flatten`、`x.flatten()` | `start_dim` 到 `end_dim` 为连续轴。保留批次可用 `x.flatten(1)` |
| 重排形状 | `torch.reshape`、`x.reshape(...)`、`x.view(...)` | 元素数不变，最多一个 `-1`。`view` 只接受形状，需满足原张量布局要求 |
| 删除单例轴 | `torch.squeeze`、`x.squeeze(...)` | 可省略轴或指定不重复的轴。至少保留一维 |
| 增加单例轴 | `torch.unsqueeze`、`x.unsqueeze(dim)` | 结果最多四维 |
| 交换两轴 | `torch.transpose`、`x.transpose(i,j)`、`torch.swapaxes`、`x.swapaxes(i,j)`、`torch.swapdims`、`x.swapdims(i,j)` | 例如 `[1,C,T]` 到 `[1,T,C]` 使用 `x.transpose(1,2)` |
| 重排所有轴 | `torch.permute`、`x.permute(...)` | 每个轴恰好出现一次，支持负轴 |
| 分块 | `torch.chunk`、`x.chunk`、`torch.split`、`x.split` | 固定轴，正整数份数、块宽或正整数分段表。只导出由固定索引或解包选中的张量。chunk 可能返回更少的块 |
| 通道重排 | `nn.ChannelShuffle`、`torch.channel_shuffle` | 三或四维，分组整除通道数。支持分组视图、交换两个通道轴、连续化、恢复原形状的标准模式 |
| 像素重排 | `nn.PixelShuffle`、`nn.PixelUnshuffle`、`F.pixel_shuffle`、`F.pixel_unshuffle` | NCHW，正整数倍率。放大时通道数须能被倍率的平方整除，缩小时高和宽都须能被倍率整除 |
| 随机深度 | `torchvision.ops.stochastic_depth` | 只接受推理模式，返回原值。不会在部署端随机丢弃分支 |
| 连续布局 | `x.contiguous()` | 默认 `torch.contiguous_format` |
| 读取静态尺寸 | `x.size()`、`x.size(dim)`、`x.shape`、`x.shape[i]`、`x.shape[-2:]` | 可用于固定形状，例如 `x.reshape(x.size(0), -1)` |
| 维数和首轴长度 | `x.dim()`、`x.ndim`、`x.ndimension()`、`len(x)` | 前三者返回轴数，最后一个返回首轴长度 |
| 元素总数 | `torch.numel`、`x.numel()`、`x.nelement()` | 固定尺寸各轴长度的乘积 |
| 取张量片段 | `x[:, -1, :]`、`x[..., ::2]` | 固定整数、正步长切片和至多一个省略号。结果不能是标量或空张量 |

用 `x.unsqueeze(dim)` 插入新轴。`x[:, None]`、布尔掩码和索引张量不在支持范围内。

**按尺寸选择分支**时，转换器从输入尺寸和已支持的算子推导中间尺寸，在电脑上完成整数运算和条件判断。以下示例把四维特征图整理成序列，再沿最后一轴取峰值。对 `[1,8,3,5]` 输入，C 接口固定接收该尺寸，输出为 `[1,8]`。

```python
def forward(self, x):
    if x.ndim == 4:
        n, c, h, w = x.shape
        x = x.reshape(n, c, h * w)
    return x.max(dim=-1).values
```

更换输入形状后需重新转换。条件若依赖运行时数值，例如 `if x.mean() > 0`，即使提供了真实样例也无法据此固定分支。

<a id="recurrent"></a>
## 循环网络

| 模块 | 输入布局 | INT8 包中 | 条件 |
|---|---|---|---|
| `nn.RNN` | `batch_first=True` 时为 `[1,T,F]`，否则为 `[T,1,F]` | **INT8** 矩阵投影 | `nonlinearity="tanh"` 或 `"relu"` |
| `nn.GRU` | 同上 | **INT8** 矩阵投影 | 按 PyTorch 的重置门、更新门、候选值顺序计算。重置门作用于包含偏置的隐藏投影 |
| `nn.LSTM` | 同上 | **INT8** 矩阵投影 | 标准四门结构，`proj_size=0` |

支持多层、双向和可选偏置。原 PyTorch 图不传外部初态。常规 C 入口按固定的特征数 `F` 和序列长度 `T` 从零状态计算。可以把卷积输出调整为序列，接 RNN、GRU、LSTM 和全连接。INT8 输入投影可选[自动、单步或两步](guide.md#recurrent-projection)。两步要求图中至少有一个循环层的 `T >= 2`。固定隐藏步长只适用于整张图中所有循环层均为 tanh RNN、GRU 或标准 LSTM 的情况。

循环投影默认[逐时间步动态量化](guide.md#recurrent-projection)，可选混合精度反馈或有界状态固定步长。适用的 INT8 通用图按预算选择[整数查表或浮点门函数](guide.md#fixed-gates)。使用[自动混合精度](guide.md#matrix-sensitivity)时，权重仍为 INT8，满足条件的循环输入、反馈和全连接输入可分别采用 INT16 临时编码。单次混合点积最多读 512 个元素。

输入直接进入唯一的单向循环模块时，可用[流式入口](guide.md#streaming)跨块延续状态。只读取末步或最终状态的分类头可以接收短块。隐藏状态与 LSTM 单元状态使用 FP32。量化分支默认用浮点门函数，可在编译时选用[定点插值](guide.md#fixed-gates)。

`nn.RNN` 与 `nn.GRU` 返回 `(output, h_n)`，`nn.LSTM` 返回 `(output, (h_n, c_n))`。在模型内选择张量，不能直接把循环层返回的嵌套元组用作单个输出。下面假设 `self.encoder` 是 `batch_first=True` 的单向 LSTM，`self.head` 接收最后一层的隐藏宽度。

```python
def forward(self, x):
    sequence, (hidden, cell) = self.encoder(x)
    return self.head(sequence[:, -1, :])
```

若训练时使用双向末状态，可用 `torch.cat((hidden[-2], hidden[-1]), dim=1)`。这与取 `sequence[:, -1, :]` 的反向部分语义不同，应按训练时的定义导出。要输出完整序列可直接 `return sequence`。

<a id="unsupported"></a>
## 常见的转换失败原因

| 模型中的写法 | 处理建议 |
|---|---|
| 普通捕获接口收到多路输入、列表或元组输出 | 把返回结果整理成扁平的张量字典，用 [`save_named_graph_checkpoint`](guide.md#named-ports) 捕获。需要保留的所有分支都要能转换 |
| `torch.argmax`、读取归约或最大池化的索引 | 只有数值会保留到 C 端。如果后续推理必须用到索引，不能直接丢弃 |
| `x.mean()`、`x.sum()` 返回标量 | 明确统计轴，并设置 `keepdim=True`，检查后续广播形状 |
| `nn.RNNCell`、`nn.GRUCell`、`nn.LSTMCell`、投影 LSTM、显式传入初始状态 | 使用上表的完整循环模块并从零状态开始，连续输入可查阅流式接口约束 |
| `nn.Conv3d`、`nn.ConvTranspose2d`、负数填充 | 无直接转换入口。调整结构后需要重新核对模型效果 |
| `torch.matmul`、依赖输入值的 `if` | 不能直接导出。逐元素二选一可检查是否符合[条件选择](#branches)的限制 |

清单以实际跟踪到的调用为准。未列出的别名或自定义算子，请先在训练环境[捕获并验证](guide.md#save-graph)。
