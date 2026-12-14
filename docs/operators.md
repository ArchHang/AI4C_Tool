# PyTorch 算子速查

[返回使用手册](guide.md) · [卷积与全连接](#layers) · [池化](#pooling) · [激活](#activations) · [分支与广播](#branches) · [形状与索引](#shapes) · [循环网络](#recurrent) · [不支持的写法](#unsupported)

本页适用于 `save_graph_checkpoint` 和“从训练权重准备计算图”生成的 `torch_graph_v1`。查找时可以直接搜索 `Conv2d`、`F.silu` 或 `x.permute`。下文用 `nn` 表示 `torch.nn`，`F` 表示 `torch.nn.functional`，`x` 和 `y` 表示张量。表中省略了构造参数和部分函数实参，**—** 表示该列没有对应写法。

## 先检查整个模型

- **接口**　`forward(x)` 接收一个 FP32 张量，返回一个 FP32 张量。批量固定为 1，输入形状在导出时确定。每个张量有 1～4 个维度，各维长度均为正数。
- **推理模式**　调用 `model.float().eval()`。权重和统计量固定，输入及结果须为有限值。模型要能深拷贝，移除前向钩子和推理时的随机操作。
- **组合方式**　可使用 `nn.Sequential` 或自定义模块，也可以重复调用同一层、将一个结果传给多个后续算子。转换器按 `torch.fx` 捕获到的运算判断兼容性。固定次数的 Python 循环会展开，依赖张量值的条件分支无法捕获。

**怎样读精度列**　下面列出的写法都能用于 FP32 图。精度列说明默认路径。导出 `int8` 或 `both` 时，图中须有至少一个标为 **INT8** 的算子。只有池化和 ReLU 的模型请选 `fp32`。

**激活步长**　默认按输入动态计算。对于不含 RNN / LSTM 的图，可用[训练样本静态校准](guide.md#static-calibration)固定 Conv1d、Conv2d、Linear、Abs 和 SiLU 的输入步长。该选项不改变下表的算子精度，节点间仍可传递 FP32 张量。

**INT16 包**　`nn.Conv1d`、`nn.Conv2d`、`nn.Linear` 及各自的函数写法采用 INT16 点积。`nn.RNN`、`nn.LSTM` 的输入投影和隐藏状态投影也支持 INT16。累加器为 INT64，其余计算保留 FP32，包括 Abs、SiLU 和循环状态。图中须至少保留一个量化投影。输入形状和算子参数限制与下表相同。[查看精度选择和动态定标](guide.md#int16)。

**INT8 启用 [Q28 定点重定标](guide.md#q28) 后的变化**　按连接关系自动选择可用片段。默认列为 FP32 的操作也可能并入整数路径。请在导出清单的 `q28.paths` 和 `q28.lookup_entries` 中核对。静态模式下，`q28.fused_max_pools` 还会列出由卷积直接计算的最大池化节点。

| 可选模式 | 能并入整数路径的 PyTorch 操作 |
|---|---|
| 动态、静态 | `Conv1d`、`Conv2d`、`Linear`、紧邻卷积的 `BatchNorm1d/2d`、`ReLU`、指定窗口的 `MaxPool1d/2d` 和保持顺序的视图 |
| 动态定点计算 | `ReLU6`、`Hardsigmoid`、`abs`、`SiLU`、`Hardswish`。后两者使用激活前的有符号步长，逐点在整数域计算门控 |
| 静态定点计算 | `ReLU6`、`Hardsigmoid`、非重叠 `AvgPool1d/2d`、输出空间为 1 的 `AdaptiveAvgPool1d/2d`、等形状或逐通道广播的张量加乘 |
| 静态查表 | 紧接投影的 `SiLU`、`GELU`、`Sigmoid`、`Tanh`、`Hardswish`、`Softplus`、`LeakyReLU`、`abs`。也支持下文列出的等价函数写法 |

<a id="layers"></a>
## 卷积、全连接和归一化

| 模块 | 函数 | INT8 包中 | 参数与形状 |
|---|---|---|---|
| `nn.Conv1d` | `F.conv1d`、`torch.conv1d` | **INT8** 点积 | `[1,C,L]`，权重 `[O,C/groups,K]` |
| `nn.Conv2d` | `F.conv2d`、`torch.conv2d` | **INT8** 点积 | `[1,C,H,W]`，权重 `[O,C/groups,Kh,Kw]` |
| `nn.Linear` | `F.linear` | **INT8** 点积 | 最后一维等于 `in_features`，前面的维度保持不变 |
| `nn.BatchNorm1d` | — | FP32 | 输入为二维或三维，通道在轴 1 |
| `nn.BatchNorm2d` | — | FP32 | 输入为四维，通道在轴 1 |
| `nn.Identity` | — | 原样传递 | 不改变布局或数值 |
| `nn.Dropout` | `F.dropout` | 原样传递 | 函数必须用 `training=False` 或评估态的 `self.training` |
| `nn.Dropout1d` | `F.dropout1d` | 原样传递 | 同上 |
| `nn.Dropout2d` | `F.dropout2d` | 原样传递 | 同上 |

- **权重**　卷积和全连接的权重、可选偏置必须是固定张量。允许 `bias=False`，函数式写法可传 `bias=None`。
- **卷积**　支持 `stride`、`dilation`、`groups` 和各轴对称的零填充。`groups` 必须整除输入和输出通道数。`padding="valid"` 等价于零个填充元素。`padding="same"` 要求步长为 1 且每轴的 `(kernel_size - 1) * dilation` 为偶数。例如核宽 3、膨胀率 1 可用，核宽 2、膨胀率 1 会要求两侧不同的填充量。
- **深度卷积**　`groups=C` 且 `C>1`，允许 `O` 是 `C` 的正整数倍。可选[输入逐通道定标或保留 FP32](guide.md#depthwise-quantization)。逐点卷积使用核宽 1 或 `1×1` 的普通卷积。
- **BatchNorm**　必须保留 `running_mean` 和 `running_var`，`track_running_stats=True`。可用 `affine=False`。支持上述模块，直接调用 `F.batch_norm` 不在转换范围内。

<a id="pooling"></a>
## 池化

| 模块 | 函数 | INT8 包中 | 可用参数与限制 |
|---|---|---|---|
| `nn.MaxPool1d` | `F.max_pool1d` | FP32 | `dilation`、`ceil_mode`，要求 `return_indices=False` |
| `nn.MaxPool2d` | `F.max_pool2d` | FP32 | 同上，每个窗口至少命中一个有效输入 |
| `nn.AvgPool1d` | `F.avg_pool1d`、`torch.avg_pool1d` | FP32 | `ceil_mode`、`count_include_pad` |
| `nn.AvgPool2d` | `F.avg_pool2d` | FP32 | 同上，还可设非零整数 `divisor_override` |
| `nn.AdaptiveAvgPool1d` | `F.adaptive_avg_pool1d`、`torch.adaptive_avg_pool1d` | FP32 | 指定输出长度，`1` 表示全局平均 |
| `nn.AdaptiveAvgPool2d` | `F.adaptive_avg_pool2d` | FP32 | 例如 `(1,1)`、`(None,4)`，`None` 保持该轴尺寸 |

一维和二维池化分别使用 `[1,C,L]`、`[1,C,H,W]`。固定窗口支持 `kernel_size`、`stride` 和 `padding`。省略步长时使用窗口大小，每侧填充不超过该轴核尺寸的一半。自适应平均池化直接指定输出尺寸。

**同名函数可能产生不同的跟踪节点。** 最大池化请用上表中的 `F.max_pool1d` 或 `F.max_pool2d`。直接调用 `torch.max_pool1d`、`torch.max_pool2d` 不在支持范围内。

<a id="activations"></a>
## 激活与绝对值

| 模块 | 函数或张量方法 | INT8 包中 | 要点 |
|---|---|---|---|
| `nn.ReLU` | `F.relu`、`torch.relu`、`x.relu()` | FP32 | 负值置零 |
| `nn.ReLU6` | `F.relu6` | FP32 | 限幅到 0～6 |
| `nn.LeakyReLU` | `F.leaky_relu` | FP32 | `negative_slope` 为固定有限数 |
| `nn.Sigmoid` | `torch.sigmoid`、`F.sigmoid`、`x.sigmoid()` | FP32 | 逐元素门控 |
| `nn.Tanh` | `torch.tanh`、`F.tanh`、`x.tanh()` | FP32 | 双曲正切 |
| `nn.Hardsigmoid` | `F.hardsigmoid` | FP32 | 分段线性门控 |
| `nn.Hardswish` | `F.hardswish` | FP32 | 输入乘以分段线性门值 |
| `nn.SiLU` | `F.silu` | **INT8** 编码 | 整数输出码按输入步长还原 |
| `nn.GELU` | `F.gelu` | FP32 | `approximate="none"` 或 `"tanh"` |
| `nn.Softplus` | `F.softplus` | FP32 | `beta` 为正，`beta` 和 `threshold` 都是有限常数 |
| — | `abs(x)`、`operator.abs`、`torch.abs`、`torch.absolute`、`x.abs()`、`x.absolute()` | **INT8** 编码 | 支持运行时张量绝对值 |

`x * torch.sigmoid(x)` 和 `F.silu(x)` 在浮点数学上等价。前者捕获为乘法与 Sigmoid 两个节点，后者能使用 SiLU 的 INT8 实现。选择写法时还要考虑量化误差。

<a id="branches"></a>
## 残差、广播和拼接

| 运算 | 支持的写法 | 条件 |
|---|---|---|
| 加法 | `x + y`、`operator.add`、`torch.add`、`x.add(y)` | `alpha=1`，支持广播 |
| 乘法 | `x * y`、`operator.mul`、`torch.mul`、`torch.multiply`、`x.mul(y)`、`x.multiply(y)` | 支持广播 |
| 拼接 | `torch.cat`、`torch.concat`、`torch.concatenate` | 非空张量列表或元组，`dim` 固定，可为负。张量秩相同，其他轴长度一致 |

加乘默认使用 FP32，拼接复制数据。加乘的另一侧可以是分支输出、有限标量或模型中保存的固定 FP32 张量。广播从末轴对齐，对应长度相同或其中一个为 1。以上操作均不接受写入调用方指定的 `out` 张量。

**例子**　`x` 为 `[1,C,H,W]` 时，`x * gate + bias` 的逐通道门值和偏置可用 `[1,C,1,1]`。单独的 `[C]` 会与宽度轴对齐，即使 `C=W` 恰好能运行，也会加到错误的方向。

<details>
<summary>已有模型使用原地操作时，哪些可以保留？</summary>

- `nn.ReLU`、`nn.ReLU6`、`nn.LeakyReLU`、`nn.SiLU`、`nn.Hardsigmoid`、`nn.Hardswish` 及其 `F.*` 形式可设 `inplace=True`。
- 还可识别 `x.relu_()`、`torch.abs_`、`x.abs_()`、`x.absolute_()`、`x.add_`、`x.mul_`、`x.multiply_`、`+=` 和 `*=`。
- 目标须为新生成且只有这一处使用的中间张量。模型输入、共享分支、视图和索引结果均应改用非原地形式。原地广播不能扩大目标形状。建议直接返回或继续使用该操作的返回值。

</details>

<a id="shapes"></a>
## 形状、布局和索引

这些操作保持数据精度。调整轴顺序或取切片可能产生数据复制。

| 用途 | 支持的写法 | 条件 |
|---|---|---|
| 展平 | `nn.Flatten`、`torch.flatten`、`x.flatten()` | `start_dim` 到 `end_dim` 为连续轴。保留批次可用 `x.flatten(1)` |
| 重排形状 | `torch.reshape`、`x.reshape(...)`、`x.view(...)` | 元素数不变，最多一个 `-1`。`view` 只接受形状，需满足原张量布局要求 |
| 删除单例轴 | `torch.squeeze`、`x.squeeze(...)` | 可省略轴或指定不重复的轴。至少保留一维 |
| 增加单例轴 | `torch.unsqueeze`、`x.unsqueeze(dim)` | 结果最多四维 |
| 交换两轴 | `torch.transpose`、`x.transpose(i,j)` | 例如 `[1,C,T]` 到 `[1,T,C]` 使用 `x.transpose(1,2)` |
| 重排所有轴 | `torch.permute`、`x.permute(...)` | 每个轴恰好出现一次，支持负轴 |
| 连续布局 | `x.contiguous()` | 默认 `torch.contiguous_format` |
| 读取静态尺寸 | `x.size()`、`x.size(dim)`、`x.shape`、`x.shape[i]` | 可用于固定形状，例如 `x.reshape(x.size(0), -1)` |
| 取张量片段 | `x[:, -1, :]`、`x[..., ::2]` | 固定整数、正步长切片和至多一个省略号。结果不能是标量或空张量 |

用 `x.unsqueeze(dim)` 插入新轴。`x[:, None]`、布尔掩码和索引张量不在支持范围内。

<a id="recurrent"></a>
## 循环网络

| 模块 | 输入布局 | INT8 包中 | 条件 |
|---|---|---|---|
| `nn.RNN` | `batch_first=True` 时为 `[1,T,F]`，否则为 `[T,1,F]` | **INT8** 矩阵投影 | `nonlinearity="tanh"` 或 `"relu"` |
| `nn.LSTM` | 同上 | **INT8** 矩阵投影 | 标准四门结构，`proj_size=0` |

支持多层、双向和可选偏置。每次调用从零状态开始，不传外部初态。输入特征数 `F` 和序列长度 `T` 固定。门函数、隐藏状态和 LSTM 单元状态使用 FP32。

循环层可以在图内返回元组，模型出口须选出一个张量。下面假设 `self.encoder` 是 `batch_first=True` 的单向 LSTM，`self.head` 接收最后一层的隐藏宽度。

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
| 两个独立输入、字典输出或多个返回值 | 有固定打包规则时，封装单输入模块并通过切片还原各路输入。出口选取业务需要的张量，确认其余运算也都受支持 |
| `nn.Softmax`、`F.softmax`、`torch.softmax`、`torch.argmax` | 若仅用于最终分类，可让模型返回原始分数，在应用层完成后处理。中间层的 Softmax 不能直接删掉 |
| `x.mean(...)`、`torch.mean` | 只对全部空间轴求平均时，可用对应的自适应平均池化，核对是否还需删除单例轴 |
| `nn.LayerNorm`、`nn.GroupNorm`、`nn.InstanceNorm2d` | 当前无对应节点。归一化方式不同，不能直接替换为冻结的 BatchNorm |
| `nn.GRU`、`nn.RNNCell`、`nn.LSTMCell`、带投影或外部状态的 LSTM | 当前循环层入口只支持上表两种模块及其状态约束 |
| `nn.Conv3d`、`nn.ConvTranspose2d`、`nn.AdaptiveMaxPool2d`、`F.pad`、`F.interpolate` | 无直接转换入口。调整结构后需要重新核对模型效果 |
| `torch.where`、`torch.matmul`、`torch.stack`、运行时比较或依赖输入值的 `if` | 这些操作不能直接导出。固定的输入预处理和输出后处理可放到应用层 |

清单以实际跟踪到的调用为准。未列出的别名或自定义算子，请先在训练环境[捕获并验证](guide.md#save-graph)。
