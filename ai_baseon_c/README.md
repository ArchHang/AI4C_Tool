# AI4C C99 算子库

[项目首页](../README.md) · [生成模型的调用方法](../docs/guide.md#c-api) · [English C API](../docs/guide.en.md#c-api)

本目录下的 `include/` 和 `src/` 提供可单独链接的 C99 算子。`tools/` 负责在电脑上生成部署包，`packaging/` 和 `tests/` 用于打包和验证。嵌入式工程只需引入实际链接的库或部署包。

**更新已有部署时**，先看工程编译的是独立库还是生成的 `model.c`。直接链接独立库时，更新匹配的头文件和源码并重新编译。使用转换器时，[通用 C99 内核](../docs/guide.md#portable-c99)和 [Arm 按层调度](../docs/guide.md#arm-static)随模型一起生成。请用相同的模型、输入约定和校准设置重新导出整个部署包，再重新编译。

| 当前材料 | 集成方式 |
|---|---|
| 已生成普通 C 部署包 | 先读包内的 `README.txt` 和 `manifest.json`，按[整网调用方法](../docs/guide.md#c-api)接入 |
| Arm 调度输出含 `model.o` 和 `flags.rsp` | 使用同一目录的 `model.o`、`model.h`。需要重编译时按响应文件的选项构建 `model.c`，不要重复链接。不同布局的头文件可能不兼容 |
| 直接使用底层算子或需要补齐运行库 | 按下文构建静态库，确认调用方与库的编译选项一致 |

## 加到已有工程

使用 C99 和 CMake 3.21 及以上版本。以下示例假设 `ai_baseon_c/` 与应用的 `CMakeLists.txt` 同级。在创建应用目标 `my_app` 后加入以下两行。

```cmake
add_subdirectory(ai_baseon_c)
target_link_libraries(my_app PRIVATE ai_baseon_c::ai_baseon_c)
```

需要安装静态库或使用 Python 导出独立运行库时，请保留仓库结构。`LICENSE` 和 `NOTICE.md` 与 `ai_baseon_c/` 同级。如果应用有自己的许可文件，可将完整仓库放到 `third_party/ai4c/` 下，改用 `add_subdirectory(third_party/ai4c/ai_baseon_c)`，链接目标保持不变。

手动集成时，把 `include/` 加入头文件搜索路径，保留 `src/` 下的私有头文件和目录结构。`src/kernels/` 的点积与行窗口头文件由实现文件包含，无需逐个加入编译目标。编译 `src/platform.c` 和实际调用的组件。只使用 RNN 时加 `src/rnn.c`，只使用 LSTM 时加 `src/lstm.c`。两者均可独立完成隐藏状态量化、序列更新和分类。直接调用 `cnn.h` 的公开函数时加 `src/cnn.c`。使用 GCC 时链接数学库并保留 `-ffp-contract=off -fno-fast-math`。

在 [Keil 工程](../docs/guide.md#keil-c99)中，Arm Compiler 5 选择 `--c99`，Arm Compiler 6 选择 `-std=c99`。如需先验证通用内核，可在全工程定义 `NN_FORCE_PORTABLE=1` 并移除强制启用的其他后端。所有编译单元使用一致的结构体对齐、浮点 ABI 和内核设置。

使用随包运行库时，按 `manifest.json` 的 `bundled_runtime.sources` 列表编译 `runtime/` 下的文件，避免再链接同一套静态库。通用算子图的该列表为空，直接编译 `model.c`。

## 选择接口

可直接包含 `<ai_baseon_c/nn.h>`，也可按需选择头文件。头文件按用途列出接口，并在类型定义中标明张量布局、缓冲区单位和有效范围。各函数的输入输出、原地操作限制和返回值见对应实现上方的 Doxygen 注释。

阅读源码时，可从 [CNN 算子](src/cnn.c)、[RNN](src/rnn.c) 或 [LSTM](src/lstm.c) 的公开入口开始。各实现文件与头文件使用相同的接口顺序。循环网络共用的状态缓冲、投影和容量检查集中在 [recurrent_internal.h](src/recurrent_internal.h)，整数点积从 [nn_dot.h](src/kernels/nn_dot.h) 选择目标后端。

| 任务 | 入口 |
|---|---|
| 卷积、池化、激活和全连接 | [cnn.h](include/ai_baseon_c/cnn.h) |
| 完整序列或末状态分类 | [rnn.h](include/ai_baseon_c/rnn.h) · [lstm.h](include/ai_baseon_c/lstm.h) |
| 为循环分类器准备输入、状态与输出 | [nn_recurrent.h](include/ai_baseon_c/nn_recurrent.h)，容量按相应类型的元素数填写 |
| 查询当前后端和检查返回码 | [nn_platform.h](include/ai_baseon_c/nn_platform.h) · [nn_status.h](include/ai_baseon_c/nn_status.h) |

工作区由调用者提供。并发任务应分别持有可写的状态和输出，初始化后可共享只读权重。每次调用成功后再读取结果。

需要跟进源码时，参阅[从一次推理读懂代码](../CONTRIBUTING.md#runtime-flow)。其中给出了两条调用路径、张量地址的读法，以及卷积边界、重定标和循环状态的调试入口。

## 配置静态库

在仓库根目录单独构建通用 C 库时运行以下命令。

```sh
cmake -S ai_baseon_c -B build/library -DNN_BACKEND=portable -DCMAKE_BUILD_TYPE=Release
cmake --build build/library --config Release
```

`NN_BACKEND` 默认值为 `auto`，按目标编译选项选取实现。还可指定 `portable`、`arm_dsp`、`neon`、`avx2`、`rvv` 或 `nuclei_dsp`。指定扩展前应确认处理器与编译器支持。`NN_FAST_ACTIVATIONS=ON` 可启用部分激活的近似计算，使用前请核对任务精度。

RISC-V 交叉编译时，先在工具链文件或 SDK 中指定 [`-march` 和 `-mabi`](../docs/guide.md#riscv)。Make 使用 `BACKEND=rvv` 或 `BACKEND=nuclei_dsp`，CMake 使用 `-DNN_BACKEND=rvv` 或 `-DNN_BACKEND=nuclei_dsp`。手动指定后端时，指令集不满足要求会触发编译错误。可通过 `nn_get_platform_info()` 查询编译结果。RVV 的 `integer_vector_bits` 表示编译目标保证的最小向量位宽，实际运算每次按硬件返回的有效长度推进。

## 在主机上验证

在仓库根目录使用现有的 CMake、Python 和 GCC 工具链。测试使用 [C 用例](tests/c/)和[固定参考数据](tests/fixtures/recurrent/)。若只构建静态库，可以省略此步骤。

```sh
cmake -S ai_baseon_c -B build/c-tests -DNN_BUILD_TESTS=ON -DNN_BACKEND=portable -DCMAKE_BUILD_TYPE=Release
cmake --build build/c-tests --config Release
ctest --test-dir build/c-tests -C Release --output-on-failure
```

[完整回归与可选验证](../CONTRIBUTING.md#checks) · [工程目录](../CONTRIBUTING.md#layout) · [许可范围](../NOTICE.md)

AI4C Tool © 2026 Bytecoin。单独分发运行库时，请一并保留 [LICENSE](../LICENSE) 和 [NOTICE.md](../NOTICE.md)。
通过 CMake 安装可在 `share/licenses/ai_baseon_c` 找到声明。导出包含独立运行库的部署包时，完整许可文本随 `runtime/nn_status.h` 一同交付。
