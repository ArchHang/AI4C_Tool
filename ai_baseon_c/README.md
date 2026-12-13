# AI4C C 算子库

如果已有转换器生成的 `model.c`，请先看部署包的 `README.txt` 和[整网调用方法](../docs/guide.md#c-api)。通用图已包含所需算子。以下步骤适用于直接调用底层算子，或为未附带运行库的时序模型链接静态库。

## 加到已有工程

将 `ai_baseon_c/` 放到应用的源码目录，使用 C11 和 CMake 3.21 及以上版本。在创建应用目标 `my_app` 后加入以下两行。

```cmake
add_subdirectory(ai_baseon_c)
target_link_libraries(my_app PRIVATE ai_baseon_c::ai_baseon_c)
```

手动集成时，将 `include/` 添加到头文件搜索路径，编译 `src/cnn.c`、`src/rnn.c`、`src/lstm.c` 和 `src/platform.c`，保留 `src/` 下的私有头文件和目录结构。使用 GCC 时链接数学库并保留 `-ffp-contract=off -fno-fast-math`。

## 选择接口

可直接包含 `<ai_baseon_c/nn.h>`，也可按需选择头文件。接口声明旁列出了布局、允许的重叠方式和错误码。

| 任务 | 入口 |
|---|---|
| 卷积、池化、激活和全连接 | [cnn.h](include/ai_baseon_c/cnn.h) |
| 完整序列或末状态分类 | [rnn.h](include/ai_baseon_c/rnn.h) · [lstm.h](include/ai_baseon_c/lstm.h) |
| 为循环分类器准备输入、状态与输出 | [nn_recurrent.h](include/ai_baseon_c/nn_recurrent.h)，容量按相应类型的元素数填写 |
| 查询当前后端和检查返回码 | [nn_platform.h](include/ai_baseon_c/nn_platform.h) · [nn_status.h](include/ai_baseon_c/nn_status.h) |

工作区由调用者提供。并发任务应分别持有可写的状态和输出，初始化后可共享只读权重。每次调用成功后再读取结果。

## 配置静态库

在仓库根目录单独构建通用 C 库时运行以下命令。

```sh
cmake -S ai_baseon_c -B build/library -DNN_BACKEND=portable -DCMAKE_BUILD_TYPE=Release
cmake --build build/library --config Release
```

`NN_BACKEND` 默认值为 `auto`，按目标编译选项选取实现。还可指定 `portable`、`arm_dsp`、`neon` 或 `avx2`。指定扩展前应确认处理器与编译器支持。`NN_FAST_ACTIVATIONS=ON` 可启用部分激活的近似计算，使用前请核对任务精度。

[项目首页](../README.md) · [工程目录与开发](../CONTRIBUTING.md#layout) · [许可范围](../NOTICE.md)
