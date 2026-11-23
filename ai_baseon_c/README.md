# AI4C C runtime and model tools

在已有 CMake 工程中，通过子目录引入本库，再将目标链接到应用。

```cmake
add_subdirectory(ai_baseon_c)
target_link_libraries(my_app PRIVATE ai_baseon_c::ai_baseon_c)
```

调用单个算子时可包含 `<ai_baseon_c/nn.h>`，也可以只包含所需的 `cnn.h`、`rnn.h` 或 `lstm.h`（使用相同的 `ai_baseon_c/` 前缀）。公共头文件放在 `include/`，四个编译单元在 `src/`。本目录顶层的同名 C 文件用于旧工程转发，构建时选择一种来源即可。

使用转换器生成的独立模型包时，按包内 `README.txt` 编译列出的 `runtime/` 源码。用模型 API 查询工作区大小和对齐要求，每个并发推理实例单独初始化工作区。[C 模型调用示例](../docs/guide.md#c-api)

命令行转换、GUI 和可运行示例见[仓库首页](../README.md)。修改算子或导出器前，可先查阅[目录与模块职责](../docs/project_layout.md)、[验证要求](../CONTRIBUTING.md)和[许可范围](../NOTICE.md)。
