# AI4C C 推理库

公共头文件在 `include/ai_baseon_c/`，CNN、RNN、LSTM 的实现分别在 `src/cnn.c`、`src/rnn.c`、`src/lstm.c`，平台内核在 `src/kernels/`。在 CMake 工程中链接 `ai_baseon_c` 即可取得公共头文件搜索路径；手动集成时，把 `include/` 加入搜索路径，按需编译 `src/` 下的实现。[C 接口和工作区](../docs/guide.md#c-api)

模型转换与 GUI 的上手步骤见[仓库首页](../README.md)。修改源码前可查阅[模块职责](../docs/project_layout.md)、[验证要求](../CONTRIBUTING.md)和[许可范围](../NOTICE.md)。
