# AI4C C 推理库

公共头文件在 `include/ai_baseon_c/`，CNN、RNN、LSTM 的实现分别在 `src/cnn.c`、`src/rnn.c`、`src/lstm.c`，平台内核在 `src/kernels/`。在 CMake 工程中链接 `ai_baseon_c` 即可取得公共头文件搜索路径；手动集成时，把 `include/` 加入搜索路径，按需编译 `src/` 下的实现。[C 接口和工作区](../docs/guide.md#c-api)

整网推理使用转换器导出的 `model.h`。自行组合算子时，可以包含 `ai_baseon_c/nn.h`，也可以只包含所需模型的头文件。RNN、LSTM 的末帧分类接口通过描述符接收输入、状态缓冲区和输出，每个容量字段都按对应类型的元素个数填写。[循环模型缓冲区定义](include/ai_baseon_c/nn_recurrent.h)

模型转换与 GUI 的上手步骤见[仓库首页](../README.md)。修改源码前可查阅[模块职责](../docs/project_layout.md)、[验证要求](../CONTRIBUTING.md)和[许可范围](../NOTICE.md)。
