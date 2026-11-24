# 工程文档

- [使用手册](guide.md)：安装、支持范围、量化公式、C API、CLI/GUI 和验证。
- [基准报告](benchmark_report.md)记录模型准确率、工作区、固件大小和实板耗时。第 11 节解释静态校准，第 12 节比较结构与剪枝，第 13 节核对代码整理前后的正确性和速度。[第 14 节](benchmark_report.md#vitis-qemu)记录九个 Vitis QEMU 配置的跨平台验证与 Cortex-M 运行库问题。
- [工程目录管理](project_layout.md)：源码与本地研究资料的边界、Git 和清理规范。
- [共享深度实验](benchmark_report.md#loop-depth)比较 CNN、RNN、LSTM 的识别率、权重大小、乘加数和 PC 原生 C 延迟，并验证推理时临时增加轮数的影响。
- [条件循环 CNN 实验](benchmark_report.md#conditional-loop)用 50 组训练比较共享卷积、按语音改变的门与固定轮次门，并用原生 C 测量单片段推理开销。
- [CNN 残差与通道注意力对照](benchmark_report.md#cnn-feature-comparison)比较普通 CNN 和三种可导出变体的识别效果、参数、工作区和 PC 延迟。[训练与转换示例](guide.md#cnn-features)
- [F446 全特性 CNN 实测](benchmark_report.md#f446-all-features)用同一份权重核对 FP32、动态 INT8、静态 INT8 的逐帧分数、实板延迟以及串口异常和硬件复位后的行为。
- [全特性 CNN 的目标 A 漏检与静态分类头校准](benchmark_report.md#f446-static-target-a)逐帧解释三个新增漏检，比较召回、误报、整体准确率和同板延迟。
