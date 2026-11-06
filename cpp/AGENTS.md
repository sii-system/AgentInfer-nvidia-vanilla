# C++ 入口

这里负责纯 CPU 的请求流转、组批、缓存管理和实例编排。各模块单独编译，目标定义在 [CMakeLists.txt](CMakeLists.txt)。

- 跨实例分配、排队、取消：[router](router/AGENTS.md)。
- 实例内 forward / retire / sample 顺序：[executor](executor/AGENTS.md)。
- 请求进度、组批和终止：[scheduler](scheduler/AGENTS.md)。
- block、前缀和缓存组：[cache](cache/AGENTS.md)。
- 分词、增量文本和 stop string：[tokenizer](tokenizer/AGENTS.md)。
- 请求与结果字段：[common](common/AGENTS.md)；ZeroMQ：[transport](transport/AGENTS.md)。
- 暴露给 Python 的接口：[bindings](bindings/AGENTS.md)。

C++ 输出 CPU 计划和命令，不持有 Torch Tensor，也不提交 GPU 工作。GPU 提交归 Python Engine。跨模块关系看 [运行时说明](../docs/runtime.md)，派生入口见 [扩展指南](../docs/extending.md)。
