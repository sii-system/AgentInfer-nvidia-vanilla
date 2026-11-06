# 验证入口

- cpp/test_cache.cpp：block、分组缓存、前缀、回收和在途保护。
- cpp/test_scheduler.cpp：真实 CPU 请求的组批、退休、取消与缓存复用。
- python/test_schemas.py：API 参数校验。
- integration/test_workers.py：真实 tokenizer 的 C++ 分词与增量解码，需要 TEST_TOKENIZER。
- correctness/test_sampling.py：GPU 采样数值。
- correctness/vanilla_check.py：短序列同步/异步、eager/graph（B1/B2 与跨页）、Transformers 参考和 TP 对照，单卡运行后再以 TP2 运行同一脚本。
- integration/weight_cache_smoke.py：真实权重小切片与 CUDA IPC，需要 TEST_CHECKPOINT 及两张空闲卡。

C++ 使用 ctest，Python 使用 pytest，独立权重脚本直接执行。构建与运行验证在独立远端目录，产物及临时目录放 tmp/。具体后端补充模型数值、通信和完整 API 验证，见 [扩展指南](../docs/extending.md)。
