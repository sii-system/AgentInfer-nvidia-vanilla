# 验证入口

- cpp/test_cache.cpp：block、分组缓存、前缀、回收和在途保护。
- cpp/radix_stress.cpp：Radix Tree 与 block 分配的压力和计时检查，按需运行，不纳入默认 CTest。
- cpp/test_scheduler.cpp：真实 CPU 请求的组批、退休、取消与缓存复用。
- cpp/test_detokenizer.cpp：真实 tokenizer 的增量解码、stop 和终态检查；手动构建 test_detokenizer 后传入 tokenizer.json，追加 --bench 比较长序列解码性能。
- python/test_schemas.py：API 参数校验。
- integration/test_workers.py：真实 tokenizer 的 C++ 分词与增量解码，需要 TEST_TOKENIZER。
- correctness/test_sampling.py：GPU 采样数值。
- correctness/vanilla_check.py：短序列同步/异步、eager/graph（B1/B2 与跨页）、Transformers 参考和 TP 对照，单卡运行后再以 TP2 运行同一脚本。
- integration/host_weight_cache_smoke.py：真实权重小切片与 CUDA IPC，需要 TEST_CHECKPOINT 及两张空闲卡。
- integration/device_weight_cache_smoke.py：真实 Qwen3-0.6B 的 HBM 常驻、加载、推理以及 rank 崩溃后重载，可用 TP1 或 TP2。

C++ 使用 ctest，Python 使用 pytest，独立权重脚本直接执行。构建与运行验证在独立远端目录，产物及临时目录放 tmp/。具体后端补充模型数值、通信和完整 API 验证，见 [扩展指南](../docs/extending.md)。

缓存压力检查：

```bash
cmake --build build/native --target test_radix_stress
build/native/cpp/test_radix_stress 4096 100 256 128 4 16
```

- correctness/glm53_check.py：GLM-5.3 的真实权重校验。覆盖 FP8 块 scale 方向、kv_b_proj 的按头反量化拆分、缓存组布局、块量化线性层、MLA 吸收式注意力、DSA indexer 打分与 top-k 不变式、noaux_tc 路由与专家 FFN、完整前向编排与层间 carry；需要 GPU 与真实 checkpoint。

参数依次为页数、请求数、上下文长度、共享前缀长度、在途请求数、每页 token 数。

- correctness/glm53_mtp_service_unit.py：不需要 checkpoint，核对单步 MTP draft 的坐标、可见窗口、prompt 预热和 PP next-token 重建。
- correctness/glm53_pp_mtp_worker_unit.py：PP 首段 rank0 与非 0 rank 的草稿提交协议，防止 socket 读取分支误包住所有 rank 的同步步骤。
- correctness/glm53_mtp_http_check.py：真实 HTTP 服务的并发、温度采样和终止检查，需先启动目标服务。

MTP 的启动配置、后端边界与未完成的数值/性能验收见 docs/glm53-deployment.md §20。
