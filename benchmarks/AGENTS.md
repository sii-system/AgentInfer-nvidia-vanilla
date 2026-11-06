# 独立模块压测

[scripts/bench_radix.cpp](scripts/bench_radix.cpp) 单独测缓存管理，不启动模型或 GPU。它覆盖前缀匹配、页分配、缓存插入、淘汰和在途引用保护。

从项目根目录构建并执行：

```bash
cmake --build build/native --target bench_radix
build/native/cpp/bench_radix 4096 100 256 128 4 16
```

参数依次为页数、请求数、上下文长度、共享前缀长度、在途请求数、每页 token 数。计时范围见源码，对应实现见 [C++ cache](../cpp/cache/AGENTS.md)。

端到端 HTTP 压测在 [python/agent_infer/bench](../python/agent_infer/bench/AGENTS.md)，接入后的性能记录按实际模型与负载维护。
