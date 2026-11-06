# 模型推理压测

[benchmark.py](benchmark.py) 是仓库内的大模型推理压测入口，向已启动的服务发送真实 HTTP/SSE 请求。实现复用可安装的 [Python 压测模块](../python/agent_infer/bench/AGENTS.md)，CLI 为 agent-infer-bench。

先启动目标模型服务，再从项目根目录执行：

```bash
bash scripts/bench.sh --config configs/benchmark.yaml --output tmp/benchmark.json
```

配置包含服务地址、请求数、并发和输入输出长度；可选 input_tokens 与 tokenizer 指定精确输入长度。报告包含输出吞吐、TTFT、TPOT、请求时延和逐请求记录，总计时包含客户端排队及服务端 prefill/decode。文本 chunk 间隔单独记录。

对比性能时记录模型、权重、硬件、运行配置和负载条件。缓存模块的压力与计时检查见 [测试入口](../tests/AGENTS.md)。
