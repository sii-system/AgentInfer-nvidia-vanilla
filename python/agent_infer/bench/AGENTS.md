# HTTP 压测

[benchmark.py](benchmark.py) 向已运行的服务发送请求，记录输出吞吐、TTFT、请求时延和文本 chunk 间隔。

仓库入口位于 [benchmarks/benchmark.py](../../../benchmarks/benchmark.py)，安装后的命令为 agent-infer-bench；两者共用这里的实现。

精确长度模式会检查分词往返，并生成不同前缀。总吞吐计时包含服务端排队、prefill 和 decode；单请求计时从获得客户端并发槽位开始。

参数来自 [configs](../../../configs/AGENTS.md) 的 benchmark YAML，命令见 [README](../../../README.md)。服务由接入的后端通过正常 API 入口启动。
