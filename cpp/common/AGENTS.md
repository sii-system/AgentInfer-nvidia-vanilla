# 请求与结果协议

[request.h](request.h) 定义跨语言 msgpack map：

- ApiRequest：用户参数和 UID。
- Envelope：submit、cancel、stop、close、complete，以及分词结果和实例归属。
- RuntimeBase / RequestTrace：请求进度、缓存信息、时间和可选事件记录。
- Output：token 增量、文本、usage 与退休终态。

字段名要与 [Python API](../../python/agent_infer/api/AGENTS.md) 的字典一致。新增字段时核对发送方、接收方和归档。

实例内部的 RankCommand 和 WorkerResult 定义在 [instance_executor.h](../executor/instance_executor.h)，具体序列化和传输由后端实现。
