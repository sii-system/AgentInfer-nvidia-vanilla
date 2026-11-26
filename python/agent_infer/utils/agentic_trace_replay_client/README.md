# Agentic Trace Replay Client

按录制的 LLM 轮次和工具等待时间重放 Agent 轨迹。客户端预先生成请求，服务端沿用 [Trace Replay](../../../../docs/trace_replay.md)。

## 轨迹 JSON

每个文件是一条轨迹。顶层 `messages` 是按时间排序的消息数组，可用 `id` 指定唯一字符串，默认用文件名去掉 `.json`。目录输入读取其中的 `*.json` 文件。

```json
{
  "id": "example",
  "messages": [
    {"role": "system", "content": "你是订单助手。"},
    {"role": "user", "content": "查一下订单 42。"},
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup_order", "arguments": "{\"order_id\":42}"}
      }]
    },
    {
      "role": "tool",
      "tool_call_id": "call_1",
      "content": "已发货",
      "execution": {"duration_ms": 120, "result_offset_ms": 180}
    },
    {"role": "assistant", "content": "订单 42 已发货。"}
  ]
}
```

- `system` 和 `user` 的 `content` 为文本。每条 `assistant` 对应一次完整 LLM 回复，`content` 可为文本或 `null`，可带 `reasoning_content` 和 `tool_calls`。如果录制器拆分了一次回复，先合并成一条。
- 本轮每个工具调用 ID 唯一。对应的 `tool` 结果在本轮 assistant 与下一轮 assistant 之间，按录制顺序排列，通过 `tool_call_id` 关联。必须提供以当前 LLM 回复结束为起点的非负整数 `execution.result_offset_ms`。`duration_ms` 可随录制保留。
- Assistant 可带非空 `output_ids`，使用目标 tokenizer 的词表。省略时，客户端从目标模板渲染出的回复段编码，属于目标模型上的重编码。可选 `step_offsets` 从 `1` 严格递增到输出长度，来自同一输出序列的逐轮记录。
- 共享工具 JSON 用 `tools` 放 OpenAI 风格的函数定义。可选 `system_messages` 用于轨迹没有自带 system 消息时。模板需要能将后一条 assistant 渲染为生成 prompt 的后续文本。

## 运行

服务启动时加 `--enable-trace-replay`。客户端使用与服务相同的 tokenizer，从仓库根目录运行。

```bash
.venv/bin/agent-infer-agentic-replay /path/to/traces \
  --tokenizer /path/to/model --tools /path/to/tools-and-system.json \
  --base-url http://127.0.0.1:8000 --concurrency 8 --duration-s 60
```

工具和 system 消息在客户端按目标模板渲染，随后调用 `/v1/completions` 并带上 `replay`。客户端预处理全部轨迹后开始计时，并打印最大单轮输出长度。服务的上下文、KV 容量和 `trace_replay.max_output_tokens` 需要覆盖所选数据。

初始 trace 同时进入 ready，按 ID 发射。LLM 请求进入 running，占用一个并发槽。回复结束就释放槽位，工具等待进入 pending，取该轮最大 `result_offset_ms`。到期后按到期时刻重新入 ready，同一时刻按 ID 排序。无工具的下一轮立即 ready。压测在全部轨迹完成或达到总时限时结束，达到时限后取消仍在途的请求。

报告默认写到 `tmp/agentic_trace_replay.json`，可用 `--output` 修改。报告包含峰值并发、完成轨迹数、完成请求数、输出吞吐，以及各轮的 ready、发射、完成时间和 TTFT。
