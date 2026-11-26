# Trace Replay

## 服务端

启动时加 `--enable-trace-replay`，或在服务配置里添加 `trace_replay: {}`。两个 HTTP 路由都接受可选的 `replay` 字段，普通请求省略即可。

```bash
bash scripts/run.sh --config configs/runtime.yaml --enable-trace-replay
```

`POST /v1/chat/completions` 请求体示例

```json
{"messages":[{"role":"user","content":"你好"}],"max_tokens":4,"ignore_eos":true,"replay":{"output_ids":[7,11,42,77],"step_offsets":[1,3,4]}}
```

`POST /v1/completions` 用 `prompt` 替代 `messages`，其余字段相同。`max_tokens` 要等于 `output_ids` 的长度，设置 `ignore_eos: true` 并省略 `stop`。当前 Vanilla 按 token 逐个回放，可选的 `step_offsets` 按投机格式校验。

服务每轮计算 logits 并运行原 GPU sampler，随后用轨迹 token 更新下一轮输入和响应。每条轨迹在入槽时异步上传一次。`trace_replay.max_output_tokens` 限制单条轨迹长度，默认 4096。`trace_replay.max_bytes` 分别限制显存和 pinned memory 的预留，默认各 64 MiB。

## 压测客户端

压测配置使用 `trace_path` 读取客户端本地的 JSONL，每行包含 `prompt`、`output_ids` 和可选的 `step_offsets`。客户端把轨迹装进请求体的 `replay` 字段。普通采样对照组设 `replay: false`，按相同的 prompt 和长度发送普通请求。两组可配置相同的 `temperature`、`top_p`、`top_k`。

带工具调用的多轮 Agent 轨迹可以用独立客户端按录制间隔做 closed-loop 回放。 [Agentic Trace Replay Client](../python/agent_infer/utils/agentic_trace_replay_client/README.md)

## 投机后端接入

支持多位置验证的后端可在同一格式里使用 `step_offsets`。

```json
{"prompt":"Hello","output_ids":[7,11,42,77],"step_offsets":[1,3,4]}
```

Prefill 提交 `7`，两个验证轮次分别提交 `[11,42]`、`[77]`。固定宽度的单链每轮最后一个 token 是纠正或 bonus token，接受的候选数等于该段长度减一。Vanilla 会逐 token 消费这条轨迹。

投机后端构造 `TraceReplay(config, last_sampled, verify_width=...)`，用 `commit` 提交 prefill 首 token。后端在 draft 候选齐备后，为实际执行的每轮调用一次 `pack_verify`，传入连续 GPU 输入缓冲和 `SampledStep.allocate` 创建的独立暂存缓冲。可在启动时用相同 dtype 和验证宽度调用 `pack_verify(..., warmup=True)` 预编译。

这个 kernel 同时打包 target 输入和暂存回放结果。真实验证采样完成后，后端把暂存结果交给原有 GPU 状态更新、D2H 和下一次起草。暂存缓冲由该轮持有，直到消费完成。

`kernels/speculative_sampling.py` 提供单链验证采样。`sample_step` 支持 greedy、target 分布独立采样，以及调用方在 GPU 上指定每轮接受候选数。`rejection_sample` 使用 FlashInfer 处理提供了实际 target 和 draft 分布的随机拒绝采样。给任一入口传入 `staged`，会实际执行采样后直接返回暂存 Tensor。 [GPU 采样实现](../python/agent_infer/kernels/speculative_sampling.py)
