# Trace Replay

## 普通回放

在服务配置中添加 `trace_replay: {path: /absolute/path/trace.jsonl}`。JSONL 每行包含唯一的 `replay_id`、分词前的 `prompt` 和按生成顺序排列的 `output_ids`。

```json
{"replay_id":"r1","prompt":"Hello","output_ids":[9707,0]}
```

请求通过 `X-Trace-Replay-Id` 选择轨迹，prompt 和 `max_tokens` 要与记录匹配，设置 `ignore_eos: true` 并省略 `stop`。启用 replay 的服务要求每个请求都选择轨迹。引擎每轮计算 logits 并按请求参数运行原 GPU sampler，再用轨迹 token 更新下一轮输入和响应。

轨迹文件留在主机，请求取得槽位后由采样 rank 异步上传该条 token 序列。普通回放的显存和 pinned memory 各按 `4 × max_requests × (最长轨迹 token 数 + 1)` 字节预留。两种回放都可用 `trace_replay.max_bytes` 设置各自上限，默认 64 MiB。

## 压测

压测配置使用 `trace_path` 读取相同的 JSONL。普通服务对照组设 `replay: false`，回放组默认发送回放请求头。两组可配置相同的 `temperature`、`top_p`、`top_k`，并使用记录里的 prompt 和长度。

## 投机后端接入

支持多位置验证的后端可在同一格式里使用 `step_offsets`。

```json
{"replay_id":"r2","prompt":"Hello","output_ids":[7,11,42,77],"step_offsets":[1,3,4]}
```

Prefill 提交 `7`，两个验证轮次分别提交 `[11,42]`、`[77]`。固定宽度的单链每轮最后一个 token 是纠正或 bonus token，接受的候选数等于该段长度减一。Vanilla 会逐 token 消费这条轨迹。

投机后端构造 `TraceReplay(config, last_sampled, verify_width=...)`，用 `commit` 提交 prefill 首 token。后端在 draft 候选齐备后，为实际执行的每轮调用一次 `pack_verify`，传入连续 GPU 输入缓冲和 `SampledStep.allocate` 创建的独立暂存缓冲。可在启动时用相同 dtype 和验证宽度调用 `pack_verify(..., warmup=True)` 预编译。

这个 kernel 同时打包 target 输入和暂存回放结果。真实验证采样完成后，后端把暂存结果交给原有 GPU 状态更新、D2H 和下一次起草。暂存缓冲由该轮持有，直到消费完成。

`kernels/speculative_sampling.py` 提供单链验证采样。`sample_step` 支持 greedy、target 分布独立采样，以及调用方在 GPU 上指定每轮接受候选数。`rejection_sample` 使用 FlashInfer 处理提供了实际 target 和 draft 分布的随机拒绝采样。给任一入口传入 `staged`，会实际执行采样后直接返回暂存 Tensor。 [GPU 采样实现](../python/agent_infer/kernels/speculative_sampling.py)
