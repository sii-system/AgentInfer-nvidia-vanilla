import json
from pathlib import Path


UID_PREFIX = "cmpl-trace-"
TRACE_HEADER = "X-Trace-Replay-Id"


def load_trace(path, vocab_size=2**31):
    rows = {}
    with Path(path).open(encoding="utf-8") as source:
        for line, raw in enumerate(source, 1):
            row = json.loads(raw)
            key, prompt, tokens = row["replay_id"], row["prompt"], row["output_ids"]
            if (not isinstance(key, str) or not key or key in rows or
                    not isinstance(prompt, str) or not prompt or
                    not isinstance(tokens, list) or not tokens or
                    any(type(token) is not int or not 0 <= token < vocab_size for token in tokens)):
                raise ValueError(f"{path}:{line}: trace replay 记录无效")
            rows[key] = (prompt, tokens)
    if not rows:
        raise ValueError(f"{path}: trace replay 文件为空")
    return rows


class TraceReplay:
    def __init__(self, config, last_sampled):
        import torch

        from agent_infer.kernels.trace_replay import commit_trace, warm_trace

        options = config["trace_replay"]
        rows = load_trace(options["path"], config["model_config"]["vocab_size"])
        stride = max(len(tokens) for _, tokens in rows.values()) + 1
        shape = (config["max_requests"], stride)
        size = shape[0] * stride * 4
        if size > options.get("max_bytes", 64 * 1024**2):
            raise ValueError(f"trace replay 需要 {size} bytes，超过 max_bytes")
        self.outputs = [torch.tensor([0, *tokens], dtype=torch.int32) for _, tokens in rows.values()]
        self.rows = torch.empty(shape, dtype=torch.int32, device="cuda")
        self.host = torch.empty(shape, dtype=torch.int32, pin_memory=True)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.uploads = [None] * shape[0]
        self.pending = None
        self.commit_trace = commit_trace
        with torch.cuda.stream(self.stream):
            warm_trace(self.rows, last_sampled)
        self.stream.synchronize()

    def accept(self, scheduler, payload):
        import msgpack
        import torch

        scheduler.accept(payload)
        message = msgpack.unpackb(payload, raw=False)
        if message["kind"] != "submit":
            return
        uid = message["api"]["uid"]
        slot = scheduler.slot_of(uid)
        if slot < 0:
            return
        index = int(uid.removeprefix(UID_PREFIX).split("-", 1)[0])
        tokens = self.outputs[index]
        # 槽释放时可能还未采样；重用 pinned buffer 前等待该槽上一轮上传。
        if (previous := self.uploads[slot]) is not None:
            previous.synchronize()
        n = tokens.numel()
        self.host[slot, :n].copy_(tokens)
        with torch.cuda.stream(self.stream):
            self.rows[slot, :n].copy_(self.host[slot, :n], non_blocking=True)
            self.pending = self.uploads[slot] = self.stream.record_event()

    def commit(self, slots, sampled, last_sampled):
        if self.pending is not None:
            self.pending.wait()
            self.pending = None
        self.commit_trace(self.rows, slots, sampled, last_sampled)

    def close(self):
        self.stream.synchronize()
