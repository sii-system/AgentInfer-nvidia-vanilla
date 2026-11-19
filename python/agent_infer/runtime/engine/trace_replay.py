from itertools import pairwise
import json
from pathlib import Path
from typing import NamedTuple


UID_PREFIX = "cmpl-trace-"
TRACE_HEADER = "X-Trace-Replay-Id"


class TraceRecord(NamedTuple):
    prompt: str
    output_ids: list[int]
    step_offsets: list[int] | None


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
            offsets = row.get("step_offsets")
            if "step_offsets" in row and (
                    not isinstance(offsets, list) or not offsets or
                    any(type(offset) is not int for offset in offsets) or
                    offsets[0] != 1 or offsets[-1] != len(tokens) or
                    any(begin >= end for begin, end in pairwise(offsets))):
                raise ValueError(f"{path}:{line}: step_offsets 必须从首 token 后严格递增到输出末尾")
            rows[key] = TraceRecord(prompt, tokens, offsets)
    if not rows:
        raise ValueError(f"{path}: trace replay 文件为空")
    return rows


class TraceReplay:
    def __init__(self, config, last_sampled, *, verify_width=1):
        import torch

        from agent_infer.kernels.trace_replay import commit_trace, pack_verify_inputs, warm_trace

        if verify_width < 1:
            raise ValueError("verify_width 必须为正数")
        self.verify_width = verify_width
        options = config["trace_replay"]
        rows = load_trace(options["path"], config["model_config"]["vocab_size"])
        self.header = 1 if verify_width == 1 else 2
        self.outputs = []
        for key, row in rows.items():
            tokens, offsets = row.output_ids, row.step_offsets
            if verify_width == 1:
                packed = [0, *tokens]
            else:
                if offsets is None or any(end - begin > verify_width for begin, end in pairwise(offsets)):
                    raise ValueError(f"{key}: 投机轨迹必须提供 step_offsets，且每轮提交长度不得超过 verify_width")
                packed = [0, self.header + len(tokens), *tokens, *offsets]
            self.outputs.append(torch.tensor(packed, dtype=torch.int32))
        stride = max(row.numel() for row in self.outputs)
        shape = (config["max_requests"], stride)
        size = shape[0] * stride * 4
        if size > options.get("max_bytes", 64 * 1024**2):
            raise ValueError(f"trace replay 需要 {size} bytes，超过 max_bytes")
        self.rows = torch.empty(shape, dtype=torch.int32, device="cuda")
        self.host = torch.empty(shape, dtype=torch.int32, pin_memory=True)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.uploads = [None] * shape[0]
        self.pending = None
        self.commit_trace = commit_trace
        self.pack_verify_inputs = pack_verify_inputs
        with torch.cuda.stream(self.stream):
            warm_trace(self.rows, last_sampled, header=self.header)
        self.stream.synchronize()

    def accept(self, scheduler, payload):
        import msgpack

        scheduler.accept(payload)
        message = msgpack.unpackb(payload, raw=False)
        if message["kind"] != "submit":
            return
        uid = message["api"]["uid"]
        slot = scheduler.slot_of(uid)
        if slot < 0:
            return
        index = int(uid.removeprefix(UID_PREFIX).split("-", 1)[0])
        self.upload(slot, index)

    def upload(self, slot, index):
        import torch

        tokens = self.outputs[index]
        # 槽释放时可能还未采样；重用 pinned buffer 前等待该槽上一轮上传。
        if (previous := self.uploads[slot]) is not None:
            previous.synchronize()
        n = tokens.numel()
        self.host[slot, :n].copy_(tokens)
        with torch.cuda.stream(self.stream):
            self.rows[slot, :n].copy_(self.host[slot, :n], non_blocking=True)
            self.pending = self.uploads[slot] = self.stream.record_event()

    def wait_upload(self):
        if self.pending is not None:
            self.pending.wait()
            self.pending = None

    def commit(self, slots, sampled, last_sampled):
        self.wait_upload()
        self.commit_trace(self.rows, slots, sampled, last_sampled, header=self.header)

    def pack_verify(self, slots, last_sampled, draft_ids, input_ids, staged, *, warmup=False):
        assert draft_ids.shape[1] + 1 == self.verify_width and self.verify_width > 1
        if not warmup:
            self.wait_upload()
        self.pack_verify_inputs(slots, last_sampled, draft_ids, input_ids, self.rows, staged, warmup=warmup)
        return staged

    def close(self):
        self.stream.synchronize()
