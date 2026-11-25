from itertools import pairwise


def valid_step_offsets(offsets, length):
    return (isinstance(offsets, list) and bool(offsets) and
            all(type(offset) is int for offset in offsets) and
            offsets[0] == 1 and offsets[-1] == length and
            all(begin < end for begin, end in pairwise(offsets)))


def replay_limit(options):
    if unknown := options.keys() - {"max_output_tokens", "max_bytes"}:
        raise ValueError(f"未知 trace_replay 配置 {sorted(unknown)}")
    limit = options.get("max_output_tokens", 4096)
    if type(limit) is not int or not 0 < limit < 2**31 - 1:
        raise ValueError("trace_replay.max_output_tokens 必须为正整数")
    return limit


class TraceReplay:
    def __init__(self, config, last_sampled, *, verify_width=1):
        import torch

        from agent_infer.kernels.trace_replay import commit_trace, pack_verify_inputs, warm_trace

        if verify_width < 1:
            raise ValueError("verify_width 必须为正数")
        self.verify_width = verify_width
        options = config["trace_replay"]
        self.header = 1 if verify_width == 1 else 2
        self.limit = replay_limit(options)
        stride = self.header * (1 + self.limit)
        shape = (config["max_requests"], stride)
        size = shape[0] * stride * 4
        if size > options.get("max_bytes", 64 * 1024**2):
            raise ValueError(f"trace replay 需要 {size} bytes，超过 max_bytes")
        self.rows = torch.empty(shape, dtype=torch.int32, device="cuda")
        self.host = torch.empty(shape, dtype=torch.int32, pin_memory=True)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.uploads = [None] * shape[0]
        self.replay_slots = [False] * shape[0]
        self.pending = None
        self.commit_trace = commit_trace
        self.pack_verify_inputs = pack_verify_inputs
        with torch.cuda.stream(self.stream):
            self.rows[:, 0].fill_(-1)
            warm_trace(self.rows, last_sampled, header=self.header)
        self.stream.synchronize()

    def pack_row(self, tokens, offsets):
        if self.verify_width == 1:
            return [0, *tokens]
        if (not valid_step_offsets(offsets, len(tokens)) or
                any(end - begin > self.verify_width for begin, end in pairwise(offsets))):
            raise ValueError("投机轨迹须提供 step_offsets，且每轮提交长度不得超过 verify_width")
        return [0, self.header + len(tokens), *tokens, *offsets]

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
        replay = message.get("replay")
        if replay and replay["output_ids"]:
            self.upload(slot, replay["output_ids"], replay["step_offsets"])
        elif self.replay_slots[slot]:
            self.upload_row(slot, [-1])
            self.replay_slots[slot] = False

    def upload(self, slot, tokens, offsets=None):
        if not 0 < len(tokens) <= self.limit:
            raise ValueError("回放轨迹长度超过槽位容量或为空")
        self.upload_row(slot, self.pack_row(tokens, offsets))
        self.replay_slots[slot] = True

    def upload_row(self, slot, packed):
        import torch

        tokens = torch.as_tensor(packed, dtype=torch.int32)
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
