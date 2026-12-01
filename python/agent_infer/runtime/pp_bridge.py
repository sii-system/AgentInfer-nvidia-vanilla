import io
import os
import socket
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.runtime import pp_transport
from agent_infer.runtime.rank_worker import VanillaDPTPRankWorker


_TORCH_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
_DTYPE_NAMES = {dtype: name for name, dtype in _TORCH_DTYPES.items()}


def _dtype_name(dtype):
    if dtype not in _DTYPE_NAMES:
        raise ValueError(f"PP 不支持的 torch dtype: {dtype}")
    return _DTYPE_NAMES[dtype]


def _torch_dtype(name):
    if name not in _TORCH_DTYPES:
        raise ValueError(f"PP 不支持的传输 dtype: {name}")
    return _TORCH_DTYPES[name]


def _tensor_buffer(tensor):
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
    tensor = tensor.detach().contiguous()
    if tensor.numel() == 0:
        return memoryview(b"")
    return memoryview(tensor.view(torch.uint8).reshape(-1).numpy())


def _tensor_from_array(frame, name):
    array = frame.arrays[name]
    dtype = _torch_dtype(array.dtype)
    if not array.data:
        return torch.empty(array.shape, dtype=dtype)
    return torch.frombuffer(array.data, dtype=torch.uint8).view(dtype).reshape(array.shape)


def _message_from_frame(frame):
    message = dict(frame.metadata)
    if frame.kind == "forward":
        message["hidden"] = _tensor_from_array(frame, "hidden")
        message["slots"] = _tensor_from_array(frame, "slots")
        message["lens"] = _tensor_from_array(frame, "lens")
    elif frame.kind == "sample":
        message["tokens"] = _tensor_from_array(frame, "tokens").tolist()
        message["next_drafts"] = _tensor_from_array(frame, "next_drafts").tolist()
    # 保持 array 的 bytearray 生命周期覆盖到调用方完成 D2H/CPU 读取。
    message["_frame"] = frame
    return message


def _legacy_load(data):
    return torch.load(io.BytesIO(data), map_location="cpu")


def _send(sock, obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    data = buffer.getbuffer()
    try:
        pp_transport.send_legacy(sock, data)
    finally:
        data.release()


def _recv(sock):
    frame = pp_transport.recv_message(sock, legacy_decoder=_legacy_load)
    return frame.obj if frame.legacy else _message_from_frame(frame)


def _broadcast_command(link, has_link, message):
    # forward 的 hidden/top-k 直接按 typed tensor 广播，避免段内再次 torch.save。
    if has_link:
        kind = message["kind"]
        if kind == "forward":
            hidden, slots, lens = message["hidden"], message["slots"], message["lens"]
            descriptor = {
                "kind": "forward", "batch": message["batch"], "plan": message["plan"],
                "ordinal": int(message["ordinal"]), "sample": bool(message.get("sample", False)),
                "hidden_shape": list(hidden.shape), "hidden_dtype": _dtype_name(hidden.dtype),
                "slots_shape": list(slots.shape), "slots_dtype": _dtype_name(slots.dtype),
                "lens_shape": list(lens.shape), "lens_dtype": _dtype_name(lens.dtype),
            }
        else:
            descriptor = {"kind": kind,
                          "message": {key: value for key, value in message.items()
                                      if key != "_frame"}}
    else:
        descriptor = None
    payload = [descriptor]
    dist.broadcast_object_list(payload, src=0)
    descriptor = payload[0]
    if descriptor["kind"] != "forward":
        return descriptor["message"]
    hidden = (message["hidden"].to("cuda") if has_link else
              torch.empty(descriptor["hidden_shape"], dtype=_torch_dtype(descriptor["hidden_dtype"]),
                          device="cuda"))
    slots = (message["slots"].to("cuda") if has_link else
             torch.empty(descriptor["slots_shape"], dtype=_torch_dtype(descriptor["slots_dtype"]),
                         device="cuda"))
    lens = (message["lens"].to("cuda") if has_link else
            torch.empty(descriptor["lens_shape"], dtype=_torch_dtype(descriptor["lens_dtype"]),
                        device="cuda"))
    for tensor in (hidden, slots, lens):
        if tensor.numel():
            dist.broadcast(tensor, src=0)
    return {"kind": "forward", "batch": descriptor["batch"], "plan": descriptor["plan"],
            "hidden": hidden, "slots": slots, "lens": lens,
            "ordinal": descriptor["ordinal"], "sample": descriptor["sample"]}


def _send_sample_reply(sock, batch, tokens, next_drafts, legacy_wire):
    if legacy_wire:
        _send(sock, {"tokens": tokens, "next_drafts": next_drafts})
        return
    token_tensor = torch.tensor(tokens, dtype=torch.int64)
    if next_drafts:
        draft_tensor = torch.tensor(next_drafts, dtype=torch.int64)
        if draft_tensor.ndim != 2:
            raise ValueError("PP next_drafts 必须是二维列表")
    else:
        draft_tensor = torch.empty((0, 0), dtype=torch.int64)
    sample_count = len(next_drafts) if next_drafts else len(tokens)
    metadata = {"batch": batch, "sample_count": sample_count,
                "draft_width": int(draft_tensor.shape[1]) if draft_tensor.ndim == 2 else 0}
    arrays = [
        ("tokens", "int64", token_tensor.shape, _tensor_buffer(token_tensor)),
        ("next_drafts", "int64", draft_tensor.shape, _tensor_buffer(draft_tensor)),
    ]
    pp_transport.send_message(sock, "sample", metadata, arrays)


def _plan_record(plan):
    group = plan.cache_groups[0]
    slots = getattr(plan, "slots", None)
    return {
        "id": plan.id,
        "slots": None if slots is None else list(slots),
        "tokens": list(plan.tokens), "sources": list(plan.sources),
        "positions": list(plan.positions), "qo_indptr": list(plan.qo_indptr),
        "sample_rows": list(plan.sample_rows), "sample_slots": list(plan.sample_slots),
        "temperature": list(plan.temperature), "top_p": list(plan.top_p),
        "top_k": list(plan.top_k),
        "speculative_widths": list(plan.speculative_widths),
        "sample_max_reached": list(plan.sample_max_reached),
        "writes": list(group.writes), "indices": list(group.indices),
        "indptr": list(group.indptr),
    }


def _plan_from_record(record):
    # 与 C++ BatchPlan 的 Python 视图保持一致：这些字段必须是 list，Engine 的
    # prepare_context 会直接用 torch.tensor(..., pin_memory=True) 构造主机缓冲；
    # 若这里先转成 tensor，torch 会拒绝 pin 一个已有 tensor 的视图。
    group = SimpleNamespace(
        group_id=0, writes=record["writes"], indices=record["indices"],
        indptr=record["indptr"])
    return SimpleNamespace(
        id=record["id"], slots=record.get("slots"), tokens=record["tokens"],
        sources=record["sources"],
        positions=record["positions"], qo_indptr=record["qo_indptr"],
        sample_rows=record["sample_rows"], sample_slots=record["sample_slots"],
        temperature=record["temperature"], top_p=record["top_p"],
        top_k=record["top_k"], speculative_widths=record["speculative_widths"],
        sample_max_reached=record["sample_max_reached"], cache_groups=[group])


class PPStage1Worker:
    # 尾段没有 C++ 调度器：只执行头段发来的计划，并在本地 LM head 采样后回传 token。
    def __init__(self, config, engine):
        self.config, self.engine = config, engine
        self.port = config["pp_port"]
        self.link = None
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.contexts = {}
        self.proactive = {}
        self.legacy_wire = os.environ.get("PP_LEGACY_WIRE") == "1"

    def _listen(self):
        if self.rank != 0:
            return
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", self.port))
        server.listen(1)
        print("PP stage1 listening", flush=True)
        self.link, _ = server.accept()
        print("PP stage1 connected", flush=True)

    def run(self, controller):
        self._listen()
        try:
            while True:
                command = _broadcast_command(self.link, self.rank == 0,
                                             _recv(self.link) if self.rank == 0 else None)
                if command["kind"] == "hello":
                    # 头段连上后先发 hello，避免尾段在首个请求前就等满 gloo 超时。
                    print("PP stage1 hello", flush=True)
                    continue
                if command["kind"] == "stop":
                    break
                batch = command["batch"]
                if command["kind"] == "forward":
                    started = time.perf_counter()
                    plan = _plan_from_record(command["plan"])
                    hidden = command["hidden"].to("cuda")
                    carry = (command["slots"].to("cuda"), command["lens"].to("cuda"),
                             int(command["ordinal"]))
                    pp_transport.validate_forward(
                        command["plan"], hidden.shape, _dtype_name(hidden.dtype),
                        carry[0].shape, _dtype_name(carry[0].dtype),
                        carry[1].shape, _dtype_name(carry[1].dtype),
                        self.engine.config["model_config"]["hidden_size"],
                        self.engine.config["model_config"]["index_topk"])
                    ctx, _ = self.engine.forward_pp(plan, hidden=hidden, carry=carry)
                    self.contexts[batch] = ctx
                    proactive = bool(command.get("sample")) and bool(
                        getattr(plan, "speculative_widths", None))
                    if (
                        os.environ.get("GLM53_MTP_TRACE") == "1"
                        and self.rank == 0
                        and not proactive
                    ):
                        ctx.done.synchronize()
                        print(f"PPFWD ts={time.time_ns()} batch={batch} "
                              f"tail={(time.perf_counter() - started) * 1000:.2f}",
                              flush=True)
                    if proactive:
                        # forward 已带 sample=true：MTP decode 在 tail 图上直接采样，
                        # 把结果提前放进 socket，stage0 的 SAMPLE 命令只需消费，
                        # 不再多等一次控制往返。
                        sample_started = time.perf_counter()
                        self.engine.sample(ctx)
                        sampled_at = time.perf_counter()
                        tokens = self.engine.wait_result(ctx)
                        waited_at = time.perf_counter()
                        next_drafts = self.engine.draft_tokens_for_pp(ctx)
                        drafted_at = time.perf_counter()
                        if self.rank == 0:
                            pp_transport.validate_sample_reply(
                                _plan_record(ctx.plan), tokens, next_drafts)
                            _send_sample_reply(self.link, batch, tokens, next_drafts,
                                               self.legacy_wire)
                        sent_at = time.perf_counter()
                        self.proactive[batch] = (tokens, next_drafts)
                        if os.environ.get("GLM53_MTP_TRACE") == "1" and self.rank == 0:
                            print(f"PPPRE ts={time.time_ns()} batch={batch} "
                                  f"sample={(sampled_at - sample_started) * 1000:.2f} "
                                  f"wait={(waited_at - sampled_at) * 1000:.2f} "
                                  f"draft={(drafted_at - waited_at) * 1000:.2f} "
                                  f"send={(sent_at - drafted_at) * 1000:.2f}", flush=True)
                elif command["kind"] == "sample":
                    if batch in self.proactive:
                        # forward 阶段已采样并回包；消费掉控制命令即可。
                        self.proactive.pop(batch)
                        continue
                    ctx = self.contexts[batch]
                    started = time.perf_counter()
                    self.engine.sample(ctx)
                    sampled_at = time.perf_counter()
                    tokens = self.engine.wait_result(ctx)
                    waited_at = time.perf_counter()
                    next_drafts = self.engine.draft_tokens_for_pp(ctx)
                    drafted_at = time.perf_counter()
                    if self.rank == 0:
                        # 非 0 rank 的温度采样 token 是占位值，只有 rank0 持有要回传
                        # HTTP 的真实结果；不能在所有 rank 上校验或发送。
                        pp_transport.validate_sample_reply(
                            _plan_record(ctx.plan), tokens, next_drafts)
                        _send_sample_reply(self.link, batch, tokens, next_drafts, self.legacy_wire)
                    sent_at = time.perf_counter()
                    if os.environ.get("GLM53_MTP_TRACE") == "1" and self.rank == 0:
                        print(f"MTPTRACE ts={time.time_ns()} batch={batch} "
                              f"sample={(sampled_at - started) * 1000:.2f} "
                              f"wait={(waited_at - sampled_at) * 1000:.2f} "
                              f"draft={(drafted_at - waited_at) * 1000:.2f} "
                              f"send={(sent_at - drafted_at) * 1000:.2f}", flush=True)
                elif command["kind"] == "retire":
                    # SAMPLE 已在回传前 wait_result，RETIRE 再同步一次只会重复等待同一事件。
                    self.contexts.pop(batch)
                else:
                    raise ValueError(f"未知 PP 命令 {command['kind']}")
        finally:
            self.close()

    def close(self):
        self.engine.close()
        if self.link is not None:
            self.link.close()
            self.link = None


class PPStage0Worker(VanillaDPTPRankWorker):
    # 头段保留原 C++ 调度/采样接口，只把每个计划的前半段与 hidden 送给尾段。
    def __init__(self, config, context, scheduler, engine, controller):
        super().__init__(context, scheduler, engine)
        self.controller = controller
        self.port = config["pp_port"]
        self.link = None
        self.sampled = {}
        self.legacy_wire = os.environ.get("PP_LEGACY_WIRE") == "1"

    def _connect(self):
        if self.context.rank != 0:
            return
        self.link = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        for _ in range(1200):
            try:
                self.link.connect(("127.0.0.1", self.port))
                print("PP stage0 connected", flush=True)
                # 先发 hello，让尾段的首个控制广播在请求到来前完成，避免 gloo 300s 超时。
                _send(self.link, {"kind": "hello"})
                print("PP stage0 sent hello", flush=True)
                return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError(f"头段连接尾段端口 {self.port} 超时")

    def _send_forward(self, plan, ctx, carry):
        if self.context.rank != 0:
            return
        # hidden 的 .cpu() 必须等 engine 的私有流完成，否则会把未算完的数据
        # 发到尾段，表现为随机 token 差异。
        ctx.done.synchronize()
        hidden = ctx.hidden.cpu()
        slots = carry[0].cpu()
        if slots.dtype != torch.int32:
            slots = slots.to(torch.int32)
        lens = carry[1].cpu()
        if lens.dtype != torch.int32:
            lens = lens.to(torch.int32)
        ordinal = int(carry[2])
        record = _plan_record(plan)
        model = self.engine.config["model_config"]
        pp_transport.validate_forward(
            record, hidden.shape, _dtype_name(hidden.dtype),
            slots.shape, _dtype_name(slots.dtype), lens.shape, _dtype_name(lens.dtype),
            model["hidden_size"], model["index_topk"])
        if self.legacy_wire:
            _send(self.link, {"kind": "forward", "batch": plan.id, "plan": record,
                              "hidden": hidden, "slots": slots, "lens": lens,
                              "ordinal": ordinal})
            return
        metadata = {"batch": plan.id, "plan": record, "ordinal": ordinal,
                    "sample": bool(plan.sample_slots)}
        arrays = [
            ("hidden", "bf16", hidden.shape, _tensor_buffer(hidden)),
            ("slots", "int32", slots.shape, _tensor_buffer(slots)),
            ("lens", "int32", lens.shape, _tensor_buffer(lens)),
        ]
        pp_transport.send_message(self.link, "forward", metadata, arrays)

    def run(self, controller):
        self._connect()
        super().run(controller)

    def execute(self, command):
        from agent_infer._runtime import Operation, WorkerResult

        scheduler, batch = self.scheduler, command.batch_id
        sampled = []
        if command.operation == Operation.FORWARD:
            for payload in command.inputs:
                self.accept(payload)
            plan = scheduler.next()
            assert plan.id == batch
            # PPStage0Worker 覆盖了基类 execute；补回 StepTrace 的分类字段，
            # 否则 prefill 会被误记成 decode。
            self.plan_rows = len(plan.slots) if plan.slots else 0
            self.plan_extend = any(token >= 0 for token in plan.tokens)
            if plan.slots:
                ctx, carry = self.engine.forward_pp(plan)
                self.current = ctx
                self.contexts[batch] = ctx
                self._send_forward(plan, ctx, carry)
        elif command.operation == Operation.SAMPLE:
            assert self.current is not None
            if self.context.rank == 0:
                sample_started = time.perf_counter()
                _send(self.link, {"kind": "sample", "batch": batch})
                sample_sent = time.perf_counter()
                sample_sent_ts = time.time_ns()
                reply = _recv(self.link)
                sample_received = time.perf_counter()
                sample_received_ts = time.time_ns()
                if os.environ.get("GLM53_MTP_TRACE") == "1":
                    print(f"S0SAMPLE ts_send={sample_sent_ts} "
                          f"ts_recv={sample_received_ts} batch={batch} "
                          f"send={(sample_sent - sample_started) * 1000:.2f} "
                          f"wait={(sample_received - sample_sent) * 1000:.2f}",
                          flush=True)
                sampled = reply["tokens"]
                count = len(self.current.plan.sample_slots)
                widths = self.current.plan.speculative_widths or [1] * count
                if len(sampled) != sum(widths):
                    raise ValueError("PP sample token 数量与计划验证宽度不一致")
                if self.current.plan.speculative_widths and len(reply["next_drafts"]) != count:
                    raise ValueError("PP next_drafts 数量与采样请求数不一致")
            # 草稿提交与主 token 广播一样，必须发生在所有首段 rank；
            # 只有读取 socket 的 steps 属于 rank0，这条分支不能包住草稿同步。
            if self.current.plan.speculative_widths:
                count = len(self.current.plan.sample_slots)
                drafts = (torch.tensor(reply["next_drafts"], device="cuda", dtype=torch.int64)
                          if self.context.rank == 0 else
                          torch.zeros((count, self.engine.speculative_width - 1),
                                      device="cuda", dtype=torch.int64))
                self.engine.commit_drafts(self.current, drafts)
            if os.environ.get("GLM53_TRACE"):
                print(f"PPSPEC batch={batch} widths={list(self.current.plan.speculative_widths)} "
                      f"rows={list(self.current.plan.sample_rows)} "
                      f"ntokens={len(self.current.plan.tokens)} sampled={sampled}", flush=True)
            if self.context.rank == 0:
                self.sampled[batch] = sampled
            # sample 的广播必须由所有头段 rank 一起调用；非0号rank用长度占位，
            # 值由 rank0 的 commit_sampled 广播覆盖。
            count = len(self.current.plan.sample_slots)
            # 只有头段 rank0 拿到尾段真实结果；其它 rank 的 sampled=[] 是
            # 等待 commit_sampled 广播的占位，不能拿它做 MTP 接受/回滚判断。
            next_tokens = (
                self.engine.next_tokens_from_spec(self.current.plan, sampled)
                if self.current.plan.speculative_widths and self.context.rank == 0
                else [0] * count if self.current.plan.speculative_widths else sampled)
            tensor = (torch.tensor(next_tokens, device="cuda", dtype=torch.int64)
                      if self.context.rank == 0 else torch.zeros(count, device="cuda", dtype=torch.int64))
            self.engine.commit_sampled(self.current, tensor)
            self.pending.append(batch)
            self.current = None
        elif command.operation == Operation.RETIRE:
            assert self.pending and self.pending[0] == batch
            ctx = self.contexts.pop(batch)
            # rank0 已在 _send_forward 等过同一事件；其它 rank 没有段间发送，退休前仍须等本段 forward。
            if self.context.rank != 0:
                ctx.done.synchronize()
            if self.context.rank == 0:
                sampled = self.sampled.pop(batch)
                _send(self.link, {"kind": "retire", "batch": batch})
            else:
                sampled = command.sampled
            scheduler.finish(ctx.plan, sampled)
            self.pending.popleft()
        else:
            raise ValueError(f"Worker 不支持命令 {command.operation}")
        outputs = scheduler.drain()
        if self.context.rank == 0:
            return WorkerResult(batch, self.current is not None, scheduler.active, sampled, outputs)
        return None
