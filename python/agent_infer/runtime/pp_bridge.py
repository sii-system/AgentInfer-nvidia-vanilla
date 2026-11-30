import io
import os
import socket
import time
from collections import deque
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.runtime.rank_worker import VanillaDPTPRankWorker


def _send(sock, obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    data = buffer.getvalue()
    sock.sendall(len(data).to_bytes(8, "little"))
    sock.sendall(data)


def _recv_exact(sock, size):
    chunks = []
    while size:
        chunk = sock.recv(size)
        if not chunk:
            raise RuntimeError("PP 对端连接提前关闭")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def _recv(sock):
    size = int.from_bytes(_recv_exact(sock, 8), "little")
    return torch.load(io.BytesIO(_recv_exact(sock, size)), map_location="cpu")


def _broadcast(sock, has_link, obj):
    # 段内只有 rank0 持有 socket；其它 rank 通过段内 NCCL 获取同一份消息。
    raw = None
    if has_link:
        buffer = io.BytesIO()
        torch.save(obj, buffer)
        raw = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
    size = torch.tensor([raw.numel() if raw is not None else 0], device="cuda",
                        dtype=torch.int64)
    dist.broadcast(size, src=0)
    count = int(size.item())
    if count == 0:
        return None
    data = raw.cuda() if has_link else torch.empty(count, dtype=torch.uint8, device="cuda")
    dist.broadcast(data, src=0)
    return obj if has_link else torch.load(
        io.BytesIO(data.cpu().numpy().tobytes()), map_location="cpu")


def _plan_record(plan):
    group = plan.cache_groups[0]
    return {
        "id": plan.id,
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
        id=record["id"], tokens=record["tokens"], sources=record["sources"],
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
                command = _broadcast(self.link, self.rank == 0,
                                      _recv(self.link) if self.rank == 0 else None)
                if command["kind"] == "hello":
                    # 头段连上后先发 hello，避免尾段在首个请求前就等满 gloo 超时。
                    print("PP stage1 hello", flush=True)
                    continue
                if command["kind"] == "stop":
                    break
                batch = command["batch"]
                if command["kind"] == "forward":
                    plan = _plan_from_record(command["plan"])
                    hidden = command["hidden"].to("cuda")
                    carry = (command["slots"].to("cuda"), command["lens"].to("cuda"),
                             int(command["ordinal"]))
                    ctx, _ = self.engine.forward_pp(plan, hidden=hidden, carry=carry)
                    self.contexts[batch] = ctx
                elif command["kind"] == "sample":
                    ctx = self.contexts[batch]
                    self.engine.sample(ctx)
                    tokens = self.engine.wait_result(ctx)
                    if self.rank == 0:
                        _send(self.link, {"tokens": tokens,
                                         "next_drafts": self.engine.draft_tokens_for_pp(ctx)})
                elif command["kind"] == "retire":
                    ctx = self.contexts.pop(batch)
                    self.engine.wait_result(ctx, read=False)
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
        _send(self.link, {
            "kind": "forward", "batch": plan.id, "plan": _plan_record(plan),
            "hidden": ctx.hidden.cpu(), "slots": carry[0].cpu(),
            "lens": carry[1].cpu().to(torch.int32),
            "ordinal": int(carry[2])})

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
            if plan.slots:
                ctx, carry = self.engine.forward_pp(plan)
                self.current = ctx
                self.contexts[batch] = ctx
                self._send_forward(plan, ctx, carry)
        elif command.operation == Operation.SAMPLE:
            assert self.current is not None
            if self.context.rank == 0:
                _send(self.link, {"kind": "sample", "batch": batch})
                reply = _recv(self.link)
                sampled = reply["tokens"]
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
