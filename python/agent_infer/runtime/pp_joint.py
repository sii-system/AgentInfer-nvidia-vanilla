import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.runtime.rank_worker import RankWorker
from agent_infer.runtime.pp_bridge import _plan_from_record, _plan_record


class PPJointWorker(RankWorker):
    # 与 SGLang PP 相同：所有段在同一个 distributed world 内，hidden/carry 通过
    # NCCL group 发送，而不是先 D2H 再经 socket。仅 rank0 持有 C++ controller。
    def __init__(self, context, scheduler, engine):
        super().__init__(context)
        self.scheduler, self.engine = scheduler, engine
        self.rank = dist.get_rank()
        self.tp_size = context.world_size
        self.stage = self.rank // self.tp_size
        self.local_rank = self.rank % self.tp_size
        self.gpu_group = context.groups["pp"]
        self.live = {}
        self.sampled = {}
        self.pending = []
        # 只有 rank0 持有 C++ controller；scheduler.finish 需要原生 BatchPlan，
        # 不能用协议里反序列化出的 SimpleNamespace 代替。
        self.plans = {}
        self.trace = bool(int(os.environ.get("PP_TRACE", "0")))

    def mark(self, text):
        if self.trace and self.rank in (0, self.tp_size):
            print(f"PPJ rank {self.rank} {text}", flush=True)

    def execute(self, message):
        from agent_infer._runtime import Operation, WorkerResult

        kind, batch = message["kind"], message.get("batch", 0)
        plan = ctx = None
        if kind == "forward":
            record = message["plan"]
            plan = _plan_from_record(record)
            if plan.tokens:
                rows = len(plan.tokens)
                self.mark(f"forward start batch {batch} rows {rows}")
                if self.stage == 0:
                    ctx, carry = self.engine.forward_pp(plan)
                    # 头段的所有 TP rank 都产生同一份段边界。源 rank 做显式完成同步，
                    # 其余 rank 也必须进入相同顺序的 NCCL broadcast。
                    ctx.done.synchronize()
                hidden = (ctx.hidden if self.stage == 0 else
                          torch.zeros(rows, self.engine.config["model_config"]["hidden_size"], device="cuda",
                                      dtype=torch.bfloat16))
                slots = (carry[0] if self.stage == 0 else
                         torch.zeros(rows, self.engine.config["model_config"]["index_topk"],
                                     device="cuda", dtype=torch.int32))
                lens = (carry[1] if self.stage == 0 else
                        torch.zeros(rows, device="cuda", dtype=torch.int32))
                ordinal = (torch.full((1,), carry[2], device="cuda", dtype=torch.int32)
                           if self.stage == 0 else
                           torch.zeros(1, device="cuda", dtype=torch.int32))
                self.mark(f"hidden broadcast batch {batch}")
                for tensor in (hidden, slots, lens, ordinal):
                    dist.broadcast(tensor, src=0, group=self.gpu_group)
                self.mark(f"hidden done batch {batch}")
                if self.stage == 1:
                    ctx, _ = self.engine.forward_pp(
                        plan, hidden, (slots, lens, int(ordinal[0].item())))
                self.live[batch] = SimpleNamespace(plan=plan, ctx=ctx)
            if self.scheduler is not None:
                need_sample = bool(plan.sample_slots) if plan.tokens else False
                result = WorkerResult(batch, need_sample, self.scheduler.active, [], [])
                self.controller.complete(result)
            return

        if batch not in self.live:
            if self.scheduler is not None:
                self.controller.complete(WorkerResult(batch, False, 0, [], []))
            return
        ctx = self.live[batch].ctx
        if kind == "sample":
            self.mark(f"sample start batch {batch}")
            if self.stage == 1:
                self.engine.sample(ctx)
                self.mark(f"engine sample done batch {batch}")
                tokens = (self.engine.wait_result(ctx, read=True)
                          if self.local_rank == 0 else [])
                self.mark(f"sample wait done batch {batch}")
            else:
                tokens = []
            payload = [tokens]
            dist.broadcast_object_list(payload, src=self.tp_size, group=dist.group.WORLD)
            self.mark(f"sample token broadcast done batch {batch}")
            tokens = payload[0]
            if self.stage == 0:
                tensor = torch.tensor(tokens, device="cuda", dtype=torch.int64)
                self.engine.commit_sampled(ctx, tensor)
                self.mark(f"sample commit done batch {batch}")
            self.sampled[batch] = tokens
            if self.scheduler is not None:
                self.pending.append(batch)
                # C++ controller 的 SAMPLE/RETIRE 都从 WorkerResult.sampled 取本批
                # token；传空列表会让 batch 无法完成，后续命令停在 retire。
                self.controller.complete(WorkerResult(batch, False, self.scheduler.active,
                                                      tokens, []))
                self.mark(f"sample complete done batch {batch}")
            return

        if kind == "retire":
            if self.stage == 1:
                self.engine.wait_result(ctx, read=False)
                self.mark(f"retire wait done batch {batch}")
            sampled = self.sampled[batch]
            if self.scheduler is not None:
                assert self.pending and self.pending.pop(0) == batch
                self.mark(f"retire finish start batch {batch}")
                self.scheduler.finish(self.plans.pop(batch), sampled)
                self.mark(f"retire finish done batch {batch}")
            del self.live[batch], self.sampled[batch]
            if self.scheduler is not None:
                self.controller.complete(WorkerResult(batch, False, self.scheduler.active,
                                                      sampled, self.scheduler.drain()))
                self.mark(f"retire complete done batch {batch}")
            return
        raise ValueError(f"未知 PP 命令 {kind}")

    def run(self, controller):
        from agent_infer._runtime import Operation

        self.controller = controller
        if controller is not None:
            controller.ready()
        while True:
            command = controller.next() if controller is not None else None
            if command is not None and command.operation == Operation.FORWARD:
                for payload in command.inputs:
                    self.scheduler.accept(payload)
                plan = self.scheduler.next()
                assert plan.id == command.batch_id
                self.plans[command.batch_id] = plan
                message = {"kind": "forward", "batch": command.batch_id,
                           "plan": _plan_record(plan)}
            elif command is not None and command.operation == Operation.SAMPLE:
                message = {"kind": "sample", "batch": command.batch_id}
            elif command is not None and command.operation == Operation.RETIRE:
                message = {"kind": "retire", "batch": command.batch_id}
            elif command is not None and command.operation == Operation.STOP:
                message = {"kind": "stop"}
            elif command is not None:
                message = {"kind": "idle"}
            else:
                message = None
            messages = [message]
            dist.broadcast_object_list(messages, src=0, group=dist.group.WORLD)
            message = messages[0]
            if message["kind"] not in ("idle", "stop"):
                self.mark(f"command {message['kind']} batch {message.get('batch')}")
            if message["kind"] == "stop":
                break
            if message["kind"] == "idle":
                continue
            self.execute(message)

    def close(self):
        self.engine.close()
        self.live.clear()
        self.sampled.clear()
        self.pending.clear()
        self.plans.clear()
