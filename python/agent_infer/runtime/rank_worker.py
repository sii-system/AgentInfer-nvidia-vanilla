from abc import ABC, abstractmethod
import argparse
from collections import deque
from datetime import timedelta
import signal
import time


class RankWorker(ABC):
    def __init__(self, context):
        self.context = context

    @abstractmethod
    def execute(self, command):
        pass

    @abstractmethod
    def run(self, controller):
        pass

    @abstractmethod
    def close(self):
        pass


class VanillaDPTPRankWorker(RankWorker):
    def __init__(self, context, scheduler, engine, accept=None):
        super().__init__(context)
        self.scheduler, self.engine = scheduler, engine
        self.accept = scheduler.accept if accept is None else accept
        self.contexts, self.pending, self.current = {}, deque(), None

    def execute(self, command):
        from agent_infer._runtime import Operation, WorkerResult

        scheduler, batch = self.scheduler, command.batch_id
        sampled = []
        if command.operation == Operation.FORWARD:
            assert self.current is None
            for payload in command.inputs:
                self.accept(payload)
            plan = scheduler.next()
            assert plan.id == batch, "Scheduler 与实例执行轮次不一致"
            if plan.slots:
                self.current = self.engine.forward(plan)
                self.contexts[batch] = self.current
        elif command.operation == Operation.RETIRE:
            assert self.pending and self.pending[0] == batch
            ctx = self.contexts[batch]
            result = self.engine.wait_result(ctx, read=self.context.rank == 0)
            sampled = result if self.context.rank == 0 else command.sampled
            scheduler.finish(ctx.plan, sampled)
            self.pending.popleft()
            del self.contexts[batch]
        elif command.operation == Operation.SAMPLE:
            assert self.current is not None and self.current.plan.id == batch
            self.engine.sample(self.current)
            self.pending.append(batch)
            self.current = None
        else:
            raise ValueError(f"Worker 不支持命令 {command.operation}")
        outputs = scheduler.drain()
        if self.context.rank == 0:
            return WorkerResult(batch, self.current is not None, scheduler.active, sampled, outputs)

    def run(self, controller):
        from agent_infer._runtime import Operation

        controller.ready()
        while True:
            command = controller.next() if self.context.rank == 0 else controller.receive()
            if command.operation == Operation.STOP:
                break
            if command.operation == Operation.IDLE:
                time.sleep(0.001)
                continue
            result = self.execute(command)
            if self.context.rank == 0:
                controller.complete(result)

    def close(self):
        self.engine.close()
        self.contexts.clear()
        self.pending.clear()
        self.current = None


def main():
    import torch
    import torch.distributed as dist

    from agent_infer.runtime.build import build_rank, validate_dp_tp
    from agent_infer.runtime.config import load
    from agent_infer.runtime.topology import RankContext

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    config = load(parser.parse_args().config)
    validate_dp_tp(config)
    context = RankContext.from_environment(config)
    torch.set_num_threads(2)
    torch.cuda.set_device(context.local_rank)
    # 首次请求会触发 flashinfer/JIT 编译，可能超过5分钟；控制组等待必须覆盖
    # 这次预热，否则尾段会在第一个段边界前被 gloo 超时杀死。
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    if config.get("pp_joint", False):
        # 与 SGLang 同构：一个 8-rank world，两段各有自己的 TP NCCL group，段间
        # hidden 用 PP NCCL group。所有 rank 按同一顺序创建两个 TP 子组。
        global_rank, world = context.rank, context.world_size
        tp = config["tp_size"]
        assert config.get("pp_size", 1) == 2 and world == tp * 2
        gpu_group = dist.new_group(ranks=list(range(world)), backend="nccl")
        groups = [dist.new_group(ranks=list(range(stage * tp, (stage + 1) * tp)),
                                 backend="nccl") for stage in range(2)]
        stage, local_rank = global_rank // tp, global_rank % tp
        context = RankContext(context.instance_id, local_rank, context.local_rank,
                              tp, {"control": dist.group.WORLD,
                                   "pp": gpu_group, "tp": groups[stage]})
        layers = config["model_config"]["num_hidden_layers"]
        split = config["split_layer"]
        config = config | {"pp_stage": stage,
                           "start_layer": 0 if stage == 0 else split,
                           "end_layer": split if stage == 0 else layers}
    else:
        context.groups.update(control=dist.group.WORLD, tp=dist.new_group(backend="nccl"))
    worker, controller = build_rank(config, context)

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        worker.run(controller)
    finally:
        if controller is not None and context.rank == 0:
            controller.close()
        worker.close()
        if controller is not None and context.rank != 0:
            controller.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
