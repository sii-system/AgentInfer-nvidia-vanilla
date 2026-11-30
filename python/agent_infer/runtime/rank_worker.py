from abc import ABC, abstractmethod
import argparse
from collections import deque
from datetime import timedelta
import os
import signal
import statistics
import time


class StepTrace:
    """`GLM53_STEP_TRACE=1` 时的逐步计时，定位每 token 的非 GPU 时间。

    每个 decode step 在实例执行器里是 FORWARD → SAMPLE → RETIRE 三条命令。
    只记录 rank0 拿到命令、执行、回写的时戳与 plan 形状，不参与任何决策，也
    不改变提交顺序；默认关闭时零开销。
    """

    def __init__(self, report_every=400):
        self.rows = []
        self.report_every = report_every
        self.reported = 0

    def add(self, label, begin, exec_begin, exec_end, end, rows, extend):
        self.rows.append((label, begin, exec_begin, exec_end, end, rows, extend))
        forwards = sum(1 for row in self.rows if row[0] == "FORWARD")
        if forwards - self.reported >= self.report_every:
            self.reported = forwards
            self.report()

    def report(self):
        """单次遍历：每个 FORWARD 到下一个 FORWARD 之间算一个 step。"""
        intervals, decode_intervals, extend_walls = [], [], []
        waits, execs, tails, decode_rows = [], [], [], []
        pending = None
        for label, begin, exec_begin, exec_end, end, rows, extend in self.rows:
            if label == "FORWARD":
                if pending is not None:
                    p_begin, p_exec, p_exec_end, p_tail, p_extend = pending
                    span = (begin - p_begin) * 1000.0
                    intervals.append(span)
                    execs.append((p_exec_end - p_exec) * 1000.0)
                    waits.append((p_exec - p_begin) * 1000.0)
                    tails.append(p_tail * 1000.0)
                    if p_extend:
                        extend_walls.append(span)
                    else:
                        decode_intervals.append(span)
                        decode_rows.append(rows)
                # SAMPLE/RETIRE 阻塞在 GPU 完成上的时间由此累计。
                pending = (begin, exec_begin, exec_end, 0.0, extend)
            elif pending is not None:
                pending = (pending[0], pending[1], pending[2],
                           pending[3] + (end - begin), pending[4])
        if len(intervals) < 4:
            return

        def line(values):
            if not values:
                return "n/a"
            ordered = sorted(values)
            return (f"mean={statistics.mean(ordered):.2f} "
                    f"median={statistics.median(ordered):.2f} "
                    f"p90={ordered[int(len(ordered) * 0.9)]:.2f} "
                    f"max={ordered[-1]:.2f}")

        total = sum(intervals)
        print(f"[step-trace] steps={len(intervals)} interval {line(intervals)} | "
              f"decode steps={len(decode_intervals)} {line(decode_intervals)} | "
              f"prefill steps={len(extend_walls)} {line(extend_walls)} "
              f"wall_share={100.0 * sum(extend_walls) / total:.1f}% | "
              f"forward_exec {line(execs)} | sample+retire {line(tails)} | "
              f"cmd_wait {line(waits)}", flush=True)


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
        self.plan_rows, self.plan_extend = 0, False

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
            self.plan_rows = len(plan.slots) if plan.slots else 0
            self.plan_extend = any(token >= 0 for token in plan.tokens)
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

        trace = (StepTrace(int(os.environ.get("GLM53_STEP_TRACE_INTERVAL", "400")))
                 if self.context.rank == 0
                 and os.environ.get("GLM53_STEP_TRACE") == "1" else None)
        controller.ready()
        try:
            self._loop(controller, trace)
        finally:
            if trace is not None:
                trace.report()

    def _loop(self, controller, trace):
        from agent_infer._runtime import Operation

        while True:
            begin = time.perf_counter()
            command = controller.next() if self.context.rank == 0 else controller.receive()
            if command.operation == Operation.STOP:
                break
            if command.operation == Operation.IDLE:
                time.sleep(0.001)
                continue
            exec_begin = time.perf_counter()
            result = self.execute(command)
            exec_end = time.perf_counter()
            if self.context.rank == 0:
                controller.complete(result)
            if trace is not None:
                label = ("FORWARD" if command.operation == Operation.FORWARD else
                         "SAMPLE" if command.operation == Operation.SAMPLE else
                         "RETIRE")
                trace.add(label, begin, exec_begin, exec_end, time.perf_counter(),
                          self.plan_rows, self.plan_extend)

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
