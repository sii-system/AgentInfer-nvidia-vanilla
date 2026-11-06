import argparse
from collections import deque
import json
import os

import msgpack
import torch
import torch.distributed as dist

from agent_infer.models.vanilla_model import random_model
from agent_infer.runtime.config import load
from agent_infer.runtime.engine.vanilla_engine import VanillaEngine


def trajectory(engine, depth, batch=1):
    scheduler = engine.cache_pool.scheduler(engine.config)
    for i in range(batch):
        scheduler.accept(msgpack.packb({"kind": "submit", "api": {"uid": f"check-{i}", "max_tokens": 6,
            "temperature": 0, "ignore_eos": True, "profile": True},
            "tokens": [100, 200, 300] if i == 0 else list(range(400, 422))}))
    pending, rows = deque(), []

    def retire():
        ctx = pending.popleft()
        scheduler.finish(ctx.plan, engine.wait_result(ctx))

    while scheduler.active or pending:
        plan = scheduler.next()
        ctx = engine.forward(plan) if plan.slots else None
        if depth == 0 and ctx is not None and plan.sample_slots:
            with torch.cuda.stream(engine.stream):
                rows.append(ctx.logits.cpu())
        if pending and (len(pending) >= depth or ctx is None):
            retire()
        if ctx is not None:
            engine.sample(ctx)
            pending.append(ctx)
            if depth == 0:
                retire()
    finals = [data for payload in scheduler.drain() if (data := msgpack.unpackb(payload, raw=False))["finish_reason"]]
    assert len(finals) == batch
    final = finals[-1]
    active = peak = 0
    for name, _ in final["trace"]["events"]:
        active += int(name.startswith("batch_begin:")) - int(name.startswith("batch_end:"))
        peak = max(peak, active)
    assert active == 0 and peak == (1 if depth == 0 else 3)
    outputs = {data["uid"]: data["runtime"]["output_ids"] for data in finals}
    return outputs["check-0"] if batch == 1 else outputs, torch.cat(rows) if rows else None


def fixed_history_logits(engine, history):
    rows = []
    for end in range(3, len(history) + 1):
        scheduler = engine.cache_pool.scheduler(engine.config)
        scheduler.accept(msgpack.packb({"kind": "submit", "api": {"uid": "fixed", "max_tokens": 1,
            "temperature": 0, "ignore_eos": True}, "tokens": history[:end]}))
        ctx = engine.forward(scheduler.next())
        with torch.cuda.stream(engine.stream):
            rows.append(ctx.logits.cpu())
        engine.sample(ctx)
        scheduler.finish(ctx.plan, engine.wait_result(ctx))
        assert scheduler.active == 0
    return torch.cat(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--baseline", default="tmp/vanilla-baseline.pt")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    group = dist.new_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    config = load(args.config)
    config.update(tp_size=world, num_pages=16, max_requests=2, max_batch_size=2, max_batch_tokens=16)
    engine = VanillaEngine(config, rank, world, group)
    try:
        synchronous, decode_logits = trajectory(engine, 0)
        asynchronous, _ = trajectory(engine, 2)
        assert synchronous == asynchronous
        graphs = engine.decode_graphs
        assert graphs, "本检查需要启用 decode_cuda_graph"
        engine.decode_graphs = {}
        try:
            eager_batch, eager_logits = trajectory(engine, 0, batch=2)
        finally:
            engine.decode_graphs = graphs
        graph_batch, _ = trajectory(engine, 2, batch=2)
        assert graph_batch == eager_batch
        assert graphs[1].replays > 0 and graphs[2].replays > 0
        baseline = torch.load(args.baseline, weights_only=True) if world > 1 else None
        history = [100, 200, 300] + (baseline["tokens"] if baseline else synchronous)[:-1]
        logits = fixed_history_logits(engine, history) if world > 1 else decode_logits
        if world == 1:
            reference = random_model(config["model_config"]).cuda().eval()
            with torch.inference_mode():
                expected = reference(torch.tensor([history], device="cuda"), use_cache=False).logits[0, 2:].float().cpu()
            torch.testing.assert_close(logits, expected, atol=0.15, rtol=0.03)
            del reference
            torch.save({"tokens": synchronous, "logits": logits}, args.baseline)
        else:
            torch.testing.assert_close(logits, baseline["logits"], atol=0.15, rtol=0.03)
            expected = baseline["logits"]
        if rank == 0:
            print(json.dumps({"tp_size": world, "tokens": synchronous,
                              "sync_async_equal": True, "peak_inflight": 3, "reference_passed": True,
                              "eager_graph_equal": True, "graph_replays": {b: g.replays for b, g in graphs.items()},
                              "max_logit_error": (logits - expected).abs().max().item()}))
    finally:
        engine.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
