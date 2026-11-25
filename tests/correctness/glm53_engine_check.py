import argparse
from collections import deque

import msgpack
import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.engine.glm53_engine import Glm53Engine
from agent_infer.runtime.config import load


def trajectory(engine, prompts, depth=2):
    # 走真实池与调度器：验证槽位分配、可见窗口与跨轮复用，而不是直连模型。
    scheduler = engine.cache_pool.scheduler(engine.config)
    for i, tokens in enumerate(prompts):
        scheduler.accept(msgpack.packb({"kind": "submit", "api": {
            "uid": f"check-{i}", "max_tokens": 4, "temperature": 0,
            "ignore_eos": True, "profile": False}, "tokens": tokens}))
    pending, seen = deque(), []
    while scheduler.active or pending:
        plan = scheduler.next()
        if not plan.slots:
            continue
        ctx = engine.forward(plan)
        seen.append({
            "rows": len(plan.tokens),
            "write_rows": ctx.write_rows.tolist(),
            "pack_slots": ctx.pack_slots.tolist(),
            "ks": ctx.ks.tolist(),
            "ke": ctx.ke.tolist(),
            "logits_finite": bool(torch.isfinite(ctx.logits).all()) if ctx.logits.numel() else True,
        })
        engine.sample(ctx)
        pending.append(ctx)
        if len(pending) >= depth:
            old = pending.popleft()
            scheduler.finish(old.plan, engine.wait_result(old))
    while pending:
        old = pending.popleft()
        scheduler.finish(old.plan, engine.wait_result(old))
    return seen, [msgpack.unpackb(payload, raw=False) for payload in scheduler.drain()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    args = parser.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    config = load(args.config)
    engine = Glm53Engine(config, rank, world, dist.group.WORLD)

    steps, finals = trajectory(engine, [[100, 200, 300], [400, 500, 600, 700]])
    assert all(step["logits_finite"] for step in steps), "前向出现非有限 logits"
    assert finals and all(item["finish_reason"] for item in finals), "请求没有正常结束"

    # 每个 token 的可见窗口必须落在本请求自己的槽位里，且包含当前 token
    for step in steps:
        for write, ks, ke in zip(step["write_rows"], step["ks"], step["ke"]):
            window = step["pack_slots"][ks:ke]
            assert write in window, f"写入槽位 {write} 不在可见窗口 {ks}:{ke} 内"
            assert len(set(window)) == len(window), "可见窗口含重复槽位"

    # 多请求同批：不同请求的可见窗口不得共享槽位
    for step in steps:
        if len(set(step["ks"])) <= 1:
            continue
        bounds = sorted(set(step["ks"]))
        spans = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        spans.append((bounds[-1], len(step["pack_slots"])))
        seen_slots = [set(step["pack_slots"][a:b]) for a, b in spans]
        for i in range(len(seen_slots)):
            for j in range(i + 1, len(seen_slots)):
                assert not (seen_slots[i] & seen_slots[j]), "不同请求的可见历史出现槽位重叠"

    if rank == 0:
        print(f"轮次数: {len(steps)}，槽位总量: {len(engine.latent[0])}")
        print("Engine 级：槽位分配 / 可见窗口 / 多请求隔离 / 正常结束 全部通过")
    dist.barrier()
    engine.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
