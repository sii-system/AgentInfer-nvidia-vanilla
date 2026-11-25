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
        ctx = engine.forward(plan) if plan.slots else None
        if ctx is not None:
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
        # 没有可运行的批次时也要退休，否则 pending 永不排空。
        if pending and (len(pending) >= depth or ctx is None):
            old = pending.popleft()
            scheduler.finish(old.plan, engine.wait_result(old))
    while pending:
        old = pending.popleft()
        scheduler.finish(old.plan, engine.wait_result(old))
    return seen, [msgpack.unpackb(payload, raw=False) for payload in scheduler.drain()]


def synthetic_engine(config, rank, world, group):
    # 用 4 层合成权重替换真实 checkpoint：注意力维度保持真实值（MLA 核按 512 宽编译），
    # 只缩层数与专家数，使调试周期从分钟级降到秒级。
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from glm53_check import build_full_layer, reduced_full_config

    model_config = dict(config["model_config"]) | reduced_full_config()
    config = dict(config) | {"model_config": model_config}

    class SyntheticEngine(Glm53Engine):
        def build_model(self, model_config, rank, world, group):
            model = Glm53Model.__new__(Glm53Model)
            model.config, model.rank, model.world, model.group = model_config, rank, world, group
            model.heads = model_config["num_attention_heads"] // world
            model.local_vocab = model_config["vocab_size"] // world
            model.vocab_start = rank * model.local_vocab
            torch.manual_seed(43)
            model.embedding = torch.randn(model_config["vocab_size"], model_config["hidden_size"],
                                          device="cuda", dtype=torch.bfloat16) * 0.05
            model.lm_head = model.embedding
            model.final_norm = torch.randn(model_config["hidden_size"], device="cuda",
                                           dtype=torch.bfloat16) * 0.1 + 1.0
            model.layers = [build_full_layer(model_config, i, world)
                            for i in range(model_config["num_hidden_layers"])]
            return model

    return SyntheticEngine(config, rank, world, group)


def generate(engine, prompt_ids, count):
    # 单请求 greedy 续写：走完整 Engine 路径，用于与裸张量缓存路径的输出对照。
    scheduler = engine.cache_pool.scheduler(engine.config)
    scheduler.accept(msgpack.packb({"kind": "submit", "api": {
        "uid": "gen", "max_tokens": count, "temperature": 0,
        "ignore_eos": True, "profile": False}, "tokens": list(prompt_ids)}))
    pending, produced = deque(), []
    while scheduler.active or pending:
        plan = scheduler.next()
        ctx = engine.forward(plan) if plan.slots else None
        if ctx is not None:
            engine.sample(ctx)
            pending.append(ctx)
        if pending and (len(pending) >= 2 or ctx is None):
            old = pending.popleft()
            tokens = engine.wait_result(old)
            produced.extend(tokens)
            scheduler.finish(old.plan, tokens)
    while pending:
        old = pending.popleft()
        tokens = engine.wait_result(old)
        produced.extend(tokens)
        scheduler.finish(old.plan, tokens)
    scheduler.drain()
    return produced[:count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    config = load(args.config)
    engine = (synthetic_engine(config, rank, world, dist.group.WORLD) if args.synthetic
              else Glm53Engine(config, rank, world, dist.group.WORLD))

    if args.prompt:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(config["tokenizer"] + "/tokenizer.json")
        prompt_ids = tokenizer.encode(args.prompt).ids
        produced = generate(engine, prompt_ids, args.tokens)
        if rank == 0:
            print("输入:", args.prompt)
            print("续写:", tokenizer.decode(produced))
            print("token:", produced)
        dist.barrier()
        engine.close()
        dist.destroy_process_group()
        return

    steps, finals = trajectory(engine, [[100, 200, 300], [400, 500, 600, 700]])
    assert all(step["logits_finite"] for step in steps), "前向出现非有限 logits"
    if rank == 0:
        print(f"轮次数 {len(steps)}，结束请求数 {len(finals)}")
    assert len(finals) >= 1, "没有任何请求正常结束"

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
