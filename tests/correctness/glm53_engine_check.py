import argparse
from collections import deque

import msgpack
import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.engine.glm53_engine import Glm53Engine
from agent_infer.runtime.config import load


def trajectory(engine, prompts, depth=2, scheduler=None):
    # 走真实池与调度器：验证槽位分配、可见窗口与跨轮复用，而不是直连模型。
    # radix 缓存挂在调度器上，跨轮复用必须传入同一个调度器。
    if scheduler is None:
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
            # forward 只把计算排到 engine.stream 上；读结果前必须与该流对齐，
            # 否则默认流会读到尚未算完的缓冲区（表现为间歇性的非有限值）。
            torch.cuda.current_stream().wait_stream(engine.stream)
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


def check_invariants(steps, label):
    # 每个 token 的可见窗口必须落在本请求自己的槽位里，且包含当前 token
    for step in steps:
        for write, ks, ke in zip(step["write_rows"], step["ks"], step["ke"]):
            window = step["pack_slots"][ks:ke]
            assert write in window, f"{label}: 写入槽位 {write} 不在可见窗口 {ks}:{ke} 内"
            assert len(set(window)) == len(window), f"{label}: 可见窗口含重复槽位"
    # 多请求同批：不同请求的可见窗口不得共享槽位
    for step in steps:
        bounds = sorted(set(step["ks"]))
        if len(bounds) <= 1:
            continue
        spans = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        spans.append((bounds[-1], len(step["pack_slots"])))
        taken = [set(step["pack_slots"][a:b]) for a, b in spans]
        for i in range(len(taken)):
            for j in range(i + 1, len(taken)):
                assert not (taken[i] & taken[j]), f"{label}: 不同请求的可见历史出现槽位重叠"


def prefix_reuse(engine, prompt):
    # 前缀命中要求请求本身超过一个块（block_tokens=64）：RadixTree 按整块匹配，
    # 且 CacheManager 把 matched 对齐到 prefix_alignment(=lcm(1,64)=64)。
    scheduler = engine.cache_pool.scheduler(engine.config)
    first, _ = trajectory(engine, [prompt], scheduler=scheduler)
    second, _ = trajectory(engine, [prompt], scheduler=scheduler)
    return first, second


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
    check_invariants(steps, "首轮")

    # 第二轮提交同样前缀：验证复用路径上的槽位与可见窗口不变式。
    # 注意：当前调度器不保留已结束请求的前缀（首批行数等于 prompt 全长），
    # 因此这里验证的是"第二轮重算"路径，前缀命中路径尚未覆盖。
    again, finals2 = trajectory(engine, [[100, 200, 300], [400, 500, 600, 700]])
    assert all(step["logits_finite"] for step in again), "复用轮出现非有限 logits"
    assert len(finals2) >= 1, "复用轮没有请求正常结束"
    check_invariants(again, "复用轮")
    if rank == 0:
        print(f"复用轮次 {len(again)}，首批行数 {again[0]['rows'] if again else 0}")

    # 前缀命中：200 token 的长 prompt 覆盖 3 个完整块，第二轮应只算未命中的尾部。
    long_prompt = [1000 + i for i in range(200)]
    first, second = prefix_reuse(engine, long_prompt)
    assert all(step["logits_finite"] for step in first + second), "长 prompt 前向出现非有限 logits"
    check_invariants(first, "首次长 prompt")
    check_invariants(second, "命中长 prompt")
    hit_rows = second[0]["rows"] if second else 0
    if rank == 0:
        print(f"长 prompt 首次行数 {first[0]['rows'] if first else 0}，"
              f"第二轮首批行数 {hit_rows}")
    assert hit_rows < len(long_prompt), "第二轮未命中前缀（行数等于 prompt 全长）"

    if rank == 0:
        print(f"槽位总量: {len(engine.latent[0])}")
        print("Engine 级：槽位分配 / 可见窗口 / 多请求隔离 / 正常结束 全部通过")
    dist.barrier()
    engine.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
