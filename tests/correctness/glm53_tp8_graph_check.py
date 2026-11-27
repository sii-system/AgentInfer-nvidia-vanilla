"""GLM-5.3 TP8/B8 实际 eager 与 decode CUDA graph 的逐 token 对照。

测试要求真实 checkpoint、8 个 H200 rank 和已安装的 FlashMLA/HPC 后端；
C++ scheduler、页表、模型权重、pinned metadata、NCCL、采样均为真实路径。
只生成 16 个 token，不是长上下文性能验收，也不启用 speculative decoding。
"""
import os

import torch.distributed as dist

from agent_infer.runtime.config import load
from agent_infer.runtime.engine.glm53_engine import Glm53Engine
from glm53_decode_profile import init_distributed, prefill_prompts, submit


def run_batch(engine, scheduler, prompts, prefix, use_graph, saved_graphs):
    # 只在测试驱动的串行阶段选择路径，保留被捕获的图及其所有 Tensor。
    # 不改变算子、权重、真实 plan 或生产默认配置。
    engine.decode_graphs = saved_graphs if use_graph else {}
    slots = [submit(scheduler, f"{prefix}-{i}", prompt, 16) for i, prompt in enumerate(prompts)]
    outputs = {slot: [] for slot in slots}
    while scheduler.active:
        plan = scheduler.next()
        if not plan.slots:
            continue
        is_decode = len(plan.tokens) > 0 and all(t < 0 for t in plan.tokens)
        if use_graph and is_decode:
            assert engine.decode_graph_for(plan) is not None, "纯 decode 没有实际选择 graph"
        ctx, _ = engine.forward_pp(plan)
        engine.sample(ctx)
        result = engine.wait_result(ctx)
        assert len(result) == len(ctx.plan.sample_slots)
        for slot, token in zip(ctx.plan.sample_slots, result):
            outputs[slot].append(token)
        scheduler.finish(ctx.plan, result)
    for payload in scheduler.drain():
        import msgpack
        msgpack.unpackb(payload, raw=False)
    assert all(len(tokens) == 16 for tokens in outputs.values()), "8 个请求的输出长度不满足预期"
    engine.decode_graphs = saved_graphs
    return [outputs[slot] for slot in slots]


def main():
    os.environ.setdefault("GLM53_FLASHMLA", "1")
    os.environ.setdefault("GLM53_MOE_HPC", "1")
    os.environ.setdefault("GLM53_DCP_RS_MERGE", "0")
    rank, world, group = init_distributed()
    assert world == 8, "此对标要求真实 TP8"
    config = load("configs/glm53-tp8-dcp8.yaml")
    config = config | {"start_layer": 0, "end_layer": 78, "pending_limit": 1,
                       "decode_cuda_graph": True, "decode_graph_quota": 82944,
                       "decode_graph_batch_sizes": [8]}
    engine = Glm53Engine(config, rank, world, group)
    scheduler = engine.cache_pool.scheduler(config)
    saved_graphs = engine.decode_graphs
    prompts = prefill_prompts(8, config["model_config"]["vocab_size"], 4, 11)
    try:
        graph = saved_graphs[8]
        before = graph.replays
        expected = run_batch(engine, scheduler, prompts, "b8-eager", False, saved_graphs)
        actual = run_batch(engine, scheduler, prompts, "b8-graph", True, saved_graphs)
        assert graph.replays > before, "第二个 B8 批次没有触发 replay"
        assert actual == expected, f"B8 eager 与 graph tokens 不一致:\n{expected}\n{actual}"
        if rank == 0:
            print(f"TP8/B8 逐 token 对照: OK; replay_steps={graph.replays - before}", flush=True)
            print(f"tokens={actual}", flush=True)
    finally:
        engine.decode_graphs = saved_graphs
        engine.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
