import argparse
import time

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model, page_size_of
from agent_infer.runtime.config import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--history", type=int, default=64)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    config = load(args.config)
    model_config = config["model_config"]
    assert world == config["tp_size"], f"world={world} 与 tp_size={config['tp_size']} 不一致"

    started = time.monotonic()
    model = Glm53Model(model_config, rank, world, dist.group.WORLD)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"权重加载完成: {time.monotonic() - started:.1f}s, "
              f"每卡 {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GiB", flush=True)

    kinds = Glm53Model.layer_kinds(model_config)
    page = page_size_of(config)
    tokens, history = args.tokens, args.history
    latent_dim = model_config["kv_lora_rank"] + model_config["qk_rope_head_dim"]
    latent = tuple(torch.zeros(history, latent_dim, device="cuda", dtype=torch.bfloat16)
                   for _ in range(model_config["num_hidden_layers"]))
    index_k = tuple(torch.zeros(history, model_config["index_head_dim"], device="cuda",
                                dtype=torch.float8_e4m3fn)
                    for kind in kinds if kind == "full")
    index_scale = tuple(torch.zeros(history, device="cuda", dtype=torch.float32)
                        for kind in kinds if kind == "full")

    from types import SimpleNamespace

    positions = torch.arange(history - tokens, history, device="cuda", dtype=torch.int64)
    ctx = SimpleNamespace(
        positions=positions,
        write_rows=torch.arange(history - tokens, history, device="cuda", dtype=torch.int64),
        visible=(torch.zeros(tokens, device="cuda", dtype=torch.int32),
                 (positions + 1).to(torch.int32)),
        sample_rows=torch.arange(tokens, device="cuda", dtype=torch.int64),
        plan=SimpleNamespace(sample_rows=list(range(tokens))),
    )
    ids = torch.tensor([100, 200, 300][:tokens], device="cuda", dtype=torch.int64)
    started = time.monotonic()
    logits = model.forward(ids, ctx, latent, index_k, index_scale)
    torch.cuda.synchronize()
    assert tuple(logits.shape) == (tokens, model_config["vocab_size"]), tuple(logits.shape)
    assert torch.isfinite(logits).all(), "真实权重前向出现非有限值"
    if rank == 0:
        print(f"前向完成: {time.monotonic() - started:.1f}s, "
              f"峰值 {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GiB", flush=True)
        print("argmax:", logits.argmax(-1).tolist())
        print("logits 绝对值均值:", float(logits.abs().mean()))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
