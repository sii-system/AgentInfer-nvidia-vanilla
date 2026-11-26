import argparse
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.config import load


def caches(model_config, length):
    layers = model_config["num_hidden_layers"]
    kinds = Glm53Model.layer_kinds(model_config)
    latent_dim = model_config["kv_lora_rank"] + model_config["qk_rope_head_dim"]
    latent = tuple(torch.zeros(length, latent_dim, device="cuda", dtype=torch.bfloat16)
                   for _ in range(layers))
    index_k = tuple(torch.zeros(length, model_config["index_head_dim"], device="cuda",
                                dtype=torch.float8_e4m3fn)
                    for kind in kinds if kind == "full")
    index_scale = tuple(torch.zeros(length, device="cuda", dtype=torch.float32)
                        for kind in kinds if kind == "full")
    return latent, index_k, index_scale


def ctx_for(begin, rows, history):
    positions = torch.arange(begin, begin + rows, device="cuda", dtype=torch.int64)
    return SimpleNamespace(
        positions=positions,
        write_rows=positions.clone(),
        pack_slots=torch.arange(history, device="cuda", dtype=torch.int32),
        ks=torch.zeros_like(positions, dtype=torch.int32),
        ke=(positions + 1).to(torch.int32),
        sample_rows=torch.tensor([rows - 1], device="cuda", dtype=torch.int64),
        plan=SimpleNamespace(sample_rows=[rows - 1]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--length", type=int, default=81920)
    parser.add_argument("--chunk", type=int, default=4096)
    args = parser.parse_args()

    config = load(args.config)
    model_config = config["model_config"]
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    model = Glm53Model(model_config, rank, world, dist.group.WORLD)
    latent, index_k, index_scale = caches(model_config, args.length)
    vocab = model_config["vocab_size"]
    generator = torch.Generator(device="cuda").manual_seed(20261106)

    # 先跑一个短块把 JIT/workspace 预热掉，再对稳态块做 profiler。
    warm = torch.randint(0, vocab, (args.chunk,), device="cuda", generator=generator)
    model.forward(warm, ctx_for(0, args.chunk, args.chunk), latent, index_k, index_scale)
    torch.cuda.synchronize()

    begin = args.length - args.chunk
    ids = torch.randint(0, vocab, (args.chunk,), device="cuda", generator=generator)
    ctx = ctx_for(begin, args.chunk, begin + args.chunk)
    torch.cuda.synchronize()
    started = time.monotonic()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=False) as profile:
        model.forward(ids, ctx, latent, index_k, index_scale)
        torch.cuda.synchronize()
    if rank == 0:
        print(f"块 {args.chunk} token（历史 {begin}）耗时: "
              f"{time.monotonic() - started:.2f}s", flush=True)
        print(profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=25),
              flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
