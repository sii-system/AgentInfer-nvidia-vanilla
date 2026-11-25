import argparse
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model, page_size_of
from agent_infer.runtime.config import load


def build_model(config):
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    assert world == config["tp_size"], f"world={world} 与 tp_size={config['tp_size']} 不一致"
    model = Glm53Model(config["model_config"], rank, world, dist.group.WORLD)
    return model, rank, world


def make_caches(model_config, length, batch=1):
    # 冷缓存下位置即槽位；batch>0 时多留一行给批内其余请求。
    layers = model_config["num_hidden_layers"]
    kinds = Glm53Model.layer_kinds(model_config)
    latent_dim = model_config["kv_lora_rank"] + model_config["qk_rope_head_dim"]
    latent = tuple(torch.zeros(length, latent_dim, device="cuda", dtype=torch.bfloat16)
                   for _ in range(layers))
    index_k = tuple(torch.zeros(length, model_config["index_head_dim"], device="cuda",
                                dtype=torch.float8_e4m3fn) for kind in kinds if kind == "full")
    index_scale = tuple(torch.zeros(length, device="cuda", dtype=torch.float32)
                        for kind in kinds if kind == "full")
    return latent, index_k, index_scale


def build_ctx(positions, sample_rows, length):
    # 冷缓存单请求：pack_slots 为恒等映射，ks=0，ke 含当前 token。
    positions = positions.to(torch.int64)
    return SimpleNamespace(
        positions=positions,
        write_rows=positions.clone(),
        pack_slots=torch.arange(length, device="cuda", dtype=torch.int32),
        ks=torch.zeros_like(positions, dtype=torch.int32),
        ke=(positions + 1).to(torch.int32),
        sample_rows=torch.tensor(sample_rows, device="cuda", dtype=torch.int64),
        plan=SimpleNamespace(sample_rows=list(sample_rows)),
    )


def step(model, ids, positions, sample_rows, caches, length):
    logits = model.forward(ids, build_ctx(positions, sample_rows, length), *caches)
    torch.cuda.synchronize()
    return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()

    config = load(args.config)
    model_config = config["model_config"]
    started = time.monotonic()
    model, rank, _ = build_model(config)
    if rank == 0:
        print(f"权重加载: {time.monotonic() - started:.1f}s, "
              f"每卡 {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GiB", flush=True)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(config["tokenizer"] + "/tokenizer.json")
    prompt_ids = tokenizer.encode(args.prompt).ids
    length = len(prompt_ids) + args.tokens + 8
    caches = make_caches(model_config, length)

    started = time.monotonic()
    logits = step(model, torch.tensor(prompt_ids, device="cuda", dtype=torch.int64),
                  torch.arange(len(prompt_ids), device="cuda"),
                  [len(prompt_ids) - 1], caches, length)
    if rank == 0:
        print(f"prefill {len(prompt_ids)} token: {time.monotonic() - started:.1f}s", flush=True)

    produced = [int(logits.argmax(-1)[0])]
    started = time.monotonic()
    for i in range(args.tokens - 1):
        position = len(prompt_ids) + i
        logits = step(model, torch.tensor([produced[-1]], device="cuda", dtype=torch.int64),
                      torch.tensor([position], device="cuda"), [0], caches, length)
        produced.append(int(logits.argmax(-1)[0]))
    if rank == 0:
        print(f"decode {args.tokens - 1} 步: {time.monotonic() - started:.1f}s", flush=True)
        print("输入:", args.prompt)
        print("续写:", tokenizer.decode(produced))
        print("token:", produced)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
