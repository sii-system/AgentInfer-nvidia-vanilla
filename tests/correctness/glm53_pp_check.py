import argparse
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model, page_size_of
from agent_infer.runtime.config import load

# 已知参考输出：TP8 单段、真实权重、greedy 续写 "The capital of France is" 的前 4 个 token
REFERENCE = [12089, 13, 31008, 504]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--tp", type=int, default=4, help="每段的 TP 宽度；总卡数 = tp * 段数")
    parser.add_argument("--split", type=int, default=41, help="第二段的起始层")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=4)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    config = load(args.config)
    model_config = config["model_config"]
    stages = world // args.tp
    assert stages * args.tp == world, f"world={world} 必须是 tp={args.tp} 的整数倍"
    stage, tp_rank = rank // args.tp, rank % args.tp
    tp_group = dist.new_group(list(range(stage * args.tp, (stage + 1) * args.tp)))
    # 段间只由两个 0 号 rank 通信，用专用 2-rank 组，避免与 world 组的 barrier 交错。
    boundary_group = dist.new_group([0, args.tp])

    start, end = (0, args.split) if stage == 0 else (args.split, model_config["num_hidden_layers"])
    started = time.monotonic()
    model = Glm53Model(model_config, tp_rank, args.tp, tp_group,
                       start_layer=start, end_layer=end)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"stage0 权重就绪 {time.monotonic() - started:.1f}s, "
              f"每卡 {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GiB", flush=True)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(config["tokenizer"] + "/tokenizer.json")
    prompt_ids = tokenizer.encode(args.prompt).ids
    history = len(prompt_ids) + args.tokens + 8
    cache_layers = model_config["num_hidden_layers"]
    kinds = Glm53Model.layer_kinds(model_config)
    latent_dim = model_config["kv_lora_rank"] + model_config["qk_rope_head_dim"]
    full_count = sum(1 for kind in kinds if kind == "full")

    # 每段都持有全部层的缓存视图：层号是全局的，写入位置也按全局层号编排。
    latent = tuple(torch.zeros(history, latent_dim, device="cuda", dtype=torch.bfloat16)
                   for _ in range(cache_layers))
    index_k = tuple(torch.zeros(history, model_config["index_head_dim"], device="cuda",
                                dtype=torch.float8_e4m3fn) for _ in range(full_count))
    index_scale = tuple(torch.zeros(history, device="cuda", dtype=torch.float32)
                        for _ in range(full_count))

    produced = []
    boundary_ms = []
    for step in range(args.tokens):
        if step == 0:
            positions = torch.arange(len(prompt_ids), device="cuda", dtype=torch.int64)
            rows = positions
            ids = torch.tensor(prompt_ids, device="cuda", dtype=torch.int64)
            sample_rows = [len(prompt_ids) - 1]
        else:
            position = torch.tensor([len(prompt_ids) + step - 1], device="cuda", dtype=torch.int64)
            positions, rows = position, position
            ids = torch.tensor([produced[-1]], device="cuda", dtype=torch.int64)
            sample_rows = [0]
        ctx = SimpleNamespace(
            positions=positions, write_rows=rows.clone(),
            pack_slots=torch.arange(history, device="cuda", dtype=torch.int32),
            ks=torch.zeros(len(positions), device="cuda", dtype=torch.int32),
            ke=(positions + 1).to(torch.int32),
            sample_rows=torch.tensor(sample_rows, device="cuda", dtype=torch.int64),
            plan=SimpleNamespace(sample_rows=sample_rows))

        if stage == 0:
            x = model.embed(ids)
            x, carry = model.forward_layers(x, ctx, latent, index_k, index_scale,
                                            start, end, (None, None, 0))
            # 段间只传一份：hidden 与 top-k 在所有 TP rank 上相同，由 0 号 rank 发出。
            if tp_rank == 0:
                # 段间按固定顺序发四份：hidden、top-k 槽位、有效长度、full 层序号。
                for tensor in (x.detach().contiguous(), carry[0].contiguous(),
                               carry[1].to(torch.int32).contiguous(),
                               torch.tensor([carry[2]], device="cuda", dtype=torch.int32)):
                    dist.send(tensor, dst=args.tp, group=boundary_group)
            dist.barrier(group=tp_group)
        else:
            if tp_rank == 0:
                x = torch.empty(len(positions), model_config["hidden_size"],
                                device="cuda", dtype=torch.bfloat16)
                dist.recv(x, src=0, group=boundary_group)
                slots = torch.empty(len(positions), model_config["index_topk"],
                                    device="cuda", dtype=torch.int32)
                dist.recv(slots, src=0, group=boundary_group)
                lens = torch.empty(len(positions), device="cuda", dtype=torch.int32)
                dist.recv(lens, src=0, group=boundary_group)
                ordinal = torch.empty(1, device="cuda", dtype=torch.int32)
                dist.recv(ordinal, src=0, group=boundary_group)
                carry = (slots, lens, int(ordinal[0]))
            else:
                x = torch.empty(len(positions), model_config["hidden_size"],
                                device="cuda", dtype=torch.bfloat16)
                slots = torch.empty(len(positions), model_config["index_topk"],
                                    device="cuda", dtype=torch.int32)
                lens = torch.empty(len(positions), device="cuda", dtype=torch.int32)
                carry = (slots, lens, 0)
                ordinal = torch.empty(1, device="cuda", dtype=torch.int32)
            # 段内广播：hidden 与 top-k 在所有 TP rank 上一致。
            for tensor in (x, slots, lens, ordinal):
                dist.broadcast(tensor, src=stage * args.tp, group=tp_group)
            carry = (slots, lens, int(ordinal[0]))
            x, _ = model.forward_layers(x, ctx, latent, index_k, index_scale,
                                        start, end, carry)
            normed = model.norm(x[ctx.sample_rows], model.final_norm)
            logits = model.lm_head_logits(normed)
            token = int(logits.argmax(-1)[0])
            token_tensor = torch.tensor([token], device="cuda", dtype=torch.int64)
            dist.broadcast(token_tensor, src=stage * args.tp, group=tp_group)
            produced.append(int(token_tensor[0]))
        dist.barrier(group=tp_group)

    if rank == world - 1:
        print("输入:", args.prompt)
        print("续写:", tokenizer.decode(produced))
        print("token:", produced, "参考:", REFERENCE[:len(produced)])
        assert produced == REFERENCE[:len(produced)], "PP 两段输出与单段参考不一致"
        print(f"PP{tp_rank and 0 or 2}×TP{args.tp} 与 TP8 单段逐 token 一致")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
