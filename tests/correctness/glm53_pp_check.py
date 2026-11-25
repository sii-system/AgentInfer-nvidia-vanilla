import argparse
import pathlib
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.config import load

# PP 的两段各自是独立实例（各自一个 torchrun 与 TP 宽度）。单作业内用
# dist.new_group 切 NCCL 子组在本环境不可用：8 卡作业里对 4-rank 子组做一次
# all_reduce 即报 ncclRemoteError（torch 2.14.1 / NCCL 2.30.7 / 8xH200）。
#
# 本脚本先只验证数值链路：stage0 把 hidden 与 top-k 落盘，stage1 读取后跑完
# 剩余层并给出 argmax，与 TP8 单段的参考 argmax 对照。段边界不做流水。

# TP8 单段、真实权重、greedy 续写 "The capital of France is" 的首个 token
REFERENCE_FIRST = 12089


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--role", choices=["stage0", "stage1"], required=True)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--split", type=int, default=41)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--boundary", default="tmp/glm53/pp-boundary")
    parser.add_argument("--history", type=int, default=0, help="缓存长度，0 表示按 prompt 长度")
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    assert world == args.tp, f"每个实例的卡数应等于 TP 宽度 {args.tp}，实际 {world}"
    config = load(args.config)
    model_config = config["model_config"]
    total_layers = model_config["num_hidden_layers"]
    start, end = (0, args.split) if args.role == "stage0" else (args.split, total_layers)

    started = time.monotonic()
    model = Glm53Model(model_config, rank, world, dist.group.WORLD,
                       start_layer=start, end_layer=end)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"{args.role} 权重就绪 {time.monotonic() - started:.1f}s, "
              f"层区间 [{start},{end}), 每卡 {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GiB",
              flush=True)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(config["tokenizer"] + "/tokenizer.json")
    prompt_ids = tokenizer.encode(args.prompt).ids
    rows = len(prompt_ids)
    # 缓存长度单独可调：用于判断它与 socket 版的数值差异是否相关。
    span = rows if args.history <= 0 else args.history
    positions = torch.arange(rows, device="cuda", dtype=torch.int64)
    ctx = SimpleNamespace(
        positions=positions, write_rows=positions.clone(),
        pack_slots=torch.arange(span, device="cuda", dtype=torch.int32),
        ks=torch.zeros(rows, device="cuda", dtype=torch.int32),
        ke=(positions + 1).to(torch.int32),
        sample_rows=torch.tensor([rows - 1], device="cuda", dtype=torch.int64),
        plan=SimpleNamespace(sample_rows=[rows - 1]))

    kinds = Glm53Model.layer_kinds(model_config)
    latent_dim = model_config["kv_lora_rank"] + model_config["qk_rope_head_dim"]
    full_count = sum(1 for kind in kinds if kind == "full")
    latent = tuple(torch.zeros(span, latent_dim, device="cuda", dtype=torch.bfloat16)
                   for _ in range(total_layers))
    index_k = tuple(torch.zeros(span, model_config["index_head_dim"], device="cuda",
                                dtype=torch.float8_e4m3fn) for _ in range(full_count))
    index_scale = tuple(torch.zeros(span, device="cuda", dtype=torch.float32)
                        for _ in range(full_count))

    boundary = pathlib.Path(args.boundary)
    if args.role == "stage0":
        ids = torch.tensor(prompt_ids, device="cuda", dtype=torch.int64)
        x, carry = model.forward_layers(model.embed(ids), ctx, latent, index_k, index_scale,
                                        start, end, (None, None, 0))
        torch.cuda.synchronize()
        assert carry[0] is not None, "stage0 应产出 top-k 供下一段继承"
        if rank == 0:
            boundary.mkdir(parents=True, exist_ok=True)
            # 段边界只传一份：hidden 与 top-k 在所有 TP rank 上相同。
            torch.save({"hidden": x.cpu(), "slots": carry[0].cpu(),
                        "lens": carry[1].cpu().to(torch.int32),
                        "ordinal": torch.tensor([carry[2]], dtype=torch.int32)},
                       boundary / "stage0.pt")
            print(f"stage0 已写出边界数据: hidden {tuple(x.shape)}, "
                  f"slots {tuple(carry[0].shape)}", flush=True)
    else:
        payload = torch.load(boundary / "stage0.pt", map_location="cuda")
        x = payload["hidden"].to("cuda")
        carry = (payload["slots"].to("cuda"), payload["lens"].to("cuda"),
                 int(payload["ordinal"][0]))
        x, _ = model.forward_layers(x, ctx, latent, index_k, index_scale, start, end, carry)
        logits = model.lm_head_logits(model.norm(x[ctx.sample_rows], model.final_norm))
        token = int(logits.argmax(-1)[0])
        if rank == 0:
            print(f"stage1 首个 token: {token}（TP8 参考 {REFERENCE_FIRST}）", flush=True)
            assert token == REFERENCE_FIRST, "PP2xTP4 与 TP8 单段输出不一致"
            print("PP2xTP4 与 TP8 单段一致: OK", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
