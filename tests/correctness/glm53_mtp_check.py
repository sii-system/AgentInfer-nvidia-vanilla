# MTP 验收：主模型 greedy 与 MTP 投机解码对照。
#
# 注意：MTP 层的历史 KV 行目前没有写入路径（只有 draft 位置会写），而 draft 的
# 可见窗口覆盖全历史，因此 MTP 注意力对历史读到的是全零。这使下文的接受率只能
# 视为下界，不能用来证明 MTP 层体完整工作。

import argparse
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.config import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--mode", choices=["greedy", "spec"], default="spec")
    parser.add_argument("--no-prime", action="store_true",
                        help="不预热 MTP 历史 KV，用于对比预热的影响")
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    config = load(args.config)
    c = config["model_config"]
    model = Glm53Model(c, rank, world, dist.group.WORLD)
    torch.cuda.synchronize()
    assert model.mtp_layer is not None, "MTP 层未加载"

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(config["tokenizer"] + "/tokenizer.json")
    prompt_ids = tokenizer.encode(args.prompt).ids
    history = len(prompt_ids) + args.tokens + 8
    kinds = Glm53Model.layer_kinds(c)
    full_count = sum(1 for kind in kinds if kind == "full")
    latent_dim = c["kv_lora_rank"] + c["qk_rope_head_dim"]
    # MTP 层按其独立 indexer 多占一份 latent 与 index-K/scale。
    latent = tuple(torch.zeros(history, latent_dim, device="cuda", dtype=torch.bfloat16)
                   for _ in range(c["num_hidden_layers"] + 1))
    index_k = tuple(torch.zeros(history, c["index_head_dim"], device="cuda",
                                dtype=torch.float8_e4m3fn) for _ in range(full_count + 1))
    index_scale = tuple(torch.zeros(history, device="cuda", dtype=torch.float32)
                        for _ in range(full_count + 1))

    def make_ctx(positions, sample_rows):
        return SimpleNamespace(
            positions=positions, write_rows=positions.clone(),
            pack_slots=torch.arange(history, device="cuda", dtype=torch.int32),
            ks=torch.zeros(len(positions), device="cuda", dtype=torch.int32),
            ke=(positions + 1).to(torch.int32),
            sample_rows=torch.tensor(sample_rows, device="cuda", dtype=torch.int64),
            plan=SimpleNamespace(sample_rows=sample_rows))

    produced, drafted, hits = [], [], 0
    forwards = 0
    started = time.monotonic()

    def run_main(ids, positions, last):
        nonlocal forwards
        ctx = make_ctx(torch.tensor(positions, device="cuda", dtype=torch.int64),
                       list(last))
        forwards += 1
        logits, hidden = model.forward(
            torch.tensor(ids, device="cuda", dtype=torch.int64), ctx,
            latent, index_k, index_scale, return_hidden=True)
        # 采样位置的 hidden 供 MTP 草稿使用；整段 hidden 供预热 MTP 历史 KV。
        picked = hidden[torch.tensor(last, device="cuda", dtype=torch.int64)]
        return logits, picked, hidden

    # 预填充
    prompt_positions = list(range(len(prompt_ids)))
    logits, hidden, hidden_full = run_main(prompt_ids, prompt_positions,
                                           [len(prompt_ids) - 1])
    produced.append(int(logits.argmax(-1)[0]))
    if args.mode == "spec" and not args.no_prime:
        # 预热 MTP 层的历史 KV：不预热的话 draft 的可见窗口覆盖全历史却只能读到
        # 全零，接受率会被人为压低。
        prompt_ctx = make_ctx(torch.tensor(prompt_positions, device="cuda", dtype=torch.int64),
                              [len(prompt_ids) - 1])
        model.mtp_prime(hidden_full, torch.tensor(prompt_ids, device="cuda",
                                                  dtype=torch.int64),
                        prompt_ctx, latent, index_k, index_scale)
        primed = True
    torch.cuda.synchronize()

    if args.mode == "greedy":
        while len(produced) < args.tokens:
            logits, hidden, _ = run_main(
                [produced[-1]], [len(prompt_ids) + len(produced) - 1], [0])
            produced.append(int(logits.argmax(-1)[0]))
        torch.cuda.synchronize()
    else:
        while len(produced) < args.tokens:
            p_next = len(prompt_ids) + len(produced) - 1
            # 草稿：主模型最后一层 hidden + 刚采出 token 的嵌入。
            draft_ctx = make_ctx(torch.tensor([p_next + 1], device="cuda", dtype=torch.int64), [0])
            draft = int(model.mtp_forward(
                hidden, torch.tensor([produced[-1]], device="cuda", dtype=torch.int64),
                draft_ctx, latent, index_k, index_scale).argmax(-1)[0])
            drafted.append(draft)
            # 一次前向验证两行：row0 用刚采出的 token，row1 用草稿。
            ids = [produced[-1], draft]
            positions = [p_next, p_next + 1]
            logits, hidden, _ = run_main(ids, positions, [0, 1])
            verified = int(logits.argmax(-1)[0])
            if verified == draft:
                hits += 1
                produced.append(draft)
                if len(produced) < args.tokens:
                    produced.append(int(logits.argmax(-1)[1]))
                    # row1 的 hidden 作为下一步草稿的输入。
                    hidden = hidden[[1]]
            else:
                produced.append(verified)
                # 未命中时只有 row0 是有效 token，hidden 要压回单行，
                # 否则下一轮 MTP 的 cat 会因行数不一致而崩。
                hidden = hidden[:1]
        produced = produced[:args.tokens]
        torch.cuda.synchronize()

    if rank == 0:
        print("输入:", args.prompt)
        print("续写:", tokenizer.decode(produced))
        print("token:", produced)
        print("草稿:", drafted)
        total = len(drafted)
        elapsed = time.monotonic() - started
        print(f"模式 {args.mode} | 主模型前向 {forwards} 次 / {args.tokens} token")
        print(f"平均 {elapsed / args.tokens * 1000:.0f} ms/token，合计 {elapsed:.1f}s")
        if args.mode == "spec":
            print(f"MTP 接受率 {hits}/{len(drafted)} = {hits / max(1, len(drafted)):.1%}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
