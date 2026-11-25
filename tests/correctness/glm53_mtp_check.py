# 当前状态：MTP 前向尚未跑通，model.mtp_layer 仍为 None。
#
# 已确认：load_weights 在完整加载时会调用 load_mtp_weights 并把 mtp.* 键并入
# 同一份字典（已核对远端代码），但 bind_weights 之后 self.mtp_layer 仍是 None，
# 说明装配段没有把这些键识别成 MTP 权重，待定位。
#
# 另一个阻塞项：host 权重缓存 daemon 不稳定。客户端正常结束会话时 daemon 会
# 在工作线程里抛 ConnectionResetError 并退出（Mlocked 从 756 GB 归零），之后
# 其它 rank 全部 ConnectionRefused。本轮两次重启 daemon 都被同一个现象带走，
# 因此改用磁盘直读（页缓存热约 214 s）继续验证。
#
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
    started = time.monotonic()
    for step in range(args.tokens):
        if step == 0:
            positions = torch.arange(len(prompt_ids), device="cuda", dtype=torch.int64)
            ids = torch.tensor(prompt_ids, device="cuda", dtype=torch.int64)
            last = [len(prompt_ids) - 1]
        else:
            positions = torch.tensor([len(prompt_ids) + step - 1], device="cuda",
                                     dtype=torch.int64)
            ids = torch.tensor([produced[-1]], device="cuda", dtype=torch.int64)
            last = [0]
        ctx = make_ctx(positions, last)
        logits, hidden = model.forward(ids, ctx, latent, index_k, index_scale,
                                       return_hidden=True)
        token = int(logits.argmax(-1)[0])
        produced.append(token)
        torch.cuda.synchronize()
        if step + 1 == args.tokens:
            break

        # MTP 草稿：用刚采出位置的 hidden 与该 token 预测下一步。
        draft_ctx = make_ctx(torch.tensor([len(prompt_ids) + step], device="cuda",
                                          dtype=torch.int64), [0])
        # 草稿的输入是刚采出的那个 token 的嵌入，与主模型本步的输入无关。
        next_ids = torch.tensor([token], device="cuda", dtype=torch.int64)
        draft = model.mtp_forward(hidden[ctx.sample_rows], next_ids, draft_ctx,
                                  latent, index_k, index_scale, (None, None, 0))
        drafted.append(int(draft.argmax(-1)[0]))
    torch.cuda.synchronize()

    # drafted[i] 是对 produced[i+1] 的草稿。
    for i, guess in enumerate(drafted):
        if guess == produced[i + 1]:
            hits += 1
    if rank == 0:
        print("输入:", args.prompt)
        print("续写:", tokenizer.decode(produced))
        print("token:", produced)
        print("草稿:", drafted)
        total = len(drafted)
        print(f"MTP 接受率 {hits}/{total} = {hits / max(1, total):.1%}")
        print(f"主模型 {(time.monotonic() - started) / args.tokens * 1000:.0f} ms/token（含 MTP）")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
