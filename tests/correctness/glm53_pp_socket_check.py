import argparse
import io
import pathlib
import socket
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.config import load
from agent_infer.runtime.parallel import DcpPartition

# PP 两段各自是独立实例（各自 torchrun 与 TP 宽度）。单作业内用 dist.new_group
# 切 NCCL 子组在本环境不可用，最小实验即可复现 ncclRemoteError。
#
# 段边界走 TCP socket：只由两个实例的 0 号 rank 传 hidden 与 top-k，段内用 NCCL。
# 解码每步双向握手：stage0 发边界数据，stage1 回采样出的 token。

REFERENCE = [12089, 13, 31008, 504]


def send_obj(sock, payload):
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    data = buffer.getvalue()
    sock.sendall(len(data).to_bytes(8, "little"))
    sock.sendall(data)


def recv_obj(sock):
    size = int.from_bytes(recv_exact(sock, 8), "little")
    return torch.load(io.BytesIO(recv_exact(sock, size)), map_location="cpu",
                      weights_only=False)


def recv_exact(sock, size):
    chunks, remaining = [], size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise RuntimeError("对端连接提前关闭")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--role", choices=["stage0", "stage1"], required=True)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--split", type=int, default=41)
    parser.add_argument("--port", type=int, default=29760)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=16)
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
    dcp = DcpPartition(size=world, rank=rank,
                       local_heads=model_config["num_attention_heads"] // world,
                       group=dist.group.WORLD) if world > 1 else None
    model = Glm53Model(model_config, rank, world, dist.group.WORLD,
                       start_layer=start, end_layer=end, dcp=dcp)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"{args.role} 权重就绪 {time.monotonic() - started:.1f}s, "
              f"层 [{start},{end}), 每卡 {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GiB",
              flush=True)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(config["tokenizer"])
    prompt_ids = tokenizer.encode(args.prompt).ids
    history = len(prompt_ids) + args.tokens + 8
    kinds = Glm53Model.layer_kinds(model_config)
    latent_dim = model_config["kv_lora_rank"] + model_config["qk_rope_head_dim"]
    full_count = sum(1 for kind in kinds if kind == "full")
    latent = tuple(torch.zeros(history, latent_dim, device="cuda", dtype=torch.bfloat16)
                   for _ in range(total_layers))
    index_k = tuple(torch.zeros(history, model_config["index_head_dim"], device="cuda",
                                dtype=torch.float8_e4m3fn) for _ in range(full_count))
    index_scale = tuple(torch.zeros(history, device="cuda", dtype=torch.float32)
                        for _ in range(full_count))

    # 段边界连接只由 0 号 rank 持有；其他 rank 通过段内 broadcast 拿到数据。
    link = None
    if rank == 0:
        if args.role == "stage0":
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", args.port))
            server.listen(1)
            print(f"stage0 等待 stage1 连接 port={args.port}", flush=True)
            link, _ = server.accept()
        else:
            link = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            for _ in range(120):
                try:
                    link.connect(("127.0.0.1", args.port))
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("stage1 连接 stage0 超时")
            print("stage1 已连接", flush=True)

    produced = []
    boundary_ms = []
    for step in range(args.tokens):
        if step == 0:
            positions = torch.arange(len(prompt_ids), device="cuda", dtype=torch.int64)
            ids = torch.tensor(prompt_ids, device="cuda", dtype=torch.int64)
            sample_rows = [len(prompt_ids) - 1]
        else:
            position = torch.tensor([len(prompt_ids) + step - 1], device="cuda",
                                    dtype=torch.int64)
            positions = position
            ids = torch.tensor([produced[-1]], device="cuda", dtype=torch.int64)
            sample_rows = [0]
        rows = len(ids)
        ctx = SimpleNamespace(
            positions=positions, write_rows=positions.clone(),
            pack_slots=torch.arange(history, device="cuda", dtype=torch.int32),
            ks=torch.zeros(rows, device="cuda", dtype=torch.int32),
            ke=(positions + 1).to(torch.int32),
            sample_rows=torch.tensor(sample_rows, device="cuda", dtype=torch.int64),
            plan=SimpleNamespace(sample_rows=sample_rows),
            # prefill 的全部 query 行走普通 TP4 attention；单 token decode 才切 DCP。
            dcp_decode=(world > 1 and step > 0))

        if args.role == "stage0":
            x = model.embed(ids)
            x, carry = model.forward_layers(x, ctx, latent, index_k, index_scale,
                                            start, end, (None, None, 0))
            if rank == 0:
                mark = time.monotonic()
                payload = {"hidden": x.cpu(), "slots": carry[0].cpu(),
                           "lens": carry[1].cpu().to(torch.int32),
                           "ordinal": torch.tensor([int(carry[2])],
                                                   dtype=torch.int32).reshape(1)}
                send_obj(link, payload)
                # 首次 prefill 时同时落盘，供顺序执行的落盘版 stage1 交叉验证。
                if step == 0:
                    pathlib.Path("tmp/glm53/pp-boundary").mkdir(parents=True, exist_ok=True)
                    torch.save(payload, "tmp/glm53/pp-boundary/stage0.pt")
                    print("stage0 已落盘 prefill 边界，供交叉验证", flush=True)
                token = torch.tensor([int(recv_obj(link)["token"])], device="cuda",
                                     dtype=torch.int64)
                boundary_ms.append((time.monotonic() - mark) * 1000)
            else:
                token = torch.zeros(1, device="cuda", dtype=torch.int64)
            # 下一轮 embed 需要同一 token：各 rank 只持有词表的一部分。
            dist.broadcast(token, src=0)
            produced.append(int(token[0]))
        else:
            if rank == 0:
                payload = recv_obj(link)
                # 与 stage0 落盘的同一份数据逐张量比对，判定 socket 反序列化是否失真。
                if step == 0:
                    dumped = torch.load("tmp/glm53/pp-boundary/stage0.pt",
                                        map_location="cpu", weights_only=False)
                    for name in ("hidden", "slots", "lens", "ordinal"):
                        assert torch.equal(payload[name], dumped[name]), (
                            f"socket 收到的 {name} 与落盘内容不一致")
                    print("socket payload 与落盘内容逐张量一致", flush=True)
                x = payload["hidden"].to("cuda")
                slots = payload["slots"].to("cuda")
                lens = payload["lens"].to("cuda")
                ordinal = payload["ordinal"].to("cuda").reshape(-1)
            else:
                x = torch.zeros(rows, model_config["hidden_size"], device="cuda",
                                dtype=torch.bfloat16)
                slots = torch.zeros(rows, model_config["index_topk"], device="cuda",
                                    dtype=torch.int32)
                lens = torch.zeros(rows, device="cuda", dtype=torch.int32)
                ordinal = torch.zeros(1, device="cuda", dtype=torch.int32)
            # 段间只有 rank0 持有 TCP 连接；后半段的所有 TP rank 必须先拿到同一份
            # hidden/top-k/lens，再执行各自的字段投影与行投影。
            for tensor in (x, slots, lens, ordinal):
                dist.broadcast(tensor, src=0)
            x, _ = model.forward_layers(x, ctx, latent, index_k, index_scale, start, end,
                                        (slots, lens, int(ordinal.reshape(-1)[0])))
            logits = model.lm_head_logits(model.norm(x[ctx.sample_rows], model.final_norm))
            token = torch.tensor([int(logits.argmax(-1)[0])], device="cuda", dtype=torch.int64)
            if rank == 0:
                send_obj(link, {"token": int(token[0])})
            produced.append(int(token[0]))
        torch.cuda.synchronize()

    if rank == 0 and args.role == "stage1":
        print("输入:", args.prompt)
        print("续写:", tokenizer.decode(produced))
        print("token:", produced, "参考:", REFERENCE[:len(produced)])
        assert produced == REFERENCE[:len(produced)], "PP 两段输出与单段参考不一致"
        print("PP2xTP4 socket 段边界: 逐 token 一致", flush=True)
    if rank == 0 and args.role == "stage0" and boundary_ms:
        print(f"段边界往返均值 {sum(boundary_ms) / len(boundary_ms):.1f} ms "
              f"(共 {len(boundary_ms)} 步)", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
