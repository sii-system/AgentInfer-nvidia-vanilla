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

# 每个 PP 段是独立的 TP4 进程组，跨段只传 hidden 与 top-k carry。
# 单个8卡NCCL组不能切成两个4卡子组：本机对子组做一次all_reduce即报ncclRemoteError。
REFERENCE = [12089, 13, 31008, 504, 12089, 311, 54831, 374, 220, 101294, 17, 13128, 11, 1393, 16293, 882]
# PP2×TP4×DCP4 自身的 greedy16 轨道，专用于对照 MTP，不混用TP8的归约结果。
DCP_REFERENCE = [12089, 13, 31008, 504, 12089, 311, 7148, 374, 220, 101135,
                 19, 13128, 11, 1393, 6010, 504]


def recv_exact(sock, size):
    chunks = []
    while size:
        chunk = sock.recv(size)
        if not chunk:
            raise RuntimeError("对端连接提前关闭")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def send_obj(sock, payload):
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    data = buffer.getvalue()
    sock.sendall(len(data).to_bytes(8, "little"))
    sock.sendall(data)


def recv_obj(sock):
    size = int.from_bytes(recv_exact(sock, 8), "little")
    return torch.load(io.BytesIO(recv_exact(sock, size)), map_location="cpu")


def encode(obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)


def bcast_message(local_obj, source_has):
    # 段内只有 rank0 持有 socket；控制消息按同一份序列化字节广播给其它 rank。
    raw = encode(local_obj) if source_has else torch.empty(0, dtype=torch.uint8)
    size = torch.tensor([raw.numel()], device="cuda", dtype=torch.int64)
    dist.broadcast(size, src=0)
    count = int(size.item())
    assert count > 0, "控制消息不应为空"
    data = (raw.cuda() if source_has and raw.is_cpu
            else torch.empty(count, dtype=torch.uint8, device="cuda"))
    dist.broadcast(data, src=0)
    return local_obj if source_has else torch.load(
        io.BytesIO(data.cpu().numpy().tobytes()), map_location="cpu")


def make_ctx(ids, positions, sample_rows, history, dcp_decode):
    rows = len(ids)
    positions_t = torch.tensor(positions, device="cuda", dtype=torch.int64)
    return SimpleNamespace(
        positions=positions_t, write_rows=positions_t.clone(),
        pack_slots=torch.arange(history, device="cuda", dtype=torch.int32),
        ks=torch.zeros(rows, device="cuda", dtype=torch.int32),
        ke=(positions_t + 1).to(torch.int32),
        sample_rows=torch.tensor(sample_rows, device="cuda", dtype=torch.int64),
        plan=SimpleNamespace(sample_rows=sample_rows),
        # DCP 只用于每请求单行的 decode；prefill 与 target verify 走完整 TP4。
        dcp_decode=dcp_decode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--role", choices=["stage0", "stage1"], required=True)
    parser.add_argument("--split", type=int, default=41)
    parser.add_argument("--port", type=int, default=29771)
    parser.add_argument("--mode", choices=["greedy", "spec"], default="spec")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--boundary", default="tmp/glm53/pp-dcp-boundary")
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4, "目标组态固定为每个 PP 段4卡"
    torch.cuda.set_device(rank)
    config = load(args.config)
    c = config["model_config"]
    total = c["num_hidden_layers"]
    start, end = (0, args.split) if args.role == "stage0" else (args.split, total)
    tail = args.role == "stage1"
    dcp = DcpPartition(4, rank, c["num_attention_heads"] // 4, dist.group.WORLD)
    model = Glm53Model(c, rank, 4, dist.group.WORLD, start_layer=start, end_layer=end,
                       dcp=dcp)
    torch.cuda.synchronize()
    assert (model.mtp_layer is not None) == tail, "只有尾段持有 MTP 层"

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(config["tokenizer"])
    prompt_ids = tokenizer.encode(args.prompt).ids
    history = len(prompt_ids) + 2 * args.tokens + 8
    kinds = Glm53Model.layer_kinds(c)
    full_count = sum(kind == "full" for kind in kinds)
    latent_dim = c["kv_lora_rank"] + c["qk_rope_head_dim"]
    # 模型层的缓存张量按全局层号索引，即使PP段只持有其中一段，因此所有段都按总层数分配。
    latent = tuple(torch.zeros(history, latent_dim, device="cuda", dtype=torch.bfloat16)
                   for _ in range(total + (1 if tail else 0)))
    index_k = tuple(torch.zeros(history, c["index_head_dim"], device="cuda",
                                dtype=torch.float8_e4m3fn)
                    for _ in range(full_count + (1 if tail else 0)))
    index_scale = tuple(torch.zeros(history, device="cuda", dtype=torch.float32)
                         for _ in range(full_count + (1 if tail else 0)))

    link = None
    if rank == 0:
        if args.role == "stage0":
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", args.port))
            server.listen(1)
            link, _ = server.accept()
        else:
            link = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            for _ in range(240):
                try:
                    link.connect(("127.0.0.1", args.port))
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("stage1 连接 stage0 超时")

    def first_stage_forward(ids, positions):
        ctx = make_ctx(ids, positions, [], history,
                       dcp_decode=(len(ids) == 1 or args.mode == "spec"))
        x = model.embed(torch.tensor(ids, device="cuda", dtype=torch.int64))
        x, carry = model.forward_layers(x, ctx, latent, index_k, index_scale,
                                        0, args.split, (None, None, 0))
        return {"hidden": x.cpu(), "slots": carry[0].cpu(),
                "lens": carry[1].cpu().to(torch.int32),
                "ordinal": torch.tensor([carry[2]], dtype=torch.int32)}

    def suffix_forward(payload, ids, positions, sample_rows, dcp_decode):
        ctx = make_ctx(ids, positions, sample_rows, history, dcp_decode)
        x = payload["hidden"].to("cuda")
        ordinal = int(payload["ordinal"][0])
        x, _ = model.forward_layers(
            x, ctx, latent, index_k, index_scale, args.split, total,
            (payload["slots"].to("cuda"), payload["lens"].to("cuda"), ordinal))
        return x, ctx

    if args.role == "stage0":
        prompt_positions = list(range(len(prompt_ids)))
        payload = first_stage_forward(prompt_ids, prompt_positions)
        boundary = pathlib.Path(args.boundary)
        boundary.mkdir(parents=True, exist_ok=True)
        torch.save(payload, boundary / "stage0.pt")
        if rank == 0:
            send_obj(link, payload)
        while True:
            task = bcast_message(recv_obj(link) if rank == 0 else None, rank == 0)
            if task["stop"]:
                break
            payload = first_stage_forward(task["ids"], task["positions"])
            if rank == 0:
                send_obj(link, payload)
        if rank == 0:
            print("PP2×TP4×DCP4×MTP stage0 正常结束", flush=True)
    else:
        payload = bcast_message(recv_obj(link) if rank == 0 else None, rank == 0)

        prompt_positions = list(range(len(prompt_ids)))
        x, ctx = suffix_forward(payload, prompt_ids, prompt_positions,
                                [len(prompt_ids) - 1], dcp_decode=False)
        logits = model.lm_head_logits(model.norm(x[ctx.sample_rows], model.final_norm))
        first = int(logits.argmax(-1)[0])
        assert first == REFERENCE[0], f"PP+DCP 首 token {first} 与参考 {REFERENCE[0]} 不一致"
        produced = [first]
        hidden = x[-1:]
        if args.mode == "spec":
            model.mtp_prime(x, torch.tensor(prompt_ids, device="cuda", dtype=torch.int64),
                            ctx, latent, index_k, index_scale)

        while len(produced) < args.tokens:
            position = len(prompt_ids) + len(produced) - 1
            draft = None
            if args.mode == "spec":
                draft_ctx = make_ctx([produced[-1]], [position], [0], history, True)
                draft_logits = model.mtp_forward(
                    hidden, torch.tensor([produced[-1]], device="cuda",
                                         dtype=torch.int64),
                    draft_ctx, latent, index_k, index_scale)
                draft = int(draft_logits.argmax(-1)[0])
            ids = [produced[-1]] if draft is None else [produced[-1], draft]
            positions = [position] if draft is None else [position, position + 1]
            task = {"stop": False, "ids": ids, "positions": positions}
            # 尾段驱动两段：把下一批目标输入发给头段，再接收它的边界数据。
            if rank == 0:
                send_obj(link, task)
            bcast_message(task, rank == 0)
            payload = bcast_message(recv_obj(link) if rank == 0 else None, rank == 0)

            rows = len(ids)
            x, ctx = suffix_forward(payload, ids, positions, list(range(rows)),
                                    # SGLang DCP 也覆盖 target_verify；必须与 decode 使用同一归约路径。
                                    dcp_decode=(rows == 1 or args.mode == "spec"))
            logits = model.lm_head_logits(model.norm(x[ctx.sample_rows], model.final_norm))
            verified = int(logits.argmax(-1)[0])
            if draft is not None and verified == draft:
                produced.append(draft)
                if len(produced) < args.tokens:
                    produced.append(int(logits.argmax(-1)[1]))
                hidden = x[1:2]
            else:
                produced.append(verified)
                hidden = x[:1]

        if rank == 0:
            send_obj(link, {"stop": True})
            print("输入:", args.prompt, flush=True)
            print("续写:", tokenizer.decode(produced), flush=True)
            target = DCP_REFERENCE if args.mode == "spec" else DCP_REFERENCE
            print("token:", produced, "DCP greedy参考:", target[:args.tokens], flush=True)
            if args.tokens >= 4:
                assert produced[:4] == REFERENCE[:4], f"前4 token 与TP8参考不一致: {produced[:4]}"
            assert produced[:args.tokens] == target[:args.tokens], (
                "PP2×TP4×DCP4×MTP 与同拓扑greedy参考不一致")
            print(f"PP2×TP4×DCP4×MTP 模式={args.mode} 逐token一致: OK", flush=True)
        # 其它rank也需要知道结束，避免在段内collective上悬停。
        dist.broadcast(torch.zeros(1, device="cuda"), src=0)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
