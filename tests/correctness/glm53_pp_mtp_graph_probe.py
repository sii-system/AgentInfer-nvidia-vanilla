"""PP2+MTP 固定形状图隔离探针（4 卡 TP4+DCP4，真实权重）。

先 `--role head` 跑 [0,41) 并保存 hidden/carry boundary；再 `--role tail` 跑
主层 [41,78)（MTP 层 78 的 draft 不在本图内）。两种角色都只用短 prompt
(128 token) 与 quota 4096，对照 eager vs graph 的 hidden/carry/logits，并测
eager、纯 replay、prepare+replay。必须设置 GLM53_FA3_DSA_DECODE=1 与
GLM53_MOE_HPC=1；不要用 8 卡 HTTP 服务。
"""

import argparse
import json
import os
import pathlib
import statistics
import time

os.environ["GLM53_FA3_DSA_DECODE"] = "1"
os.environ["GLM53_MOE_HPC"] = "1"
os.environ["GLM53_FLASHMLA"] = "0"

import torch
import torch.distributed as dist

from agent_infer.runtime.config import load
from agent_infer.runtime.engine.glm53_decode_graph import (
    CaptureProfile, DecodeGraphBlocked, Glm53DecodeGraph, preflight)
from agent_infer.runtime.engine.glm53_engine import Glm53Engine
from agent_infer.runtime.pp_bridge import _plan_record
from glm53_decode_profile import init_distributed, submit


def _prompt(vocab, length):
    generator = torch.Generator().manual_seed(20261201)
    return torch.randint(0, vocab, (length,), generator=generator).tolist()


def _summary(values):
    return {
        "n": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def _event_ms(engine, body):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(engine.stream)
    keepalive = body()
    end.record(engine.stream)
    end.synchronize()
    elapsed = begin.elapsed_time(end)
    del keepalive
    return elapsed


def _time_eager(engine, plan, hidden, carry, iters):
    def once():
        if hidden is None:
            return engine.forward_pp(plan)
        return engine.forward_pp(plan, hidden=hidden, carry=carry)

    warmup = [once() for _ in range(5)]
    engine.stream.synchronize()
    del warmup
    return [_event_ms(engine, once) for _ in range(iters)]


def _time_graph(engine, graph, plan, iters, include_prepare):
    def once():
        with torch.cuda.stream(engine.stream):
            if include_prepare:
                graph.prepare(plan)
            graph.replay()

    for _ in range(5):
        once()
    engine.stream.synchronize()
    return [_event_ms(engine, once) for _ in range(iters)]


def _assert_same(name, actual, expected, atol, rtol):
    """bf16/fp32 图重放允许 kernel 调度带来的末位差，但必须记录实际差值。"""
    assert actual.shape == expected.shape, f"{name} 形状 {actual.shape} != {expected.shape}"
    diff = (actual.float() - expected.float()).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    exact = bool(torch.equal(actual, expected))
    if not exact and not torch.allclose(actual.float(), expected.float(),
                                        atol=atol, rtol=rtol):
        raise AssertionError(
            f"{name} graph/eager 不一致: max_abs={max_abs:.6g}, "
            f"actual={tuple(actual.shape)}, expected={tuple(expected.shape)}")
    return {"exact": exact, "max_abs": max_abs}


def _assert_exact(name, actual, expected):
    if not torch.equal(actual, expected):
        diff = (actual.to(torch.int64) - expected.to(torch.int64)).abs()
        raise AssertionError(
            f"{name} graph/eager 不一致: max_abs={diff.max().item()}, "
            f"actual={tuple(actual.shape)}, expected={tuple(expected.shape)}")


def _decode_plan(engine, scheduler, prompt, out_tokens, sampled_token, draft_token,
                 prefill_hidden=None, prefill_carry=None):
    slot = submit(scheduler, "pp-mtp-graph-probe", prompt, out_tokens)
    prefill = scheduler.next()
    assert prefill.slots and len(prefill.tokens) == len(prompt), (
        f"prefill 形状异常: slots={prefill.slots}, rows={len(prefill.tokens)}")
    if prefill_hidden is None:
        ctx, prefill_carry = engine.forward_pp(prefill)
    else:
        ctx, prefill_carry = engine.forward_pp(
            prefill, hidden=prefill_hidden, carry=prefill_carry)
    engine.stream.synchronize()
    hidden = ctx.hidden
    assert hidden is not None, "prefill 没有产出 hidden"
    scheduler.finish(prefill, [sampled_token])
    plan = scheduler.next()
    assert plan.slots == [slot], f"decode plan slots={plan.slots}, slot={slot}"
    assert len(plan.tokens) == 2, f"MTP verify 应为 2 行，实际 {len(plan.tokens)}"
    assert list(plan.qo_indptr) == [0, 2], f"qo_indptr={list(plan.qo_indptr)}"
    assert list(plan.sample_rows) == [0, 1], f"sample_rows={list(plan.sample_rows)}"
    assert list(plan.speculative_widths) == [2], (
        f"speculative_widths={list(plan.speculative_widths)}")
    engine.last_sampled_tokens[slot] = sampled_token
    engine.last_draft_tokens[slot, 0] = draft_token
    return plan, hidden, prefill_carry


def _save_boundary(path, plan, hidden, carry, sampled_token, draft_token,
                   prefill_hidden, prefill_carry):
    path.mkdir(parents=True, exist_ok=True)
    if dist.get_rank() == 0:
        payload = {
            "plan": _plan_record(plan),
            "hidden": hidden.cpu(),
            "prefill_hidden": prefill_hidden.cpu(),
            "prefill_slots": prefill_carry[0].cpu(),
            "prefill_lens": prefill_carry[1].cpu().to(torch.int32),
            "prefill_ordinal": int(prefill_carry[2]),
            "slots": carry[0].cpu(),
            "lens": carry[1].cpu().to(torch.int32),
            "ordinal": int(carry[2]),
            "sampled_token": int(sampled_token),
            "draft_token": int(draft_token),
        }
        torch.save(payload, path / "head-boundary.pt")


def _load_boundary(path):
    payload = torch.load(path / "head-boundary.pt", map_location="cpu", weights_only=False)
    return (payload["plan"], payload["hidden"].to("cuda"),
            payload["slots"].to("cuda"), payload["lens"].to("cuda"),
            int(payload["ordinal"]), int(payload["sampled_token"]), int(payload["draft_token"]),
            payload["prefill_hidden"].to("cuda"),
            (payload["prefill_slots"].to("cuda"), payload["prefill_lens"].to("cuda"),
             int(payload["prefill_ordinal"])))


def _graph(mode, plan, quota):
    return CaptureProfile(mode, size=len(plan.tokens), quota=quota, width=2, boundary=True)


def _run_head(engine, scheduler, args, report):
    prompt = _prompt(engine.config["model_config"]["vocab_size"], args.prompt_tokens)
    plan, prefill_hidden, prefill_carry = _decode_plan(
        engine, scheduler, prompt, 8, args.sampled_token, args.draft_token)
    ctx, carry = engine.forward_pp(plan)
    engine.stream.synchronize()
    assert ctx.hidden is not None and carry[0] is not None, "head eager 没有产出 hidden/carry"
    _save_boundary(args.boundary, plan, ctx.hidden, carry, args.sampled_token,
                   args.draft_token, prefill_hidden, prefill_carry)

    profile = _graph("pp_head", plan, args.quota)
    blockers, warnings = preflight(engine, profile)
    report["preflight"] = {"blockers": blockers, "warnings": warnings}
    if blockers:
        raise DecodeGraphBlocked("\n  - ".join(blockers))
    graph = Glm53DecodeGraph(engine, profile)
    with torch.cuda.stream(engine.stream):
        graph.prepare(plan)
    graph.capture()
    with torch.cuda.stream(engine.stream):
        graph.prepare(plan)
        graph.replay()
    engine.stream.synchronize()

    hidden, graph_carry = graph.boundary_outputs()
    hidden_stats = _assert_same("head.hidden", hidden, ctx.hidden, atol=1e-2, rtol=1e-2)
    _assert_exact("head.carry_slots", graph_carry[0], carry[0])
    _assert_exact("head.carry_lens", graph_carry[1], carry[1].to(torch.int32))
    assert graph_carry[2] == carry[2], f"head carry ordinal {graph_carry[2]} != {carry[2]}"

    eager = _time_eager(engine, plan, None, (None, None, 0), args.iters)
    replay = _time_graph(engine, graph, plan, args.iters, include_prepare=False)
    step = _time_graph(engine, graph, plan, args.iters, include_prepare=True)
    report["correctness"] = {"hidden": hidden_stats, "carry_exact": True,
                             "carry_ordinal": int(carry[2])}
    report["eager"] = _summary(eager)
    report["replay"] = _summary(replay)
    report["prepare_replay"] = _summary(step)
    graph.close()


def _run_tail(engine, scheduler, args, report):
    (record, hidden, slots, lens, ordinal, sampled_token, draft_token,
     prefill_hidden, prefill_carry) = _load_boundary(args.boundary)
    # 尾段必须自己跑一遍 prefill，才能把它自己层的 KV 写进本实例缓存；否则
    # decode 读到的是未初始化页。输入必须用 head prefill 的 hidden（层 40 输出）
    # 与 head 的 top-k carry，不能用原始 embedding。
    prompt = _prompt(engine.config["model_config"]["vocab_size"], args.prompt_tokens)
    plan, _, _ = _decode_plan(engine, scheduler, prompt, 8, sampled_token, draft_token,
                              prefill_hidden=prefill_hidden,
                              prefill_carry=prefill_carry)
    assert list(plan.positions) == list(record["positions"]), (
        f"尾段 decode positions={list(plan.positions)} 与头段 {record['positions']} 不一致")
    carry = (slots, lens, ordinal)

    ctx, _ = engine.forward_pp(plan, hidden=hidden, carry=carry)
    engine.stream.synchronize()
    assert ctx.logits is not None and ctx.hidden is not None, "tail eager 没有产出 logits/hidden"

    profile = _graph("pp_tail", plan, args.quota)
    blockers, warnings = preflight(engine, profile)
    report["preflight"] = {"blockers": blockers, "warnings": warnings}
    if blockers:
        raise DecodeGraphBlocked("\n  - ".join(blockers))
    graph = Glm53DecodeGraph(engine, profile)
    with torch.cuda.stream(engine.stream):
        graph.load_boundary(hidden, slots, lens, ordinal)
        graph.prepare(plan)
    graph.capture()
    with torch.cuda.stream(engine.stream):
        graph.load_boundary(hidden, slots, lens, ordinal)
        graph.prepare(plan)
        graph.replay()
    engine.stream.synchronize()

    logits_stats = _assert_same("tail.logits", graph.logits, ctx.logits,
                                atol=1e-3, rtol=1e-3)
    hidden_stats = _assert_same("tail.hidden", graph.hidden_out, ctx.hidden,
                                atol=1e-2, rtol=1e-2)

    eager = _time_eager(engine, plan, hidden, carry, args.iters)
    replay = _time_graph(engine, graph, plan, args.iters, include_prepare=False)
    step = _time_graph(engine, graph, plan, args.iters, include_prepare=True)
    report["correctness"] = {"logits": logits_stats, "hidden": hidden_stats}
    report["eager"] = _summary(eager)
    report["replay"] = _summary(replay)
    report["prepare_replay"] = _summary(step)
    graph.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["head", "tail"], required=True)
    parser.add_argument("--config", default="configs/glm53-pp2-dcp4-mtp.yaml")
    parser.add_argument("--split", type=int, default=41)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--quota", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--sampled-token", type=int, default=12089)
    parser.add_argument("--draft-token", type=int, default=13)
    parser.add_argument("--boundary", type=pathlib.Path,
                        default=pathlib.Path("tmp/glm53-pp-mtp-graph/boundary"))
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("tmp/glm53-pp-mtp-graph"))
    args = parser.parse_args()
    assert args.prompt_tokens >= 2, "短输入至少 2 token"
    assert args.quota >= args.prompt_tokens + 2, "quota 必须覆盖短输入与 MTP slack"

    rank, world, group = init_distributed()
    assert world == 4, f"此探针要求 4 卡 TP4+DCP4，实际 world={world}"
    config = load(args.config)
    layers = config["model_config"]["num_hidden_layers"]
    config = config | {
        "start_layer": 0 if args.role == "head" else args.split,
        "end_layer": args.split if args.role == "head" else layers,
        "pending_limit": 1,
        "decode_cuda_graph": False,
    }
    engine = Glm53Engine(config, rank, world, group)
    report = {
        "role": args.role,
        "world": world,
        "layers": [engine.start_layer, engine.end_layer],
        "prompt_tokens": args.prompt_tokens,
        "quota": args.quota,
        "fa3_dsa_decode": os.environ.get("GLM53_FA3_DSA_DECODE"),
        "moe_hpc": os.environ.get("GLM53_MOE_HPC"),
    }
    started = time.monotonic()
    try:
        scheduler = engine.cache_pool.scheduler(config)
        if args.role == "head":
            _run_head(engine, scheduler, args, report)
        else:
            _run_tail(engine, scheduler, args, report)
        report["elapsed_s"] = time.monotonic() - started
    except Exception as exc:
        report["elapsed_s"] = time.monotonic() - started
        report["error"] = f"{type(exc).__name__}: {exc}"
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{args.role}-rank0.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2), flush=True)
        raise
    else:
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{args.role}-rank0.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2), flush=True)
    finally:
        engine.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
