import argparse
import ast
import atexit
import contextlib
import functools
import io
import json
import os
import pathlib
import signal
import socket
import sys
import time

# 本文件的 torch/dist 依赖一律在函数内 import：这样 --self-test（判定逻辑自检）
# 在只有 CPU、甚至完全没装 torch 的机器上也能跑，符合"可跑无 GPU 静态检查"。

# 目标负载形状：72K 共享前缀 + 8K 随机尾，与 benchmark_serving 的 seed 一致。
PREFIX_TOKENS, TAIL_TOKENS, SEED = 73728, 8192, 20261106

# 计时清单：名字即报告行。父阶段包含子阶段，报告里同时给 inclusive wall 与 GPU busy。
PHASES = (
    "plan",
    "prepare_context",
    "fill_visible",
    "slot_table",
    "model.forward_layers",
    "write_index_k",
    "index_projection",
    "index_topk",
    "index_topk_for_context",
    "mqa_logits",
    "slots_from_logits",
    "fast_topk",
    "topk_slots",
    "mla",
    "gather_q",
    "local_public_kv",
    "sparse_mla",
    "mla_plan",
    "mla_run",
    "merge_attention",
    "moe",
    "grouped_experts",
    "hpc_experts",
    "lm_head",
    "sample",
    "wait_result",
    "pp_send",
    "pp_recv",
    "pp_broadcast",
)

GPU_PHASES = {"plan", "model.forward_layers", "mla", "sparse_mla", "mqa_logits",
              "fast_topk", "topk_slots", "moe", "grouped_experts", "merge_attention",
              "fill_visible", "lm_head", "mla_run", "local_public_kv", "index_projection",
              "index_topk", "index_topk_for_context"}

# C++ 调度器用 -1 表示 decode 行的 token 占位（cpp/scheduler/scheduler.cpp:181），
# 真实 token id 在 finish 里被断言非负。这个哨兵是 mixed/pure 判定的唯一依据。
DECODE_TOKEN = -1


def classify(tokens, spans):
    """把一个 plan 判成 pure_decode / mixed / pure_prefill。

    **plan.tokens 是 flattened 的 packed query token**：C++ 调度器把每个请求的 query
    token 依次塞进同一个向量（`p.tokens.push_back(...)` 后紧跟
    `p.qo_indptr.push_back(p.tokens.size())`），`spans`（qo_indptr 的一阶差分）才是
    每个请求的 token 数。因此正确的不变式是

        len(tokens) == sum(spans)        # packed 行数 = 各请求跨度之和

    而不是 `len(tokens) == len(spans)`——后者只在"每个请求恰好 1 行"的纯 decode 下
    偶然成立，遇到第一个 pure-prefill/mixed plan 就会误报（8192 行 vs 1 个请求）。

    解码行恒为单 token 且用 -1 占位，所以判定必须按请求切片：
      - span == 1 且该行是 -1 → 这个请求是 decode；
      - span == 1 但 token >= 0 → 单 token prefill（最后一行重算），不是 decode；
      - span > 1 里出现 -1 → 哨兵语义变了，直接报错，避免静默把整批判成 prefill。
    """
    assert spans, "qo_indptr 至少要描述一个请求"
    assert all(span >= 1 for span in spans), f"每个请求至少 1 个 query token：{spans}"
    assert len(tokens) == sum(spans), (
        f"packed query token 数 {len(tokens)} != qo_indptr 跨度和 {sum(spans)}"
        f"（spans={spans}）")
    decode, offset = 0, 0
    for request, span in enumerate(spans):
        row = tokens[offset:offset + span]
        if span == 1 and row[0] == DECODE_TOKEN:
            decode += 1
        elif DECODE_TOKEN in row:
            raise AssertionError(
                f"请求 {request} 的 {span} 行里出现 {DECODE_TOKEN}：-1 只能作为单行 decode 占位")
        offset += span
    if decode and decode == len(spans):
        return "pure_decode", decode
    if not decode:
        return "pure_prefill", 0
    return "mixed", decode


def attribute(interval, plans):
    """把一段时间区间拆成各 plan 类型占用，外加未覆盖的空闲。返回占比。"""
    begin, end = interval
    width = end - begin
    assert width > 0, "区间必须为正"
    buckets = {"mixed": 0.0, "pure_decode": 0.0, "pure_prefill": 0.0}
    for plan in plans:
        overlap = min(end, plan["finished"]) - max(begin, plan["started"])
        if overlap > 0:
            buckets[plan["kind"]] += overlap
    covered = sum(buckets.values())
    buckets["uncovered"] = max(0.0, width - covered)
    return {name: value / width for name, value in buckets.items()}


def dominant(interval, plans):
    begin, end = interval
    best, best_overlap = None, 0.0
    for plan in plans:
        overlap = min(end, plan["finished"]) - max(begin, plan["started"])
        if overlap > best_overlap:
            best, best_overlap = plan, overlap
    return best


def judge(requests, plans):
    """给出 mixed vs pure decode 的可判定结论。

    判据：取 TTFT 最大的请求（最吃排队的那条），看它所有 TPOT 区间里落在
    mixed plan 上的时间占比。mixed 计划含整块 prefill，若占比高则 TPOT 是
    被 prefill 拖的；pure_decode 至少要有 2 个区间才谈得上"纯 decode 稳态"。
    """
    assert requests, "没有可判定的请求"
    assert plans, "没有 plan 记录"
    pure_decode = [plan for plan in plans if plan["kind"] == "pure_decode"]
    mixed = [plan for plan in plans if plan["kind"] == "mixed"]
    slowest = max(requests, key=lambda row: row["ttft_ms"])
    intervals = slowest["intervals"]
    assert len(intervals) >= 2, (
        f"请求 {slowest['slot']} 只有 {len(intervals)} 个 TPOT 区间，"
        "需要更大的 --tokens 才能判定")
    shares = [attribute(interval, plans) for interval in intervals]
    mixed_share = sum(share["mixed"] for share in shares) / len(shares)
    decode_share = sum(share["pure_decode"] for share in shares) / len(shares)
    if not pure_decode:
        verdict = "UNSEPARABLE"
    elif mixed_share >= 0.6:
        verdict = "MIXED_DOMINATED"
    elif decode_share >= 0.6:
        verdict = "DECODE_DOMINATED"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "verdict": verdict,
        "request": slowest["slot"],
        "ttft_ms": slowest["ttft_ms"],
        "intervals": len(intervals),
        "mixed_share": mixed_share,
        "pure_decode_share": decode_share,
        "mixed_plans": len(mixed),
        "pure_decode_plans": len(pure_decode),
        "mixed_mean_ms": (sum(plan["wall_ms"] for plan in mixed) / len(mixed)) if mixed else 0.0,
        "pure_decode_mean_ms": (sum(plan["wall_ms"] for plan in pure_decode)
                                / len(pure_decode)) if pure_decode else 0.0,
    }


def _ast_params(path, name):
    """源文件里第一个同名函数的参数名列表（用于 CPU 侧签名守卫）。"""
    tree = ast.parse(pathlib.Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return [arg.arg for arg in node.args.args]
    return None


def _nested_params(path, outer, inner="wrapper"):
    """outer 函数体内嵌套函数 inner 的参数名列表。"""
    tree = ast.parse(pathlib.Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == outer:
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == inner:
                    return [arg.arg for arg in sub.args.args]
    return None


def check_hook_signatures():
    """CPU 侧守卫：hook 目标必须存在，容易漂移的签名必须与生产代码一致。

    这些在无 torch 的机器上也能判定；漏一个 hook 只会"少一行计时"，但签名漂移会让
    profile 在 mixed plan 上直接 TypeError，所以两者都在 self-test 里拦住。
    """
    root = pathlib.Path(__file__).resolve().parents[2]
    model_path = root / HOOK_SOURCES["model"]
    engine_path = root / HOOK_SOURCES["engine"]
    parallel_path = root / HOOK_SOURCES["parallel"]
    bridge_path = root / HOOK_SOURCES["pp_bridge"]

    for name, _phase, _stream in ENGINE_HOOKS:
        assert _ast_params(engine_path, name) is not None, f"Glm53Engine.{name} 不存在"
    for name, _phase in MODEL_HOOKS:
        assert _ast_params(model_path, name) is not None, f"Glm53Model.{name} 不存在"
    for name in DCP_HOOKS:
        assert _ast_params(parallel_path, name) is not None, f"DcpPartition.{name} 不存在"
    for name, _phase in PP_HOOKS:
        assert _ast_params(bridge_path, name) is not None, f"pp_bridge.{name} 不存在"

    # 覆盖：scope-aware 的入口与 packed merge 的 collective 必须在计时表里
    assert ("index_topk_for_context", "index_topk_for_context") in MODEL_HOOKS, \
        "没装 index_topk_for_context：mixed plan 的索引器只剩子阶段可见"
    assert "all_gather_into_tensor" in COLLECTIVES, \
        "packed merge_attention 的 collective 没被计时（层内 NCCL 会消失）"

    # 签名：三处手写代码（模型、本文件的 hook、本文件的 wrapper）共享同一参数表
    assert tuple(_ast_params(model_path, "index_topk")) == EXPECTED_INDEX_TOPK_PARAMS, \
        _ast_params(model_path, "index_topk")
    assert _ast_params(model_path, "index_topk_for_context")[-1] == "ctx"
    assert tuple(_ast_params(model_path, "_mqa_logits")) == (
        "self", "q_fp8", "k_fp8", "k_scale", "weights", "ks", "ke")
    assert tuple(_ast_params(model_path, "topk_slots")) == ("self", "logits", "visible", "k")
    assert tuple(_ast_params(parallel_path, "merge_attention")) == (
        "self", "out", "lse", "valid_lengths")
    assert tuple(_ast_params(parallel_path, "local_public_kv")) == ("self", "slot_indices")
    wrapper = _nested_params(pathlib.Path(__file__), "install_chunk_equivalence")
    assert wrapper is not None and tuple(wrapper) == EXPECTED_INDEX_TOPK_PARAMS, (
        f"install_chunk_equivalence 的 wrapper 参数 {wrapper} 与 index_topk 不一致，"
        "mixed plan 会 TypeError")

    # 默认 logits 预算必须与 --bench logits 里写死的 2 GiB 一致
    assert "2 * 1024 ** 3" in model_path.read_text(), \
        "index_topk 的默认 logits 预算变了，bench_logits_budget 的 2 GiB 需同步"
    hooks = len(ENGINE_HOOKS) + len(MODEL_HOOKS) + len(DCP_HOOKS) + len(PP_HOOKS)
    print(f"hook 契约自检通过：{hooks} 个 hook、{len(COLLECTIVES)} 个 collective 覆盖；"
          f"index_topk 参数表与生产一致（含 projection/row_budget_bytes）")


def self_test():
    # 用合成 plan 与采样时刻验证判定链路：不依赖 torch / CUDA。
    check_hook_signatures()
    plans = [
        {"id": 1, "kind": "pure_prefill", "started": 0.0, "finished": 3.20, "wall_ms": 3200.0},
        {"id": 2, "kind": "mixed", "started": 3.20, "finished": 4.90, "wall_ms": 1700.0},
        {"id": 3, "kind": "pure_decode", "started": 4.90, "finished": 6.25, "wall_ms": 1351.0},
        {"id": 4, "kind": "pure_decode", "started": 6.25, "finished": 7.60, "wall_ms": 1351.0},
        {"id": 5, "kind": "mixed", "started": 7.60, "finished": 9.30, "wall_ms": 1700.0},
        {"id": 6, "kind": "pure_decode", "started": 9.30, "finished": 10.65, "wall_ms": 1351.0},
    ]
    # ---- 分类器：plan.tokens 是 flattened packed query token，不是"每行一个请求" ----
    # 纯 prefill：一个请求 8192 行。旧实现写 len(tokens)==len(spans)，会在这里
    # 报 8192 != 1 —— 这正是首个 plan（pure prefill）崩溃的真实原因。
    assert classify([7] * 8192, [8192]) == ("pure_prefill", 0)
    assert classify([7] * 8192, [4096, 4096]) == ("pure_prefill", 0)
    # 纯 decode：8 个请求各 1 行 -1
    assert classify([DECODE_TOKEN] * 8, [1] * 8) == ("pure_decode", 8)
    # mixed：8 个 decode 行 + 一个 8192 行的 prefill 请求
    assert classify([DECODE_TOKEN] * 8 + [7] * 8192, [1] * 8 + [8192]) == ("mixed", 8)
    # 单 token prefill（最后一行重算）不能算成 decode
    assert classify([7], [1]) == ("pure_prefill", 0)
    # packed 行数与 qo_indptr 跨度不符：两个方向都必须在 classify 处拦住
    for tokens, spans in (([7] * 8191, [8192]),
                          ([7] * 8193, [8192]),
                          ([DECODE_TOKEN] * 8, [1] * 7 + [2]),
                          ([7] * 8192, [4096])):
        raised = False
        try:
            classify(tokens, spans)
        except AssertionError:
            raised = True
        assert raised, f"packed 行数 {len(tokens)} 与 spans={spans} 不符时必须报错"
    # span < 1 非法
    for spans in ([0], [1, 0], []):
        raised = False
        try:
            classify([], spans)
        except AssertionError:
            raised = True
        assert raised, f"spans={spans} 非法时必须报错"
    # -1 出现在多 token span 里：哨兵语义变了，必须报错而不是静默判成 prefill
    raised = False
    try:
        classify([DECODE_TOKEN, 7], [2])
    except AssertionError:
        raised = True
    assert raised, "-1 只能作为单行 decode 占位"
    # plan_shape：rows = packed 行数 = sum(spans)，requests = len(slots)
    from types import SimpleNamespace

    def fake_plan(tokens, spans, slots):
        indptr = [0]
        for span in spans:
            indptr.append(indptr[-1] + span)
        return SimpleNamespace(tokens=tokens, qo_indptr=indptr, slots=slots,
                               cache_groups=[SimpleNamespace(indices=list(range(4)))])

    shape = plan_shape(fake_plan([7] * 8192, [8192], [0]))
    assert shape == {"requests": 1, "rows": 8192, "decode_rows": 0,
                     "prefill_rows": 8192, "kind": "pure_prefill", "pages": 4}, shape
    shape = plan_shape(fake_plan([DECODE_TOKEN] * 8, [1] * 8, list(range(8))))
    assert shape["kind"] == "pure_decode" and shape["decode_rows"] == 8, shape
    shape = plan_shape(fake_plan([DECODE_TOKEN] * 8 + [7] * 8192, [1] * 8 + [8192],
                                list(range(9))))
    assert shape["kind"] == "mixed" and shape["decode_rows"] == 8 \
        and shape["prefill_rows"] == 8192 and shape["rows"] == 8200, shape
    raised = False
    try:
        plan_shape(fake_plan([7] * 8192, [8192], [0, 1]))   # slots 与请求数不一致
    except AssertionError:
        raised = True
    assert raised, "plan.slots 与 qo_indptr 请求数不一致必须报错"
    # 区间归因：4.90..6.25 恰好整段落在 plan 3
    share = attribute((4.90, 6.25), plans)
    assert abs(share["pure_decode"] - 1.0) < 1e-9, share
    assert abs(share["mixed"]) < 1e-9 and abs(share["uncovered"]) < 1e-9, share
    # 3.20..4.90 整段落在 mixed
    share = attribute((3.20, 4.90), plans)
    assert abs(share["mixed"] - 1.0) < 1e-9, share
    # 4.45..5.35 一半 mixed（0.45 s）一半 pure decode（0.45 s）
    share = attribute((4.45, 5.35), plans)
    assert abs(share["mixed"] - 0.5) < 1e-9, share
    assert abs(share["pure_decode"] - 0.5) < 1e-9, share
    # 落在计划之外的区间必须记成 uncovered
    share = attribute((-1.0, -0.5), [{"kind": "mixed", "started": 0.0, "finished": 1.0}])
    assert abs(share["uncovered"] - 1.0) < 1e-9, share
    assert dominant((3.20, 4.90), plans)["id"] == 2
    assert dominant((4.90, 6.25), plans)["id"] == 3
    # 判定：首请求（slot 0）TPOT 区间依次落在 mixed / pure decode 上
    requests = [{"slot": 0, "ttft_ms": 3200.0,
                 "intervals": [(3.20, 4.90), (4.90, 6.25), (7.60, 9.30)]}]
    result = judge(requests, plans)
    assert result["verdict"] == "MIXED_DOMINATED", result
    # 没有 pure decode plan 时必须给 UNSEPARABLE，而不是硬下结论
    result = judge(requests, [plan for plan in plans if plan["kind"] != "pure_decode"])
    assert result["verdict"] == "UNSEPARABLE", result
    # 只有 pure decode 的稳态
    result = judge([{"slot": 0, "ttft_ms": 10.0, "intervals": [(4.90, 6.25), (6.25, 7.60)]}], plans)
    assert result["verdict"] == "DECODE_DOMINATED", result
    print("self-test: classify / attribute / dominant / judge 全部通过（无需 torch）")


class Recorder:
    def __init__(self, gpu_phases=GPU_PHASES):
        self.gpu_phases = set(gpu_phases)
        self.stats = {}
        self.plans = []
        self.samples = []
        self.memory = []
        self.peak_mib = 0.0
        self._events = {}

    def _events_of(self, name):
        import torch

        pair = self._events.get(name)
        if pair is None:
            pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            self._events[name] = pair
        return pair

    @contextlib.contextmanager
    def phase(self, name, stream=None):
        import torch

        entry = self.stats.setdefault(
            name, {"count": 0, "wall_s": 0.0, "gpu_s": 0.0, "max_wall_s": 0.0})
        timed = name in self.gpu_phases
        if timed:
            begin, _ = self._events_of(name)
            if stream is None:
                begin.record()
            else:
                with torch.cuda.stream(stream):
                    begin.record()
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            entry["count"] += 1
            entry["wall_s"] += elapsed
            entry["max_wall_s"] = max(entry["max_wall_s"], elapsed)
            if timed:
                _, end = self._events_of(name)
                if stream is None:
                    end.record()
                else:
                    with torch.cuda.stream(stream):
                        end.record()
                end.synchronize()
                entry["gpu_s"] += begin.elapsed_time(end) / 1000.0

    def ordered(self):
        return [name for name in PHASES if name in self.stats] + \
               [name for name in self.stats if name not in PHASES]

    def table(self, plans=1, layers=1):
        head = (f"{'phase':22s} {'n/plan':>8s} {'wall ms/plan':>13s} {'gpu ms/plan':>12s} "
                f"{'host gap':>9s} {'max ms':>9s} {'ms/layer':>9s}")
        lines = [head, "-" * len(head)]
        for name in self.ordered():
            entry = self.stats[name]
            wall = entry["wall_s"] * 1000.0 / max(1, plans)
            gpu = entry["gpu_s"] * 1000.0 / max(1, plans)
            gap = f"{wall - gpu:9.2f}" if name in self.gpu_phases else f"{'-':>9s}"
            per_layer = entry["wall_s"] * 1000.0 / max(1, layers)
            lines.append(f"{name:22s} {entry['count'] / max(1, plans):8.2f} {wall:13.2f} "
                         f"{gpu:12.2f} {gap} {entry['max_wall_s'] * 1000.0:9.2f} "
                         f"{per_layer:9.3f}")
        return "\n".join(lines)


def memory_snapshot():
    import torch

    free, total = torch.cuda.mem_get_info()
    return {"allocated_mib": torch.cuda.memory_allocated() / 1024 ** 2,
            "reserved_mib": torch.cuda.memory_reserved() / 1024 ** 2,
            "free_mib": free / 1024 ** 2, "total_mib": total / 1024 ** 2}


def install_memory(recorder):
    # engine __init__ 末尾的 empty_cache 是本轮实测的关键动作（allocated≈115 /
    # reserved≈140 GiB），必须在构造 engine 之前装上才能记录到它。
    import torch

    original = torch.cuda.empty_cache

    def wrapper():
        before = memory_snapshot()
        original()
        after = memory_snapshot()
        recorder.memory.append({"event": "empty_cache", "before": before, "after": after})
        print(f"empty_cache: reserved {before['reserved_mib'] / 1024:.1f} -> "
              f"{after['reserved_mib'] / 1024:.1f} GiB, free {after['free_mib'] / 1024:.1f} GiB",
              flush=True)

    torch.cuda.empty_cache = wrapper


class Patch:
    def __init__(self, recorder):
        self.recorder = recorder
        self.applied = []

    def method(self, owner, name, phase=None, plan_stream=False):
        original = getattr(owner, name)
        recorder = self.recorder
        label = phase or name

        def wrapper(*args, **kwargs):
            stream = args[0].stream if plan_stream else None
            with recorder.phase(label, stream=stream):
                return original(*args, **kwargs)

        functools.update_wrapper(wrapper, original)
        setattr(owner, name, wrapper)
        self.applied.append(f"{getattr(owner, '__name__', owner)}.{name}")

    def module_function(self, module, name, phase=None):
        original = getattr(module, name)
        recorder = self.recorder
        label = phase or name

        def wrapper(*args, **kwargs):
            with recorder.phase(label):
                return original(*args, **kwargs)

        functools.update_wrapper(wrapper, original)
        setattr(module, name, wrapper)
        self.applied.append(f"{module.__name__}.{name}")

    def collective(self, name):
        import torch.distributed as dist

        original = getattr(dist, name)
        recorder = self.recorder

        def wrapper(*args, **kwargs):
            with recorder.phase(f"nccl.{name}"):
                return original(*args, **kwargs)

        setattr(dist, name, wrapper)
        self.applied.append(f"torch.distributed.{name}")


# hook 目标函数与其所属源文件：self_test 用 AST 在这里做 CPU 侧「存在性 + 签名」守卫，
# 生产代码改名/改签名时不需要 GPU 就能发现（而不是跑到第一个 plan 才 TypeError）。
HOOK_SOURCES = {
    "model": "python/agent_infer/models/glm53_model.py",
    "engine": "python/agent_infer/runtime/engine/glm53_engine.py",
    "parallel": "python/agent_infer/runtime/parallel.py",
    "pp_bridge": "python/agent_infer/runtime/pp_bridge.py",
}
# (方法名, phase 名, 是否按 engine.stream 记 GPU 事件)
ENGINE_HOOKS = (
    ("forward", "plan", True),
    ("forward_pp", "plan", True),
    ("prepare_context", "prepare_context", False),
    ("fill_visible", "fill_visible", False),
    ("slot_table", "slot_table", False),
    ("sample", "sample", False),
    ("wait_result", "wait_result", False),
)
MODEL_HOOKS = (
    ("forward_layers", "model.forward_layers"),
    ("write_index_k", "write_index_k"),
    ("index_projection", "index_projection"),
    # 生产 forward_layers 现在调 index_topk_for_context（纯 decode 时它转调 index_topk，
    # mixed plan 时按 request 切片后逐请求调 index_topk）。不装它就只能看到子阶段。
    ("index_topk_for_context", "index_topk_for_context"),
    ("index_topk", "index_topk"),
    ("score_index", "score_index"),          # 已不在热路径：计数应为 0
    ("_slots_from_logits", "slots_from_logits"),
    ("_mqa_logits", "mqa_logits"),
    ("topk_slots", "topk_slots"),
    ("mla", "mla"),
    ("_sparse_mla", "sparse_mla"),
    ("moe", "moe"),
    ("grouped_experts", "grouped_experts"),
    ("hpc_experts", "hpc_experts"),
    ("lm_head_logits", "lm_head"),
)
DCP_HOOKS = ("gather_q", "local_public_kv", "merge_attention")
PP_HOOKS = (("_send", "pp_send"), ("_recv", "pp_recv"),
             ("_broadcast_command", "pp_broadcast"))
# merge_attention 现在只发一次 packed all_gather_into_tensor（不是两次 all_gather），
# 所以这个集合同样要裁进计时表，否则层内 NCCL 在 collective 级看不到。
COLLECTIVES = ("all_reduce", "all_gather", "all_gather_into_tensor", "broadcast")


def install(recorder):
    import sgl_kernel

    from agent_infer.models import glm53_model
    from agent_infer.runtime import parallel, pp_bridge
    from agent_infer.runtime.engine import glm53_engine

    patch = Patch(recorder)
    for name, phase, plan_stream in ENGINE_HOOKS:
        patch.method(glm53_engine.Glm53Engine, name, phase, plan_stream=plan_stream)
    for name, phase in MODEL_HOOKS:
        patch.method(glm53_model.Glm53Model, name, phase)
    for name in DCP_HOOKS:
        patch.method(parallel.DcpPartition, name, name)
    for name, phase in PP_HOOKS:
        patch.module_function(pp_bridge, name, phase)
    for name in COLLECTIVES:
        patch.collective(name)
    patch.module_function(sgl_kernel, "fast_topk_v2", "fast_topk")
    install_kernel_timers(recorder)
    return patch


def install_kernel_timers(recorder):
    # flashinfer 的 plan/run 是 Python 方法，可在不改生产文件的前提下分段计时。
    import flashinfer

    wrapper = flashinfer.BatchMLAPagedAttentionWrapper
    original_plan, original_run = wrapper.plan, wrapper.run

    def plan(*args, **kwargs):
        with recorder.phase("mla_plan"):
            return original_plan(*args, **kwargs)

    def run(*args, **kwargs):
        with recorder.phase("mla_run"):
            return original_run(*args, **kwargs)

    wrapper.plan, wrapper.run = plan, run


EXPECTED_INDEX_TOPK_PARAMS = ("self", "layer", "x_norm", "q_lora", "positions", "packed_k",
                              "packed_scale", "visible", "pack_slots", "projection",
                              "row_budget_bytes")


def install_chunk_equivalence(recorder, check_times=1):
    """验证 indexer 行分块不影响结果：用更小的行预算把**生产函数本身**再跑一遍比对。

    为什么必须镜像 index_topk 的完整签名：mixed plan 里 index_topk_for_context 会给
    index_topk 传 `projection=`（此时 x_norm/q_lora 是 None），少一个参数不是"漏计时"
    而是直接 TypeError 把 profile 跑挂。参考那次用 `row_budget_bytes` 强制至少切 2 块，
    确保真的走到分块分支；比较仍是逐位相等（torch.equal），不放松。
    """
    import torch

    from agent_infer.models.glm53_model import Glm53Model

    original = Glm53Model.index_topk
    state = {"left": check_times, "checked": 0, "skipped": 0}

    def wrapper(self, layer, x_norm, q_lora, positions, packed_k, packed_scale, visible,
                pack_slots, projection=None, row_budget_bytes=None):
        result = original(self, layer, x_norm, q_lora, positions, packed_k, packed_scale,
                          visible, pack_slots, projection=projection,
                          row_budget_bytes=row_budget_bytes)
        if state["left"] > 0:
            state["left"] -= 1
            rows, columns = positions.shape[0], packed_k.shape[0]
            if rows < 2:
                state["skipped"] += 1
                print(f"chunk 等价性：rows={rows} < 2，构不出更小的行预算，跳过", flush=True)
                return result
            row_bytes = -(-columns // 256) * 256 * 4
            max_rows = max(1, rows // 2)          # => 至少 2 块
            ref = original(self, layer, x_norm, q_lora, positions, packed_k, packed_scale,
                           visible, pack_slots, projection=projection,
                           row_budget_bytes=max_rows * row_bytes)
            equal = (bool(torch.equal(result[0].to(ref[0].dtype), ref[0]))
                     and bool(torch.equal(result[1].to(ref[1].dtype), ref[1])))
            state["checked"] += 1
            recorder.chunk_equivalence = equal
            print(f"chunk 等价性（{max_rows} 行/块 vs 生产预算，rows={rows}, "
                  f"columns={columns}）：{'相同' if equal else '不同'}", flush=True)
            assert equal, "indexer 行分块改变了结果，行分块前提不成立"
        return result

    Glm53Model.index_topk = wrapper
    return state


def plan_shape(plan):
    """plan 的形状摘要。rows 是 packed query 行数（= sum(spans)），requests 是请求数。"""
    spans = [end - begin for begin, end in zip(plan.qo_indptr, plan.qo_indptr[1:])]
    # 正确的配对是「请求 ↔ qo_indptr 跨度」：plan.slots 每请求一个槽位。
    assert len(plan.slots) == len(spans), (
        f"plan.slots {len(plan.slots)} 与 qo_indptr 请求数 {len(spans)} 不一致")
    kind, decode_requests = classify(list(plan.tokens), spans)
    return {"requests": len(plan.slots), "rows": len(plan.tokens),
            "decode_rows": decode_requests,
            "prefill_rows": len(plan.tokens) - decode_requests,
            "kind": kind, "pages": len(plan.cache_groups[0].indices)}


def submit(scheduler, uid, tokens, out_tokens):
    import msgpack

    scheduler.accept(msgpack.packb({"kind": "submit", "api": {
        "uid": uid, "max_tokens": out_tokens, "temperature": 0,
        "ignore_eos": True, "profile": False}, "tokens": tokens}))
    slot = scheduler.slot_of(uid)
    assert slot >= 0, f"请求 {uid} 未被接纳（容量不足），先减小 --prefix-tokens 或 --requests"
    return slot


def drive(engine, recorder, scheduler, args, trace_out):
    import msgpack
    import torch

    # 一律走 forward_pp：它按 start_layer/end_layer 跑，且末段自带 lm_head 与采样。
    # 只跑一部分层时没有 logits，不能采样；此时用 --max-plans 截断，只测 plan 内耗时。
    complete = engine.end_layer >= engine.config["model_config"]["num_hidden_layers"]
    assert complete or args.max_plans > 0, (
        "只跑部分层时无法采样推进调度，必须配 --max-plans 截断")
    pending = []
    step = 0
    idle = 0
    while scheduler.active or pending:
        plan = scheduler.next()
        if not plan.slots:
            idle += 1
            assert idle < 100000, "调度器长时间没有可运行计划"
            if not pending:
                time.sleep(0.001)
            continue
        idle = 0
        shape = plan_shape(plan)
        record = {"id": plan.id, "step": step, **shape,
                  "started": time.perf_counter(), "finished": None}
        torch.cuda.reset_peak_memory_stats()
        if args.trace and step == args.trace_at:
            context = trace_plan(engine, plan, args.trace_at, trace_out)
        else:
            context, _ = engine.forward_pp(plan)
        engine.stream.synchronize()
        record["finished"] = time.perf_counter()
        record["wall_ms"] = (record["finished"] - record["started"]) * 1000.0
        record["peak_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
        recorder.peak_mib = max(recorder.peak_mib, record["peak_mib"])
        recorder.plans.append(record)
        step += 1
        if complete:
            engine.sample(context)
            now = time.perf_counter()
            for slot in plan.sample_slots:
                recorder.samples.append((slot, now))
            pending.append(context)
            if pending and (len(pending) >= args.pending or not scheduler.active):
                oldest = pending.pop(0)
                scheduler.finish(oldest.plan, engine.wait_result(oldest))
        if args.max_plans and step >= args.max_plans:
            break
    while pending:
        oldest = pending.pop(0)
        scheduler.finish(oldest.plan, engine.wait_result(oldest))
    for payload in scheduler.drain():
        msgpack.unpackb(payload, raw=False)


def trace_plan(engine, plan, step, trace_out):
    from torch.profiler import ProfilerActivity, profile

    # 先跑一次把该 shape 的 JIT 与 workspace 预热掉，再抓同一条计划。
    context, _ = engine.forward_pp(plan)
    engine.stream.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False, with_stack=True) as captured:
        context, _ = engine.forward_pp(plan)
        engine.stream.synchronize()
    trace_out.mkdir(parents=True, exist_ok=True)
    # 所有 rank 都跑 profiler 以保持集合通信对齐，但只有 rank0 落盘；
    # 多 rank 写同一文件会在 rename 阶段互相覆盖并留下不存在的 .tmp。
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        captured.export_chrome_trace(str(trace_out / "plan-trace-rank0.json"))
        (trace_out / "plan-kernels.txt").write_text(
            captured.key_averages().table(sort_by="self_cuda_time_total", row_limit=80))
        counts = sorted(((row.count, row.key) for row in captured.key_averages()), reverse=True)
        (trace_out / "plan-launches.txt").write_text(
            "\n".join(f"{count:8d}  {key}" for count, key in counts[:60]) + "\n")
        print(f"plan #{step} 的 trace 已写入 {trace_out}/plan-trace-rank0.json", flush=True)
    return context


def attribution(recorder, submitted):
    tokens = {}
    for slot, at in recorder.samples:
        tokens.setdefault(slot, []).append(at)
    rows = []
    for slot, ats in sorted(tokens.items()):
        if slot not in submitted:
            continue
        intervals = [(a, b) for a, b in zip(ats, ats[1:])]
        tpot = [(b - a) * 1000.0 for a, b in intervals]
        rows.append({"slot": slot, "ttft_ms": (ats[0] - submitted[slot]) * 1000.0,
                     "tpot_ms": tpot,
                     "tpot_mean_ms": sum(tpot) / len(tpot) if tpot else 0.0,
                     "intervals": intervals})
    return rows


def group(plans):
    if not plans:
        return {"plans": 0, "mean_ms": 0.0, "max_ms": 0.0, "sum_ms": 0.0}
    walls = [plan["wall_ms"] for plan in plans]
    return {"plans": len(plans), "mean_ms": sum(walls) / len(walls),
            "max_ms": max(walls), "sum_ms": sum(walls)}


def summary(recorder, layers, start_plan):
    plans = [plan for plan in recorder.plans if plan["step"] >= start_plan]
    return {
        "plans": len(plans),
        "total_ms": sum(plan["wall_ms"] for plan in plans),
        "pure_decode": group([plan for plan in plans if plan["kind"] == "pure_decode"]),
        "mixed": group([plan for plan in plans if plan["kind"] == "mixed"]),
        "pure_prefill": group([plan for plan in plans if plan["kind"] == "pure_prefill"]),
        "peak_mib": recorder.peak_mib,
        "memory": recorder.memory,
        "layers": layers,
        "phases": {name: dict(entry) for name, entry in recorder.stats.items()},
    }


def prefill_prompts(count, vocab, prefix_tokens, tail_tokens):
    import torch

    generator = torch.Generator().manual_seed(SEED)
    prefix = torch.randint(0, vocab, (prefix_tokens,), generator=generator).tolist()
    prompts = []
    for _ in range(count):
        tail = torch.randint(0, vocab, (tail_tokens,), generator=generator).tolist()
        prompts.append(prefix + tail)
    return prompts


def init_distributed():
    import torch
    import torch.distributed as dist

    if "RANK" in os.environ:
        # 本工具是单机 TP profile：必须在建 NCCL group 前选当前 local device。
        torch.cuda.set_device(int(os.environ["RANK"]))
        dist.init_process_group("nccl")
        return dist.get_rank(), dist.get_world_size(), dist.group.WORLD
    torch.cuda.set_device(0)
    return 0, 1, None


def emit(recorder, report, args, plans):
    output = pathlib.Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, default=str))
    lines = [f"plan 总数 {report['plans']}（跳过前 {args.start_plan} 个），"
             f"总时长 {report['elapsed_ms']:.0f} ms",
             f"pure_decode {report['pure_decode']}",
             f"mixed       {report['mixed']}",
             f"pure_prefill{report['pure_prefill']}",
             f"单 plan 峰值显存 {report['peak_mib'] / 1024:.2f} GiB", "",
             recorder.table(plans=report["plans"], layers=report["layers"]), ""]
    if report["memory"]:
        for event in report["memory"]:
            after = event["after"]
            lines.append(f"{event['event']}: reserved {after['reserved_mib'] / 1024:.1f} GiB, "
                         f"allocated {after['allocated_mib'] / 1024:.1f} GiB, "
                         f"free {after['free_mib'] / 1024:.1f} GiB")
    complete_run = args.end_layer < 0 or args.end_layer >= args.layers
    if complete_run:
        verdict = judge(report["attribution"], plans) if plans else None
    else:
        # partial-head 没有末段 lm_head/sample，不产生 TTFT/TPOT；这里只报告
        # 已完成的 kernel/阶段统计，不能把空 attribution 当运行失败或 SLA 结果。
        verdict = None
        lines += ["", f"partial-head: 只跑层 [0,{args.end_layer})，不生成 TTFT/TPOT verdict"]
    if verdict is not None:
        lines += ["", "mixed vs pure decode 判定：",
                  f"  verdict = {verdict['verdict']}",
                  f"  请求 {verdict['request']}：TTFT {verdict['ttft_ms']:.0f} ms，"
                  f"{verdict['intervals']} 个 TPOT 区间",
                  f"  区间内 mixed 占比 {verdict['mixed_share']:.0%}，"
                  f"pure_decode 占比 {verdict['pure_decode_share']:.0%}",
                  f"  mixed {verdict['mixed_plans']} 个，均值 {verdict['mixed_mean_ms']:.0f} ms；"
                  f"pure_decode {verdict['pure_decode_plans']} 个，"
                  f"均值 {verdict['pure_decode_mean_ms']:.0f} ms"]
    lines += ["", "逐请求 TTFT/TPOT（ms）："]
    for row in report["attribution"]:
        lines.append(f"  slot {row['slot']}: TTFT {row['ttft_ms']:.0f}, "
                     f"TPOT mean {row['tpot_mean_ms']:.0f}, "
                     f"TPOT {[round(value) for value in row['tpot_ms'][:8]]}")
    text = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(text)
    print(text, flush=True)


def run_engine(args):
    from agent_infer.runtime.config import load
    from agent_infer.runtime.engine.glm53_engine import Glm53Engine

    config = load(args.config)
    if args.cache_blocks > 0:
        config = config | {"cache_group_blocks": {"glm53": args.cache_blocks},
                           "num_pages": args.cache_blocks}
    if args.dcp_size >= 0:
        config = config | {"dcp_size": args.dcp_size}
    rank, world, process_group = init_distributed()
    layers = config["model_config"]["num_hidden_layers"]
    end_layer = layers if args.end_layer < 0 else args.end_layer
    assert args.start_layer < end_layer <= layers, "层区间无效"
    config = config | {"start_layer": args.start_layer, "end_layer": end_layer}
    if world == 1 and config.get("dcp_size", 1) != 1:
        print("单进程运行：强制 dcp_size=1，只用于仪表冒烟，不能当作 DCP 计时", flush=True)
        config = config | {"dcp_size": 1}
    recorder = Recorder()
    install_memory(recorder)
    engine = Glm53Engine(config, rank, world, process_group)
    recorder.memory.append({"event": "engine_ready", "before": None, "after": memory_snapshot()})
    patch = install(recorder)
    if args.check_chunks:
        install_chunk_equivalence(recorder)
        if args.start_plan == 0:
            print("注意：--check-chunks 会给第一次 index_topk 追加一次参考计算，"
                  "该 plan 的 index_topk/_mqa_logits/slots_from_logits 计数翻倍；"
                  "统计请配 --start-plan >= 1", flush=True)
    scheduler = engine.cache_pool.scheduler(config)
    prompts = prefill_prompts(args.requests, config["model_config"]["vocab_size"],
                              args.prefix_tokens, args.tail_tokens)
    submitted = {}
    started = time.perf_counter()
    for index, prompt in enumerate(prompts):
        submitted[submit(scheduler, f"profile-{index}", prompt, args.tokens)] = \
            time.perf_counter()
    trace_out = pathlib.Path(args.out) / "trace"
    drive(engine, recorder, scheduler, args, trace_out)
    elapsed = time.perf_counter() - started
    report = summary(recorder, engine.end_layer - engine.start_layer, args.start_plan)
    report["elapsed_ms"] = elapsed * 1000.0
    report["attribution"] = attribution(recorder, submitted)
    report["patched"] = patch.applied
    if rank == 0:
        emit(recorder, report, args, [plan for plan in recorder.plans
                                      if plan["step"] >= args.start_plan])
    import torch.distributed as dist

    if dist.is_initialized():
        dist.barrier()
    engine.close()
    if dist.is_initialized():
        dist.destroy_process_group()


def bench_bridge(args):
    # 复刻 PPStage0Worker/PPStage1Worker 的 forward 命令，量化段边界固定开销。
    import torch

    from agent_infer.runtime import pp_bridge

    hidden = torch.randn(args.bridge_rows, args.hidden_size, dtype=torch.bfloat16)
    slots = torch.randint(0, 4096, (args.bridge_rows, args.index_topk), dtype=torch.int32)
    lens = torch.full((args.bridge_rows,), args.index_topk, dtype=torch.int32)
    indices = list(range(args.bridge_pages))
    payload = {
        "kind": "forward", "batch": 7, "plan": {
            "id": 7, "tokens": [-1] * args.bridge_rows,
            "sources": list(range(args.bridge_rows)),
            "positions": [100] * args.bridge_rows,
            "qo_indptr": list(range(args.bridge_rows + 1)),
            "sample_rows": list(range(args.bridge_rows)),
            "sample_slots": list(range(args.bridge_rows)),
            "temperature": [0.0] * args.bridge_rows, "top_p": [1.0] * args.bridge_rows,
            "top_k": [0] * args.bridge_rows, "writes": list(range(args.bridge_rows)),
            "indices": indices, "indptr": [len(indices)]},
        "hidden": hidden, "slots": slots, "lens": lens, "ordinal": 21}
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.bridge_port))
    server.listen(1)
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect(("127.0.0.1", args.bridge_port))
    link, _ = server.accept()
    for _ in range(5):
        pp_bridge._send(client, payload)
        pp_bridge._recv(link)
    started = time.perf_counter()
    for _ in range(args.bridge_iters):
        pp_bridge._send(client, payload)
        pp_bridge._recv(link)
    elapsed = (time.perf_counter() - started) / args.bridge_iters * 1000.0
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    print(f"段边界单命令往返 {elapsed:.2f} ms（payload {len(buffer.getvalue()) / 1024.0:.0f} KiB，"
          f"rows {args.bridge_rows}，pages {args.bridge_pages}）")
    print(f"生产每 plan 至少 3 条命令（forward/sample/retire），固定开销下界约 "
          f"{elapsed * 3:.0f} ms/plan")
    client.close()
    link.close()
    server.close()


def bench_fill_visible(args):
    # slot_table 的 Python 展开与 H2D 在 decode 每步重建，单独量化。
    import torch

    page = 64
    for pages in args.fill_pages:
        owned = list(range(pages))
        started = time.perf_counter()
        slots = [index * page + offset for index in owned for offset in range(page)]
        expand = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        torch.tensor(slots, dtype=torch.int32, device="cuda")
        upload = (time.perf_counter() - started) * 1000.0
        torch.cuda.synchronize()
        started = time.perf_counter()
        torch.tensor(slots, dtype=torch.int32, pin_memory=True).to("cuda", non_blocking=True)
        pinned = (time.perf_counter() - started) * 1000.0
        torch.cuda.synchronize()
        gpu_pages = torch.arange(pages, device="cuda", dtype=torch.int32) * page
        offsets = torch.arange(page, device="cuda", dtype=torch.int32)
        started = time.perf_counter()
        torch.add(gpu_pages.repeat_interleave(page), offsets.repeat(pages))
        torch.cuda.synchronize()
        gpu_build = (time.perf_counter() - started) * 1000.0
        print(f"pages {pages:5d} slots {len(slots):7d}: Python 展开 {expand:7.2f} ms, "
              f"torch.tensor(list) {upload:7.2f} ms, pinned 上传 {pinned:7.2f} ms, "
              f"纯 GPU 构造 {gpu_build:7.2f} ms")
    print("生产 decode 每步对每个请求各做一次；c8×82K 上下文合计 8×1280 页")


def bench_logits_budget(args):
    # 只估算分块行数，不需要 GPU：用于核对 2 GiB 预算在目标形状下的切分。
    for columns in args.budget_columns:
        row_bytes = -(-columns // 256) * 256 * 4
        max_rows = max(1, 2 * 1024 ** 3 // row_bytes)
        print(f"columns {columns:7d}: row_bytes {row_bytes / 1024 ** 2:6.2f} MiB, "
              f"2 GiB 预算下每块 {max_rows:5d} 行；"
              f"c8 混合 plan（8 200 行）切 {-(-8200 // max_rows)} 块，"
              f"c1 chunk（8 192 行）切 {-(-8192 // max_rows)} 块")


def bench_dcp(args):
    import torch

    from agent_infer.runtime.parallel import DcpPartition

    if not torch.distributed.is_initialized():
        raise SystemExit("DCP 计时需要 torchrun 启动（--nproc-per-node=4）才能建立通信组")
    rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    torch.cuda.set_device(rank)
    dcp = DcpPartition(world, rank, args.heads, torch.distributed.group.WORLD)
    rows, topk = args.bridge_rows, args.index_topk
    q_abs = torch.randn(rows, args.heads, 512, device="cuda", dtype=torch.bfloat16)
    out = torch.randn(rows, args.heads * world, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.randn(rows, args.heads * world, device="cuda", dtype=torch.float32)
    slots = torch.randint(0, 4096, (rows, topk), device="cuda", dtype=torch.int32)

    def timed(name, function, iters=20):
        for _ in range(5):
            function()
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(iters):
            function()
        torch.cuda.synchronize()
        print(f"{name:20s} {(time.perf_counter() - started) / iters * 1000.0:7.3f} ms/次")

    timed("local_public_kv", lambda: dcp.local_public_kv(slots))
    timed("gather_q", lambda: dcp.gather_q(q_abs))
    timed("merge_attention", lambda: dcp.merge_attention(out, lse))
    # merge_attention 现在是**一次 packed all_gather_into_tensor**（out+LSE 打包进 int32），
    # 不是两次 all_gather；q_replicated 时两个 gather_q 由 q_b_qrep 省掉。
    print(f"每层最多 2 次 gather_q + 1 次 merge_attention（后者含 1 次 packed "
          f"all_gather_into_tensor，合计 3 次 collective 上界）；"
          f"{args.layers} 层即 {3 * args.layers} 次/plan")
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def run_phase(args):
    if args.bench == "logits":
        bench_logits_budget(args)
        return
    import torch

    torch.cuda.init()
    if args.bench == "bridge":
        bench_bridge(args)
        return
    if args.bench == "fill":
        torch.cuda.set_device(0)
        bench_fill_visible(args)
        return
    if args.bench == "dcp":
        init_distributed()
        bench_dcp(args)
        return
    raise SystemExit(f"未知 --bench {args.bench}")


def run_server(args):
    # 生产服务的测量入口：先装仪表，再用生产入口启动，收到信号或正常退出时落盘。
    import runpy

    recorder = Recorder()
    install_memory(recorder)
    install(recorder)
    dumped = []

    def dump(*_):
        if dumped:
            return
        dumped.append(True)
        output = pathlib.Path(args.out)
        output.mkdir(parents=True, exist_ok=True)
        report = summary(recorder, args.layers, 0)
        report["attribution"] = []
        (output / "server-summary.json").write_text(json.dumps(report, indent=2, default=str))
        text = recorder.table(plans=max(1, report["plans"]), layers=args.layers)
        (output / "server-summary.txt").write_text(text + "\n")
        print(text, flush=True)
        raise SystemExit(0)

    atexit.register(dump)
    signal.signal(signal.SIGTERM, dump)
    signal.signal(signal.SIGINT, dump)
    sys.argv = ["agent_infer.api.server"] + list(args.server_argv)
    runpy.run_module("agent_infer.api.server", run_name="__main__")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["engine", "phase", "server", "self-test"],
                        default="engine")
    parser.add_argument("--config", default="configs/glm53-pp2-dcp4.yaml")
    parser.add_argument("--out", default="tmp/glm53-opt/profile")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--pending", type=int, default=1)
    parser.add_argument("--prefix-tokens", type=int, default=PREFIX_TOKENS)
    parser.add_argument("--tail-tokens", type=int, default=TAIL_TOKENS)
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--end-layer", type=int, default=-1,
                        help="默认全部层；TP4 全模型会超过单卡显存，须用 41 只跑头段")
    parser.add_argument("--layers", type=int, default=78)
    parser.add_argument("--start-plan", type=int, default=0)
    parser.add_argument("--cache-blocks", type=int, default=0,
                        help="覆盖 cache_group_blocks（0 表示沿用配置）；81920 token 需要 >=1280")
    parser.add_argument("--dcp-size", type=int, default=-1,
                        help="覆盖 dcp_size（-1 表示沿用配置）；TP8 冒烟时设为 1")
    parser.add_argument("--max-plans", type=int, default=0,
                        help="截断到前 N 个 plan；只跑部分层时必填")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--trace-at", type=int, default=2)
    parser.add_argument("--check-chunks", action="store_true",
                        help="用一半的行预算重算 indexer top-k 并断言与生产路径逐位相同")
    parser.add_argument("--bench", choices=["bridge", "fill", "dcp", "logits"], default="fill")
    parser.add_argument("--bridge-rows", type=int, default=8)
    parser.add_argument("--bridge-pages", type=int, default=1280)
    parser.add_argument("--bridge-port", type=int, default=30411)
    parser.add_argument("--bridge-iters", type=int, default=200)
    parser.add_argument("--hidden-size", type=int, default=6144)
    parser.add_argument("--index-topk", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--fill-pages", type=int, nargs="+", default=[1280, 1280 * 8])
    parser.add_argument("--budget-columns", type=int, nargs="+",
                        default=[81920, 655360, 737280])
    parser.add_argument("--server-argv", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if args.mode == "self-test":
        self_test()
        return
    if args.mode == "phase":
        run_phase(args)
        return
    if args.mode == "server":
        run_server(args)
        return
    run_engine(args)


if __name__ == "__main__":
    main()
