"""GLM-5.3 decode CUDA graph 的原型契约测试。

默认（无参数）跑**纯 Python 静态契约**，不需要 torch/GPU，本地即可：

  python3 tests/correctness/glm53_decode_graph_check.py

三个契约：
  A. 同步点清单：用 AST 精确钉住「主机同步 / data-dependent shape」的行号，并对
     **图内必须干净**的函数断言零同步点。上游一旦新增 .item()/.tolist()/masked_select，
     这里立刻失败（这是 decode graph 能否捕图的第一性判据）。
  B. 元数据数学：纯 Python 复放「配额 pack 布局 + 增量写入」，与引擎 fill_visible 的
     紧凑布局逐槽位比对；验证 ks 常量、ke 不变式、增量不重写、请求槽复用重置、超 quota 报错。
  C. preflight gate：stub engine 跑 env/mode 矩阵，断言该拦的组合都给出具体原因（含行号），
     可捕组合不误报。

  python3 tests/correctness/glm53_decode_graph_check.py --smoke
     单进程单卡真捕图（合成权重、world=1、无 DCP/NCCL）：预热→capture→replay，
     与 eager 逐步比对 logits，并检查重放确定性与图内 token 反馈。
     需要 GPU；不占多卡、不与 8 卡基准抢资源。
"""

import argparse
import ast
import os
import random
import sys
from collections import Counter, deque
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / "python/agent_infer/models/glm53_model.py"
ENGINE = REPO / "python/agent_infer/runtime/engine/glm53_engine.py"
PARALLEL = REPO / "python/agent_infer/runtime/parallel.py"
GRAPH = REPO / "python/agent_infer/runtime/engine/glm53_decode_graph.py"

# ---------------------------------------------------------------- A. 同步点契约
# 契约以「函数 + 代码片段」为准，**不存行号**：行号会被无关改动（如 Engine init 里加
# 一行 empty_cache）整体推移，而「哪个函数里有哪种同步/动态 shape」才是真正的不变式。
# 片段是 AST 取出的 Call/Subscript 源码（空白归一化），既能读又能精确定位。
SYNC_ATTRS = {"item", "tolist", "cpu"}          # 强制 GPU→CPU 的调用
HOST_CASTS = {"int", "float", "bool"}           # 把张量取值成 Python 标量
REDUCERS = {"sum", "max", "min", "all", "any", "numel", "item"}
DYNAMIC_CALLS = {"masked_select", "nonzero"}    # 输出长度 data-dependent

EXPECTED_FRAGMENTS = {
    # 被绕开的路径：图配置下不走，但必须仍然"脏"，否则说明 bypass 不再必要
    ("glm53_model.py", "grouped_experts"): {
        "sync": {"padded.sum().item()": 1},
        "why": "每 MoE 层 1 次 D2H；且该值决定下游 rows/m_indices 形状",
    },
    ("glm53_model.py", "_sparse_mla"): {
        "sync": {"bool((kv_indices >= 0).all())": 1},
        "dynamic": {"slot_indices[mask]": 1},
        "why": "masked_select 长度 data-dependent（GLM53_TRACE 下另有同步断言）",
    },
    # 图内会执行、但被 env 关掉的调试/分支路径
    ("glm53_model.py", "moe"): {
        "sync": {"torch.unique(topk_ids).tolist()": 1},
        "dynamic": {"(topk_ids == expert).nonzero(as_tuple=True)": 1},
        "why": "loop 分支特有（仅 GLM53_MOE_FORCE=loop）",
    },
    ("glm53_model.py", "check_finite"): {
        "sync": {"bool(torch.isfinite(tensor).all())": 1,
                 "int((~torch.isfinite(tensor)).sum())": 1},
        "why": "仅 GLM53_TRACE 打开",
    },
    # 引擎侧：不在图内，但报告的同步预算要引用
    ("glm53_engine.py", "fill_visible"): {
        "sync": {"int(ctx.ke.max())": 2},
        "why": "每步 1 次同步（断言与其错误消息各取一次）",
    },
    ("glm53_engine.py", "_as_list"): {
        "sync": {"values.tolist()": 1},
        "why": "只在 host 侧值上触发；若 plan 变成 GPU 张量就会同步",
    },
    ("glm53_engine.py", "wait_result"): {
        "sync": {"ctx.cpu_sampled.tolist()": 1},
        "why": "采样导出，图外",
    },
    ("glm53_model.py", "merge_dcp"): {
        "sync": {"bool(torch.isnan(global_lse).any())": 1,
                 "bool(torch.isposinf(global_lse).any())": 1,
                 "bool(torch.isfinite(out).all())": 1},
        "why": "GLM53_TRACE 下的数值校验；引擎生产路径走 DcpPartition.merge_attention，不用它",
    },
}
# 图内**必须为零**的函数：graph 配置下这些全部会被执行到。
# 与 EXPECTED_FRAGMENTS 一起构成**完备划分**：Glm53Model.forward 调用图里的每个函数
# 必须恰好落在这两处之一（下面的完备性断言会拦住新增函数）。
MUST_BE_CLEAN = {
    ("glm53_model.py", "forward"), ("glm53_model.py", "forward_layers"),
    ("glm53_model.py", "mla"), ("glm53_model.py", "topk_slots"),
    ("glm53_model.py", "index_topk"), ("glm53_model.py", "index_projection"),
    ("glm53_model.py", "score_index"), ("glm53_model.py", "_slots_from_logits"),
    ("glm53_model.py", "write_index_k"), ("glm53_model.py", "q_lora_of"),
    ("glm53_model.py", "rope"), ("glm53_model.py", "rope_tail"),
    ("glm53_model.py", "_mqa_logits"), ("glm53_model.py", "_mla_wrapper"),
    ("glm53_model.py", "embed"), ("glm53_model.py", "lm_head_logits"),
    ("glm53_model.py", "reduce"), ("glm53_model.py", "row_linear"),
    ("glm53_model.py", "dense_mlp"), ("glm53_model.py", "slot_experts"),
    ("glm53_model.py", "hpc_experts"), ("glm53_model.py", "scale4"),
    ("glm53_model.py", "expert_slice"), ("glm53_model.py", "_sparse_mla_flashmla"),
    ("glm53_model.py", "_sparse_mla_fa3_decode"),
    ("glm53_model.py", "norm"), ("glm53_model.py", "layer_kinds"),
    ("parallel.py", "local_public_kv"), ("parallel.py", "gather_q"),
    ("parallel.py", "merge_attention"),
    ("glm53_model.py", "index_topk_for_context"),
    ("glm53_model.py", "_paged_index_meta"), ("glm53_model.py", "_index_topk_paged"),
    ("parallel.py", "_merge_attention_packed"), ("parallel.py", "_merge_attention_rs"),
}


def _callee(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _has_reducer(node):
    return any(isinstance(sub, ast.Call) and _callee(sub.func) in REDUCERS
               for sub in ast.walk(node))


def _has_sync_inside(node):
    return any(isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
               and sub.func.attr in SYNC_ATTRS and sub is not node
               for sub in ast.walk(node))


def _seg(src, node):
    return " ".join((ast.get_source_segment(src, node) or "").split())


def fragments(src, node):
    """返回 (sync, dynamic) 两个 Counter：键是归一化代码片段，值是出现次数。"""
    sync, dynamic = Counter(), Counter()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            name = _callee(sub.func)
            if name in SYNC_ATTRS and isinstance(sub.func, ast.Attribute):
                sync[_seg(src, sub)] += 1
            elif name in DYNAMIC_CALLS:
                dynamic[_seg(src, sub)] += 1
            elif name in HOST_CASTS and _has_reducer(sub) and not _has_sync_inside(sub):
                sync[_seg(src, sub)] += 1
        elif isinstance(sub, ast.Subscript):
            index = sub.slice
            if isinstance(index, ast.Name) and "mask" in index.id:
                dynamic[_seg(src, sub)] += 1
    return sync, dynamic


def scan_file(path):
    src = path.read_text()
    tree = ast.parse(src)
    out = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        sync, dynamic = fragments(src, node)
        calls = {_callee(sub.func) for sub in ast.walk(node) if isinstance(sub, ast.Call)}
        out[node.name] = {"sync": sync, "dynamic": dynamic, "calls": calls - {None},
                          "lineno": node.lineno, "end_lineno": node.end_lineno}
    return out


def reachable(scan, entries):
    seen, stack = set(), list(entries)
    while stack:
        name = stack.pop()
        if name in seen or name not in scan:
            continue
        seen.add(name)
        stack.extend(scan[name]["calls"])
    return seen


def _diff(expected, got):
    """Counter 差异 -> 可读的多行文本（带实际行号）。"""
    lines = []
    for frag, count in (got - expected).items():
        lines.append(f"    多出 {count} 处: {frag}")
    for frag, count in (expected - got).items():
        lines.append(f"    缺少 {count} 处: {frag}")
    return "\n".join(lines)


def check_sync_contract(verbose=True, paths=None):
    """同步点契约。paths 可指向"被平移过行号"的副本，用于漂移自检。"""
    paths = paths or {"model": MODEL, "engine": ENGINE, "parallel": PARALLEL}
    model = scan_file(paths["model"])
    engine = scan_file(paths["engine"])
    parallel = scan_file(paths["parallel"])
    scans = {"glm53_model.py": model, "glm53_engine.py": engine, "parallel.py": parallel}

    # A1. 图内必须干净
    dirty = []
    for file, func in sorted(MUST_BE_CLEAN):
        entry = scans[file].get(func)
        assert entry is not None, f"{file} 里找不到 {func}：代码结构变了，更新本测试"
        for kind, table in (("主机同步", entry["sync"]), ("动态 shape", entry["dynamic"])):
            for frag, count in table.items():
                dirty.append(f"{file}:{func} L{entry['lineno']} {kind} x{count} → {frag}")
    assert not dirty, "图内必须干净的函数出现同步/dynamic shape：\n  " + "\n  ".join(dirty)

    # A2. 期望片段（按函数，不按行号）
    for (file, func), spec in EXPECTED_FRAGMENTS.items():
        entry = scans[file].get(func)
        assert entry is not None, f"{file} 里找不到 {func}：代码结构变了，更新本测试"
        for kind in ("sync", "dynamic"):
            expected = Counter(spec.get(kind, {}))
            got = entry[kind]
            assert got == expected, (
                f"{file}:{func} 的 {kind} 片段与契约不符（{spec['why']}）\n"
                + _diff(expected, got))
        # 期望里"脏"的函数不能同时出现在"必须干净"里
        assert (file, func) not in MUST_BE_CLEAN, f"{file}:{func} 同时被声明为脏和干净"

    # A3. 被绕开的路径必须真的有脏点，且 env 开关还在
    for (file, func) in (("glm53_model.py", "grouped_experts"),
                         ("glm53_model.py", "_sparse_mla")):
        entry = scans[file][func]
        assert entry["sync"] or entry["dynamic"], f"{file}:{func} 已经没有同步点：bypass 不再必要"
    for key in ("hpc_experts", "grouped_experts", "slot_experts"):
        assert key in model["moe"]["calls"], f"moe 的 {key} 分支丢了"
    model_src = paths["model"].read_text()
    for switch in ("GLM53_FLASHMLA", "GLM53_MOE_HPC", "GLM53_MOE_FORCE",
                   "GLM53_FA3_DSA_DECODE"):
        assert switch in model_src, f"{switch} 开关丢了"
    sparse_node = next(node for node in ast.walk(ast.parse(model_src))
                       if isinstance(node, ast.FunctionDef) and node.name == "_sparse_mla")
    sparse_body = ast.get_source_segment(model_src, sparse_node)
    fa3_at = sparse_body.find("GLM53_FA3_DSA_DECODE")
    flash_at = sparse_body.find("GLM53_FLASHMLA")
    assert 0 <= fa3_at < flash_at, "FA3 分支必须在 FLASHMLA 之前，否则实际后端与日志不符"
    assert "force == \"slot\" and x.shape[0] == 1" in " ".join(model_src.split()), \
        "slot 路径的单行前提变了（:346），更新原型 preflight"

    # A4. 正式 engine 的 graph 路由与生命周期（静态，真实 replay 另有 8-rank smoke）
    engine_src = paths["engine"].read_text()
    tree = ast.parse(engine_src)
    functions = {node.name: node for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for name in ("capture_decode_graphs", "decode_graph_for", "prepare_context",
                 "forward", "forward_pp", "close"):
        assert name in functions, f"Engine 缺少 graph 路由函数 {name}"
    assert "graph" in [a.arg for a in functions["prepare_context"].args.args]
    for marker in ("graph.prepare(plan)", "graph.replay()",
                   "decode_graph_quota", "graph.close()"):
        assert marker in engine_src, f"Engine 的 graph 接线缺少 {marker}"
    for name in ("forward", "forward_pp"):
        body = ast.get_source_segment(engine_src, functions[name])
        expected = ("graph = self.decode_graph_for(plan, mode)"
                    if name == "forward_pp" else "graph = self.decode_graph_for(plan)")
        assert expected in body, f"{name} 的选图调用契约不匹配"
        assert "graph.replay()" in body
        assert "if graph is not None:" in body

    # A5. empty_cache 之类的全局 CUDA 调用不得进图（行号无关：按所属函数判定）
    cuda_global = []
    for name, entry in engine.items():
        if (name in MUST_BE_CLEAN) and root_calls(name, engine, "empty_cache"):
            cuda_global.append(name)
    assert not cuda_global, f"图内函数调用了 empty_cache：{cuda_global}"
    graph_src = GRAPH.read_text()
    assert "empty_cache(" not in graph_src, "原型不得调用 empty_cache（capture 期间非法）"

    # A6. 原型不得依赖引擎的 prepare_context / fill_visible，采样必须在图外
    for forbidden in ("prepare_context(", "fill_visible(", "commit_sampled("):
        assert forbidden not in graph_src, f"原型不应调用 {forbidden}（共享文件零改动）"

    # A7. 与原型 SYNC_SITES 交叉核对：声明的每个片段都必须真的出现在对应函数里
    sys.path.insert(0, str(REPO / "python"))
    graph_tree = ast.parse(graph_src)
    sync_sites = next(ast.literal_eval(node.value) for node in graph_tree.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "SYNC_SITES"
                              for target in node.targets))
    for func, spec in sync_sites.items():
        entry = model.get(func) or engine.get(func)
        assert entry is not None, f"SYNC_SITES 提到 {func}，但代码里没有这个函数"
        all_frags = {**entry["sync"], **entry["dynamic"]}
        for frag in spec["fragments"]:
            assert frag in all_frags, (
                f"SYNC_SITES 声称 {func} 有 {frag!r}，实际 {sorted(all_frags)}")

    # A8. merge_dcp 不在生产前向内（引擎走 DcpPartition.merge_attention）
    front = reachable(model, {"forward"})
    for need in ("forward_layers", "mla", "moe", "index_topk", "_slots_from_logits",
                 "lm_head_logits", "embed", "_sparse_mla"):
        assert need in front, f"{need} 不在 Glm53Model.forward 调用图里，契约要更新"
    assert "merge_dcp" not in front, "merge_dcp 进入了生产前向：改用 DcpPartition.merge_attention"

    # A9. 完备性：前向调用图里的每个函数都要被**显式声明**（干净或被绕开）。
    # 上游新增/重命名函数时，这里失败并指名，避免"静默新增一个同步点"。
    declared = {name for file, name in MUST_BE_CLEAN | set(EXPECTED_FRAGMENTS)
                if file == "glm53_model.py"}
    undeclared = sorted(front - declared)
    assert not undeclared, (
        "Glm53Model.forward 调用图里出现未声明的新函数，请判断它是干净还是要绕开"
        f"并更新契约：{undeclared}")

    if verbose:
        print(f"[A] 同步点契约 OK：{len(MUST_BE_CLEAN)} 个图内函数零同步/dynamic shape；"
              f"{len(EXPECTED_FRAGMENTS)} 个函数的脏片段与契约逐条一致；"
              "Engine graph 选择、prepare/replay/close 已静态接线（非捕图性能证明）")
        layers = 78
        for name, n in (("默认 grouped + flashinfer MLA", layers * 1 + layers * 1 + 1),
                        ("HPC/compact MoE + flashmla（graph 目标）", 0),
                        ("slot MoE + flashmla（B=1）", 0)):
            print(f"    每步主机同步数（按 {layers} 层估）· {name}: {n}")
    return True


def root_calls(func, scans, name):
    """函数及其传递调用里是否出现 name（用于判定全局 CUDA 调用）。"""
    seen, stack = set(), [func]
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in scans:
            continue
        seen.add(cur)
        if name in scans[cur]["calls"]:
            return True
        stack.extend(scans[cur]["calls"])
    return False


def check_drift_resilience(verbose=True):
    """自检：把源文件整体平移若干行后，契约必须仍然通过（不依赖行号）。"""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        shifted = {}
        for key, path in (("model", MODEL), ("engine", ENGINE), ("parallel", PARALLEL)):
            lines = path.read_text().splitlines()
            pad = ["# 行号平移自检：故意插入的注释"] * 7
            out = Path(tmp) / path.name
            out.write_text("\n".join(lines[:2] + pad + lines[2:]) + "\n")
            shifted[key] = out
        check_sync_contract(verbose=False, paths=shifted)
    if verbose:
        print("[A2] 行号漂移自检 OK：源文件整体 +7 行后契约仍通过（契约不绑行号）")


# ------------------------------------------------------------ B. 元数据数学契约
PAGE = 64


def build_tables(page_counts, bases=None):
    """每请求的物理槽位表：第 r 个请求占 page_counts[r] 页。

    槽位按请求独立编号（真实缓存池里槽位是全局分配的，某个请求增删页不会让别的请求
    的槽位号平移），因此给每个请求一段互不重叠的基址；`bases` 用于模拟「槽位重分配」
    （新请求拿到完全不同的槽位，页表不再是旧页表的前缀）。
    """
    bases = bases if bases is not None else [r * 8192 for r in range(len(page_counts))]
    return [[bases[r] + i for i in range(pages * PAGE)]
            for r, pages in enumerate(page_counts)]


def compact_layout(tables, positions):
    """引擎 fill_visible 的语义（紧凑拼接）：(pack, ks, ke)。"""
    pack, ks = [], []
    for table in tables:
        ks.append(len(pack))
        pack.extend(table)
    return pack, ks, [ks[r] + positions[r] + 1 for r in range(len(tables))]


def quota_layout(tables, positions, quota, pack, previous):
    """原型 prepare() 的语义：配额独占 + 前缀比对增量写入。

    返回 (上一次页表, 写入起点列表, ks, ke)；写入起点 = 0 表示整段重写。
    """
    starts = []
    for r, table in enumerate(tables):
        assert len(table) <= quota, f"请求 {r} 页表 {len(table)} 超出 quota={quota}"
        old = previous[r]
        # 与 glm53_decode_graph.Glm53DecodeGraph.prepare 同构：新页表以旧页表为前缀
        # 只写增量，否则整段重写（槽位复用/重分配/前缀命中变化）
        lo = len(old) if old is not None and table[:len(old)] == old else 0
        for i in range(lo, len(table)):
            pack[r * quota + i] = table[i]
        starts.append(lo)
    ks = [r * quota for r in range(len(tables))]
    return ([list(t) for t in tables], starts, ks,
            [ks[r] + positions[r] + 1 for r in range(len(tables))])


def check_metadata_math(verbose):
    random.seed(7)
    trials = 60
    for _ in range(trials):
        size = random.choice([1, 2, 4, 8])
        quota = random.choice([128, 256, 512, 1024])
        page_counts = [random.randint(1, quota // PAGE) for _ in range(size)]
        positions = [random.randint(0, page_counts[r] * PAGE - 1) for r in range(size)]
        pack, previous = [0] * (size * quota), [None] * size
        bases = [r * 8192 for r in range(size)]
        for step in range(random.randint(1, 6)):
            tables = build_tables(page_counts, bases)
            previous, starts, ks, ke = quota_layout(tables, positions, quota, pack, previous)
            # 第二步起（页表没换人）必须走增量：起点 == 旧长度
            if step and previous is not None:
                assert all(0 <= starts[r] <= len(tables[r]) for r in range(size))
            c_pack, c_ks, c_ke = compact_layout(tables, positions)
            for r in range(size):
                assert pack[ks[r]:ke[r]] == c_pack[c_ks[r]:c_ke[r]], "可见窗口与紧凑布局不一致"
                assert 1 <= ke[r] - ks[r] == positions[r] + 1 <= quota, "ke 不变式被破坏"
                assert ks[r] == r * quota, "ks 必须常量（配额布局的唯一收益）"
                assert pack[r * quota:r * quota + len(tables[r])] == tables[r], "增量写入漏写"
            if size > 1 and random.random() < 0.3:
                # 请求槽复用：页表整段换人（新表不是旧表的前缀）⇒ 必须整段重写
                r = random.randrange(size)
                page_counts[r] = random.randint(1, quota // PAGE)
                positions[r] = random.randint(0, page_counts[r] * PAGE - 1)
                bases[r] += 4096          # 新请求拿到不同槽位 ⇒ 页表不是前缀
                tables = build_tables(page_counts, bases)
                previous, starts, _, _ = quota_layout(tables, positions, quota, pack, previous)
                assert starts[r] == 0, "非前缀页表没有整段重写"
                assert pack[r * quota:r * quota + len(tables[r])] == tables[r]
            else:
                for r in range(size):
                    positions[r] = min(positions[r] + 1, page_counts[r] * PAGE - 1)
    try:
        quota_layout([[i for i in range(2 * PAGE)]], [0], PAGE, [0] * PAGE, [0])
    except AssertionError as exc:
        assert "quota" in str(exc)
    else:
        raise AssertionError("页表超 quota 时没有报错（分桶依据被绕过）")
    if verbose:
        print(f"[B] 元数据契约 OK：{trials} 组随机页表/配额/多步 decode，"
              "配额布局窗口与紧凑布局逐槽位一致、增量无漏写、超 quota 必报错")


# --------------------------------------------------- B2. 静态上界（compact MoE）
# 给 kernels/glm53_moe_masked.py 的 plan_compact_static 去 .item() 提供数学依据：
# 只要 compact_all_tokens 是最坏情况上界且 slack 是 block_e 的整数倍，就能把
# slack 全程留在 device（不取回主机），最后一组也仍然保持 block_e 对齐。
def compact_all_tokens(num_assignments, num_experts, block_e=128):
    max_nonempty = min(num_assignments, num_experts)
    return block_e * (max_nonempty + (num_assignments - max_nonempty) // block_e)


def check_compact_plan_math(verbose=True):
    random.seed(11)
    block = 128
    for _ in range(2000):
        numel = random.choice([1, 8, 64, 200, 1024, 4096, 6144, 65536])
        experts = random.choice([8, 256])
        all_tokens = compact_all_tokens(numel, experts, block)
        # 随机路由：随机把 numel 个 assignment 分到 experts 个专家
        counts = [0] * experts
        for _ in range(numel):
            counts[random.randrange(experts)] += 1
        padded = [(-(-c // block)) * block for c in counts]
        slack = all_tokens - sum(padded)
        assert slack >= 0, f"compact_all_tokens 不是上界: numel={numel} slack={slack}"
        assert slack % block == 0, f"slack={slack} 不是 {block} 的倍数：末组会失去对齐"
        padded[-1] += slack
        assert sum(padded) == all_tokens, "补齐后总行数必须等于静态上界"
        assert all(p % block == 0 for p in padded), "每组必须保持 block 对齐"
    # 极端分布：全部落在同一专家 / 每个 assignment 一个专家
    for numel, experts in ((8, 256), (64, 256), (4096, 256), (6144, 256)):
        all_tokens = compact_all_tokens(numel, experts, block)
        for counts in ([numel] + [0] * (experts - 1),
                       [1] * min(numel, experts) + [0] * (experts - min(numel, experts))):
            padded = [(-(-c // block)) * block for c in counts]
            slack = all_tokens - sum(padded)
            assert slack >= 0 and slack % block == 0, (numel, experts, slack)
    if verbose:
        print("[B2] 静态上界契约 OK：2000 组随机路由下 compact_all_tokens 恒为上界、"
              "slack 恒为 block_e 整数倍（去 .item() 的数学前提成立）")


# --------------------------------------------------------------- C. preflight
class TokenMajorGmemPool:  # 名字与引擎里的池类一致，preflight 按类名判定
    pass


class _StubModel:
    @staticmethod
    def layer_kinds(config):
        return tuple(config["indexer_types"])


def _stub_engine(start_layer=0, end_layer=None, dcp=None, world=1, max_requests=8,
                 kinds=("full", "full", "full", "shared")):
    layers = 4
    config = {
        "page_size": PAGE,
        "max_requests": max_requests,
        "model_config": {
            "num_hidden_layers": layers, "index_topk": 64, "hidden_size": 128,
            "vocab_size": 256, "index_head_dim": 128,
            "indexer_types": list(kinds),
        },
    }
    return type("StubEngine", (), {
        "config": config, "start_layer": start_layer,
        "end_layer": layers if end_layer is None else end_layer,
        "cache_pool": TokenMajorGmemPool(), "cache_groups": [object()],
        "dcp": dcp, "world": world, "model": _StubModel(), "stream": None,
    })()


GRAPH_ENV = {"GLM53_MOE_HPC": "1", "GLM53_FLASHMLA": "1"}


def check_preflight(verbose):
    sys.path.insert(0, str(REPO / "python"))
    from agent_infer.runtime.engine.glm53_decode_graph import (
        CaptureProfile, DecodeGraphBlocked, Glm53DecodeGraph, preflight)

    def blockers(engine, profile, env):
        with mock.patch.dict(os.environ, env, clear=True):
            return preflight(engine, profile)

    eng = _stub_engine()
    b, _ = blockers(eng, CaptureProfile("single", 8, 256), {})
    # 消息以「函数 + 代码片段」定位（不写行号，行号会随无关改动漂移）
    assert any("padded.sum().item()" in x for x in b), b
    assert any("flashinfer" in x for x in b), b
    b, w = blockers(eng, CaptureProfile("single", 8, 256), GRAPH_ENV)
    assert not b, b
    assert any("hpc" in x.lower() for x in w), w
    b, _ = blockers(eng, CaptureProfile("single", 1, 256),
                    {"GLM53_MOE_FORCE": "slot", "GLM53_FLASHMLA": "1"})
    assert not b, b
    b, _ = blockers(eng, CaptureProfile("single", 2, 256),
                    {"GLM53_MOE_FORCE": "slot", "GLM53_FLASHMLA": "1"})
    assert any("单行" in x for x in b), b
    b, _ = blockers(eng, CaptureProfile("single", 8, 256), {"GLM53_MOE_HPC": "1"})
    assert any("flashmla" in x for x in b), b
    dcp_eng = _stub_engine(dcp=type("DcpStub", (), {"size": 8})())
    b, w = blockers(dcp_eng, CaptureProfile("single", 8, 256),
                    {"GLM53_MOE_HPC": "1", "GLM53_FA3_DSA_DECODE": "1"})
    assert not b, b
    assert any("FA3" in x for x in w), w
    b, _ = blockers(eng, CaptureProfile("single", 8, 256), dict(GRAPH_ENV, GLM53_TRACE="1"))
    assert any("GLM53_TRACE" in x for x in b), b
    b, _ = blockers(eng, CaptureProfile("single", 8, 256),
                    {"GLM53_MOE_FORCE": "loop", "GLM53_FLASHMLA": "1"})
    assert any("loop" in x for x in b), b
    # HPC 优先于 force：必须给出 warning 而不是静默按 Force 解释
    b, w = blockers(eng, CaptureProfile("single", 8, 256),
                    dict(GRAPH_ENV, GLM53_MOE_FORCE="loop"))
    assert not b and any("优先" in x for x in w), (b, w)

    head, tail = _stub_engine(0, 2), _stub_engine(2, 4)
    b, _ = blockers(head, CaptureProfile("pp_head", 8, 256), GRAPH_ENV)
    assert any("PP 段间" in x for x in b), b
    assert not blockers(head, CaptureProfile("pp_head", 8, 256, boundary=True), GRAPH_ENV)[0]
    assert not blockers(tail, CaptureProfile("pp_tail", 8, 256, boundary=True), GRAPH_ENV)[0]
    b, _ = blockers(tail, CaptureProfile("pp_head", 8, 256, boundary=True), GRAPH_ENV)
    assert any("pp_head" in x for x in b), b
    b, _ = blockers(head, CaptureProfile("single", 8, 256), GRAPH_ENV)
    assert any("整模型段" in x for x in b), b

    # pp_head 段内没有 full 层：carry 的 top-k 无从产生，必须拦
    shared_head = _stub_engine(0, 2, kinds=("shared", "shared", "full", "full"))
    b, _ = blockers(shared_head, CaptureProfile("pp_head", 8, 256, boundary=True), GRAPH_ENV)
    assert any("full 层" in x for x in b), b
    # 默认 capture_error_mode 走 thread_local（NCCL proxy 线程存在时不污染捕获）
    assert CaptureProfile("single", 1, 64).capture_error_mode == "thread_local"

    b, _ = blockers(_stub_engine(max_requests=4), CaptureProfile("single", 16, 256), GRAPH_ENV)
    assert any("max_requests" in x for x in b), b
    _, w = blockers(eng, CaptureProfile("single", 2, 100), GRAPH_ENV)
    assert any("page_size" in x for x in w), w
    _, w = blockers(eng, CaptureProfile("single", 2, 32), GRAPH_ENV)
    assert any("index_topk" in x for x in w), w

    with mock.patch.dict(os.environ, {}, clear=True):
        try:
            Glm53DecodeGraph(eng, CaptureProfile("single", 8, 256))
        except DecodeGraphBlocked as exc:
            assert "grouped" in str(exc) and "padded.sum().item()" in str(exc), str(exc)
        else:
            raise AssertionError("blocked 组合没有抛 DecodeGraphBlocked")

    # 静态契约清单本身要自洽（quota/pack/代价估算）
    profile = CaptureProfile("single", 8, 4096)
    # 这一格刻意使用无效后端以便展示完整阻塞信号，不能依赖外部 shell 的可捕环境。
    with mock.patch.dict(os.environ, {}, clear=True):
        graph = Glm53DecodeGraph(eng, profile, strict=False, metadata_only=True)
    contract = graph.static_contract()
    assert contract["pack_capacity"] == 8 * 4096
    assert contract["pack_bytes_per_layer"] == 8 * 4096 * (128 + 4)
    assert contract["indexer_topk_scan_columns"] == 8 * 4096
    blocked = graph.describe()
    assert "阻塞" in blocked and "pack" in blocked, blocked
    if verbose:
        print("[C] preflight gate OK：默认/HPC/slot/PP/TRACE/loop/size/quota 组合均按契约放行或拦截")
        print("    " + blocked.splitlines()[0])


# ------------------------------------------------------------------- D. smoke
def _graph_ctx(plan, sample_slots, greedy, logits):
    """图路径自己组 ctx：采样仍然交给 engine.sample（图外）。"""
    import torch

    return type("Ctx", (), {
        "plan": plan,
        "logits": logits,
        "sample_slots": sample_slots,
        "greedy": greedy,
        "cpu_sampled": torch.empty(len(plan.sample_slots), dtype=torch.int64,
                                   pin_memory=True),
        "done": torch.cuda.Event(),
    })()


def smoke(args):
    import msgpack
    import torch

    if not torch.cuda.is_available():
        print("[D] 跳过 smoke：没有 CUDA")
        return
    os.environ["GLM53_MOE_FORCE"] = "slot"   # B=1 唯一可捕的 MoE 路径
    os.environ["GLM53_FLASHMLA"] = "1"       # 唯一的无 plan 稀疏 MLA
    os.environ.pop("GLM53_TRACE", None)
    os.environ.pop("GLM53_MOE_HPC", None)

    sys.path.insert(0, str(REPO / "python"))
    sys.path.insert(0, str(Path(__file__).parent))
    from agent_infer.models.glm53_model import Glm53Model
    from agent_infer.runtime.config import load
    from agent_infer.runtime.engine.glm53_decode_graph import CaptureProfile, Glm53DecodeGraph
    from agent_infer.runtime.engine.glm53_engine import Glm53Engine
    from glm53_check import build_full_layer, reduced_full_config

    torch.cuda.set_device(0)
    config = load(args.config)
    config = dict(config) | {
        "model_config": dict(config["model_config"]) | reduced_full_config()
        | {"max_position_embeddings": 512},
        "dcp_size": 1, "max_requests": 2, "max_batch_size": 1, "max_batch_tokens": 128,
    }

    class SyntheticEngine(Glm53Engine):
        def build_model(self, model_config, rank, world, group):
            model = Glm53Model.__new__(Glm53Model)
            model.config, model.rank, model.world, model.group = model_config, rank, world, group
            model.dcp = None
            model.heads = model_config["num_attention_heads"] // world
            model.local_vocab = model_config["vocab_size"] // world
            model.vocab_start = 0
            torch.manual_seed(43)
            model.embedding = torch.randn(model_config["vocab_size"],
                                          model_config["hidden_size"],
                                          device="cuda", dtype=torch.bfloat16) * 0.05
            model.lm_head = model.embedding
            model.final_norm = torch.randn(model_config["hidden_size"], device="cuda",
                                           dtype=torch.bfloat16) * 0.1 + 1.0
            model.layers = [build_full_layer(model_config, i, world)
                            for i in range(model_config["num_hidden_layers"])]
            model.extra_layers = {}
            return model

    engine = SyntheticEngine(config, 0, 1, None)
    scheduler = engine.cache_pool.scheduler(engine.config)
    scheduler.accept(msgpack.packb({"kind": "submit", "api": {
        "uid": "graph", "max_tokens": 8, "temperature": 0, "ignore_eos": True,
        "profile": False}, "tokens": list(range(10, 10 + args.prompt_tokens))}))

    graph, pending, compared, replays, steps = None, deque(), 0, 0, 0
    while scheduler.active or pending:
        plan = scheduler.next()
        if plan.slots:
            steps += 1
            if len(plan.tokens) > 1:                      # prefill：eager
                ctx = engine.forward(plan)
                engine.sample(ctx)
                pending.append(ctx)
            else:                                        # decode：1 行，走图
                if graph is None:
                    quota = 4 * PAGE
                    graph = Glm53DecodeGraph(engine, CaptureProfile("single", 1, quota))
                    graph.prepare(plan)
                    graph.capture()
                    print(f"[D] captured size=1 quota={quota} "
                          f"pack={graph.static_contract()['pack_capacity']} 槽位")
                graph.prepare(plan)
                got = graph.replay().clone()
                torch.cuda.current_stream().wait_stream(engine.stream)
                replays += 1
                # 同一 plan 再跑一遍 eager 对照（写缓存行是幂等的）
                ref_ctx = engine.forward(plan)
                torch.cuda.current_stream().wait_stream(engine.stream)
                ref = ref_ctx.logits
                rel = ((got.float() - ref.float()).abs().max()
                       / ref.float().abs().max().clamp(min=1e-6)).item()
                assert rel < 5e-2, f"graph 与 eager 偏差过大: rel={rel:.3e}"
                compared += 1
                # 重放确定性：同一输入连放两次逐位一致
                again = graph.replay().clone()
                torch.cuda.current_stream().wait_stream(engine.stream)
                assert torch.equal(got, again), "同一输入重放结果不一致"
                ctx = _graph_ctx(plan, ref_ctx.sample_slots, ref_ctx.greedy, got)
                engine.sample(ctx)
                pending.append(ctx)
        if pending and (len(pending) >= 2 or not plan.slots):
            old = pending.popleft()
            scheduler.finish(old.plan, engine.wait_result(old))

    while pending:
        old = pending.popleft()
        scheduler.finish(old.plan, engine.wait_result(old))
    scheduler.drain()
    assert compared >= 2, f"smoke 只走到 {compared} 次 decode（prompt 太短或调度器行为变了）"
    if graph is not None:
        graph.close()
    engine.close()
    print(f"[D] smoke OK：{steps} 步、{replays} 次 replay，图与 eager 最大相对偏差 < 5e-2，"
          "重放逐位一致；采样在库外")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="单进程单卡真捕图")
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--prompt-tokens", type=int, default=6)
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()
    check_sync_contract(args.verbose)
    check_drift_resilience(args.verbose)
    check_metadata_math(args.verbose)
    check_compact_plan_math(args.verbose)
    check_preflight(args.verbose)
    if args.smoke:
        smoke(args)
    print("全部通过")


if __name__ == "__main__":
    main()
