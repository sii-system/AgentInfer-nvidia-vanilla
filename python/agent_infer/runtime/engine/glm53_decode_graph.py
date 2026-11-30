"""固定 batch 与 sequence quota 的 GLM-5.3 decode CUDA graph。

目标：把 decode 的一步整体捕进一张图，图内只允许「固定 shape 的 kernel + 固定 shape
的 NCCL 集合通信 + 对静态缓冲的 copy」，图外只做「pinned 元数据 H2D + 采样」。

`Glm53Engine` 只在完整单段部署时按 batch 构造本图。图内使用固定形状的 NCCL、
HPC/FlashMLA kernel 与静态缓存；图外由 engine 负责 plan 校验、pinned 元数据传输、
采样、广播以及结果生命周期。`prepare_context` 的 graph 参数由 engine 传入，不能
把 static ctx 当成真实 sample/context 生命周期。

之所以要有 preflight 而不是直接把 kernel 塞进图：当前 decode 前向里仍有「主机同步」
和「data-dependent shape」，二者在 `torch.cuda.graph` 内都不合法。`preflight()` 会把
它们逐条列成阻塞原因（带行号），`describe()` 打印静态缓冲清单与代价估算。

典型用法（单卡 smoke / 单段部署）：

    graph = Glm53DecodeGraph(engine, CaptureProfile("single", size=1, quota=4096))
    graph.capture()                     # 内部先预热 3 轮再捕图
    for plan in scheduler:
        graph.prepare(plan)             # 只做 pinned H2D，不同步
        logits = graph.replay()
        engine.sample(...)              # 采样/广播在图外

PP2 生产拓扑：用 "pp_head"/"pp_tail" 两个 profile 各捕一张图，段间 hidden/carry 交换
仍在图外（transport），由 `boundary` 缓冲接线；本文件已把接线点留好但默认 gated，
因为驱动侧（`forward_pp` 的调用方）尚未改成写静态缓冲。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace

import torch

MODES = ("single", "pp_head", "pp_tail")
# 契约以「函数 + 代码片段」为准，**不写行号**：行号会被无关改动（例如 Engine init 里加一行
# empty_cache 就整体 +4）推移，而"哪个函数里有哪种同步"才是真正的不变式。
# tests/correctness/glm53_decode_graph_check.py 会用 AST 核对这里的每个片段确实存在。
SYNC_SITES = {
    "grouped_experts": {
        "fragments": ["padded.sum().item()"],
        "why": "每 MoE 层 1 次 D2H，且该值决定下游 rows/m_indices 形状（不是纯值同步）",
    },
    "moe": {
        "fragments": ["torch.unique(topk_ids).tolist()",
                      "(topk_ids == expert).nonzero(as_tuple=True)"],
        "why": "loop 分支特有（仅 GLM53_MOE_FORCE=loop 可达）",
    },
    "_sparse_mla": {
        "fragments": ["slot_indices[mask]", "bool((kv_indices >= 0).all())"],
        "why": "masked_select 长度 data-dependent；断言仅在 GLM53_TRACE 下同步",
    },
    "check_finite": {
        "fragments": ["bool(torch.isfinite(tensor).all())",
                      "int((~torch.isfinite(tensor)).sum())"],
        "why": "仅在 GLM53_TRACE 打开时执行",
    },
    "fill_visible": {
        "fragments": ["int(ctx.ke.max())"],
        "why": "引擎每步 1 次同步；原型用静态 quota 缓冲绕开，不改该文件",
    },
}
# 引擎侧 API 级 gate（不是张量同步，因此不进 SYNC_SITES）：按函数体结构核对
ENGINE_GATE = {"func": "prepare_context", "test": "graph is None"}


class DecodeGraphBlocked(RuntimeError):
    """捕获前提不满足。消息逐条给出原因与最小改法。"""


@dataclass(frozen=True)
class CaptureProfile:
    """一张图的固定形状契约。"""

    mode: str
    size: int          # 图固定的 query 行数（MTP verify 时每请求 2 行）
    quota: int         # 每请求在 pack 缓冲里独占的可见槽位配额（必须 >= 最大页表长度）
    width: int = 1     # 每请求 query 行数；普通 decode=1，单步 MTP verify=2
    warmup: int = 3    # 捕图前的 eager 预热轮数（NCCL 建连 + deep_gemm/flashinfer JIT）
    boundary: bool = False  # PP 段间接线是否已改成静态缓冲（默认 False → pp 段被 gate 掉）
    # NCCL 有自己的 proxy 线程：global 模式下别的线程的任何 CUDA 调用都会污染捕获，
    # thread_local 只约束本线程，是 TP/PP 场景的常用选择（vLLM/SGLang 也用这一档）。
    capture_error_mode: str = "thread_local"

    def __post_init__(self):
        if self.capture_error_mode not in ("global", "thread_local", "relaxed"):
            raise ValueError(f"capture_error_mode 非法: {self.capture_error_mode!r}")
        if self.mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES}，实际 {self.mode!r}")
        if self.size < 1:
            raise ValueError(f"size 必须 >= 1，实际 {self.size}")
        if self.width < 1:
            raise ValueError(f"width 必须 >= 1，实际 {self.width}")
        if self.size % self.width:
            raise ValueError(f"size={self.size} 必须是 width={self.width} 的整数倍")
        if self.quota < 1:
            raise ValueError(f"quota 必须 >= 1，实际 {self.quota}")

    @property
    def requests(self):
        return self.size // self.width

    @property
    def pack_capacity(self):
        return self.size * self.quota

    def pack_bytes(self, index_head_dim):
        # 每层一次 pack gather：fp8 的 index-K + fp32 scale。
        return self.pack_capacity * (index_head_dim + 4)


def preflight(engine, profile):
    """返回 (blockers, warnings)。纯主机判断，不建张量、不做同步。

    blockers 非空 ⇒ 该 profile 在当前代码/环境假设下**不能**捕图；
    warnings 非空 ⇒ 可捕但需要在远端实测确认（不阻塞）。
    """
    blockers, warnings = [], []
    config = engine.config
    model_config = config["model_config"]
    layers = model_config["num_hidden_layers"]

    # ---- 1) 段划分：single 要求整模型；pp 段要求边界清楚 ----
    full = engine.start_layer == 0 and engine.end_layer >= layers
    if profile.mode == "single" and not full:
        blockers.append(
            f"mode=single 需要整模型段，实际 [{engine.start_layer}, {engine.end_layer}) / {layers} 层；"
            "PP 下请用 pp_head/pp_tail")
    if profile.mode == "pp_head" and not (engine.start_layer == 0 and engine.end_layer < layers):
        blockers.append(f"mode=pp_head 需要 start_layer=0 且 end_layer<{layers}，"
                        f"实际 [{engine.start_layer}, {engine.end_layer})")
    if profile.mode == "pp_tail" and not (engine.start_layer > 0 and engine.end_layer >= layers):
        blockers.append(f"mode=pp_tail 需要 start_layer>0 且 end_layer={layers}，"
                        f"实际 [{engine.start_layer}, {engine.end_layer})")
    if profile.mode == "pp_head":
        kinds = type(engine.model).layer_kinds(model_config)
        if not any(kinds[i] == "full" for i in range(engine.start_layer, engine.end_layer)):
            blockers.append("pp_head 段内没有任何 full 层：段间 carry 的 top-k 无从产生，"
                            "必须让首段包含至少一个 full 层（layer_kinds 里 full/dense 层）")
    if profile.mode != "single" and not profile.boundary:
        blockers.append(
            "PP 段间 hidden/carry 交换仍在图外且用一次性张量：未接线。需要驱动侧把"
            "forward_pp 的入参/出参改成静态缓冲（本模块已留 hidden_in/hidden_out/"
            "carry_in_*/carry_out_*，接线方案见 tmp/glm53-opt/decode-graph.md §PP）。"
            "确认接线后传 CaptureProfile(..., boundary=True) 解除本 gate")

    # ---- 2) trace 开关：图内断言/有限性检查会同步 ----
    if os.environ.get("GLM53_TRACE"):
        blockers.append("GLM53_TRACE 打开时 check_finite 的 "
                        "`bool(torch.isfinite(tensor).all())` 与 _sparse_mla 的 "
                        "`bool((kv_indices >= 0).all())` 会在图内同步")

    # ---- 3) 稀疏 MLA：flashinfer plan 不可捕，decode 必须走固定 shape 后端 ----
    flashmla = os.environ.get("GLM53_FLASHMLA") == "1"
    fa3_decode = ((os.environ.get("GLM53_FA3_DSA_DECODE") == "1"
                   or model_config.get("fa3_dsa_decode", False))
                  and engine.dcp is not None)
    if not flashmla and not fa3_decode:
        blockers.append(
            "稀疏 MLA 必须走固定 shape 后端（flashmla_sparse：设 GLM53_FLASHMLA=1；"
            "或 DCP decode 的 FA3：设 GLM53_FA3_DSA_DECODE=1）："
            "(a) flashinfer 0.6.2 的 BatchMLAPagedAttentionWrapper.plan() 内部对 "
            "qo_indptr/kv_indptr/kv_len_arr 各做一次 .to('cpu')，且 plan_info 在 host 侧算 → "
            "图内非法、也无法提到图外（kv_len 是图内才确定的）；"
            "(b) _sparse_mla 的 kv_indices 来自 `slot_indices[mask]` → 长度 data-dependent。"
            "固定 shape 后端直接吃 [rows,topk] 索引 + topk_length，无 plan")
    elif fa3_decode:
        warnings.append(
            "DCP decode 实际走 FA3 sparse（GLM53_FA3_DSA_DECODE=1 优先于 FLASHMLA）；"
            "prefill/混合批次仍由既有分支处理，不能用本图声明 FA3 覆盖 prefill")
        if not flashmla:
            warnings.append(
                "未启用 GLM53_FLASHMLA：图中只有纯 decode 的 FA3；eager prefill/混合批次"
                "会回到 flashinfer plan，只允许用于本 TP8 graph 专项验证")
    if profile.width > 1 and not fa3_decode:
        blockers.append(
            "MTP target_verify 会显式绕开 FlashMLA 并落到 FlashInfer plan；"
            "width>1 的图必须设 GLM53_FA3_DSA_DECODE=1 且启用 DCP")

    # ---- 4) MoE：grouped 每层一次 .item()；loop 同步+动态 shape ----
    force = os.environ.get("GLM53_MOE_FORCE")
    hpc = os.environ.get("GLM53_MOE_HPC") == "1"
    if hpc:
        if force is not None:
            warnings.append(f"GLM53_MOE_HPC=1 优先于 GLM53_MOE_FORCE={force!r}"
                            "（moe 里先判 HPC 分支），force 不会生效")
        warnings.append(
            "MoE 走 hpc.fuse_moe_blockwise：单 kernel、shape 固定，"
            "理论上可捕；但 hpc 包是否在图内做 host 同步/读 topk_ids 到主机、workspace 是否"
            "固定分配，本地无该包无法验证 —— 远端单进程捕一次即可判定（本文件 --smoke 覆盖不到）")
    elif force == "slot":
        if profile.size != 1:
            blockers.append(
                f"MoE slot 路径只处理单行（slot_experts 里 `assert x.shape[0] == 1`，且 moe 的 "
                f"`gathered = force == \"slot\" and x.shape[0] == 1`），profile.size="
                f"{profile.size} 不满足；B>1 需要 GLM53_MOE_HPC=1")
        else:
            warnings.append("MoE 走 slot 路径（B==1）：图内无同步，8 次按专家下标 gather 权重")
    elif force == "grouped":
        blockers.append(
            "MoE grouped 每层的 `padded.sum().item()` → 图内非法；且 padded 总行数决定下游 "
            "rows/m_indices 形状，不是纯值同步。"
            "可选修法二：改用 kernels/glm53_moe_masked.py 的 plan_compact_static（静态 "
            "all_tokens 上界，形状与路由无关），但需先去掉 pad_expert_counts / "
            "plan_compact_static 里那 2 处 int(padded.sum().item())")
    elif force == "loop":
        blockers.append("MoE loop 分支 `torch.unique(topk_ids).tolist()` + "
                        "`(topk_ids == expert).nonzero(...)` → 同步 + 动态 shape")
    elif force is None:
        blockers.append(
            "MoE 默认走 grouped（`grouped = force != \"loop\" and force != \"slot\"`），"
            "每层一次 `padded.sum().item()` → 图内非法。可捕组合只有两种：GLM53_MOE_HPC=1（shape 固定，待远端验证）"
            "或 GLM53_MOE_FORCE=slot + size==1")
    else:
        blockers.append(f"未知 GLM53_MOE_FORCE={force!r}（moe 自己会抛 ValueError）")

    # ---- 5) 缓存布局与缓存组数量 ----
    pool_name = type(engine.cache_pool).__name__ if engine.cache_pool is not None else "None"
    if pool_name != "TokenMajorGmemPool":
        blockers.append(f"GLM-5.3 decode graph 需要 token_major 缓存池（槽位即行号），"
                        f"实际 {pool_name}")
    if len(engine.cache_groups) != 1:
        blockers.append(f"GLM-5.3 只有 1 个缓存组，实际 {len(engine.cache_groups)}")

    # ---- 6) size / quota 的上界 ----
    if profile.requests > config["max_requests"]:
        blockers.append(f"requests={profile.requests} 超过 max_requests={config['max_requests']}")
    if profile.width > getattr(engine, "speculative_width", 1):
        blockers.append(
            f"profile.width={profile.width} 超过 engine.speculative_width="
            f"{getattr(engine, 'speculative_width', 1)}：last_draft_tokens 没有对应列")
    page = config.get("page_size", 64)
    if profile.quota % page:
        warnings.append(f"quota={profile.quota} 不是 page_size={page} 的整数倍："
                        f"页表长度按整页分配，会浪费 {profile.quota % page} 个槽位")
    if profile.quota < model_config["index_topk"]:
        warnings.append(f"quota={profile.quota} < index_topk={model_config['index_topk']}："
                        "长上下文时可见窗口会超出配额，必须按 seq 分桶捕多张图")

    # ---- 7) DCP / NCCL ----
    if engine.dcp is not None:
        warnings.append(
            f"DCP size={engine.dcp.size}：当前 Q replication/gather、packed merge（或可选 "
            "RS merge）及 MoE reduce 会进入图。所有 rank 必须用相同 shape、相同集合序列；"
            "通信组/Triton 在 capture 前预热，eager prefill 与 graph decode 混用也必须实测。"
            "这里只校验配置，成功 smoke 不推广成其它 world/batch/通信后端的保证")
    elif engine.world > 1:
        warnings.append("TP>1 但 DCP 关闭：每层 all_reduce 进图，同样需要预热与一致的 rank 行为")

    # ---- 8) 采样必须在图外 ----
    if profile.size < 1:
        blockers.append("图内不覆盖采样；size 必须与每步 sample_slots 的数量一致")

    return blockers, warnings


class Glm53DecodeGraph:
    """一张固定 (mode, size, quota) 的 decode 图 + 它的静态元数据缓冲。

    生命周期：prepare() 每步一次（图外，pinned H2D，不同步）→ replay() 每步一次。
    """

    def __init__(self, engine, profile, strict=True, metadata_only=False):
        self.engine, self.profile, self.metadata_only = engine, profile, metadata_only
        self.blockers, self.warnings = preflight(engine, profile)
        if self.blockers and strict:
            raise DecodeGraphBlocked(
                f"decode graph 无法在 {profile.mode}/size={profile.size} 下捕获：\n  - "
                + "\n  - ".join(self.blockers))
        self.captured = False
        self.graph = None
        self.logits = None
        self._prev_pages = [None] * profile.size
        self.replays = 0
        if not metadata_only:
            self._build_buffers()

    # ------------------------------------------------------------------ buffers
    def _build_buffers(self):
        p = self.profile
        self.device = "cuda"
        self.tokens = torch.full((p.size,), -1, dtype=torch.int64, device=self.device)
        # 捕获预热时 sources 还没被真实 plan 覆盖；last_sampled_tokens 只有
        # max_requests 行，必须取模，否则 width=2、B>max_requests/2 会越界。
        self.sources = (torch.arange(p.size, dtype=torch.int64, device=self.device)
                        % self.engine.config["max_requests"])
        self.positions = torch.zeros(p.size, dtype=torch.int32, device=self.device)
        self.write_rows = torch.zeros(p.size, dtype=torch.int64, device=self.device)
        self.sample_rows = torch.arange(p.size, dtype=torch.int64, device=self.device)
        self.pack_slots = torch.zeros(p.pack_capacity, dtype=torch.int32, device=self.device)
        # 配额布局：query 行 r 独占 [r*quota, r*quota+quota)，因此 ks 是常量。
        # MTP verify 的 width 行复制同一请求页表到各自配额段，避免两行共享
        # 同一个 ks 起点后读到对方的 packed 列。
        self.ks = (torch.arange(p.size, dtype=torch.int32, device=self.device)
                   * p.quota).contiguous()
        self.ke = self.ks.clone()
        if p.width > 1:
            row = torch.arange(p.size, dtype=torch.int64, device=self.device) % p.width
            self._draft_row = row > 0
            self._draft_col = (row - 1).clamp(min=0)
        else:
            self._draft_row = self._draft_col = None
        # PP 段间接线缓冲（boundary=True 才使用）
        if p.mode != "single":
            hidden = self.engine.config["model_config"]["hidden_size"]
            topk = self.engine.config["model_config"]["index_topk"]
            self.hidden_in = torch.zeros(p.size, hidden, dtype=torch.bfloat16,
                                         device=self.device)
            self.hidden_out = torch.zeros(p.size, hidden, dtype=torch.bfloat16,
                                          device=self.device)
            self.carry_in_slots = torch.zeros(p.size, topk, dtype=torch.int32,
                                              device=self.device)
            self.carry_in_lens = torch.zeros(p.size, dtype=torch.int32, device=self.device)
            self.carry_out_slots = torch.zeros(p.size, topk, dtype=torch.int32,
                                               device=self.device)
            self.carry_out_lens = torch.zeros(p.size, dtype=torch.int32, device=self.device)
            self._carry_full = self._full_layers_before(self.engine)
            kinds = type(self.engine.model).layer_kinds(self.engine.config["model_config"])
            self.carry_out_ordinal = sum(
                1 for i in range(self.engine.start_layer, self.engine.end_layer) if kinds[i] == "full")
        # 图内复用的 ctx：图内不新建 Python 对象
        self._ctx = SimpleNamespace(
            plan=SimpleNamespace(sample_rows=list(range(p.size))),
            positions=self.positions, write_rows=self.write_rows,
            pack_slots=self.pack_slots, ks=self.ks, ke=self.ke,
            sample_rows=self.sample_rows,
            dcp_decode=self.engine.dcp is not None,
            paged_quota=(p.quota if getattr(self.engine.model, "index_kv", None) else None),
            is_target_verify=p.width > 1,
        )
        # 每步 pinned staging（复用固定 pinned 张量；数量少，全部非阻塞 H2D）
        self._staging = {
            name: torch.empty(p.size, dtype=dtype, pin_memory=True)
            for name, dtype in (("tokens", torch.int64), ("sources", torch.int64),
                                ("positions", torch.int32), ("write_rows", torch.int64),
                                ("ke", torch.int32))
        }
        # 每个请求独立 pinned 页缓冲，避免下一个请求的 H2D 覆盖未消费的上一个。
        self._pack_staging = torch.empty((p.size, p.quota), dtype=torch.int32,
                                         pin_memory=True)
        # 非阻塞 H2D 仍需保活未消费的主机 staging；只等待上一轮 metadata 的
        # 事件，不把等待采样/整个模型图的结果混在这个保护里。
        self._metadata_done = torch.cuda.Event()

    @staticmethod
    def _full_layers_before(engine):
        kinds = type(engine.model).layer_kinds(engine.config["model_config"])
        return sum(1 for i in range(engine.start_layer) if kinds[i] == "full")

    # ------------------------------------------------------------- metadata math
    def slot_tables(self, plan):
        """按页表展开每个请求的物理槽位（与 glm53_engine.slot_table 同构，但留在 host）。

        与引擎那份的唯一区别是不建 CUDA 张量：图路径只需要把增量写进静态 pinned 缓冲，
        省掉每步 torch.tensor + torch.cat 的分配。
        """
        page = self.engine.config["page_size"]
        group = plan.cache_groups[0]
        pages = self.engine._as_list(group.indices)
        indptr = self.engine._as_list(group.indptr)
        qo = self.engine._as_list(plan.qo_indptr)
        tables = []
        for r in range(len(qo) - 1):
            owned = pages[indptr[r]:indptr[r + 1]]
            # 页号 -> 物理槽位（与 glm53_engine.slot_table:93-104 的展开完全一致）
            table = [page_id * page + off for page_id in owned for off in range(page)]
            tables.extend([table] * self.profile.width)
        return tables

    def validate_plan(self, plan):
        """纯 host 校验，不做任何张量同步。decode-only + 全采样 + 段内一致。"""
        p = self.profile
        assert len(plan.slots) == p.requests, \
            f"plan 请求数 {len(plan.slots)} != 图 requests {p.requests}"
        assert list(plan.qo_indptr) == list(range(0, p.size + 1, p.width)), \
            f"decode 图要求每请求 {p.width} 行，qo_indptr={list(plan.qo_indptr)}"
        assert list(plan.sample_rows) == list(range(p.size)), \
            f"decode 图要求全部行参与采样，sample_rows={list(plan.sample_rows)}"
        assert len(plan.sample_slots) == p.requests, "采样槽位数必须等于请求数"
        assert len(plan.tokens) == p.size, f"tokens 行数 {len(plan.tokens)} != {p.size}"
        assert len(plan.sources) == p.size, f"sources 行数 {len(plan.sources)} != {p.size}"
        assert len(plan.positions) == p.size, f"positions 行数 {len(plan.positions)} != {p.size}"
        assert len(plan.cache_groups[0].writes) == p.size, "writes 行数必须等于 query 行数"
        widths = list(getattr(plan, "speculative_widths", []))
        if p.width > 1:
            assert widths == [p.width] * p.requests, \
                f"target verify 宽度 {widths} != {[p.width] * p.requests}"
        else:
            assert not widths or all(width == 1 for width in widths), \
                f"width=1 图不能接收投机宽度 {widths}"

    def prepare(self, plan, force_rebuild=False):
        """图外每步一次：pinned → 静态 device，H2D 非阻塞，事件保护旧 staging。

        增量写入依赖「同一请求的页表只增不减」。请求索引会被调度器回收复用
        （`plan.slots` 就是请求索引，cpp/scheduler/scheduler.cpp:178），所以不能只看
        sources：这里拿上一步的主机页表做**前缀比对**——新页表以旧页表为前缀就只写增量，
        否则（换人/重分配/前缀命中变化）整段重写。判据精确，不依赖调度器语义。
        """
        if self.metadata_only:
            raise RuntimeError("metadata_only 仅用于静态配额检查，不能 prepare")
        self.validate_plan(plan)
        p, st = self.profile, self._staging
        page = self.engine.config["page_size"]
        group = plan.cache_groups[0]
        pages = self.engine._as_list(group.indices)
        indptr = self.engine._as_list(group.indptr)
        # 保护复用的 pinned buffers；live plan 与 pages 仍允许来自上一事件，
        # 因为它们只在主机上被读取并重新构造，不修改 GPU staging。
        self._metadata_done.synchronize()
        sources = list(plan.sources)
        positions = list(plan.positions)
        previous = (list(self._prev_pages) if not force_rebuild else [None] * p.size)
        if len(previous) != p.size:
            previous = [None] * p.size
        current = []
        for r in range(p.size):
            request = r // p.width
            owned = pages[indptr[request]:indptr[request + 1]]
            visible = positions[r] + 1
            slots_total = len(owned) * page
            assert visible <= slots_total <= p.quota, (
                f"请求 {r} 的可见长度 {visible} 与实际页表/配额不符: "
                f"pages={len(owned)}, quota={p.quota}：需要按 seq 分桶捕图，"
                "或增大 quota（代价见 describe()）")
            old = previous[r]
            # 页表以旧页表为前缀 ⇒ 只展开新增页；否则整段重写（槽位复用/重分配）。
            lo = len(old) if old is not None and owned[:len(old)] == old else 0
            hi = len(owned)
            if hi > lo:
                n = (hi - lo) * page
                slots = [page_id * page + off
                         for page_id in owned[lo:hi] for off in range(page)]
                staging = self._pack_staging[r]
                staging[:n].copy_(torch.tensor(slots, dtype=torch.int32))
                base = r * p.quota + lo * page
                self.pack_slots[base:base + n].copy_(
                    staging[:n], non_blocking=True)
            current.append(list(owned))

        st["tokens"].copy_(torch.tensor(list(plan.tokens), dtype=torch.int64))
        st["sources"].copy_(torch.tensor(sources, dtype=torch.int64))
        st["positions"].copy_(torch.tensor(positions, dtype=torch.int32))
        st["write_rows"].copy_(torch.tensor(list(plan.cache_groups[0].writes), dtype=torch.int64))
        st["ke"].copy_(torch.tensor([p.quota * r + positions[r] + 1 for r in range(p.size)],
                                    dtype=torch.int32))
        self.tokens.copy_(st["tokens"], non_blocking=True)
        self.sources.copy_(st["sources"], non_blocking=True)
        self.positions.copy_(st["positions"], non_blocking=True)
        self.write_rows.copy_(st["write_rows"], non_blocking=True)
        self.ke.copy_(st["ke"], non_blocking=True)
        self._metadata_done.record()
        self._prev_pages = current
        return self

    # ------------------------------------------------------------------ capture
    def _body(self):
        engine, model = self.engine, self.engine.model
        ctx = self._ctx
        sampled = engine.last_sampled_tokens[self.sources]
        if self.profile.width > 1:
            draft = engine.last_draft_tokens[self.sources, self._draft_col]
            sampled = torch.where(self._draft_row, draft, sampled)
        tokens = torch.where(self.tokens < 0, sampled, self.tokens)
        if self.profile.mode == "single":
            return model.forward(tokens, ctx, engine.latent, engine.index_k,
                                 engine.index_scale)
        x = model.embed(tokens) if self.profile.mode == "pp_head" else self.hidden_in
        carry = ((None, None, 0) if self.profile.mode == "pp_head"
                 else (self.carry_in_slots, self.carry_in_lens, self._carry_full))
        x, carry = model.forward_layers(x, ctx, engine.latent, engine.index_k,
                                        engine.index_scale,
                                        engine.start_layer, engine.end_layer, carry)
        if self.profile.mode == "pp_head":
            # 段间输出必须落在静态缓冲里，图外 transport 才能直接读同一块地址
            self.hidden_out.copy_(x)
            self.carry_out_slots.copy_(carry[0])
            self.carry_out_lens.copy_(carry[1])
            return None
        self.hidden_out.copy_(x)
        rows = ctx.sample_rows
        return model.lm_head_logits(model.norm(x[rows], model.final_norm))

    def load_boundary(self, hidden, slots, lens, ordinal):
        """PP 尾段在图外把 transport 收到的 hidden/carry 写进静态缓冲。"""
        if self.profile.mode != "pp_tail":
            raise RuntimeError(f"mode={self.profile.mode} 没有 tail 输入边界")
        if int(ordinal) != self._carry_full:
            raise ValueError(f"carry ordinal={ordinal} != 图内 {self._carry_full}")
        self.hidden_in.copy_(hidden)
        self.carry_in_slots.copy_(slots)
        self.carry_in_lens.copy_(lens)

    def boundary_outputs(self):
        if self.profile.mode != "pp_head":
            raise RuntimeError(f"mode={self.profile.mode} 没有 head 输出边界")
        return self.hidden_out, (self.carry_out_slots, self.carry_out_lens,
                                 self.carry_out_ordinal)

    def capture(self):
        """预热 warmup 轮（NCCL 建连 / JIT）后捕图。必须在 engine.stream 上捕、在原流上放。"""
        if self.metadata_only:
            raise RuntimeError("metadata_only 仅用于静态配额检查，不能 capture")
        if self.blockers:
            raise DecodeGraphBlocked("\n  - ".join(self.blockers))
        if not torch.cuda.is_available():
            raise RuntimeError("capture() 需要 CUDA")
        stream = self.engine.stream
        self.graph = torch.cuda.CUDAGraph()
        stream.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(self.profile.warmup):
                self._body()
        stream.synchronize()
        with torch.cuda.graph(self.graph, stream=stream,
                              capture_error_mode=self.profile.capture_error_mode):
            self.logits = self._body()
        stream.synchronize()
        self.captured = True
        return self

    # ------------------------------------------------------------------- replay
    def replay(self, copy_to=None):
        """重放一步。返回图内存池里的 logits（**下一次 replay 会覆盖它**）。

        copy_to: 可选的调用方自有缓冲；给了就先拷出去，避免与下一轮 replay 竞争
        （engine 的 pending_limit>1 时两轮会重叠）。
        """
        if not self.captured:
            raise RuntimeError("先 capture()")
        self.graph.replay()
        self.replays += 1
        if copy_to is not None and self.logits is not None:
            copy_to.copy_(self.logits)
            return copy_to
        return self.logits

    def close(self):
        if self.graph is not None:
            self.graph.reset()
        self.graph, self.logits, self.captured = None, None, False

    # ------------------------------------------------------------------ describe
    def static_contract(self):
        """测试与报告共用的固定形状清单。"""
        model_config = self.engine.config["model_config"]
        p = self.profile
        head_dim = model_config["index_head_dim"]
        return {
            "mode": p.mode,
            "size": p.size,
            "width": p.width,
            "requests": p.requests,
            "quota": p.quota,
            "pack_capacity": p.pack_capacity,
            "pack_bytes_per_layer": p.pack_bytes(head_dim),
            "ks": "常量 [r*quota]",
            "ke": f"每步 ke=ks+pos+1，<= {p.quota}",
            "indexer_topk_scan_columns": p.pack_capacity,
            "logits": (p.size, model_config["vocab_size"]),
        }

    def describe(self):
        c = self.static_contract()
        lines = [
            f"[decode-graph] mode={c['mode']} rows={c['size']} width={c['width']} "
            f"requests={c['requests']} quota={c['quota']} "
            f"pack={c['pack_capacity']} 槽位 / {c['pack_bytes_per_layer'] / 2 ** 20:.1f} MiB 每层 gather",
            f"  pack 容量 = size*quota；每层索引器要对 {c['indexer_topk_scan_columns']} 列打分"
            f"（快 top-k 的扫描宽度），因此必须按 seq 分桶捕多张图",
            f"  ks={c['ks']}，{c['ke']}",
        ]
        lines += [f"  阻塞: {b}" for b in self.blockers]
        lines += [f"  风险: {w}" for w in self.warnings]
        return "\n".join(lines)
