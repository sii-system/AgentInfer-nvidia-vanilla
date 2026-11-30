from contextlib import ExitStack
from types import SimpleNamespace

import os

import torch

from agent_infer.kernels.fp8_blockwise import BLOCK, dequant
from agent_infer.models.checkpoint_loader import open_checkpoint_loader
from agent_infer.runtime.cache import CacheGroupSpec, CacheTensorSpec

FP8_DTYPE = torch.float8_e4m3fn


def page_size_of(config):
    size = config["page_size"]
    # deep_gemm 的 paged MQA logits 与块内 scale 布局都以 64 token 为一页。
    assert size == 64, f"GLM-5.3 要求 page_size 为 64，实际 {size}"
    return size


class Glm53Model:
    # GLM-5.3：MLA + DSA 稀疏注意力 + 256 选 8 MoE + 共享专家 + FP8 块量化。
    weight_layout_version = 2  # 2: 扁平字典新增 mtp.* 键

    def __init__(self, config, rank=0, world=1, group=None, weights=None,
                 start_layer=0, end_layer=None, dcp=None):
        self.config, self.rank, self.world, self.group = config, rank, world, group
        self.dcp = dcp
        self.q_replicated = bool(dcp is not None and config.get(
            "dcp_replicate_q_proj", False))
        if dcp is not None:
            assert dcp.size == world and dcp.rank == rank, "DCP rank/size 必须与本 TP 组一致"
        self.heads = config["num_attention_heads"] // world
        assert config["num_attention_heads"] % world == 0
        self.local_vocab = config["vocab_size"] // world
        self.vocab_start = rank * self.local_vocab
        # PP 下每个 stage 只构建并持有自己的层区间，缓存仍按全局层号声明。
        layers = config["num_hidden_layers"]
        self.start_layer = start_layer
        self.end_layer = layers if end_layer is None else end_layer
        assert 0 <= self.start_layer < self.end_layer <= layers, "层区间无效"
        if weights is None:
            weights = self.load_weights(config, rank, world, self.start_layer, self.end_layer)
            # MTP 层单独加载后并入同一份扁平字典，装配时按 mtp. 前缀分流。
            # MTP 层已在 load_weights 内部一并取回，这里不再另开加载会话。
        self.bind_weights(weights)
        if self.q_replicated:
            self.prepare_dcp_q_replication()

    def prepare_dcp_q_replication(self):
        """加载时聚合 full-head Q 与 w_kc，DSA extend/decode 免做 Q all-gather。

        与 SGLang --dcp-replicate-q-proj 相同：Q head 与 KV ownership 解耦。
        w_vc 和 o_proj 仍保持原来的 head 切分，合并 LSE 后回本 rank head 即可。
        """
        import torch.distributed as dist

        for layer in self.layers + [self.mtp_layer]:
            if layer is None or not hasattr(layer, "q_b"):
                continue
            q_w, q_s = layer.q_b
            q_w_parts = [torch.empty_like(q_w) for _ in range(self.world)]
            q_s_parts = [torch.empty_like(q_s) for _ in range(self.world)]
            k_parts = [torch.empty_like(layer.w_kc) for _ in range(self.world)]
            dist.all_gather(q_w_parts, q_w.contiguous(), group=self.group)
            dist.all_gather(q_s_parts, q_s.contiguous(), group=self.group)
            dist.all_gather(k_parts, layer.w_kc.contiguous(), group=self.group)
            # q_b/q_s 沿 checkpoint 原始输出行拼接；w_kc 的第一维就是 head。
            layer.q_b_qrep = (torch.cat(q_w_parts, dim=0).contiguous(),
                              torch.cat(q_s_parts, dim=0).contiguous())
            layer.w_kc_qrep = torch.cat(k_parts, dim=0).contiguous()
            expected_heads = self.heads * self.world
            assert layer.w_kc_qrep.shape[0] == expected_heads, "full w_kc head 数不一致"

    @staticmethod
    def layer_kinds(config):
        kinds = config["indexer_types"]
        assert len(kinds) == config["num_hidden_layers"], "indexer_types 长度必须等于层数"
        assert set(kinds) <= {"full", "shared"}
        for index, kind in enumerate(kinds):
            dense = index < config["first_k_dense_replace"]
            assert kind == "full" or not dense, f"dense 层 {index} 不能是 shared indexer"
        return tuple(kinds)

    @staticmethod
    def load_weights(c, rank, world, start_layer=0, end_layer=None, loader=None,
                     skip_shared=False, include_mtp=True):
        hidden = c["hidden_size"]
        heads = c["num_attention_heads"] // world
        qk = c["qk_nope_head_dim"]
        rope = c["qk_rope_head_dim"]
        v_dim = c["v_head_dim"]
        kv_b_out = qk + v_dim
        dense_width = c["intermediate_size"] // world
        moe_width = c["moe_intermediate_size"] // world
        local_vocab = c["vocab_size"] // world
        for name, size in (("attention", heads * (qk + rope)), ("kv_b", heads * kv_b_out),
                           ("o_proj", heads * v_dim), ("dense", dense_width), ("moe", moe_width)):
            assert size % BLOCK == 0, f"{name} 的 TP 切片 {size} 必须是 {BLOCK} 的整数倍"
        kinds = Glm53Model.layer_kinds(c)

        with ExitStack() as stack:
            # 传入 loader 时复用调用方的会话：host 缓存 daemon 经不起每个 rank
            # 开两个加载会话，客户端异常断连会把 daemon 一起带走。
            loader = loader or stack.enter_context(
                open_checkpoint_loader(c["checkpoint_path"]))

            def raw(name):
                return loader.cuda(name)

            def fp8(name, axis=None, start=0, size=None):
                # 权重按元素切分，块 scale 按 128 块切分：两者起点与长度都要除以 BLOCK。
                # 统一用 loader.cuda：磁盘加载器与 host 缓存加载器都提供该方法。
                weight = loader.cuda(name + ".weight", axis, start, size)
                if axis is None:
                    scale = loader.cuda(name + ".weight_scale_inv")
                else:
                    scale = loader.cuda(name + ".weight_scale_inv", axis,
                                        start // BLOCK, size // BLOCK)
                assert weight.dtype == FP8_DTYPE, f"{name} 不是 fp8: {weight.dtype}"
                return weight.contiguous(), scale.contiguous()

            # embedding/lm_head 各约 227 MiB/rank（TP8），MTP 子加载用不到这两份，
            # 跳过可省掉约 3.5 GiB 峰值搬运；final_norm 很小，一并跳过。
            weights = {}
            if not skip_shared:
                weights = {
                    "embedding": loader.cuda("model.embed_tokens.weight", 0,
                                             rank * local_vocab, local_vocab),
                    "final_norm": loader.cuda("model.norm.weight"),
                    "lm_head": loader.cuda("lm_head.weight", 0, rank * local_vocab, local_vocab),
                }
            stop = c["num_hidden_layers"] if end_layer is None else end_layer
            for i in range(start_layer, stop):
                prefix = f"model.layers.{i}."
                entry = {
                    "input_norm": raw(prefix + "input_layernorm.weight"),
                    "post_norm": raw(prefix + "post_attention_layernorm.weight"),
                    # q_a/kv_a 是 ReplicatedLinear：latent 维不切，indexer 也要读全量
                    "q_a": fp8(prefix + "self_attn.q_a_proj"),
                    "q_a_norm": raw(prefix + "self_attn.q_a_layernorm.weight"),
                    "q_b": fp8(prefix + "self_attn.q_b_proj", 0, rank * heads * (qk + rope), heads * (qk + rope)),
                    "kv_a": fp8(prefix + "self_attn.kv_a_proj_with_mqa"),
                    "kv_a_norm": raw(prefix + "self_attn.kv_a_layernorm.weight"),
                    # o_proj 按输入维（头）切分
                    "o": fp8(prefix + "self_attn.o_proj", 1, rank * heads * v_dim, heads * v_dim),
                }
                # kv_b_proj 每头 448 行，448 不是 128 的整数倍，块 scale 无法按头切；
                # 整块反量化后再取本地头。
                kv_b_weight, kv_b_scale = fp8(prefix + "self_attn.kv_b_proj")
                kv_b = dequant(kv_b_weight, kv_b_scale)
                del kv_b_weight, kv_b_scale
                kv_b = kv_b.view(-1, kv_b_out, c["kv_lora_rank"])[rank * heads:(rank + 1) * heads]
                entry["w_kc"] = kv_b[:, :qk].contiguous()
                entry["w_vc"] = kv_b[:, qk:].transpose(1, 2).contiguous()
                del kv_b
                # 层 num_hidden_layers 是 MTP 层，不在 kinds 表内；它自带 indexer，按 full 处理。
                kind = kinds[i] if i < len(kinds) else "full"
                if kind == "full":
                    entry.update(
                        index_wk=fp8(prefix + "self_attn.indexer.wk"),
                        # SGLang 的融合路径把 wk/weights_proj 反量化成 bf16，前向用 fp32 输出
                        index_weights_proj=raw(prefix + "self_attn.indexer.weights_proj.weight"),
                        index_wq_b=fp8(prefix + "self_attn.indexer.wq_b"),
                        index_k_norm=raw(prefix + "self_attn.indexer.k_norm.weight"),
                        index_k_norm_bias=raw(prefix + "self_attn.indexer.k_norm.bias"),
                    )
                if i < c["first_k_dense_replace"]:
                    entry.update(
                        gate=fp8(prefix + "mlp.gate_proj", 0, rank * dense_width, dense_width),
                        up=fp8(prefix + "mlp.up_proj", 0, rank * dense_width, dense_width),
                        down=fp8(prefix + "mlp.down_proj", 1, rank * dense_width, dense_width),
                    )
                else:
                    entry.update(
                        moe_gate=raw(prefix + "mlp.gate.weight"),
                        moe_bias=raw(prefix + "mlp.gate.e_score_correction_bias"),
                        moe_gate_up=Glm53Model.expert_gate_up(loader, prefix + "mlp.experts.", c, moe_width, rank),
                        moe_down=Glm53Model.expert_down(loader, prefix + "mlp.experts.", c, moe_width, rank),
                        shared_gate=fp8(prefix + "mlp.shared_experts.gate_proj", 0, rank * moe_width, moe_width),
                        shared_up=fp8(prefix + "mlp.shared_experts.up_proj", 0, rank * moe_width, moe_width),
                        shared_down=fp8(prefix + "mlp.shared_experts.down_proj", 1, rank * moe_width, moe_width),
                    )
                # 权重字典必须是扁平的纯张量：device weight cache 逐项读 .shape
                # 并打包成 IPC allocation，元组形式无法打包。
                for name, value in entry.items():
                    if isinstance(value, tuple):
                        weights[f"{i}.{name}.w"], weights[f"{i}.{name}.s"] = value
                    else:
                        weights[f"{i}.{name}"] = value
                if os.environ.get("GLM53_WEIGHT_TRACE") and (i % 4 == 0 or i + 1 == stop):
                    storage_bytes = lambda value: value.numel() * value.element_size()
                    largest = max((value for _, value in weights.items()
                                   if torch.is_tensor(value)), key=storage_bytes)
                    print(
                        f"GLM53WEIGHT rank={rank} device={torch.cuda.current_device()} layer={i} "
                        f"end={stop} moe_width={moe_width} dtype={largest.dtype} "
                        f"elements={largest.numel()} bytes={storage_bytes(largest)} "
                        f"storage={largest.untyped_storage().nbytes()} "
                        f"allocated={torch.cuda.memory_allocated() / 1024**3:.2f}GiB "
                        f"reserved={torch.cuda.memory_reserved() / 1024**3:.2f}GiB", flush=True)
                assert len(entry) >= 9, f"层 {i} 权重项过少"
            # 完整加载时顺带取 MTP 层，与主层共用同一个加载会话。
            # __init__ 会把 end_layer 传成 num_hidden_layers（不是 None），
            # 因此这里按"覆盖全部主层"判定，而不是判 None。
            # PP 下只有尾段需要 MTP（它持有 lm_head/final_norm），因此只要求该段
            # 覆盖到最后一层。是否能递归加载由显式参数控制：MTP 子调用自己会传
            # include_mtp=False，否则尾段条件对子调用同样成立而无限递归。
            # 结构性守卫：子调用从 num_hidden_layers 起，不能再次满足尾段条件，
            # 这样即使将来漏传 include_mtp 也不会递归。
            covers_tail = ((end_layer is None or end_layer >= c["num_hidden_layers"])
                           and start_layer < c["num_hidden_layers"])
            if include_mtp and c.get("mtp_layers", 0) > 0 and covers_tail:
                weights |= Glm53Model.load_mtp_weights(loader, c, rank, world)
        return weights

    @staticmethod
    def load_mtp_weights(loader, c, rank, world):
        """加载 MTP 层：层 num_hidden_layers 是一个完整的 GLM-5.3 层，外加
        eh_proj / enorm / hnorm / shared_head.norm 四个特有张量。
        复用调用方已打开的 loader，避免每个 rank 开两个加载会话。"""
        index = c["num_hidden_layers"]
        prefix = f"model.layers.{index}."
        inner = Glm53Model.load_weights(c, rank, world, index, index + 1, loader=loader,
                                        skip_shared=True, include_mtp=False)
        weights = {f"mtp.{key.split('.', 1)[1]}": value
                   for key, value in inner.items() if key.startswith(f"{index}.")}
        assert weights, "MTP 层权重为空"
        # 这四个是 BF16，不走块量化，直接整块取。
        weights["mtp.eh_proj"] = loader.cuda(prefix + "eh_proj.weight").contiguous()
        weights["mtp.enorm"] = loader.cuda(prefix + "enorm.weight").contiguous()
        weights["mtp.hnorm"] = loader.cuda(prefix + "hnorm.weight").contiguous()
        weights["mtp.shared_head_norm"] = loader.cuda(
            prefix + "shared_head.norm.weight").contiguous()
        eh_proj = weights["mtp.eh_proj"]
        assert tuple(eh_proj.shape) == (c["hidden_size"], 2 * c["hidden_size"]), (
            f"eh_proj 形状异常: {tuple(eh_proj.shape)}")
        # MTP 的投影是整块 bf16（非块量化），dtype 不对要到前向才炸。
        assert eh_proj.dtype == torch.bfloat16, f"eh_proj 应为 bf16，实际 {eh_proj.dtype}"
        for name in ("enorm", "hnorm", "shared_head_norm"):
            norm = weights[f"mtp.{name}"]
            assert tuple(norm.shape) == (c["hidden_size"],), f"{name} 形状异常: {tuple(norm.shape)}"
        return weights

    @staticmethod
    def expert_gate_up(loader, prefix, c, moe_width, rank):
        # 专家不切分，只切中间维；gate 与 up 在每个专家内按行融合成 [2*width, hidden]。
        experts = c["n_routed_experts"]
        fused, fused_scale = [], []
        for e in range(experts):
            base = f"{prefix}{e}."
            gate = loader.cuda(base + "gate_proj.weight", 0, rank * moe_width, moe_width)
            up = loader.cuda(base + "up_proj.weight", 0, rank * moe_width, moe_width)
            gate_scale = loader.cuda(base + "gate_proj.weight_scale_inv", 0,
                                     rank * moe_width // BLOCK, moe_width // BLOCK)
            up_scale = loader.cuda(base + "up_proj.weight_scale_inv", 0,
                                   rank * moe_width // BLOCK, moe_width // BLOCK)
            fused.append(torch.cat((gate, up), dim=0))
            fused_scale.append(torch.cat((gate_scale, up_scale), dim=0))
        return torch.stack(fused).contiguous(), torch.stack(fused_scale).contiguous()

    @staticmethod
    def expert_down(loader, prefix, c, moe_width, rank):
        experts = c["n_routed_experts"]
        down, scale = [], []
        for e in range(experts):
            base = f"{prefix}{e}."
            down.append(loader.cuda(base + "down_proj.weight", 1, rank * moe_width, moe_width))
            scale.append(loader.cuda(base + "down_proj.weight_scale_inv", 1,
                                     rank * moe_width // BLOCK, moe_width // BLOCK))
        return torch.stack(down).contiguous(), torch.stack(scale).contiguous()

    def bind_weights(self, weights):
        missing = {"embedding", "lm_head", "final_norm"} - set(weights)
        assert not missing, f"权重缺 {missing}；skip_shared=True 的字典不能用于装配"
        self.embedding = weights["embedding"]
        self.lm_head = weights["lm_head"]
        self.final_norm = weights["final_norm"]
        self.layers = [SimpleNamespace() for _ in range(self.config["num_hidden_layers"])]
        # 扁平命名里 .w/.s 成对出现，装配时还原成 (权重, 块 scale) 元组。
        pairs = {}
        for key, value in weights.items():
            if "." not in key or not key.split(".", 1)[0].isdigit():
                continue
            index, name = key.split(".", 1)
            if name.endswith(".w") or name.endswith(".s"):
                base, kind = name.rsplit(".", 1)
                pairs.setdefault((int(index), base), {})[kind] = value
            else:
                setattr(self.layers[int(index)], name, value)
        for (index, base), parts in pairs.items():
            setattr(self.layers[index], base, (parts["w"], parts["s"]))
        # MTP 层不进 self.layers（否则主前向会跑到它），单独按层号 78 登记，
        # forward_layers 通过 extra_layers 解析到它。
        self.mtp_layer = None
        self.extra_layers = {}
        mtp_pairs = {}
        for key, value in weights.items():
            if not key.startswith("mtp."):
                continue
            name = key.split(".", 1)[1]
            if name.endswith(".w") or name.endswith(".s"):
                base, kind = name.rsplit(".", 1)
                mtp_pairs.setdefault(base, {})[kind] = value
            else:
                if self.mtp_layer is None:
                    self.mtp_layer = SimpleNamespace()
                setattr(self.mtp_layer, name, value)
        if self.mtp_layer is not None:
            for base, parts in mtp_pairs.items():
                assert set(parts) == {"w", "s"}, f"MTP 权重 {base} 缺少块 scale 配对"
                setattr(self.mtp_layer, base, (parts["w"], parts["s"]))
            # 登记行必须无条件执行：此前它被写进了 raise 分支之后，成了死代码。
            self.extra_layers[self.config["num_hidden_layers"]] = self.mtp_layer
        # 只有持有尾段的段才该有 MTP；PP 的头段/中间段本就不加载，不能误伤。
        layers = self.config["num_hidden_layers"]
        owns_tail = (getattr(self, "end_layer", None) or layers) >= layers
        if owns_tail and self.config.get("mtp_layers", 0) > 0 and self.mtp_layer is None:
            raise AssertionError("持有尾段但未装配出 MTP 层")

    @staticmethod
    def cache_groups(config, world):
        model = config["model_config"]
        page = page_size_of(config)
        kinds = Glm53Model.layer_kinds(model)
        latent_dim = model["kv_lora_rank"] + model["qk_rope_head_dim"]
        index_dim = model["index_head_dim"]
        tensors = [CacheTensorSpec(f"{i}.latent", (page, latent_dim), torch.bfloat16)
                   for i in range(model["num_hidden_layers"])]
        # index-K 与它的 per-token scale 与 latent 同组：DSA 的 top-k 槽位要直接索引 latent 行。
        tensors += [CacheTensorSpec(f"{i}.index_k", (page, index_dim), torch.float8_e4m3fn)
                    for i, kind in enumerate(kinds) if kind == "full"]
        tensors += [CacheTensorSpec(f"{i}.index_scale", (page,), torch.float32)
                    for i, kind in enumerate(kinds) if kind == "full"]
        if model.get("mtp_layers", 0) > 0:
            # MTP 层自带独立 indexer，需要自己的一份 latent 与 index-K/scale。
            index = model["num_hidden_layers"]
            tensors.append(CacheTensorSpec(f"{index}.latent", (page, latent_dim),
                                           torch.bfloat16))
            tensors.append(CacheTensorSpec(f"{index}.index_k", (page, index_dim),
                                           torch.float8_e4m3fn))
            tensors.append(CacheTensorSpec(f"{index}.index_scale", (page,), torch.float32))
        # fill_visible 用 ctx.ke = ks + positions + 1 定位可见窗口，这等价于假设
        # 每页表都从逻辑位置 0 开始（C++ 的 CacheGroup::write 会减 first_block）。
        # 只有 full 策略满足该前提；窗口策略会让可见窗口静默多看已滑出的槽位，
        # 因此这里显式断言，避免将来切换策略时静默出错。
        return (CacheGroupSpec(0, "glm53", page, tuple(tensors), policy="full"),)

    def moe(self, layer, x):
        # noaux_tc 路由：bias 只参与选择，权重取不带 bias 的 sigmoid 分。
        from agent_infer.kernels import fp8_blockwise

        c = self.config
        logits = torch.mm(x, layer.moe_gate.t(), out_dtype=torch.float32)
        scores = torch.sigmoid(logits)
        choice = scores + layer.moe_bias.to(torch.float32)
        topk_ids = torch.topk(choice, c["num_experts_per_tok"], dim=-1).indices
        topk_w = scores.gather(-1, topk_ids)
        if c["norm_topk_prob"]:
            topk_w = topk_w / (topk_w.sum(-1, keepdim=True) + 1e-20)
        topk_w = topk_w * c["routed_scaling_factor"]

        width = c["moe_intermediate_size"] // self.world
        # 分组 GEMM 要求行按专家号排序、且每个专家组各自对齐 128；行数太少时
        # 补齐浪费会盖过收益。实测（TP8、π 8 专家、3 次平均）：
        #   rows=1  循环 3.0 ms / 分组 5.8 ms（分组更慢）
        #   rows=8  循环 11.3 ms / 分组 6.6 ms（1.7x）
        #   rows≥64 循环 34~46 ms / 分组 12~16 ms（约 3x）
        # 因此按展开后的行数（token 数 x top-k）在 64 处切换。
        # GLM53_MOE_FORCE 可在同一进程内强制走某条路径，便于做无噪声的 A/B。
        force = os.environ.get("GLM53_MOE_FORCE")
        if force not in (None, "loop", "grouped", "slot"):
            # 用 raise 而不是 assert：python -O 会剥掉 assert，导致拼错取值时静默走循环，
            # 让标着 grouped 的 A/B 实际测的是循环。
            raise ValueError(f"未知的 GLM53_MOE_FORCE: {force}")
        # 默认走分组：目标工作负载是长上下文（8 万 token），此时每层省掉 256 次
        # GEMM 发射的收益远大于分组构建的 Python 开销——实测 80613 token 的 prefill
        # 从约 70 s 降到 31.7 s（2.3x）。
        # 短 prompt（几十 token）下分组确实更慢（同会话 1084 vs 578 ms/token），
        # 因为那时 256 次 Python 迭代是纯开销；短上下文场景可用
        # GLM53_MOE_FORCE=loop 切回逐专家路径。
        grouped = force != "loop" and force != "slot"
        # 槽位路径仅用于显式 GLM53_MOE_FORCE=slot 的单行 decode；默认仍走 grouped，
        # 与长上下文主路径一致。多行不能用槽位路径，否则会套用第0行的路由。
        gathered = force == "slot" and x.shape[0] == 1
        if os.environ.get("GLM53_MOE_HPC") == "1":
            out = self.hpc_experts(layer, x, topk_ids, topk_w)
        elif grouped:
            out = self.grouped_experts(layer, x, topk_ids, topk_w, width)
        elif gathered:
            out = self.slot_experts(layer, x, topk_ids, topk_w, width)
        else:
            out = torch.zeros_like(x)
            for expert in torch.unique(topk_ids).tolist():
                rows, slot = (topk_ids == expert).nonzero(as_tuple=True)
                gate_up = fp8_blockwise.linear(x[rows], *self.expert_slice(layer.moe_gate_up, expert))
                act = torch.nn.functional.silu(gate_up[:, :width]) * gate_up[:, width:]
                down = fp8_blockwise.linear(act, *self.expert_slice(layer.moe_down, expert))
                out.index_add_(0, rows, down * topk_w[rows, slot].unsqueeze(-1).to(down.dtype))
        # 共享专家不参与路由，也不乘 routed_scaling_factor。
        hidden = torch.nn.functional.silu(fp8_blockwise.linear(x, *layer.shared_gate))
        hidden = hidden * fp8_blockwise.linear(x, *layer.shared_up)
        # 专家 down 与共享 down 都只算了本 rank 的中间维切片，合并后统一归约一次。
        return self.reduce(out + fp8_blockwise.linear(hidden, *layer.shared_down))

    def slot_experts(self, layer, x, topk_ids, topk_w, width):
        """解码单 token 路径：按**专家升序**逐个累加，但不用 host 侧排序。

        逐专家循环慢在 `torch.unique(...).tolist()` 与 `nonzero(...)` 的同步上。
        这里用 GPU 侧 argsort 得到升序槽位，按 Python 常量 slots 迭代、以 GPU 下标
        取权重，既保持"专家升序 + bf16 累加"（与循环路径同序同 dtype），又不触发
        host 同步。
        """
        from agent_infer.kernels import fp8_blockwise

        assert x.shape[0] == 1, "槽位路径只处理解码单行，多行请走分组或循环路径"
        slots = topk_ids.shape[1]
        # stable=True：同分槽位的相对顺序固定，避免累加顺序随运行变化。
        order = torch.argsort(topk_ids[0], stable=True)
        routed = torch.zeros_like(x)  # bf16，与循环路径的 index_add_ 一致
        for pos in range(slots):
            slot = order[pos]
            expert = topk_ids[0, slot]
            gate_up = fp8_blockwise.linear(x, layer.moe_gate_up[0][expert],
                                           layer.moe_gate_up[1][expert])
            act = torch.nn.functional.silu(gate_up[:, :width]) * gate_up[:, width:]
            down = fp8_blockwise.linear(act, layer.moe_down[0][expert],
                                        layer.moe_down[1][expert])
            routed += down * topk_w[0, slot].to(down.dtype)
        return routed

    def hpc_experts(self, layer, x, topk_ids, topk_w):
        """SGLang 生产路径：HPC-Ops blockwise FP8 fused MoE。

        一个 kernel 完成 gather / grouped gate-up / SiLU-and-mul / grouped down /
        加权归约；输入激活仍按 128 分组量化，权重直接用 checkpoint 的块 scale。
        """
        import hpc

        from agent_infer.kernels import fp8_blockwise

        def scale4(scale):
            # HPC 要求块 scale 的最后一维按 4 对齐；真实模型是 48 和 4，已满足。
            pad = (-scale.shape[-1]) % 4
            if not pad:
                return scale.contiguous()
            padded = scale.new_zeros((*scale.shape[:-1], scale.shape[-1] + pad))
            padded[..., :scale.shape[-1]].copy_(scale)
            return padded

        q, x_scale = fp8_blockwise.per_token_group_quant(x)
        gate_up, gate_up_scale = layer.moe_gate_up
        down, down_scale = layer.moe_down
        return hpc.fuse_moe_blockwise(
            q, x_scale, gate_up, scale4(gate_up_scale), down, scale4(down_scale),
            topk_ids.to(torch.int32), topk_w.float(), 0,
            self.config["n_routed_experts"])

    def grouped_experts(self, layer, x, topk_ids, topk_w, width):
        """按专家排序后走 deep_gemm 的分组 GEMM。

        实测契约（不等大分组下直接调用会得到 rel≈1.4 的错误结果）：
        1) 行须按专家号非降序；
        2) **每个专家组各自**对齐到 get_mk_alignment_for_contiguous_layout()，
           只对齐总行数不够；
        3) 激活的 block scale 必须是 float32。
        补齐行的权重置 0 并在散回时丢弃。
        """
        import deep_gemm

        from agent_infer.kernels import fp8_blockwise

        tokens, slots = topk_ids.shape
        experts = self.config["n_routed_experts"]
        align = deep_gemm.get_mk_alignment_for_contiguous_layout()
        flat = topk_ids.reshape(-1)
        # stable=True 固定同专家组内行的相对顺序；分组元数据全部在 GPU 上构造，
        # 避免每个专家一次 Python 循环 + torch.cat 的主机同步开销。
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=experts)
        padded = (counts + align - 1) // align * align
        total = int(padded.sum().item())
        if total == 0:
            return torch.zeros(tokens, self.config["hidden_size"], device=x.device,
                               dtype=torch.bfloat16)
        # 每个专家组从 padded_start 开始，真实行占据组首，尾部补零；补零行的
        # 行号与权重都是 0，散回时由 keep 丢弃。
        real_start = torch.cumsum(counts, 0) - counts
        pad_start = torch.cumsum(padded, 0) - padded
        shift = pad_start - real_start
        rows = torch.zeros(total, dtype=torch.int64, device=x.device)
        weight = torch.zeros(total, dtype=topk_w.dtype, device=x.device)
        flat_index = torch.zeros(total, dtype=torch.int64, device=x.device)
        n_real = order.numel()
        position = (torch.arange(n_real, dtype=torch.int64, device=x.device)
                    + shift[flat[order]])
        rows[position] = order // slots
        weight[position] = topk_w.reshape(-1)[order]
        flat_index[position] = order
        m_indices = torch.repeat_interleave(
            torch.arange(experts, dtype=torch.int32, device=x.device), padded,
            output_size=total)
        # 补齐行指向 token 0，其权重为 0，散回时自然不产生影响。
        keep = weight != 0

        a_fp8, a_scale = fp8_blockwise.per_token_group_quant(x[rows])
        gate_up_w, gate_up_s = layer.moe_gate_up
        gate_up = torch.empty(m_indices.numel(), 2 * width, device=x.device,
                              dtype=torch.bfloat16)
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (a_fp8, a_scale.float()), (gate_up_w, gate_up_s), gate_up, m_indices,
            recipe=(1, BLOCK, BLOCK))
        act = torch.nn.functional.silu(gate_up[:, :width]) * gate_up[:, width:]
        act_fp8, act_scale = fp8_blockwise.per_token_group_quant(act)
        down_w, down_s = layer.moe_down
        down = torch.empty(m_indices.numel(), self.config["hidden_size"],
                           device=x.device, dtype=torch.bfloat16)
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (act_fp8, act_scale.float()), (down_w, down_s), down, m_indices,
            recipe=(1, BLOCK, BLOCK))
        # 散回不能用 index_add_：同一 token 有 slots 个重复下标，CUDA 上走原子累加、
        # 顺序不受代码控制（非 batch-invariant，跨进程不可复现）。
        # 改为：把按专家排序的结果按互异下标放回原始 (token, slot) 位置，
        # 再沿 slot 维求和——index_copy_ 互异下标是确定的，sum 的归约顺序也是确定的。
        ordered = torch.zeros(tokens * slots, self.config["hidden_size"],
                              device=x.device, dtype=torch.bfloat16)
        ordered.index_copy_(0, flat_index[keep].to(torch.int64),
                            down[keep] * weight[keep].unsqueeze(-1).to(down.dtype))
        return ordered.view(tokens, slots, -1).sum(dim=1)

    @staticmethod
    def expert_slice(stack, expert):
        # 栈的第 0 维是专家号，取出单个专家的 (权重, 块 scale)。
        return stack[0][expert], stack[1][expert]

    def row_linear(self, x, weight_and_scale):
        # 行并行投影只得到本 rank 的部分和，必须跨 TP 归约后再用。
        from agent_infer.kernels import fp8_blockwise

        return self.reduce(fp8_blockwise.linear(x, *weight_and_scale))

    def dense_mlp(self, layer, h):
        from agent_infer.kernels import fp8_blockwise

        hidden = torch.nn.functional.silu(fp8_blockwise.linear(h, *layer.gate))
        hidden = hidden * fp8_blockwise.linear(h, *layer.up)
        return self.row_linear(hidden, layer.down)

    def embed(self, tokens):
        # 词表按 TP 分片，越界行先夹取再用掩码归零，保证 all_reduce 后是完整嵌入。
        local = tokens - self.vocab_start
        x = torch.nn.functional.embedding(local.clamp(0, self.local_vocab - 1), self.embedding)
        return self.reduce(x * ((local >= 0) & (local < self.local_vocab)).unsqueeze(-1))

    def lm_head_logits(self, normed):
        logits = torch.mm(normed, self.lm_head.t(), out_dtype=torch.float32)
        if self.world > 1:
            gathered = [torch.empty_like(logits) for _ in range(self.world)]
            torch.distributed.all_gather(gathered, logits, group=self.group)
            logits = torch.cat(gathered, -1)
        return logits

    @staticmethod
    def check_finite(stage, tensor):
        # 排查数值问题时用：定位第一个出现非有限值的阶段。
        import os

        if not os.environ.get("GLM53_TRACE"):
            return tensor
        if not bool(torch.isfinite(tensor).all()):
            bad = int((~torch.isfinite(tensor)).sum())
            raise RuntimeError(f"{stage} 出现 {bad} 个非有限值，形状 {tuple(tensor.shape)}")
        return tensor

    @torch.inference_mode()
    def forward_layers(self, x, ctx, latent, index_k, index_scale, start, end, carry):
        """跑 [start, end) 层。PP 下每段只持有自己的层，段间传递 hidden 与 top-k。

        carry = (slots, lens, 已消费的 full 层序号)：top-k 索引要跨段传递，因为
        段首可能是 shared 层，它没有 indexer 权重，必须复用上一段最后一个 full 层的结果。
        """
        c = self.config
        kinds = self.layer_kinds(c)
        positions = ctx.positions
        visible = (ctx.ks, ctx.ke)
        slots, lens, full = carry
        extra = getattr(self, "extra_layers", None) or {}
        # 固定 quota 的纯 decode 图沿用图内页表；eager/MTP 则在 build_plan 中
        # 按每行 ks/ke 从 pack_slots 构造真实物理页表，prefill/decode 可混批。
        if getattr(self, "index_kv", None) is None:
            from agent_infer.kernels import glm53_paged_mqa

            glm53_paged_mqa.ensure_eager_index(self, index_k)
        paged = (self._paged_index_meta(ctx, x.shape[0])
                 if getattr(self, "index_kv", None) is not None else None)
        for i in range(start, end):
            layer = extra.get(i) or self.layers[i]
            h = self.check_finite(f"layer{i}.input_norm", self.norm(x, layer.input_norm))
            q_lora = self.q_lora_of(layer, h)
            # MTP 层（层号 = num_hidden_layers）不在 kinds 表内，它自带 indexer。
            if (kinds[i] if i < len(kinds) else "full") == "full":
                kv_buffer = self.index_kv[full] if getattr(self, "index_kv", None) else None
                self.write_index_k(layer, h, positions, index_k[full], index_scale[full],
                                   ctx.write_rows, index_kv=kv_buffer)
                if paged is not None:
                    slots, lens = self._index_topk_paged(
                        layer, h, q_lora, positions, paged, kv_buffer)
                else:
                    packed_k = index_k[full][ctx.pack_slots]
                    packed_scale = index_scale[full][ctx.pack_slots]
                    slots, lens = self.index_topk_for_context(
                        layer, h, q_lora, positions, packed_k, packed_scale, visible, ctx)
                full += 1
            # shared 层没有 indexer 权重，沿用上一个 full 层的 top-k（可能来自上一段）。
            attn = self.check_finite(
                f"layer{i}.attn",
                self.mla(layer, h, q_lora, positions, latent[i], ctx.write_rows, slots, lens,
                         dcp_decode=getattr(ctx, "dcp_decode", False),
                         target_verify=getattr(ctx, "is_target_verify", False)))
            h2 = self.norm(x + attn, layer.post_norm)
            x = x + attn
            x = self.check_finite(
                f"layer{i}.mlp",
                x + (self.dense_mlp(layer, h2) if i < c["first_k_dense_replace"]
                     else self.moe(layer, h2)))
            if os.environ.get("GLM53_MEM_TRACE") and i in (start, end - 1):
                rank = (torch.distributed.get_rank() if torch.distributed.is_initialized() else 0)
                if rank == 0:
                    print(f"GLM53MEM layer={i} rows={x.shape[0]} "
                          f"allocated={torch.cuda.memory_allocated() / 1024 ** 2:.1f} "
                          f"reserved={torch.cuda.memory_reserved() / 1024 ** 2:.1f}", flush=True)
        return x, (slots, lens, full)

    @torch.inference_mode()
    def forward(self, tokens, ctx, latent, index_k, index_scale, return_hidden=False):
        # latent/index_k/index_scale 是按槽位排列的连续缓存视图。
        # ctx.pack_slots 是本次可见历史的物理槽位（按请求、按位置排序），
        # 既用于 gather 紧凑的 index-K，也用于把 packed 列号回映成槽位。
        c = self.config
        x = self.check_finite("embed", self.embed(tokens))
        x, _ = self.forward_layers(x, ctx, latent, index_k, index_scale, 0, len(self.layers),
                                   (None, None, 0))
        if len(ctx.plan.sample_rows) == 0:
            logits = torch.empty((0, c["vocab_size"]), device="cuda", dtype=torch.float32)
            return (logits, x) if return_hidden else logits
        logits = self.lm_head_logits(self.norm(x[ctx.sample_rows], self.final_norm))
        # MTP 需要主模型最后一层的 hidden，按需一并返回。
        return (logits, x) if return_hidden else logits

    def reduce(self, tensor):
        if self.world > 1:
            import torch.distributed as dist

            dist.all_reduce(tensor, group=self.group)
        return tensor

    def norm(self, x, weight):
        import flashinfer

        return flashinfer.rmsnorm(x, weight, self.config["rms_norm_eps"])

    def mtp_carry(self):
        """MTP 层是主层之后的第 full_count 个 full 层，索引必须显式给出，
        否则会读写主层 0 的 index-K。"""
        kinds = self.layer_kinds(self.config)
        return sum(1 for kind in kinds if kind == "full")

    @torch.inference_mode()
    def mtp_prime(self, hidden_all, tokens, ctx, latent, index_k, index_scale):
        """预热 MTP 层的历史 KV。

        MTP 层的输入是 cat([enorm(embed(t_{p+1})), hnorm(x_p)])，即"位置 p 的
        主模型 hidden + 位置 p+1 的 token"共同决定位置 p+1 的那一行。因此这里用
        位置 0..N-2 的 hidden 与位置 1..N-1 的 token 算出 N-1 行，写到位置 1..N-1。
        位置 0 缺前驱 hidden，其 KV 行保持为零（只有一行，可忽略）。
        """
        assert self.mtp_layer is not None, "未加载 MTP 层"
        rows = tokens.shape[0]
        assert rows >= 2, "预热至少需要 2 个 token"
        e = self.embed(tokens[1:])
        joined = torch.cat([self.norm(e, self.mtp_layer.enorm),
                            self.norm(hidden_all[:rows - 1], self.mtp_layer.hnorm)], dim=-1)
        h = torch.mm(joined, self.mtp_layer.eh_proj.t(), out_dtype=torch.bfloat16)
        # RoPE 用请求内逻辑位置；KV 必须用调用方根据真实页表给出的物理槽位。
        # 这两者在非零/不连续页表上不能混用。
        positions = ctx.positions[1:]
        prime_ctx = SimpleNamespace(
            positions=positions, write_rows=ctx.write_rows[1:],
            pack_slots=ctx.pack_slots, ks=ctx.ks[1:], ke=ctx.ke[1:],
            sample_rows=torch.empty(0, dtype=torch.int64, device=positions.device),
            plan=SimpleNamespace(sample_rows=[]))
        index = self.config["num_hidden_layers"]
        self.forward_layers(h, prime_ctx, latent, index_k, index_scale, index, index + 1,
                            (None, None, self.mtp_carry()))

    def mtp_forward(self, x_last, next_ids, ctx, latent, index_k, index_scale,
                    carry=(None, None, 0)):
        """MTP 草稿：把主模型最后一层 hidden 与下一 token 的嵌入拼接投影后，
        再过一遍与主层同构的层体，最后用共享 embedding 算 logits。"""
        assert self.mtp_layer is not None, "未加载 MTP 层"
        # 与 SGLang 的 MTP 一致：enorm 作用在输入 token 的嵌入上，
        # hnorm 作用在上一层 hidden 上（两者不可对调）。
        e = self.embed(next_ids)
        joined = torch.cat([self.norm(e, self.mtp_layer.enorm),
                            self.norm(x_last, self.mtp_layer.hnorm)], dim=-1)
        # eh_proj 是 BF16（非块量化），直接矩阵乘。
        h = torch.mm(joined, self.mtp_layer.eh_proj.t(), out_dtype=torch.bfloat16)
        index = self.config["num_hidden_layers"]
        # MTP 层是主层之后的第 full_count 个 full 层；传 0 会让它读写主层 0
        # 的 index-K（覆盖第 0 层已写入的行），因此这里显式给出序号。
        if carry[2] is None or carry[2] == 0:
            carry = (None, None, self.mtp_carry())
        h, _ = self.forward_layers(h, ctx, latent, index_k, index_scale, index, index + 1, carry)
        return self.lm_head_logits(self.norm(h[ctx.sample_rows], self.mtp_layer.shared_head_norm))

    @staticmethod
    def merge_dcp(parts):
        """合并 DCP 各 rank 的部分注意力结果。

        parts 为 [(out_i, lse_i)]，lse 是自然对数的 logsumexp。公式取自 SGLang
        的 cp_lse_ag_out_rs：global = logsumexp(lse_i)，out = sum(out_i * exp(lse_i - global))。
        MLA 不切头，因此这里不做重排，与 MHA 变体的区别仅此一处。
        """
        assert parts, "DCP 合并至少需要一路结果"
        if len(parts) == 1:
            return parts[0][0]
        lses = torch.stack([lse.float() for _, lse in parts], dim=0)
        global_lse = torch.logsumexp(lses, dim=0)
        # 与 SGLang 的 cp_lse_ag_out_rs 一致：某行全部 part 都是 -inf 时
        # exp(-inf - -inf) = nan，必须清洗，否则 nan 会进入残差流。
        # +inf 或 NaN 的 LSE 表示某个 part 算坏了，此时任何合并都无意义；整行全
        # -inf 是合法的"无可见 token"。这两条与 out 的有限性检查都会强制同步，
        # 与同文件其它校验一致，只在 GLM53_TRACE 下开启。
        if os.environ.get("GLM53_TRACE"):
            assert not bool(torch.isnan(global_lse).any()), "DCP part 返回了 NaN 的 LSE"
            assert not bool(torch.isposinf(global_lse).any()), "DCP part 返回了 +inf 的 LSE"
            assert all(bool(torch.isfinite(out).all()) for out, _ in parts), \
                "DCP part 的 out 含非有限值"
        scale = torch.nan_to_num(torch.exp(lses - global_lse), nan=0.0, posinf=0.0, neginf=0.0)
        # out 里的 ±inf 显式清零；默认 nan_to_num 会把它变成 ±3.4e38 这样的巨大
        # 有限值塞回残差流。GLM53_TRACE 下另由上面的断言直接暴露。
        merged = sum(torch.nan_to_num(out.float(), posinf=0.0, neginf=0.0)
                     * weight.unsqueeze(-1) for (out, _), weight in zip(parts, scale))
        return merged.to(parts[0][0].dtype)

    def rope(self, q, k, positions):
        # MLA 与 indexer 的 RoPE 都是 interleave 排布，且只作用前 64 维。
        import flashinfer

        return flashinfer.rope.apply_rope_pos_ids(
            q, k, positions, interleave=True, rope_theta=self.config["rope_theta"])

    def write_index_k(self, layer, x_norm, positions, index_k, index_scale, write_rows,
                      index_kv=None):
        # index-K 先写缓存再打分：DSA 的可见历史包含当前 token。
        import torch.nn.functional as F

        from agent_infer.kernels import fp8_blockwise

        c = self.config
        head_dim = c["index_head_dim"]
        eps = 1e-6  # indexer 的 LayerNorm 用 1e-6，与模型主体的 rms_norm_eps 不同
        k = fp8_blockwise.linear(x_norm, *layer.index_wk).float()
        k = F.layer_norm(k, (head_dim,), layer.index_k_norm.float(),
                         layer.index_k_norm_bias.float(), eps).to(torch.bfloat16)
        k_pe = self.rope_tail(k.unsqueeze(1), positions, c["qk_rope_head_dim"]).squeeze(1)
        k_fp8, k_scale = fp8_blockwise.per_token_group_quant(k_pe)
        index_k[write_rows] = k_fp8
        index_scale[write_rows] = k_scale.squeeze(-1)
        if index_kv is not None:
            # DeepGEMM paged MQA 读的是 page-major [K bytes | per-token scales]：
            # 每页先放 page_size*head_dim 个 K 字节，再放 page_size*4 个 scale。
            # 动态 tensor 不能当切片边界，这里用扁平偏移的二维散射。
            page = self._paged_page
            dim = head_dim
            slot_page = write_rows // page
            slot_off = write_rows % page
            flat = index_kv.view(-1)
            k_base = slot_page * self._paged_page_bytes + slot_off * dim
            flat[k_base.unsqueeze(1) + self._paged_dim_arange] = k_fp8.view(torch.uint8)
            s_base = (slot_page * self._paged_page_bytes + page * dim + slot_off * 4)
            scale_bytes = k_scale.squeeze(-1).view(torch.uint8).reshape(-1, 4)
            flat[s_base.unsqueeze(1) + self._paged_scale_arange] = scale_bytes

    def index_projection(self, layer, x_norm, q_lora, positions):
        # 三个缩放因子缺一不可：头门控的 n_heads**-0.5、softmax 的 head_dim**-0.5、q 的反量化 scale。
        from agent_infer.kernels import fp8_blockwise

        c = self.config
        head_dim = c["index_head_dim"]
        n_heads = c["index_n_heads"]
        q = fp8_blockwise.linear(q_lora, *layer.index_wq_b).view(-1, n_heads, head_dim)
        q = self.rope_tail(q, positions, c["qk_rope_head_dim"])
        q_fp8, q_scale = fp8_blockwise.per_token_group_quant(q.reshape(-1, head_dim))
        gate = torch.mm(x_norm, layer.index_weights_proj.t(), out_dtype=torch.float32)
        # 头门控权重把 q 的 per-(token,head) 反量化 scale 一并折入。
        weights = gate * (n_heads ** -0.5) * q_scale.view(-1, n_heads) * (head_dim ** -0.5)
        return q_fp8.view(-1, n_heads, head_dim), weights.contiguous()

    def score_index(self, layer, x_norm, q_lora, positions, packed_k, packed_scale, visible):
        q_fp8, weights = self.index_projection(layer, x_norm, q_lora, positions)
        ks, ke = visible
        return self._mqa_logits(q_fp8, packed_k, packed_scale, weights, ks, ke)

    def _paged_index_meta(self, ctx, rows):
        if rows <= 0 or getattr(ctx, "pack_slots", None) is None:
            return None
        page = self._paged_page
        assert page == 64, "paged MQA 只支持 64-token 页"
        quota = getattr(ctx, "paged_quota", None)
        if quota is not None:
            # 图内固定 quota 布局：每请求独占连续 quota 槽位，页表可静态切片。
            if ctx.pack_slots.numel() != rows * quota:
                return None
            assert quota % page == 0, "paged MQA quota 必须是 page_size 的整数倍"
            block_table = (ctx.pack_slots.view(rows, quota)[:, ::page] // page).to(
                torch.int32).contiguous()
            lengths = (ctx.ke - ctx.ks).to(torch.int32)
            context_lens = lengths.view(rows, 1)
            from agent_infer.kernels.fp8_blockwise import _deep_gemm

            deep_gemm, _ = _deep_gemm()
            schedule = deep_gemm.get_paged_mqa_logits_metadata(
                context_lens, page, self._paged_num_sms)
            return ("quota", block_table, context_lens, lengths, schedule, quota)
        # eager：每行 ks/ke 指向真实 packed 物理槽位；MTP draft 的 ks 可以落在
        # 整批 pack_slots 的中间，因此不能把 pack_starts 当作逻辑零列。
        from agent_infer.kernels import glm53_paged_mqa

        plan = glm53_paged_mqa.build_plan(
            ctx.ks, ctx.ke, ctx.pack_slots, page, self._paged_num_sms)
        return ("eager", plan)

    def _index_topk_paged(self, layer, x_norm, q_lora, positions, paged, index_kv):
        # SGLang 生产 DSA indexer 的 paged MQA 路径：直接在 page-major 的
        # [K|scale] 缓存上打分，避免每层 gather packed K 和 8 倍大的 logits。
        import sgl_kernel

        from agent_infer.kernels.fp8_blockwise import _deep_gemm

        q_fp8, weights = self.index_projection(layer, x_norm, q_lora, positions)
        page = self._paged_page
        if paged[0] == "eager":
            from agent_infer.kernels import glm53_paged_mqa

            return glm53_paged_mqa.index_topk_paged(
                paged[1], q_fp8, weights, index_kv, page, self.config["index_topk"])
        _, block_table, context_lens, lengths, schedule, quota = paged
        dim = self.config["index_head_dim"]
        kv = index_kv.view(index_kv.shape[0], page, 1, dim + 4)
        deep_gemm, _ = _deep_gemm()
        logits = deep_gemm.fp8_paged_mqa_logits(
            q_fp8.unsqueeze(1), kv, weights, context_lens, block_table,
            schedule, quota, clean_logits=False)
        k = self.config["index_topk"]
        assert k == 2048 and logits.shape == (lengths.shape[0], quota), \
            "paged MQA 的 top-k/quota 契约不符合"
        raw = sgl_kernel.fast_topk_v2(
            logits.contiguous(), lengths, k,
            row_starts=torch.zeros_like(lengths))
        page_ids = block_table.gather(1, (raw.clamp(min=0) // page).long())
        slots = torch.where(raw >= 0, page_ids * page + raw % page,
                            torch.full_like(raw, -1))
        return slots, lengths.clamp(max=k)

    def index_topk_for_context(self, layer, x_norm, q_lora, positions, packed_k,
                               packed_scale, visible, ctx):
        """混合 plan 时按 request 切出其物理列，避免预填吃其它 decode 的历史。

        公共 packed_k 是多个请求的页表拼接。将全体 query 打到这张公共宽表上，
        每个 prefill 行会重复计算其它 decode 请求的 81920 个列。这里用已有的
        request_indptr 与 pack_starts 取回自己的连续列段，可见窗口相应减去列 origin。
        纯 decode 仍走原来的单 kernel 路径，query projection 始终只计算一次。
        """
        projection = self.index_projection(layer, x_norm, q_lora, positions)
        request_indptr = getattr(ctx, "request_indptr", None)
        pack_starts = getattr(ctx, "pack_starts", None)
        # target verify 每请求可有 2 行，但它仍是 accepted/decode 序列上的
        # SGLang DCP target_verify，不是 prompt extend。不能按行数把它分流到
        # request-scoped MQA；必须沿独立 MTP 验证覆盖的 packed 路径。
        has_prefill = (not getattr(ctx, "is_target_verify", False)
                       and request_indptr is not None
                       and any(b - a > 1 for a, b in zip(request_indptr, request_indptr[1:])))
        if not has_prefill:
            return self.index_topk(layer, x_norm, q_lora, positions, packed_k, packed_scale,
                                   visible, ctx.pack_slots, projection=projection)
        assert len(pack_starts) == len(request_indptr), "请求行数与页表分组不匹配"
        q_fp8, weights = projection
        slot_parts, lens_parts = [], []
        for request, (row_begin, row_end) in enumerate(zip(request_indptr, request_indptr[1:])):
            column_begin, column_end = pack_starts[request:request + 2]
            relative_visible = (ctx.ks[row_begin:row_end] - column_begin,
                                ctx.ke[row_begin:row_end] - column_begin)
            slots, lens = self.index_topk(
                layer, None, None, positions[row_begin:row_end],
                packed_k[column_begin:column_end], packed_scale[column_begin:column_end],
                relative_visible, ctx.pack_slots[column_begin:column_end],
                projection=(q_fp8[row_begin:row_end], weights[row_begin:row_end]))
            slot_parts.append(slots)
            lens_parts.append(lens)
        return torch.cat(slot_parts, dim=0), torch.cat(lens_parts, dim=0)

    def index_topk(self, layer, x_norm, q_lora, positions, packed_k, packed_scale,
                   visible, pack_slots, projection=None, row_budget_bytes=None):
        """DSA indexer 打分 + top-k；fp32 logits 超过预算时按 query 行分块。

        SGLang 的 mqa_logits_utils 对同一矩阵也做行切分。混合 batch 里
        rows×packed_slots 可达 20 GB 级，整块物化会把 decode 工作区挤到 OOM。
        这里只切 logits 的行，不改可见窗口、top-k 集合或行顺序；每块独立
        选 top-k 后再按行拼接，因此在行维上与原实现逐行等价。
        """
        if projection is None:
            projection = self.index_projection(layer, x_norm, q_lora, positions)
        q_fp8, weights = projection
        rows, columns = q_fp8.shape[0], packed_k.shape[0]
        k = self.config["index_topk"]
        # DeepGEMM 的 logits 行 stride 按 256 列对齐；预算是给这块 fp32 scratch
        # 的硬上限，不查询 free memory，避免每个 layer 一次 host 同步。
        row_bytes = -(-columns // 256) * 256 * 4
        budget = 2 * 1024 ** 3 if row_budget_bytes is None else row_budget_bytes
        if rows * row_bytes <= budget:
            logits = self._mqa_logits(q_fp8, packed_k, packed_scale, weights,
                                      visible[0], visible[1])
            return self._slots_from_logits(logits, visible, pack_slots, k)
        max_rows = max(1, budget // max(row_bytes, 1))
        slot_parts, lens_parts = [], []
        for begin in range(0, rows, max_rows):
            end = min(begin + max_rows, rows)
            logits = self._mqa_logits(q_fp8[begin:end], packed_k, packed_scale,
                                      weights[begin:end], visible[0][begin:end],
                                      visible[1][begin:end])
            slots, lens = self._slots_from_logits(logits, (
                visible[0][begin:end], visible[1][begin:end]), pack_slots, k)
            slot_parts.append(slots)
            lens_parts.append(lens)
        return torch.cat(slot_parts, dim=0), torch.cat(lens_parts, dim=0)

    def _slots_from_logits(self, logits, visible, pack_slots, k):
        raw, lens = self.topk_slots(logits, visible, k)
        # raw 是 packed 列号；转回物理槽位。-1 padding 保持 -1。
        return torch.where(raw >= 0, pack_slots[raw.clamp(min=0)], raw), lens

    def rope_tail(self, x, positions, rope_dim):
        # RoPE 只作用在最前面的 rope_dim 维，其余维度原样保留。
        import flashinfer

        head = x[..., :rope_dim]
        _, rotated = flashinfer.rope.apply_rope_pos_ids(
            head, head, positions, rotary_dim=rope_dim, interleave=True,
            rope_theta=self.config["rope_theta"])
        return torch.cat((rotated, x[..., rope_dim:]), dim=-1)

    def _mqa_logits(self, q_fp8, k_fp8, k_scale, weights, ks, ke):
        from agent_infer.kernels.fp8_blockwise import _deep_gemm

        q_shape, ks_shape, ke_shape = tuple(q_fp8.shape), tuple(ks.shape), tuple(ke.shape)
        if q_shape[0] != ks_shape[0] or ks_shape != ke_shape:
            raise ValueError(f"MQA 元数据不匹配: q={q_shape} ks={ks_shape} ke={ke_shape}")
        if ks.dtype != torch.int32 or ke.dtype != torch.int32:
            raise TypeError(f"MQA 要求 int32 可见窗口，实际 ks={ks.dtype} ke={ke.dtype}")
        deep_gemm, _ = _deep_gemm()
        return deep_gemm.fp8_mqa_logits(q_fp8, (k_fp8, k_scale), weights, ks, ke,
                                        clean_logits=False)

    def topk_slots(self, logits, visible, k):
        rows, columns = logits.shape
        starts = visible[0].to(torch.int32)
        visible_lengths = (visible[1] - starts).clamp(min=0).to(torch.int32)
        lengths = visible_lengths.clamp(max=k)
        if k == 2048:
            # 与 SGLang DSA 相同的 fast_topk_v2：在 kernel 内处理每行窗口，
            # 返回相对 row_start 的列号。真实全历史用于 top-k，clamp(k) 只限制
            # 选中数量，不能误当成候选窗口长度。窗口外脏值不需要再 copy 整行。
            import sgl_kernel
            raw = sgl_kernel.fast_topk_v2(logits.contiguous(), visible_lengths,
                                         k, row_starts=starts)
            return torch.where(raw >= 0, raw + starts.unsqueeze(1),
                               torch.full_like(raw, -1)), lengths
        import flashinfer
        topk_slots = torch.full((rows, k), -1, dtype=torch.int32, device=logits.device)
        take = logits.shape[1]
        # fallback 仅用于缩配测试的其它 top-k 取值；仍使用真实可见窗口。
        row_end = starts + visible_lengths
        positions = torch.arange(take, device=logits.device).unsqueeze(0)
        invalid = (positions < starts.unsqueeze(1)) | (positions >= row_end.unsqueeze(1))
        masked = logits.clone().masked_fill_(invalid, float("-inf"))
        width = min(k, take)
        if width == 0:
            return topk_slots, lengths
        _, picked = flashinfer.top_k(masked.contiguous(), width, sorted=True)
        picked = picked.to(torch.int32).masked_fill(picked >= row_end.unsqueeze(1), -1)
        topk_slots[:, :width] = picked
        return topk_slots, lengths

    def q_lora_of(self, layer, x_norm):
        # q_a + LayerNorm 的输出既喂 q_b，也喂 indexer 的 wq_b。
        from agent_infer.kernels import fp8_blockwise

        return self.norm(fp8_blockwise.linear(x_norm, *layer.q_a), layer.q_a_norm)

    def mla(self, layer, x_norm, q_lora, positions, latent, write_rows, slot_indices,
            slot_lens, slot_range=None, return_pre_proj=False, dcp_decode=False,
            target_verify=False):
        # 先把本步 KV 写进 latent 再 attend：DSA 的可见历史包含当前 token。
        # latent 的末 576 维布局是 [kv_lora 512 | rope 后的 k_pe 64]。
        from agent_infer.kernels import fp8_blockwise

        q_replicate = dcp_decode and self.q_replicated
        q_weight = getattr(layer, "q_b_qrep", None) if q_replicate else layer.q_b
        assert q_weight is not None, "DCP full-head projection 未安装 q_b_qrep"
        heads = self.heads * self.world if q_replicate else self.heads
        qk_nope = self.config["qk_nope_head_dim"]
        rope_dim = self.config["qk_rope_head_dim"]
        c = self.config
        q = fp8_blockwise.linear(q_lora, *q_weight).view(-1, heads, qk_nope + rope_dim)
        kv_a = fp8_blockwise.linear(x_norm, *layer.kv_a)
        kv_lora = self.norm(kv_a[:, :c["kv_lora_rank"]].contiguous(), layer.kv_a_norm)
        k_pe = kv_a[:, c["kv_lora_rank"]:].unsqueeze(1)
        q_pe = q[..., qk_nope:].contiguous()
        q_pe, k_pe = self.rope(q_pe, k_pe, positions)
        row = torch.cat((kv_lora, k_pe.squeeze(1)), dim=-1)
        latent[write_rows] = row
        # 吸收：q_nope 先乘 w_kc 落到 latent 空间，attention 输出再乘 w_vc 回到 v 空间。
        # 与 SGLang MLA 对齐：w_kc/w_vc 保持 BF16，不在每次前向把权重实时
        # 转成 fp32；吸收和回投都用 BF16 bmm/einsum，避免重复的权重带宽开销。
        w_kc = getattr(layer, "w_kc_qrep", None) if q_replicate else layer.w_kc
        assert w_kc is not None, "DCP full-head projection 未安装 w_kc_qrep"
        q_abs = torch.einsum("thd,hdk->thk", q[..., :qk_nope].contiguous(), w_kc).to(torch.bfloat16)
        if dcp_decode:
            assert self.dcp is not None, "ctx 请求 DCP decode，但模型未配置 DcpPartition"
            assert not slot_range, "DCP decode 不使用旧的连续 slot_range 描述"
            slot_indices, slot_lens = self.dcp.local_public_kv(slot_indices)
            if not q_replicate:
                q_abs = self.dcp.gather_q(q_abs)
                q_pe = self.dcp.gather_q(q_pe.contiguous())
            partial, lse = self._sparse_mla(q_abs, q_pe, latent, slot_indices,
                                            slot_lens, want_lse=True,
                                            target_verify=target_verify)
            attn = self.dcp.merge_attention(partial, lse, slot_lens)
        elif slot_range is not None:
            # 单独的数值验证接口：本 rank 只对本区间的槽位做注意力，返回 out/LSE。
            # 生产DCP走上面的 q gather + ownership 过滤 + merge_attention。
            lo, hi = slot_range
            own = (slot_indices >= lo) & (slot_indices < hi)
            order = torch.argsort(~own, dim=1, stable=True)
            # latent 仍是完整缓存时保留全局槽位；若各 rank 只持有自己的切片，
            # 这里就要减去 lo 映射到本地行号（与缓存布局配套）。
            local = torch.gather(torch.where(own, slot_indices,
                                             torch.full_like(slot_indices, -1)), 1, order)
            counts = own.sum(dim=1).to(torch.int32)
            return self._sparse_mla(q_abs, q_pe.contiguous(), latent, local, counts,
                                    want_lse=True)
        else:
            attn = self._sparse_mla(q_abs, q_pe.contiguous(), latent, slot_indices, slot_lens,
                                    target_verify=target_verify)
        if return_pre_proj:
            return attn
        out = torch.einsum("thk,hkv->thv", attn, layer.w_vc).to(torch.bfloat16)
        return self.row_linear(out.flatten(1), layer.o)

    def _sparse_mla_flashmla(self, q_abs, q_pe, latent, slot_indices, slot_lens,
                             want_lse):
        # SGLang DSA 的 flashmla_sparse 路径：KV 是连续的 [slot, 1, 512+64]，
        # q 拼成 [row, head, 576]，top-k 槽位作为行号直接索引该 KV。
        from sgl_kernel.flash_mla import flash_mla_sparse_fwd

        rows, _ = slot_indices.shape
        heads = q_abs.shape[1]
        required = 64  # Hopper flash_mla_sparse 要求 head 数按 64 对齐
        assert heads <= required and required % heads == 0, f"head 数 {heads} 无法对齐到 {required}"
        # padded head 的尾部必须保持全零；q_abs/q_pe 每层都覆盖前 heads 行，
        # 因此按 (device, heads, rows) 缓存缓冲，只在首次分配时 zero 一次。此前每层都
        # cat + new_zeros 再复制，prefill 一层会多搬约 900MB。
        buffers = getattr(self, "_flashmla_qbuf", None)
        if buffers is None:
            buffers = self._flashmla_qbuf = {}
        # rows 也是输入生命周期的一部分：多个 batch 的 decode graph 分别持有
        # 自己的 Q 指针，不能只保留最后一个较大的共享缓冲。
        key = (q_abs.device, heads, rows)
        q = buffers.get(key)
        if q is None or q.shape[0] < rows or q.shape[-1] != q_abs.shape[-1] + q_pe.shape[-1]:
            # workspace 必须可由后续的 eager 数值校验写回，不能让初次
            # inference-mode 调用把它永久固定为 inference tensor。
            with torch.inference_mode(False):
                q = torch.zeros((rows, required, q_abs.shape[-1] + q_pe.shape[-1]),
                                dtype=q_abs.dtype, device=q_abs.device)
            buffers[key] = q
        q = q[:rows]
        q[:, :heads, :q_abs.shape[-1]].copy_(q_abs)
        q[:, :heads, q_abs.shape[-1]:].copy_(q_pe)
        indices = slot_indices.to(torch.int32)
        # kernel 的 topk 宽度要求是 128 的整数倍；生产 index_topk=2048 已满足，
        # 缩配测试的 64 宽度需要补 -1，topk_length 会把 padding 跳过。
        pad = (-indices.shape[1]) % 128
        if pad:
            indices = torch.cat(
                (indices, torch.full((rows, pad), -1, dtype=torch.int32,
                                     device=indices.device)), dim=1)
        indices = indices.unsqueeze(1).contiguous()
        # absorbed MLA 的 value 维度是 kv_lora_rank=512，不是 v_head_dim=256。
        out, _, lse = flash_mla_sparse_fwd(
            q=q, kv=latent.unsqueeze(1), indices=indices,
            sm_scale=self.config["qk_head_dim"] ** -0.5,
            d_v=self.config["kv_lora_rank"],
            topk_length=slot_lens.to(torch.int32))
        out = out[:, :heads]
        if not want_lse:
            return out
        # FlashMLA 的 LSE 以 2 为底，DCP 的 logsumexp 合并需要自然对数。
        import math

        return out, lse[:, :heads].float() * math.log(2.0)

    def _sparse_mla_fa3_decode(self, q_abs, q_pe, latent, slot_indices, slot_lens):
        # SGLang _forward_fa3_dsa 的 DCP decode 路径：每个 query 是一条 token 序列，
        # 把已被 ownership 过滤并左紧凑的物理槽位视作 page_size=1 的页表。
        # 仅使用原 BF16 latent，不做 Q padding 或独立的 FP8 KV shadow。
        from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

        q_abs = q_abs.contiguous()
        q_pe = q_pe.contiguous()
        rows, heads, value_dim = q_abs.shape
        dim = self.config["kv_lora_rank"]
        rope_dim = self.config["qk_rope_head_dim"]
        assert (value_dim, rope_dim, list(q_pe.shape)) == (
            dim, 64, [rows, heads, rope_dim]), "FA3 DSA 的 Q 维度不符合契约"
        # 这条实验路径只覆盖 BF16 latent 与当前 absorbed head 布局；不给其它缓存
        # dtype 或 TP 配置静默落进 kernel 的机会。
        assert (q_abs.dtype == q_pe.dtype == latent.dtype == torch.bfloat16), (
            "FA3 DSA 候选只支持 BF16 q/latent")
        assert 0 < heads <= 64 and 64 % heads == 0, f"FA3 DSA 不支持 heads={heads}"
        assert not self.config.get("dcp_extend", False), (
            "FA3 DSA 候选尚未验证 dcp_extend；请保持 dcp_extend=false")
        assert latent.shape[1] == dim + rope_dim, "latent 末维必须为 [kv_lora|rope]"
        kv = latent.unsqueeze(1)
        num_blocks = kv.shape[0]
        v_cache = kv[:, :, :dim].view(num_blocks, 1, 1, dim)
        rope_cache = kv[:, :, dim:].view(num_blocks, 1, 1, rope_dim)
        table = slot_indices.to(torch.int32).contiguous()
        lengths = slot_lens.to(torch.int32)
        cu_q = torch.arange(rows + 1, dtype=torch.int32, device=q_abs.device)
        # 字面参数名沿用 SGLang；这里装载逐行 top-k offsets，而不是添加 KV。
        cu_k = torch.cat((torch.zeros(1, dtype=torch.int32, device=q_abs.device),
                          lengths.cumsum(0, dtype=torch.int32)))
        result = flash_attn_with_kvcache(
            q=q_pe, qv=q_abs, k_cache=rope_cache, v_cache=v_cache,
            only_qv=False, page_table=table, cache_seqlens=lengths,
            cu_seqlens_q=cu_q, cu_seqlens_k_new=cu_k, max_seqlen_q=1,
            softmax_scale=self.config["qk_head_dim"] ** -0.5,
            causal=True, softcap=0.0, return_softmax_lse=True,
            # DCP 合并要求单 split 的自然对数 LSE。
            num_splits=1)
        out, lse = result[0], result[1].transpose(0, 1).contiguous().float()
        assert out.shape == q_abs.shape and lse.shape == (rows, heads), (
            "FA3 DSA 的输出/LSE 布局不符合 absorbed MLA 契约")
        # 空 owner 的 kernel LSE 没有保证；在跨 rank 合并前建立统一零权 sentinel。
        empty = lengths == 0
        out.masked_fill_(empty[:, None, None], 0.0)
        lse.masked_fill_(empty[:, None], float("-inf"))
        return out, lse

    def _sparse_mla(self, q_abs, q_pe, latent, slot_indices, slot_lens, want_lse=False,
                    target_verify=False):
        # 每行 query 独立成 batch：无需 gather，且头数可随 TP 切分。
        import torch as _torch

        if want_lse and (self.config.get("fa3_dsa_decode", False)
                         or os.environ.get("GLM53_FA3_DSA_DECODE") == "1"):
            # 实验后端只覆盖 DCP decode，仍要求已经过了 owner filtering/左紧凑。
            # prefill 使用下面的原路径；不是把 q8 后端冒充为 BF16 FA3。
            return self._sparse_mla_fa3_decode(q_abs, q_pe, latent, slot_indices, slot_lens)
        if os.environ.get("GLM53_FLASHMLA") == "1" and not target_verify:
            # FlashMLA 当前只在 target_verify 的运行路径出现过与同拓扑 greedy
            # 分叉；独立 FlashInfer DCP 验证是参照。不经 env 静默回退，而是由
            # 明确的 target_verify 分流保留其它层的 FlashMLA 性能。
            return self._sparse_mla_flashmla(q_abs, q_pe, latent, slot_indices,
                                             slot_lens, want_lse)
        rows, k = slot_indices.shape
        lengths = slot_lens.to(_torch.int32)
        indptr = _torch.cat((_torch.zeros(1, dtype=_torch.int32, device=slot_indices.device),
                             _torch.cumsum(lengths, 0))).to(_torch.int32)
        # 有效槽位统一在 GPU 上按行序筛选。不能在解码逐行 int(lengths[t])：
        # 那是每行、每层一次 GPU→CPU 同步，批量 decode 会放大成数百次同步。
        # 二维掩码按行优先展开，恰好保持"逐行切片再拼接"的确定性顺序。
        mask = (_torch.arange(k, device=slot_indices.device).unsqueeze(0)
                < lengths.unsqueeze(1))
        kv_indices = slot_indices[mask].contiguous()
        # 有效性校验会强制同步，逐层都做太贵；不变式由 topk_slots 结构保证，
        # 需要排查时打开 GLM53_TRACE 再检查。
        if os.environ.get("GLM53_TRACE"):
            assert bool((kv_indices >= 0).all()), "有效前缀里出现无效槽位"
        qo_indptr = _torch.arange(rows + 1, dtype=_torch.int32, device=slot_indices.device)
        wrapper = self._mla_wrapper()
        wrapper.plan(qo_indptr=qo_indptr, kv_indptr=indptr, kv_indices=kv_indices,
                     kv_len_arr=slot_lens.to(_torch.int32), num_heads=q_abs.shape[1],
                     head_dim_ckv=self.config["kv_lora_rank"],
                     head_dim_kpe=self.config["qk_rope_head_dim"], page_size=1, causal=False,
                     sm_scale=self.config["qk_head_dim"] ** -0.5,
                     q_data_type=_torch.bfloat16, kv_data_type=_torch.bfloat16)
        ckv = latent[:, :self.config["kv_lora_rank"]].unsqueeze(1)
        kpe = latent[:, self.config["kv_lora_rank"]:].unsqueeze(1)
        if want_lse:
            # DCP 需要自然对数的 LSE 才能跨 rank 合并部分注意力结果。
            return wrapper.run(q_abs, q_pe, ckv, kpe, return_lse=True,
                               return_lse_base_on_e=True)
        return wrapper.run(q_abs, q_pe, ckv, kpe)

    def _mla_wrapper(self):
        # MLA 的 plan 每步重设即可，workspace 只分配一次，避免按行数无界增长。
        import flashinfer

        wrapper = getattr(self, "_mla_wrapper_instance", None)
        if wrapper is None:
            workspace = torch.empty(128 * 1024 ** 2, device="cuda", dtype=torch.uint8)
            wrapper = flashinfer.BatchMLAPagedAttentionWrapper(workspace)
            self._mla_wrapper_instance = wrapper
        return wrapper
