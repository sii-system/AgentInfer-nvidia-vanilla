from abc import ABC, abstractmethod

import torch


class GmemPool(ABC):
    def __init__(self, groups, capacities):
        self.groups, self.capacities = tuple(groups), tuple(capacities)
        assert [group.id for group in groups] == list(range(len(groups)))
        assert len({group.name for group in groups}) == len(groups)
        assert all(capacity > 0 for capacity in capacities)
        self.storage, self.views = [], {}

    @abstractmethod
    def allocate(self):
        pass

    def bind(self, group, raw, count, block_bytes):
        # 每层只覆盖本组有效区域，block 间距保留其他层及 padding 的空间。
        for tensor, offset in group.placements:
            view = raw.as_strided((count, tensor.nbytes), (block_bytes, 1), offset)
            self.views[group.id, tensor.name] = view.view(tensor.dtype).view(count, *tensor.shape)

    def view(self, group_id, name):
        return self.views[group_id, name]

    def scheduler(self, config):
        from agent_infer._scheduler import ContinuousBatchScheduler

        scheduler = ContinuousBatchScheduler([group.cpu_policy() for group in self.groups],
            list(self.capacities), self.shared, config["max_requests"], config["max_batch_size"],
            config["max_batch_tokens"], config["model_config"]["max_position_embeddings"],
            config["model_config"]["eos_token_id"], config.get("isolate_decode", False),
            config.get("speculative_width", 1))
        return scheduler


class SeparateGmemPool(GmemPool):
    shared = False

    def allocate(self):
        assert not self.storage
        for group, count in zip(self.groups, self.capacities):
            raw = torch.empty(count * group.block_bytes, device="cuda", dtype=torch.uint8)
            self.storage.append(raw)
            self.bind(group, raw, count, group.block_bytes)


class TokenMajorGmemPool(GmemPool):
    # 每个张量独占一段连续存储、按 token 行优先排列，使单张量跨块也连续。
    # DSA 的稀疏注意力需要按槽位直接取 latent 行，交错 block 布局无法满足。
    shared = False

    def allocate(self):
        assert not self.storage
        for group, count in zip(self.groups, self.capacities):
            rows = count * group.block_tokens
            for tensor in group.tensors:
                # 行数与行字节必须同源，否则 arena 大小与视图会静默错位。
                assert tensor.shape[0] == group.block_tokens, (
                    f"{tensor.name} 的首维 {tensor.shape[0]} 必须等于 block_tokens {group.block_tokens}")
                # 上面的首维校验已经保证视图与 arena 同源（row_bytes 由
                # prod(shape[1:]) 推出，视图 numel 必等于 arena numel），
                # 这一层不再重复断言。
                row_bytes = tensor.nbytes // tensor.shape[0]
                # 用 zeros 而非 empty：未写入的槽位若被读到会变成 NaN 等垃圾值，
                # 表现为间歇性的数值异常。零页映射不产生实际写入开销。
                raw = torch.zeros(rows * row_bytes, device="cuda", dtype=torch.uint8)
                self.storage.append(raw)
                self.views[group.id, tensor.name] = raw.view(tensor.dtype).view(
                    rows, *tensor.shape[1:])
