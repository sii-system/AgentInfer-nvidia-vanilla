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
            config["model_config"]["eos_token_id"])
        return scheduler


class SeparateGmemPool(GmemPool):
    shared = False

    def allocate(self):
        assert not self.storage
        for group, count in zip(self.groups, self.capacities):
            raw = torch.empty(count * group.block_bytes, device="cuda", dtype=torch.uint8)
            self.storage.append(raw)
            self.bind(group, raw, count, group.block_bytes)
