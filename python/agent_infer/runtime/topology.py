from dataclasses import dataclass, field
import os


@dataclass(frozen=True)
class InstanceSpec:
    # 实例的启动描述；devices 是分配给该实例的可见 GPU，不持有运行时资源。
    instance_id: int
    devices: tuple[str, ...]
    config: dict
    command: tuple[str, ...]


@dataclass
class RankContext:
    # rank 身份与通信组由具体后端初始化。
    instance_id: int
    rank: int
    local_rank: int
    world_size: int
    groups: dict = field(default_factory=dict)

    @classmethod
    def from_environment(cls, config):
        # 可选辅助入口，适用于后端使用 torchrun 注入的 rank 环境变量。
        return cls(config.get("instance_id", 0), int(os.environ["RANK"]),
                   int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"]))
