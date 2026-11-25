from functools import partial
import sys

from agent_infer.runtime.topology import InstanceSpec


def validate_dp_tp(config):
    world, model = config["tp_size"], config["model_config"]
    assert config["dp_size"] > 0 and world > 0
    assert model["num_attention_heads"] % world == 0
    kv = model["num_key_value_heads"]
    assert kv % world == 0 or world % kv == 0
    assert model["intermediate_size"] % world == 0
    assert model["vocab_size"] % world == 0


def build_instances(config, devices):
    validate_dp_tp(config)
    tp = config["tp_size"]
    assert len(devices) >= config["dp_size"] * tp, "可见 GPU 数量不足 dp_size × tp_size"
    instances = []
    for instance in range(config["dp_size"]):
        port = config["distributed_port"] + instance
        local = config | {"instance_id": instance, "distributed_port": port}
        command = (sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
                   f"--nproc-per-node={tp}", f"--master-port={port}",
                   "--module", "agent_infer.runtime.rank_worker")
        instances.append(InstanceSpec(instance, tuple(devices[instance * tp:(instance + 1) * tp]), local, command))
    return instances


def build_rank(config, context):
    from agent_infer._runtime import VanillaDPTPInstance, RankChannel
    from agent_infer.runtime.config import endpoints
    from agent_infer.runtime.engine.vanilla_engine import TraceReplayEngine, VanillaEngine
    from agent_infer.runtime.rank_worker import VanillaDPTPRankWorker

    validate_dp_tp(config)
    assert context.world_size == config["tp_size"]
    ep = endpoints(config)
    controller = (VanillaDPTPInstance(ep["instance"], ep["detokenize"], ep["ready"],
                                     context.instance_id, context.world_size)
                  if context.rank == 0 else RankChannel(ep["instance"], context.rank))
    if context.rank == 0:
        controller.pending_limit(config.get("pending_limit", 2))
    replay = "trace_replay" in config
    if config["model_config"].get("model_type") == "glm53":
        from agent_infer.runtime.engine.glm53_engine import Glm53Engine

        # GLM-5.3 的稀疏注意力与缓存布局和 vanilla 不同，没有轨迹重放的接入点。
        assert not replay, "glm53 不支持 trace_replay"
        engine_type = Glm53Engine
    else:
        engine_type = TraceReplayEngine if replay else VanillaEngine
    engine = engine_type(config, context.rank, context.world_size, context.groups["tp"])
    scheduler = engine.cache_pool.scheduler(config)
    accept = partial(engine.replay.accept, scheduler) if replay and context.rank == 0 else None
    return VanillaDPTPRankWorker(context, scheduler, engine, accept), controller
