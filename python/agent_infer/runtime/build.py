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
    pp = config.get("pp_size", 1)
    assert pp in (1, 2), "当前 PP2 实现只支持两段"
    assert len(devices) >= config["dp_size"] * tp * pp, "可见 GPU 数量不足 dp × tp × pp"
    instances = []
    for instance in range(config["dp_size"]):
        base = instance * tp * pp
        if pp == 1:
            local = config | {"instance_id": instance,
                              "distributed_port": config["distributed_port"] + instance}
            command = (sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
                       f"--nproc-per-node={tp}",
                       f"--master-port={local['distributed_port']}",
                       "--module", "agent_infer.runtime.rank_worker")
            instances.append(InstanceSpec(instance, tuple(devices[base:base + tp]),
                                          local, command))
        else:
            split = config["split_layer"]
            layers = config["model_config"]["num_hidden_layers"]
            if config.get("pp_joint", False):
                local = config | {"instance_id": instance, "pp_size": 2,
                                  "pp_joint": True, "split_layer": split,
                                  "distributed_port": config["distributed_port"] + instance}
                command = (sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
                           f"--nproc-per-node={tp * pp}",
                           f"--master-port={local['distributed_port']}",
                           "--module", "agent_infer.runtime.rank_worker")
                instances.append(InstanceSpec(instance, tuple(devices[base:base + tp * pp]),
                                              local, command))
                continue
            for stage in range(2):
                port = config["distributed_port"] + instance * pp + stage
                local = config | {
                    "instance_id": instance, "pp_stage": stage, "pp_size": 2,
                    "distributed_port": port, "pp_port": config["pp_port"],
                    "start_layer": 0 if stage == 0 else split,
                    "end_layer": split if stage == 0 else layers,
                }
                command = (sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
                           f"--nproc-per-node={tp}", f"--master-port={port}",
                           "--module", "agent_infer.runtime.rank_worker")
                instances.append(InstanceSpec(instance, tuple(
                    devices[base + stage * tp:base + stage * tp + tp]), local, command))
    return instances


def build_rank(config, context):
    from agent_infer._runtime import VanillaDPTPInstance, RankChannel
    from agent_infer.runtime.config import endpoints
    from agent_infer.runtime.engine.vanilla_engine import TraceReplayEngine, VanillaEngine
    from agent_infer.runtime.rank_worker import VanillaDPTPRankWorker

    validate_dp_tp(config)
    assert context.world_size == config["tp_size"]
    pp_stage = config.get("pp_stage", 0)
    if config.get("pp_joint", False):
        from agent_infer.runtime.engine.glm53_engine import Glm53Engine
        from agent_infer.runtime.pp_joint import PPJointWorker

        # controller 只接收路由命令；rank 间广播由 PPJointWorker 完成。
        import torch.distributed as dist
        ep = endpoints(config)
        controller = (VanillaDPTPInstance(ep["instance"], ep["detokenize"], ep["ready"],
                                         context.instance_id, 1)
                      if dist.get_rank() == 0 else None)
        if controller is not None:
            controller.pending_limit(config.get("pending_limit", 2))
        engine = Glm53Engine(config, context.rank, context.world_size, context.groups["tp"])
        scheduler = engine.cache_pool.scheduler(config) if controller is not None else None
        return PPJointWorker(context, scheduler, engine), controller
    replay = "trace_replay" in config
    if pp_stage == 1:
        from agent_infer.runtime.engine.glm53_engine import Glm53Engine
        from agent_infer.runtime.pp_bridge import PPStage1Worker

        engine = Glm53Engine(config, context.rank, context.world_size, context.groups["tp"])
        return PPStage1Worker(config, engine), None
    ep = endpoints(config)
    controller = (VanillaDPTPInstance(ep["instance"], ep["detokenize"], ep["ready"],
                                     context.instance_id, context.world_size)
                  if context.rank == 0 else RankChannel(ep["instance"], context.rank))
    if context.rank == 0:
        controller.pending_limit(config.get("pending_limit", 2))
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
    if pp_stage == 0 and config.get("pp_size", 1) > 1:
        from agent_infer.runtime.pp_bridge import PPStage0Worker

        return PPStage0Worker(config, context, scheduler, engine, controller), controller
    return VanillaDPTPRankWorker(context, scheduler, engine, accept), controller
