import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import yaml

from agent_infer.utils.weight_cache.weight_cache_rpc import request


PROJECT = Path(__file__).resolve().parents[2]


def worker(config_path, work, phase):
    import torch
    import torch.distributed as dist

    from agent_infer.runtime.config import load
    from agent_infer.runtime.engine.vanilla_engine import VanillaEngine
    from vanilla_check import trajectory

    torch.set_num_threads(2)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    config = load(config_path)
    group = dist.group.WORLD
    torch.zeros(1, device="cuda").add_(1)
    dist.barrier()
    torch.cuda.synchronize()

    def mark_running():
        (work / f"{phase}-{rank}.pid").write_text(str(os.getpid()))

    class StartupCrashEngine(VanillaEngine):
        def bind_cache(self):
            assert self.weight_lease is not None
            mark_running()
            signal.pause()

    engine_class = StartupCrashEngine if phase == "startup-crash" else VanillaEngine
    begin = time.perf_counter()
    engine = engine_class(config, rank, world, group)
    stats = {"engine_seconds": time.perf_counter() - begin}
    try:
        tokens, logits = trajectory(engine, 0)
        assert engine.decode_graphs[1].replays > 0
        if engine.weight_lease:
            lease = engine.weight_lease
            stats.update(lease.stats)
            assert all(tensor.untyped_storage().data_ptr() == lease.mapping
                       for tensor in lease.weights.values())
        model = engine.model
        assert model.embedding is model.lm_head
        if phase in ("baseline", "reload"):
            tensors = [model.embedding, model.final_norm]
            tensors += [tensor for layer in model.layers for tensor in vars(layer).values()]
            fingerprint = hashlib.sha256()
            for tensor in tensors:
                fingerprint.update(tensor.detach().cpu().view(torch.uint8).numpy())
            stats["sha256"] = fingerprint.hexdigest()
            del tensors, tensor
        del model
        torch.save({"tokens": tokens, "logits": logits, "stats": stats}, work / f"{phase}-{rank}.pt")
        if phase == "running-crash":
            mark_running()
            while True:
                trajectory(engine, 2)
    finally:
        engine.close()
        dist.destroy_process_group()


def used_mib():
    # 容器内 PID 与 NVML 返回的宿主 PID 可能不同，按物理 GPU UUID 对比显存。
    query = ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"]
    rows = csv.reader(subprocess.check_output(query, text=True).splitlines(), skipinitialspace=True)
    return {uuid.removeprefix("GPU-"): int(mib) for uuid, mib in rows}


def wait_for(process, ready, timeout=240):
    deadline = time.monotonic() + timeout
    while not ready():
        assert process.poll() is None, f"子进程退出: {process.args}"
        assert time.monotonic() < deadline, f"子进程超时: {process.args}"
        time.sleep(0.05)


def run(checkpoint, world, work):
    import torch

    from agent_infer.models.vanilla_model import VanillaModel
    from agent_infer.runtime.config import load
    from agent_infer.runtime.weight_cache import deployment_key

    model = yaml.safe_load((PROJECT / "configs/model.yaml").read_text())
    model.update(checkpoint_path=str(checkpoint), name="Qwen3-0.6B")
    model_path = work / "model.yaml"
    model_path.write_text(yaml.safe_dump(model))
    config = yaml.safe_load((PROJECT / "configs/runtime.yaml").read_text())
    config.update(model=str(model_path), tp_size=world, num_pages=16, max_requests=2,
                  max_batch_size=1, max_batch_tokens=16)
    config_path = work / "runtime.yaml"
    config_path.write_text(yaml.safe_dump(config))
    address = work / "device.sock"
    env = os.environ | {
        "TMPDIR": str(work),
        "PYTHONPATH": os.pathsep.join((str(PROJECT / "python"), str(PROJECT / "tests/correctness"))),
    }
    env.pop("DEVICE_WEIGHT_CACHE_SOCKET", None)
    client_env = env | {"DEVICE_WEIGHT_CACHE_SOCKET": str(address)}

    def run_ranks(phase, environment, verify=None):
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc-per-node", str(world), __file__, str(config_path), "--phase", phase]
        crash = phase.endswith("-crash")
        with (work / f"{phase}.log").open("w") as log, subprocess.Popen(
                command, env=environment, stdout=log, stderr=subprocess.STDOUT) as launcher:
            try:
                if crash:
                    files = [work / f"{phase}-{rank}.pid" for rank in range(world)]
                    wait_for(launcher, lambda: all(path.exists() and path.stat().st_size for path in files))
                    assert request(address, "status")["active"] == world
                    assert "error" in request(address, "stop")
                else:
                    assert launcher.wait(timeout=240) == 0, work / f"{phase}.log"
                results = verify(phase) if verify else None
                if crash:
                    os.kill(int(files[0].read_text()), signal.SIGKILL)
                    assert launcher.wait(timeout=60) != 0
                return results
            finally:
                if launcher.poll() is None:
                    launcher.terminate()
                    launcher.wait(timeout=60)

    run_ranks("baseline", env)
    baseline = [torch.load(work / f"baseline-{rank}.pt", weights_only=True) for rank in range(world)]
    before = used_mib()
    command = [sys.executable, "-m", "agent_infer.runtime.weight_cache", "serve",
               "--socket", str(address), "--config", str(config_path)]
    with (work / "device.log").open("w") as log, subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT) as device_daemon:
        try:
            wait_for(device_daemon, address.exists)
            initial = request(address, "status")
            assert initial["active"] == initial["hits"] == 0
            assert len(initial["shards"]) == world
            key = deployment_key(VanillaModel, load(config_path)["model_config"], world)
            shards = initial["shards"]

            def resident_mib():
                current = used_mib()
                deltas = {uuid: current[uuid] - before[uuid] for uuid in shards}
                for uuid, shard in shards.items():
                    assert (deltas[uuid] + 1) * 1024 ** 2 >= shard["bytes"], (uuid, deltas[uuid], shard)
                return deltas

            for uuid, shard in shards.items():
                assert "模型配置" in request(address, "attach", deployment="different",
                                              rank=shard["rank"], uuid=uuid)["error"]
                assert "TP 分片" in request(address, "attach", deployment=key,
                                             rank=world, uuid=uuid)["error"]
            assert "GPU UUID" in request(address, "attach", deployment=key, rank=0, uuid="missing")["error"]

            def verify_ranks(phase):
                attempts = []
                for rank, expected in enumerate(baseline):
                    actual = torch.load(work / f"{phase}-{rank}.pt", weights_only=True)
                    assert actual["stats"]["cache_id"] == initial["cache_id"]
                    if phase == "reload":
                        assert actual["stats"]["sha256"] == expected["stats"]["sha256"]
                    assert actual["tokens"] == expected["tokens"]
                    torch.testing.assert_close(actual["logits"], expected["logits"], atol=0, rtol=0)
                    stats = actual["stats"] | {"baseline_engine_seconds": expected["stats"]["engine_seconds"]}
                    attempts.append(stats)
                return attempts

            report = {"tp_size": world, "preload_seconds": initial["preload_seconds"],
                      "resident_mib": resident_mib(), "phases": {}}
            hits = 0
            for phase in ("first", "startup-crash", "running-crash", "reload"):
                results = run_ranks(phase, client_env, verify=None if phase == "startup-crash" else verify_ranks)
                hits += world
                status = request(address, "status")
                assert status["pid"] == initial["pid"] and status["cache_id"] == initial["cache_id"]
                assert status["active"] == 0 and status["hits"] == hits and status["shards"] == initial["shards"]
                resident_mib()
                if results is not None:
                    report["phases"][phase] = results
            assert request(address, "stop") == {"stopped": True}
            assert device_daemon.wait(timeout=60) == 0
            after = used_mib()
            for uuid in shards:
                assert abs(after[uuid] - before[uuid]) <= 64, (uuid, before[uuid], after[uuid])
            (work / "results.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
        finally:
            if device_daemon.poll() is None:
                device_daemon.terminate()
                device_daemon.wait(timeout=60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_or_config", type=Path)
    parser.add_argument("--tp-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--phase")
    args = parser.parse_args()
    if args.phase:
        worker(args.checkpoint_or_config, args.checkpoint_or_config.parent, args.phase)
        return
    checkpoint = args.checkpoint_or_config.resolve()
    assert (checkpoint / "config.json").is_file()
    work = Path(tempfile.mkdtemp(prefix=f"dwc-tp{args.tp_size}-", dir=PROJECT / "tmp"))
    print(work, flush=True)
    run(checkpoint, args.tp_size, work)


if __name__ == "__main__":
    main()
