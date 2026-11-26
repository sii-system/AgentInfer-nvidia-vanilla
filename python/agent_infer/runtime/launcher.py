import os
from pathlib import Path
import signal
import subprocess
import sysconfig
import time

import zmq
import yaml

from agent_infer.runtime.config import endpoints
from agent_infer.runtime.build import build_instances


class Launcher:
    # API 持有 Launcher，统一启动共享 CPU workers 和各实例的 rank 进程。
    def __init__(self, config, config_path, endpoints):
        self.config, self.config_path, self.endpoints = config, config_path, endpoints
        self.processes, self.logs = [], []

    def spawn(self, command, name, env=None):
        path = Path("tmp/logs")
        path.mkdir(parents=True, exist_ok=True)
        log = (path / f"{name}.log").open("w")
        self.logs.append(log)
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        self.processes.append((name, process))

    def check(self):
        for name, process in self.processes:
            if process.poll() is not None:
                raise RuntimeError(f"{name} 进程退出，code={process.returncode}，查看 tmp/logs/{name}.log")

    def start(self, ready):
        c, ep = self.config, self.endpoints
        binaries = Path(sysconfig.get_path("platlib")) / "agent_infer/bin"
        count = c["dp_size"] * c["tp_size"] * c.get("pp_size", 1)
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(count)))).split(",")
        devices = tuple(device for device in devices if device)
        instances = []
        for spec in build_instances(c, devices):
            instance = spec.instance_id
            config = {key: value for key, value in spec.config.items() if key != "model_config"}
            config["instance_id"] = instance
            stage = spec.config.get("pp_stage", 0)
            path = Path("tmp").resolve() / f"runtime-{c['port']}-i{instance}-p{stage}.yaml"
            path.write_text(yaml.safe_dump(config))
            instances.append((spec, path, endpoints(config)))
        router_instances = [item for item in instances if item[0].config.get("pp_stage", 0) == 0]
        self.spawn([str(binaries / "infer_router"), ep["router"], ep["detokenize"],
                    str(c["max_requests"]),
                    *[item[2]["instance"] for item in router_instances]], "router")
        for i in range(c["tokenizer_workers"]):
            self.spawn([str(binaries / "infer_tokenizer"), c["tokenizer"], ep["tokenize"], ep["router"]],
                       f"tokenizer-{i}")
        self.spawn([str(binaries / "infer_detokenizer"), c["tokenizer"], ep["detokenize"],
                    ep["output"], ep["router"]], "detokenizer")
        for spec, path, _ in instances:
            # 后端给出完整启动命令；--config 传入每实例配置，设备按实例隔离。
            instance = spec.instance_id
            stage = spec.config.get("pp_stage", 0)
            env = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(spec.devices)}
            self.spawn([*spec.command, "--config", str(path)],
                       f"ranks-{instance}-p{stage}", env)
        deadline = time.monotonic() + c["startup_timeout_s"]
        initialized = set()
        expected = {spec.instance_id for spec, _, _ in router_instances}
        # 每个 Executor 汇总所属 ranks 就绪后才上报；所有实例就绪后开放 API。
        while initialized != expected:
            self.check()
            if time.monotonic() > deadline:
                raise TimeoutError(f"Engine 初始化超过 {c['startup_timeout_s']} 秒")
            if ready.poll(100):
                instance = int(ready.recv())
                assert instance in expected and instance not in initialized
                initialized.add(instance)

    def stop(self):
        for _, process in reversed(self.processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for _, process in self.processes:
            process.wait(timeout=30)
        for log in self.logs:
            log.close()
