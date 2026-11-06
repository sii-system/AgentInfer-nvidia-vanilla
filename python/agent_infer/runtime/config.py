from pathlib import Path
import json

import yaml


def load(path):
    config = yaml.safe_load(Path(path).read_text())
    config.setdefault("dp_size", 1)
    config.setdefault("tp_size", 1)
    config.setdefault("cache_pool", "general")
    config["model_config"] = yaml.safe_load(Path(config["model"]).read_text())
    model = config["model_config"]
    if "checkpoint_path" in model or "config_path" in model:
        # checkpoint 提供结构默认值，模型 YAML 中显式给出的字段优先。
        source = Path(model["config_path"]) if "config_path" in model else Path(model["checkpoint_path"]) / "config.json"
        checkpoint = json.loads(source.read_text())
        config["model_config"] = checkpoint | checkpoint.get("text_config", {}) | model
    return config


def endpoints(config):
    # 前端 IPC 由实例共享，实例控制端点按 instance_id 隔离。
    root = Path(config["ipc_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    instance = root / f"i{config.get('instance_id', 0)}"
    instance.mkdir(exist_ok=True)
    return {name: f"ipc://{root / name}" for name in
            ("tokenize", "router", "detokenize", "output", "ready")} | {"instance": f"ipc://{instance / 'control'}"}
