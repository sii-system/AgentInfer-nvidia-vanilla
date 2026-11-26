import argparse
from functools import partial
import hashlib
from importlib import import_module
import json
from pathlib import Path

from agent_infer.utils.weight_cache.weight_cache_rpc import request


DEFAULT_MODEL = "agent_infer.models.vanilla_model:VanillaModel"


def deployment_key(model_type, config, world, start_layer=0, end_layer=None):
    model = model_type.__module__ + ":" + model_type.__qualname__
    settings = dict(config)
    settings["checkpoint_path"] = str(Path(config["checkpoint_path"]).resolve())
    identity = (model, model_type.weight_layout_version, world, settings, start_layer, end_layer)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["serve", "status", "stop"])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--config")
    parser.add_argument("--tp-size", type=int)
    parser.add_argument("--dp-size", type=int)
    parser.add_argument("--model-class", default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.operation != "serve":
        reply = request(args.socket, args.operation)
        if "error" in reply:
            raise SystemExit(reply["error"])
        print(json.dumps(reply, ensure_ascii=False, indent=2), flush=True)
        return

    import torch

    from agent_infer.runtime.config import load
    from agent_infer.utils.weight_cache.device_weight_cache.server import serve

    if not args.config:
        parser.error("serve 需要 --config")
    config = load(args.config)
    dp = config["dp_size"] if args.dp_size is None else args.dp_size
    tp = config["tp_size"] if args.tp_size is None else args.tp_size
    assert dp > 0 and tp > 0 and dp * tp <= torch.cuda.device_count(), "可见 GPU 数量不足或 DP/TP 无效"
    module, name = args.model_class.split(":", 1)
    model_type = getattr(import_module(module), name)
    model_config = config["model_config"]
    # 与默认 DP/TP 部署一致，每组连续设备各持有一份 TP 分片。
    shards = [(device, device % tp) for device in range(dp * tp)]
    serve(args.socket, deployment_key(model_type, model_config, tp), shards,
          partial(model_type.load_weights, model_config, world=tp))


if __name__ == "__main__":
    main()
