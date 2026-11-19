import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from agent_infer.utils.weight_cache.host_weight_cache import CheckpointLoader
from agent_infer.utils.weight_cache.weight_cache_rpc import request


PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "tmp/host-weight-cache/smoke"


def fixture():
    public = Path(os.environ["TEST_CHECKPOINT"])
    # 使用公共真实权重的小切片，按官方 safetensors 格式落盘；全部路径走真实 CUDA IPC。
    index = json.loads((public / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for filename in sorted(set(index.values())):
        with safe_open(public / filename, framework="pt", device="cpu") as source:
            for name in source.keys():
                view = source.get_slice(name)
                kind, shape = view.get_dtype(), view.get_shape()
                if kind in ("BF16", "F8_E4M3") and kind not in tensors and len(shape) == 2 and min(shape) >= 96:
                    tensors[kind] = view[:64, :96].contiguous()
        if len(tensors) == 2:
            break
    assert len(tensors) == 2
    OUT.mkdir(parents=True, exist_ok=True)
    save_file(tensors, OUT / "model.safetensors")


def verify_upload_paths(weights_loader, source):
    weights_loader.validate({name: tensor.shape for name, tensor in source.items()},
                            {"BF16": "BF16", "F8_E4M3": "F8_E4M3"})
    for name, tensor in source.items():
        for axis, start, size in ((None, 0, None), (0, 1, 3), (1, 2, 5)):
            expected = tensor if axis is None else tensor.narrow(axis, start, size)
            actual = weights_loader.cuda(name, axis, start, size)
            assert torch.equal(actual.view(torch.uint8).cpu(), expected.contiguous().view(torch.uint8))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        backing = torch.full((2, 6, 104), -1, device="cuda", dtype=torch.bfloat16)
        target = backing[1, :, 3:99]
        weights_loader.copy(target, "BF16", 0, 1, 6)
        assert torch.equal(target.float().cpu(), source["BF16"][1:7].float())
        assert backing[1, :, :3].eq(-1).all().item() and backing[1, :, 99:].eq(-1).all().item()
        # 返回后立即打包消费，覆盖加载器 QKV concat 的真实依赖。
        packed = torch.cat([weights_loader.cuda("BF16", 0, i, 1) for i in range(3)])
        assert torch.equal(packed.cpu(), source["BF16"][:3])
        values = []
        for i in range(1000):
            tensor = weights_loader.cuda("BF16", 0, i % 4, 1)
            values.append(tensor.float().mul(1.5).add(0.25))
            del tensor
        actual = torch.cat(values).cpu()
        expected = source["BF16"][:4].float().repeat(250, 1).mul(1.5).add(0.25)
        assert torch.equal(actual, expected)


def worker(label):
    torch.cuda.set_device(0)
    source = load_file(OUT / "model.safetensors")
    with CheckpointLoader(OUT) as weights_loader:
        if label != "reconnect":
            # 两个客户端都打开会话后再开始上传，短用例也能覆盖并发连接。
            deadline = time.monotonic() + 60
            while True:
                status = request(os.environ["HOST_WEIGHT_CACHE_SOCKET"], "status")
                if status["active"] + status["completed"] >= 2:
                    break
                assert time.monotonic() < deadline
                time.sleep(0.05)
        if label == "client0":
            verify_upload_paths(weights_loader, source)
        actual = weights_loader.cuda("BF16", 0, 1, 3)
    # 会话结束后直接使用导入的 GPU Tensor。
    assert torch.equal(actual.float().add(1).cpu(), source["BF16"][1:4].float().add(1))
    result = {"passed": True, "pid": os.getpid(), "version": weights_loader.manifest["version"],
              "server_pid": weights_loader.server["pid"], "device_uuid": str(torch.cuda.get_device_properties(0).uuid),
              "stats": weights_loader.stats}
    (OUT / f"{label}.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    fixture()
    address = PROJECT / "tmp/wc-smoke.sock"
    environment = os.environ | {"PYTHONPATH": str(PROJECT / "python"), "HOST_WEIGHT_CACHE_SOCKET": str(address),
                               "CUDA_VISIBLE_DEVICES": "0,1", "TMPDIR": str(PROJECT / "tmp")}
    with (OUT / "daemon.log").open("w") as log:
        daemon = subprocess.Popen([sys.executable, "-m", "agent_infer.utils.weight_cache.host_weight_cache",
            "serve", "--socket", str(address),
            "--checkpoint", str(OUT)], env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while not address.exists():
                assert daemon.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.2)
            before = request(address, "status")
            clients = [subprocess.Popen([sys.executable, __file__, "--worker", label],
                env=environment | {"CUDA_VISIBLE_DEVICES": device})
                for label, device in (("client0", "1"), ("client1", "0"))]
            for client in clients:
                assert client.wait(timeout=120) == 0
            subprocess.run([sys.executable, __file__, "--worker", "reconnect"],
                env=environment | {"CUDA_VISIBLE_DEVICES": "1"}, check=True, timeout=120)
            after = request(address, "status")
            assert after["active"] == 0 and after["completed"] == 3
            assert before["pid"] == after["pid"] and before["version"] == after["version"]
            results = [json.loads((OUT / f"{name}.json").read_text()) for name in ("client0", "client1", "reconnect")]
            assert all(result["passed"] and result["version"] == before["version"] for result in results)
            assert after["copies"] == sum(result["stats"]["copies"] for result in results)
            assert after["bytes"] == sum(result["stats"]["bytes"] for result in results)
            (OUT / "results.json").write_text(json.dumps({"passed": True, "before": before,
                "after": after, "clients": results}, indent=2))
            print("IPC smoke passed", after, flush=True)
        finally:
            if daemon.poll() is None:
                request(address, "stop")
                assert daemon.wait(timeout=120) == 0


if __name__ == "__main__":
    main()
