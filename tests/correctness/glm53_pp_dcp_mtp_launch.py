import argparse
import os
import pathlib
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]


def spawn(role, gpids, port, config, args, logdir):
    log = open(logdir / f"{role}.log", "w")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
        "--nproc-per-node=4", f"--master-port={port}",
        str(ROOT / "tests/correctness/glm53_pp_dcp_mtp_check.py"),
        "--role", role, "--port", str(args.port), "--config", config,
        "--mode", args.mode, "--tokens", str(args.tokens), "--split", str(args.split),
    ]
    env = os.environ | {"CUDA_VISIBLE_DEVICES": gpids}
    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, env=env)
    return process, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/glm53-runtime.yaml")
    parser.add_argument("--mode", choices=["greedy", "spec"], default="spec")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--split", type=int, default=41)
    parser.add_argument("--port", type=int, default=29771)
    parser.add_argument("--stage0-port", type=int, default=30350)
    parser.add_argument("--stage1-port", type=int, default=30352)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    logdir = ROOT / f"tmp/glm53/pp-dcp-logs-{args.mode}-{args.tokens}"
    logdir.mkdir(parents=True, exist_ok=True)

    stage0, log0 = spawn("stage0", "0,1,2,3", args.stage0_port, args.config,
                         args, logdir)
    time.sleep(5)
    stage1, log1 = spawn("stage1", "4,5,6,7", args.stage1_port, args.config,
                         args, logdir)
    deadline = time.monotonic() + args.timeout
    try:
        while True:
            if stage0.poll() is not None or stage1.poll() is not None:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"PP 两段运行超过 {args.timeout}s，见 {logdir}")
            time.sleep(2)
    finally:
        for process in (stage0, stage1):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        log0.close()
        log1.close()
    code0 = stage0.wait()
    code1 = stage1.wait()
    print(f"stage0 exit={code0}, stage1 exit={code1}, logs={logdir}")
    if code0 or code1:
        print((logdir / "stage1.log").read_text()[-4000:])
        raise SystemExit(1)
    print((logdir / "stage1.log").read_text()[-2500:])


if __name__ == "__main__":
    main()
