import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {"tmp", "build", ".venv", ".git", "__pycache__", ".pytest_cache", "third_party", "assets", ".DS_Store"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--remote", required=True)
    args = parser.parse_args()
    remote = Path(args.remote)
    if not remote.is_absolute() or remote.name != ROOT.name:
        raise ValueError("远端须为独立绝对路径，目录名与本地工程一致")
    scratch = ROOT / "tmp"
    scratch.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(scratch)
    archive = scratch / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(ROOT.rglob("*")):
            parts = path.relative_to(ROOT).parts
            if path.is_file() and (not any(part in EXCLUDE for part in parts)
                                   or path == ROOT / "third_party/README.md"):
                tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    if archive.stat().st_size > 64 * 1024 * 1024:
        raise RuntimeError("源码归档超过 64 MiB，需先确认传输大小")
    # 上传完整源码归档；全部写入仅限显式指定的新工程目录。
    ssh = ["ssh", "-CAXY", "-p", str(args.port), args.host]
    target = shlex.quote(str(remote))
    subprocess.run([*ssh, f"mkdir -p {target}/tmp"], check=True)
    with archive.open("rb") as source:
        subprocess.run([*ssh, f"cat > {target}/tmp/source.tar.gz"], stdin=source, check=True)
    subprocess.run([*ssh, f"cd {target} && tar -xzf tmp/source.tar.gz"], check=True)
    print(f"已同步完整源码：{archive.stat().st_size} bytes → {remote}")


if __name__ == "__main__":
    main()
