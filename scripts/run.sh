set -eu
cd "$(dirname "$0")/.."
mkdir -p tmp
export TMPDIR="$PWD/tmp"
export XDG_CACHE_HOME="$TMPDIR/cache"
export TRITON_CACHE_DIR="$TMPDIR/triton"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torchinductor"
export FLASHINFER_WORKSPACE_BASE="$TMPDIR/flashinfer"
exec .venv/bin/python -m agent_infer.api.server "$@"
