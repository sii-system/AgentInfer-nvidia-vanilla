set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/python -m agent_infer.bench.benchmark "$@"
