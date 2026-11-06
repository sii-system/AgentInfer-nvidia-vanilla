set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/python benchmarks/benchmark.py "$@"
