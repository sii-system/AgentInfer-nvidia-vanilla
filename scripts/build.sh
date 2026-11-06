set -eu
cd "$(dirname "$0")/.."
mkdir -p tmp
export TMPDIR="$PWD/tmp"
export UV_CACHE_DIR="$TMPDIR/uv-cache"
if [ ! -d .venv ]; then
  uv venv --system-site-packages --python "$(command -v python)" .venv
fi
wheel_args=()
if [ -n "${WHEELHOUSE:-}" ]; then
  wheel_args=(--no-index --find-links "$WHEELHOUSE")
fi
uv pip install --python .venv/bin/python --only-binary=:all: "${wheel_args[@]}" nanobind scikit-build-core pytest fastapi uvicorn pydantic pyzmq msgpack PyYAML numpy tokenizers 'transformers>=5,<6' httpx httpx-sse
uv pip install --python .venv/bin/python --no-deps --no-build-isolation "${wheel_args[@]}" -e .
