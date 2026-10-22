#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

UV_CACHE_DIR="$project_dir/.uv-cache" uv venv --python 3.12 .venv
UV_CACHE_DIR="$project_dir/.uv-cache" uv pip install --python .venv/bin/python torch torchvision torchaudio
UV_CACHE_DIR="$project_dir/.uv-cache" uv pip install --python .venv/bin/python -r requirements/core.txt

.venv/bin/python scripts/check_environment.py

if [[ ! -d competition-kit/.git ]]; then
  git clone --depth 1 https://github.com/neural-interfaces26/2026-competition.git competition-kit
fi

echo "Local setup complete. Activate it with: source .venv/bin/activate"
