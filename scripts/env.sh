#!/usr/bin/env bash
# Keep all caches, models, browsers, and temporary files inside the project directory.
EVOCA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EVOCA_ROOT

mkdir -p \
  "$EVOCA_ROOT/.cache/hf" \
  "$EVOCA_ROOT/.cache/uv" \
  "$EVOCA_ROOT/.cache/ms-playwright" \
  "$EVOCA_ROOT/.cache/triton" \
  "$EVOCA_ROOT/.cache/inductor" \
  "$EVOCA_ROOT/.cache/vllm" \
  "$EVOCA_ROOT/.cache/pip" \
  "$EVOCA_ROOT/.tmp" \
  "$EVOCA_ROOT/runs/teacher_ws" \
  "$EVOCA_ROOT/runs/sandbox" \
  "$EVOCA_ROOT/runs/serve" \
  "$EVOCA_ROOT/runs/evals" \
  "$EVOCA_ROOT/models"

export HF_HOME="$EVOCA_ROOT/.cache/hf"
export UV_CACHE_DIR="$EVOCA_ROOT/.cache/uv"
export XDG_CACHE_HOME="$EVOCA_ROOT/.cache"
export PLAYWRIGHT_BROWSERS_PATH="$EVOCA_ROOT/.cache/ms-playwright"
export TRITON_CACHE_DIR="$EVOCA_ROOT/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$EVOCA_ROOT/.cache/inductor"
export VLLM_CACHE_ROOT="$EVOCA_ROOT/.cache/vllm"
export FLASHINFER_WORKSPACE_BASE="$EVOCA_ROOT"
export TMPDIR="$EVOCA_ROOT/.tmp"
export PIP_CACHE_DIR="$EVOCA_ROOT/.cache/pip"

set -a
if [ -f "$EVOCA_ROOT/.env" ]; then
  # shellcheck disable=SC1091
  . "$EVOCA_ROOT/.env"
fi
set +a
