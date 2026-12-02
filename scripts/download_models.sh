#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

cd "$EVOCA_ROOT"
uv run python -c "
from evoca.local.models import download_model
for m in ['Qwen3-VL-2B-Instruct', 'Qwen3-VL-4B-Instruct', 'Qwen3-0.6B']:
    p = download_model(m)
    print('Ready:', m, '->', p)
"
