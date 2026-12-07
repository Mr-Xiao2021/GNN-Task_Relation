#!/usr/bin/env bash
# All training is detached into a new tmux session; this command returns promptly.
set -euo pipefail
RGAT_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$RGAT_SCRIPT_DIR/launch.py" "$@"
