#!/usr/bin/env bash
# Foreground entry for the shared single-GPU suite; use launch.sh for tmux.
set -euo pipefail
LAB1_DIRECTORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$LAB1_DIRECTORY/../common/all_node_queue.py" "$@"
