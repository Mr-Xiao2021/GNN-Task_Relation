#!/usr/bin/env bash
set -euo pipefail
mixed_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$mixed_dir/run_queue.py" --launch "$@"
