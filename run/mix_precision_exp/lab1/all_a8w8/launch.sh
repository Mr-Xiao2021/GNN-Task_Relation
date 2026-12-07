#!/usr/bin/env bash
set -euo pipefail
LAB1_DIRECTORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$LAB1_DIRECTORY/run.py" "$@"
