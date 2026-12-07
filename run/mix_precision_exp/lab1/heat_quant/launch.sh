#!/usr/bin/env bash
# Launch a sequential alpha sweep on physical GPU0.
set -euo pipefail
HEAT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
HEAT_CODE="$HEAT_ROOT/run/mix_precision_exp/lab1/heat_quant"
HEAT_ALPHAS=(20 30 40 50)
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --alphas)
            shift
            HEAT_ALPHAS=()
            while [[ "$#" -gt 0 && "$1" != --* ]]; do
                HEAT_ALPHAS+=("$1")
                shift
            done
            ;;
        -h|--help)
            printf 'Usage: bash %s [--alphas 20 30 40 50]\n' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$1" >&2
            exit 2
            ;;
    esac
done
if [[ "${#HEAT_ALPHAS[@]}" == 0 ]]; then
    printf '%s\n' '--alphas requires at least one percentage' >&2
    exit 2
fi
HEAT_SESSION="heat-alpha-gpu0-$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)"
HEAT_RUN_DIR="$HEAT_CODE/results/runs/$HEAT_SESSION"
python3 -B "$HEAT_CODE/prepare.py" --alphas "${HEAT_ALPHAS[@]}"
mkdir -p "$HEAT_RUN_DIR"
printf -v HEAT_COMMAND '%q ' bash "$HEAT_CODE/queue.sh" "$HEAT_RUN_DIR" "${HEAT_ALPHAS[@]}"
tmux new-session -d -s "$HEAT_SESSION" -c "$HEAT_ROOT"
tmux set-option -t "$HEAT_SESSION" remain-on-exit on
tmux send-keys -t "$HEAT_SESSION" "exec $HEAT_COMMAND" C-m
python3 - "$HEAT_CODE/results/latest.json" "$HEAT_SESSION" "$HEAT_RUN_DIR" "${HEAT_ALPHAS[@]}" <<'PY'
import json
from pathlib import Path
import sys
path, session, directory, *values = sys.argv[1:]
path = Path(path)
temporary = path.with_suffix('.json.tmp')
temporary.write_text(json.dumps(dict(session=session, gpu=0, run_dir=directory,
    alphas=list(map(int, values)), queue_log=directory + '/queue.log',
    status=directory + '/status.json'), indent=2) + '\n')
temporary.replace(path)
PY
printf 'tmux: %s\nAlphas: %s\nResults: %s/results\nLog: %s/queue.log\n' \
    "$HEAT_SESSION" "${HEAT_ALPHAS[*]}" "$HEAT_CODE" "$HEAT_RUN_DIR"
