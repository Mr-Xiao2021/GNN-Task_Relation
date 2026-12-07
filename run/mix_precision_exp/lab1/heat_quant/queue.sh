#!/usr/bin/env bash
# Sweep high-precision node percentages on GPU0, reusing retained FP32 scores.
set -uo pipefail
HEAT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
HEAT_CODE="$HEAT_ROOT/run/mix_precision_exp/lab1/heat_quant"
HEAT_PYTHON=/data1/xxr_data/new_conda/ofa/bin/python
HEAT_RUN_DIR="${1:?run directory}"
shift
if [[ "$#" == 0 ]]; then
    set -- 20 30 40 50
fi
HEAT_ALPHAS=("$@")
for HEAT_ALPHA in "${HEAT_ALPHAS[@]}"; do
    if [[ ! "$HEAT_ALPHA" =~ ^([1-9]0|100)$ ]]; then
        printf 'Invalid alpha percentage: %s\n' "$HEAT_ALPHA" >&2
        exit 2
    fi
done
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
export TRITON_CACHE_DIR="$HEAT_RUN_DIR/triton"
cd "$HEAT_ROOT" || exit 1
exec >> "$HEAT_RUN_DIR/queue.log" 2>&1
HEAT_FAILURES=0
HEAT_COMPLETED=0
HEAT_ALPHA=""
HEAT_TASK=""
heat_status() {
    python3 - "$HEAT_RUN_DIR/status.json" "$1" "$HEAT_COMPLETED" "$HEAT_FAILURES" \
        "$HEAT_ALPHA" "$HEAT_TASK" "${HEAT_ALPHAS[@]}" <<'PY'
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo
path, state, completed, failed, current_alpha, current_task, *values = sys.argv[1:]
alphas = list(map(int, values))
path = Path(path)
temporary = path.with_suffix('.json.tmp')
temporary.write_text(json.dumps(dict(state=state, completed_tasks=int(completed),
    failed_tasks=int(failed), processed_tasks=int(completed) + int(failed),
    total_tasks=6 * len(alphas), gpu=0, backend_count=2, alphas=alphas,
    current_alpha_pct=int(current_alpha) if current_alpha else None,
    current_task=current_task or None, quantized_conditions_per_backend=3,
    quantized_conditions_total=36 * len(alphas), fp32_baseline_reused=True,
    updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()), indent=2) + '\n')
temporary.replace(path)
PY
}
heat_status running
for HEAT_ALPHA in "${HEAT_ALPHAS[@]}"; do
    mkdir -p "$HEAT_RUN_DIR/alpha$HEAT_ALPHA"
    for HEAT_TASK in cora_node cora_link pubmed_node pubmed_link wn18rr arxiv; do
        heat_status running
        printf '%s alpha=%s task=%s started\n' "$(date --iso-8601=seconds)" "$HEAT_ALPHA" "$HEAT_TASK"
        if "$HEAT_PYTHON" -B -u "$HEAT_CODE/run.py" --task "$HEAT_TASK" --alpha "$HEAT_ALPHA" \
            --output "$HEAT_CODE/results" --device cuda:0 --threads 4 --gpu-memory-gb 12 \
            > "$HEAT_RUN_DIR/alpha$HEAT_ALPHA/$HEAT_TASK.log" 2>&1; then
            HEAT_COMPLETED=$((HEAT_COMPLETED + 1))
            printf '%s alpha=%s task=%s completed\n' "$(date --iso-8601=seconds)" "$HEAT_ALPHA" "$HEAT_TASK"
        else
            HEAT_EXIT=$?
            HEAT_FAILURES=$((HEAT_FAILURES + 1))
            printf '%s alpha=%s task=%s failed exit=%s\n' "$(date --iso-8601=seconds)" "$HEAT_ALPHA" "$HEAT_TASK" "$HEAT_EXIT"
        fi
        heat_status running
    done
done
HEAT_ALPHA=""
HEAT_TASK=""
if [[ "$HEAT_FAILURES" == 0 ]]; then
    heat_status completed
else
    heat_status failed
fi
exit "$HEAT_FAILURES"
