#!/usr/bin/env bash
# Full offline Encode/GNN/Other replay with the six historical checkpoints.
set -uo pipefail
LAB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$LAB_DIR/../.." && pwd)"
RESULT_DIR="${1:?Usage: run_offline_six.sh NEW_OUTPUT_DIRECTORY}"
PYTHON_BIN="${PYTHON_BIN:-/data1/xxr_data/new_conda/ofa/bin/python}"
REFERENCE_DIR="$PROJECT_DIR/exp/encode/tf_profile/results/offline_tf_profile_260923005943"
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$PROJECT_DIR"
mkdir -p "$RESULT_DIR"
if [[ -e "$RESULT_DIR/run_status.csv" ]]; then
    printf 'Use a new output directory: %s\n' "$RESULT_DIR" >&2
    exit 2
fi
export TRITON_CACHE_DIR="$RESULT_DIR/triton_cache"

# Export task/checkpoint pairs, preserving spaces in checkpoint paths.
if ! "$PYTHON_BIN" -B - "$REFERENCE_DIR/run_status.csv" "$RESULT_DIR/checkpoints.tsv" <<'PY'
import csv
import sys
from pathlib import Path
rows = list(csv.DictReader(Path(sys.argv[1]).open()))
tasks = ["cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "WN18RR"]
by_task = {row["task"]: row for row in rows}
selected = [(task, by_task[task]["checkpoint"]) for task in tasks]
for task, checkpoint in selected:
    if not Path(checkpoint).exists():
        raise FileNotFoundError(f"{task}: {checkpoint}")
Path(sys.argv[2]).write_text("".join(f"{task}\t{checkpoint}\n" for task, checkpoint in selected))
PY
then
    exit 2
fi

printf 'task,status,exit_code\n' > "$RESULT_DIR/run_status.csv"
failures=0
while IFS=$'\t' read -r task checkpoint; do
    printf 'running task=%s\n' "$task" > "$RESULT_DIR/runner.state"
    "$PYTHON_BIN" -B exp/time_pipe/encode-gnn/offline_encode_gnn_time.py \
        --checkpoint "$checkpoint" --split test --loader-index 0 --batch-num -1 \
        --warmup-batches 5 --encode-warmup-batches 1 --repeats 5 \
        --sampling-hops 2 --include-embedding-transfer --device cuda:0 \
        task_names "$task" llm_name ST llm_max_length 500 \
        batch_size 128 llm_b_size 100 num_workers 0 train_sample_size -1 \
        emb_dim 768 num_layers 6 JK last dropout 0.0 \
        > "$RESULT_DIR/$task.log" 2>&1
    code=$?
    status=success
    if [[ "$code" -ne 0 ]]; then
        status=failed
        failures=$((failures + 1))
    fi
    printf '%s,%s,%s\n' "$task" "$status" "$code" >> "$RESULT_DIR/run_status.csv"
done < "$RESULT_DIR/checkpoints.tsv"

if [[ "$failures" -ne 0 ]]; then
    printf 'complete failures=%s\n' "$failures" > "$RESULT_DIR/runner.state"
    exit 1
fi
"$PYTHON_BIN" -B "$LAB_DIR/summarize_encode_gnn.py" \
    --encode-dir "$RESULT_DIR" --gnn-dir "$RESULT_DIR" \
    --output-dir "$RESULT_DIR/system_timing"
code=$?
printf 'complete failures=0 summary_exit=%s\n' "$code" > "$RESULT_DIR/runner.state"
exit "$code"
