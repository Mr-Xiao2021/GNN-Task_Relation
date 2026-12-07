#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
RESULT_DIR="${1:?Usage: bash run_encode_cpu_six.sh OUTPUT_DIRECTORY}"
PYTHON_BIN="${PYTHON_BIN:-/data1/xxr_data/new_conda/ofa/bin/python}"
GPU="${GPU:-1}"
cd "$PROJECT_ROOT"
mkdir -p "$RESULT_DIR"

export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled
export TZ=Asia/Shanghai
export TRITON_CACHE_DIR="$RESULT_DIR/triton_cache"

comparison_args=()
if [[ -n "${ENCODE_COMPARE_DIR:-}" ]]; then
    comparison_args=(--compare-dir "$ENCODE_COMPARE_DIR")
fi

printf '%s\n' "$$" > "$RESULT_DIR/runner.pid"
printf 'task,status,exit_code,duration_seconds\n' > "$RESULT_DIR/run_status.csv"
nvidia-smi > "$RESULT_DIR/gpu_at_launch.txt"

wait_for_gpu() {
    local task="$1"
    local gpu_status gpu_memory gpu_utilization
    while true; do
        if ! gpu_status=$(nvidia-smi -i "$GPU" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits); then
            printf 'failed phase=gpu_query task=%s\n' "$task" > "$RESULT_DIR/runner.state"
            return 2
        fi
        IFS=', ' read -r gpu_memory gpu_utilization <<< "$gpu_status"
        if [[ ! "$gpu_memory" =~ ^[0-9]+$ || ! "$gpu_utilization" =~ ^[0-9]+$ ]]; then
            printf 'failed phase=gpu_query_parse task=%s\n' "$task" > "$RESULT_DIR/runner.state"
            return 2
        fi
        if (( gpu_memory <= 1024 && gpu_utilization <= 5 )); then
            return 0
        fi
        printf 'waiting_for_gpu gpu=%s task=%s memory_MiB=%s utilization=%s updated_at=%s\n' \
            "$GPU" "$task" "$gpu_memory" "$gpu_utilization" "$(date --iso-8601=seconds)" > "$RESULT_DIR/runner.state"
        printf '[%s] WAIT gpu=%s task=%s memory_MiB=%s utilization=%s\n' \
            "$(date --iso-8601=seconds)" "$GPU" "$task" "$gpu_memory" "$gpu_utilization"
        sleep 20
    done
}

failures=0
for task in cora_node cora_link pubmed_node pubmed_link arxiv WN18RR; do
    if ! wait_for_gpu "$task"; then
        exit 2
    fi
    started=$(date +%s)
    printf 'running task=%s updated_at=%s\n' "$task" "$(date --iso-8601=seconds)" > "$RESULT_DIR/runner.state"
    printf '[%s] START %s\n' "$(date --iso-8601=seconds)" "$task"
    "$PYTHON_BIN" -B exp/encode/tf_profile/profile_encode_cpu.py \
        --task "$task" --output-dir "$RESULT_DIR" \
        --repeats 5 --baseline-repeats 1 --warmup-batches 1 --device cuda:0 \
        "${comparison_args[@]}" \
        > "$RESULT_DIR/${task}.log" 2>&1
    code=$?
    finished=$(date +%s)
    status=success
    if [[ "$code" -ne 0 ]]; then
        status=failed
        failures=$((failures + 1))
    fi
    printf '%s,%s,%s,%s\n' "$task" "$status" "$code" "$((finished - started))" >> "$RESULT_DIR/run_status.csv"
    printf '[%s] END %s status=%s exit=%s\n' "$(date --iso-8601=seconds)" "$task" "$status" "$code"
done
"$PYTHON_BIN" -B exp/encode/tf_profile/profile_encode_cpu.py --summarize --output-dir "$RESULT_DIR" "${comparison_args[@]}"
summary_code=$?
if [[ "$summary_code" -ne 0 ]]; then
    failures=$((failures + 1))
fi
printf 'complete failures=%s updated_at=%s\n' "$failures" "$(date --iso-8601=seconds)" > "$RESULT_DIR/runner.state"
printf '[%s] COMPLETE failures=%s\n' "$(date --iso-8601=seconds)" "$failures"
if [[ "$failures" -ne 0 ]]; then
    exit 1
fi
