#!/usr/bin/env bash
set -uo pipefail
LAB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$LAB_DIR/../.." && pwd)"
RESULT_DIR="${1:?Usage: run_encode_cpu_six.sh OUTPUT_DIRECTORY}"
PYTHON_BIN="${PYTHON_BIN:-/data1/xxr_data/new_conda/ofa/bin/python}"
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR="$RESULT_DIR/triton_cache"
cd "$PROJECT_DIR"
mkdir -p "$RESULT_DIR"
printf 'task,status,exit_code\n' > "$RESULT_DIR/run_status.csv"
nvidia-smi > "$RESULT_DIR/gpu_at_launch.txt"
nvidia-smi --query-gpu=index,name,uuid,clocks.max.sm,clocks.max.memory,power.limit --format=csv > "$RESULT_DIR/hardware.csv"
failures=0
for task in cora_node cora_link pubmed_node pubmed_link arxiv WN18RR; do
    printf 'running task=%s\n' "$task" > "$RESULT_DIR/runner.state"
    printf 'START %s\n' "$task"
    "$PYTHON_BIN" -B "$LAB_DIR/profile_encode_cpu.py" --task "$task" \
        --output-dir "$RESULT_DIR" --repeats 5 --baseline-repeats 1 \
        > "$RESULT_DIR/$task.log" 2>&1
    code=$?
    status=success
    if [[ "$code" -ne 0 ]]; then
        status=failed
        failures=$((failures + 1))
    fi
    printf '%s,%s,%s\n' "$task" "$status" "$code" >> "$RESULT_DIR/run_status.csv"
    printf 'END %s status=%s\n' "$task" "$status"
done
printf 'calibrating\n' > "$RESULT_DIR/runner.state"
"$PYTHON_BIN" -B "$LAB_DIR/calibrate.py" --output "$RESULT_DIR/calibration.json" > "$RESULT_DIR/calibration.log" 2>&1
printf '%s\n' "$?" > "$RESULT_DIR/calibration.exit_code"
printf 'profiling_roofline\n' > "$RESULT_DIR/runner.state"
bash "$LAB_DIR/collect_roofline.sh" "$RESULT_DIR"
printf 'analyzing\n' > "$RESULT_DIR/runner.state"
"$PYTHON_BIN" -B "$LAB_DIR/analyze.py" --results "$RESULT_DIR" > "$RESULT_DIR/analysis.log" 2>&1
analysis_code=$?
printf 'complete failures=%s analysis_exit=%s\n' "$failures" "$analysis_code" > "$RESULT_DIR/runner.state"
printf 'COMPLETE failures=%s analysis_exit=%s\n' "$failures" "$analysis_code"
if [[ "$failures" -ne 0 || "$analysis_code" -ne 0 ]]; then
    exit 1
fi
