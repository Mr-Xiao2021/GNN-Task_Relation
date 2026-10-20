#!/usr/bin/env bash
# 每张卡运行一个独立队列，各承担三个 HEAT 候选；GPU1 另运行一次 FP32 和 Fig.4。
# 两张卡使用不同任务目录，同时保留队列总日志及每个任务的完整日志。
set -euo pipefail
gpu="${1:?Usage: bash run/quant/run_gpu_queue.sh 0|1 [experiment arguments]}"
shift
case "$gpu" in
    0)
        configs=(A8W8_A6W6 A8W8_A4W4 A8W8_A2W4)
        extra_flags=(--skip-fp32)
        ;;
    1)
        configs=(A10W8_A6W6 A10W8_A4W4 A10W8_A2W4)
        extra_flags=()
        ;;
    *) echo "GPU must be 0 or 1" >&2; exit 2 ;;
esac

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON_BIN="${PYTHON_BIN:-/data1/xxr_data/new_conda/ofa/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/heat_parallel}"
read -r -a tasks <<< "${TASK_LIST:-cora_node cora_link pubmed_node pubmed_link arxiv wn18rr}"
mkdir -p "$OUTPUT_ROOT/logs"
exec > >(tee -a "$OUTPUT_ROOT/logs/gpu${gpu}.log") 2>&1

# 每个任务失败后保留其日志，再执行其他任务；pipefail 保留 Python 的失败退出码。
failed=0
for task in "${tasks[@]}"; do
    task_dir="$OUTPUT_ROOT/gpu${gpu}/$task"
    mkdir -p "$task_dir"
    command=("$PYTHON_BIN" -u run/quant/experiment.py
             --task "$task" --output "$task_dir"
             --epochs 50 --workers 0
             --heat-configs "${configs[@]}" "${extra_flags[@]}" "$@")
    echo "START gpu=$gpu task=$task $(date --iso-8601=seconds)"
    printf 'COMMAND '
    printf '%q ' "${command[@]}"
    printf '\n'
    if "${command[@]}" 2>&1 | tee -a "$task_dir/run.log"; then
        echo "DONE gpu=$gpu task=$task $(date --iso-8601=seconds)"
    else
        failed=1
        echo "FAILED gpu=$gpu task=$task; see $task_dir/run.log; continuing"
    fi
done
echo "QUEUE FINISHED gpu=$gpu failed=$failed $(date --iso-8601=seconds)"
exit "$failed"
