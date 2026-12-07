#!/usr/bin/env bash
# One physical GPU per process queue. All device scheduling stays in Bash.
set -uo pipefail
LAB1_ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
LAB1_PYTHON=/data1/xxr_data/new_conda/ofa/bin/python
LAB1_GPU="${1:?physical GPU index}"
LAB1_SUITE="${2:?suite output directory}"
shift 2
LAB1_TASKS=("$@")
export CUDA_VISIBLE_DEVICES="$LAB1_GPU"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR="/tmp/lab1-multitask-gpu${LAB1_GPU}-triton"
export TZ=Asia/Shanghai
cd "$LAB1_ROOT" || exit 1
mkdir -p "$LAB1_SUITE"
exec >> "$LAB1_SUITE/gpu${LAB1_GPU}_queue.log" 2>&1
LAB1_EVENTS="$LAB1_SUITE/gpu${LAB1_GPU}_events.tsv"
if [[ ! -e "$LAB1_EVENTS" ]]; then
    printf 'time\ttask\tstate\texit_code\n' > "$LAB1_EVENTS"
fi
LAB1_FAILURES=0
for LAB1_TASK in "${LAB1_TASKS[@]}"; do
    LAB1_OUT="$LAB1_SUITE/$LAB1_TASK"
    mkdir -p "$LAB1_OUT"
    printf '%s\t%s\trunning\t\n' "$(date --iso-8601=seconds)" "$LAB1_TASK" >> "$LAB1_EVENTS"
    printf 'Starting %s on physical GPU %s\n' "$LAB1_TASK" "$LAB1_GPU"
    if "$LAB1_PYTHON" -B -u run/mix_precision_exp/lab1/multitask/run_task.py \
        --task "$LAB1_TASK" --project-root "$LAB1_ROOT" \
        --cache-root "$LAB1_ROOT/run/mix_precision_exp" --output "$LAB1_OUT" \
        --device cuda:0 --encode-batch-size 8 --eval-batch-size 8 \
        --sampling-shard-size 1024 --threads 4 --gpu-memory-gb 12 --repeats 1 \
        >> "$LAB1_OUT/run.log" 2>&1; then
        printf '%s\t%s\tcompleted\t0\n' "$(date --iso-8601=seconds)" "$LAB1_TASK" >> "$LAB1_EVENTS"
    else
        LAB1_EXIT=$?
        printf '%s\t%s\tfailed\t%s\n' "$(date --iso-8601=seconds)" "$LAB1_TASK" "$LAB1_EXIT" >> "$LAB1_EVENTS"
        LAB1_FAILURES=$((LAB1_FAILURES + 1))
    fi
done
printf '%s\tQUEUE\tfinished\t%s\n' "$(date --iso-8601=seconds)" "$LAB1_FAILURES" >> "$LAB1_EVENTS"
exit "$LAB1_FAILURES"
