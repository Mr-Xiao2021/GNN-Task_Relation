#!/usr/bin/env bash
# Physical GPU assignment and task scheduling are confined to Bash.
set -uo pipefail
LAB1_ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
LAB1_PYTHON=/data1/xxr_data/new_conda/ofa/bin/python
LAB1_CODE="$LAB1_ROOT/run/mix_precision_exp/lab1/escape_quant"
LAB1_GPU="${1:?physical GPU index}"
LAB1_OUTPUT="${2:?absolute result root}"
shift 2
export CUDA_VISIBLE_DEVICES="$LAB1_GPU"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
export TRITON_CACHE_DIR="/tmp/lab1-escape_quant-gpu${LAB1_GPU}-triton"
cd "$LAB1_ROOT" || exit 1
mkdir -p "$LAB1_OUTPUT"
exec >> "$LAB1_OUTPUT/gpu${LAB1_GPU}_queue.log" 2>&1
LAB1_EVENTS="$LAB1_OUTPUT/gpu${LAB1_GPU}_events.tsv"
if [[ ! -e "$LAB1_EVENTS" ]]; then
    printf 'time\ttask\tstate\texit_code\n' > "$LAB1_EVENTS"
fi
LAB1_FAILURES=0
for LAB1_TASK in "$@"; do
    LAB1_TASK_OUTPUT="$LAB1_OUTPUT/$LAB1_TASK"
    mkdir -p "$LAB1_TASK_OUTPUT"
    printf '%s\t%s\trunning\t\n' "$(date --iso-8601=seconds)" "$LAB1_TASK" >> "$LAB1_EVENTS"
    if "$LAB1_PYTHON" -B -u "$LAB1_CODE/run.py" \
        --task "$LAB1_TASK" --project-root "$LAB1_ROOT" \
        --output "$LAB1_TASK_OUTPUT" --device cuda:0 --threads 4 --gpu-memory-gb 12 \
        >> "$LAB1_TASK_OUTPUT/run.log" 2>&1; then
        printf '%s\t%s\tcompleted\t0\n' "$(date --iso-8601=seconds)" "$LAB1_TASK" >> "$LAB1_EVENTS"
    else
        LAB1_EXIT=$?
        printf '%s\t%s\tfailed\t%s\n' "$(date --iso-8601=seconds)" "$LAB1_TASK" "$LAB1_EXIT" >> "$LAB1_EVENTS"
        LAB1_FAILURES=$((LAB1_FAILURES + 1))
    fi

done
printf '%s\tQUEUE\tfinished\t%s\n' "$(date --iso-8601=seconds)" "$LAB1_FAILURES" >> "$LAB1_EVENTS"
exit "$LAB1_FAILURES"
