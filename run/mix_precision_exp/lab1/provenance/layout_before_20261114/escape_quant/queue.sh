#!/usr/bin/env bash
# Physical-device assignment and task scheduling live only in Bash.
set -uo pipefail
ESCAPE_ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
ESCAPE_PYTHON=/data1/xxr_data/new_conda/ofa/bin/python
ESCAPE_GPU="${1:?physical GPU index}"
ESCAPE_OUTPUT="${2:?absolute result root}"
shift 2
export CUDA_VISIBLE_DEVICES="$ESCAPE_GPU"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
export TRITON_CACHE_DIR="/tmp/lab1-escape-gpu${ESCAPE_GPU}-triton"
cd "$ESCAPE_ROOT" || exit 1
mkdir -p "$ESCAPE_OUTPUT"
exec >> "$ESCAPE_OUTPUT/gpu${ESCAPE_GPU}_queue.log" 2>&1
ESCAPE_EVENTS="$ESCAPE_OUTPUT/gpu${ESCAPE_GPU}_events.tsv"
if [[ ! -e "$ESCAPE_EVENTS" ]]; then
    printf 'time\ttask\tstate\texit_code\n' > "$ESCAPE_EVENTS"
fi
ESCAPE_FAILURES=0
for ESCAPE_TASK in "$@"; do
    ESCAPE_TASK_OUTPUT="$ESCAPE_OUTPUT/$ESCAPE_TASK"
    mkdir -p "$ESCAPE_TASK_OUTPUT"
    printf '%s\t%s\trunning\t\n' "$(date --iso-8601=seconds)" "$ESCAPE_TASK" >> "$ESCAPE_EVENTS"
    if "$ESCAPE_PYTHON" -B -u run/mix_precision_exp/lab1/escape_quant/experiment.py \
        --task "$ESCAPE_TASK" --project-root "$ESCAPE_ROOT" \
        --output "$ESCAPE_TASK_OUTPUT" --device cuda:0 --threads 4 --gpu-memory-gb 12 \
        >> "$ESCAPE_TASK_OUTPUT/run.log" 2>&1; then
        printf '%s\t%s\tcompleted\t0\n' "$(date --iso-8601=seconds)" "$ESCAPE_TASK" >> "$ESCAPE_EVENTS"
    else
        ESCAPE_EXIT=$?
        printf '%s\t%s\tfailed\t%s\n' "$(date --iso-8601=seconds)" "$ESCAPE_TASK" "$ESCAPE_EXIT" >> "$ESCAPE_EVENTS"
        ESCAPE_FAILURES=$((ESCAPE_FAILURES + 1))
    fi
done
printf '%s\tQUEUE\tfinished\t%s\n' "$(date --iso-8601=seconds)" "$ESCAPE_FAILURES" >> "$ESCAPE_EVENTS"
exit "$ESCAPE_FAILURES"
