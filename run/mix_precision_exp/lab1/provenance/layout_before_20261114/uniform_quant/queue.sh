#!/usr/bin/env bash
# Physical GPU selection and task ordering are confined to this Bash script.
set -uo pipefail
UNIFORM_ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
UNIFORM_PYTHON=/data1/xxr_data/new_conda/ofa/bin/python
UNIFORM_CODE="$UNIFORM_ROOT/run/mix_precision_exp/lab1/uniform_quant"
UNIFORM_GPU="${1:?physical GPU index}"
UNIFORM_OUTPUT="${2:?absolute result root}"
shift 2
export CUDA_VISIBLE_DEVICES="$UNIFORM_GPU"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
export TRITON_CACHE_DIR="/tmp/lab1-uniform-a8w8-gpu${UNIFORM_GPU}-triton"
cd "$UNIFORM_ROOT" || exit 1
exec >> "$UNIFORM_OUTPUT/gpu${UNIFORM_GPU}_queue.log" 2>&1
UNIFORM_EVENTS="$UNIFORM_OUTPUT/gpu${UNIFORM_GPU}_events.tsv"
if [[ ! -e "$UNIFORM_EVENTS" ]]; then
    printf 'time\ttask\tstate\texit_code\n' > "$UNIFORM_EVENTS"
fi
UNIFORM_FAILURES=0
for UNIFORM_TASK in "$@"; do
    UNIFORM_TASK_OUTPUT="$UNIFORM_OUTPUT/$UNIFORM_TASK"
    mkdir -p "$UNIFORM_TASK_OUTPUT"
    printf '%s\t%s\trunning\t\n' "$(date --iso-8601=seconds)" "$UNIFORM_TASK" >> "$UNIFORM_EVENTS"
    if "$UNIFORM_PYTHON" -B -u "$UNIFORM_CODE/experiment.py" \
        --task "$UNIFORM_TASK" --project-root "$UNIFORM_ROOT" \
        --output "$UNIFORM_TASK_OUTPUT" --device cuda:0 --threads 4 --gpu-memory-gb 12 \
        >> "$UNIFORM_TASK_OUTPUT/run.log" 2>&1; then
        printf '%s\t%s\tcompleted\t0\n' "$(date --iso-8601=seconds)" "$UNIFORM_TASK" >> "$UNIFORM_EVENTS"
    else
        UNIFORM_EXIT=$?
        printf '%s\t%s\tfailed\t%s\n' "$(date --iso-8601=seconds)" "$UNIFORM_TASK" "$UNIFORM_EXIT" >> "$UNIFORM_EVENTS"
        UNIFORM_FAILURES=$((UNIFORM_FAILURES + 1))
    fi
    if ! python3 "$UNIFORM_CODE/summarize.py" "$UNIFORM_OUTPUT" --write; then
        printf 'Summary update failed after %s\n' "$UNIFORM_TASK"
        UNIFORM_FAILURES=$((UNIFORM_FAILURES + 1))
    fi
done
printf '%s\tQUEUE\tfinished\t%s\n' "$(date --iso-8601=seconds)" "$UNIFORM_FAILURES" >> "$UNIFORM_EVENTS"
exit "$UNIFORM_FAILURES"
