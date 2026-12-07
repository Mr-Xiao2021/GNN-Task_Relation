#!/usr/bin/env bash
set -euo pipefail
UNIFORM_ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
UNIFORM_CODE="$UNIFORM_ROOT/run/mix_precision_exp/lab1/uniform_quant"
UNIFORM_OUTPUT="${1:-$UNIFORM_ROOT/run/mix_precision_exp/lab1/results/uniform_a8w8}"
UNIFORM_PREFIX="${2:-lab1-uniform-a8w8-20261113}"
case "$UNIFORM_OUTPUT" in /*) ;; *) printf 'Use an absolute output root\n' >&2; exit 2;; esac
for UNIFORM_GPU in 0 1; do
    if tmux has-session -t "${UNIFORM_PREFIX}-gpu${UNIFORM_GPU}" 2>/dev/null; then
        printf 'Session already running: %s-gpu%s\n' "$UNIFORM_PREFIX" "$UNIFORM_GPU" >&2
        exit 1
    fi
done
mkdir -p "$UNIFORM_OUTPUT"
if [[ ! -e "$UNIFORM_OUTPUT/plan.tsv" ]]; then
    printf 'gpu\ttask\tstrategy\texpected_conditions\ttest_queries\n0\tcora_node\tuniform_quant\t1\t2068\n0\tcora_link\tuniform_quant\t1\t1056\n0\tpubmed_node\tuniform_quant\t1\t19157\n0\tpubmed_link\tuniform_quant\t1\t8866\n0\twn18rr\tuniform_quant\t1\t3134\n1\tarxiv\tuniform_quant\t1\t48603\n' > "$UNIFORM_OUTPUT/plan.tsv"
fi
python3 "$UNIFORM_CODE/summarize.py" "$UNIFORM_OUTPUT" --write
printf -v UNIFORM_COMMAND '%q %q %q %q %q %q %q %q %q' bash "$UNIFORM_CODE/queue.sh" 0 "$UNIFORM_OUTPUT" cora_node cora_link pubmed_node pubmed_link wn18rr
tmux new-session -d -s "${UNIFORM_PREFIX}-gpu0" -c "$UNIFORM_ROOT" "$UNIFORM_COMMAND"
printf -v UNIFORM_COMMAND '%q %q %q %q %q' bash "$UNIFORM_CODE/queue.sh" 1 "$UNIFORM_OUTPUT" arxiv
tmux new-session -d -s "${UNIFORM_PREFIX}-gpu1" -c "$UNIFORM_ROOT" "$UNIFORM_COMMAND"
printf 'Started %s-gpu0 and %s-gpu1\nResults: %s\n' "$UNIFORM_PREFIX" "$UNIFORM_PREFIX" "$UNIFORM_OUTPUT"
