#!/usr/bin/env bash
set -euo pipefail
LAB1_ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
LAB1_STRATEGY=escape_quant
LAB1_CODE="$LAB1_ROOT/run/mix_precision_exp/lab1/$LAB1_STRATEGY"
LAB1_STAMP="$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)"
LAB1_OUTPUT="${1:-$LAB1_CODE/runs/new_$LAB1_STAMP}"
LAB1_PREFIX="${2:-lab1-${LAB1_STRATEGY}-${LAB1_STAMP}}"
case "$LAB1_OUTPUT" in /*) ;; *) printf 'Use an absolute output root\n' >&2; exit 2;; esac
for LAB1_GPU in 0 1; do
    if tmux has-session -t "${LAB1_PREFIX}-gpu${LAB1_GPU}" 2>/dev/null; then
        printf 'Session already running: %s-gpu%s\n' "$LAB1_PREFIX" "$LAB1_GPU" >&2
        exit 1
    fi
done
mkdir -p "$LAB1_OUTPUT"
if [[ ! -e "$LAB1_OUTPUT/plan.tsv" ]]; then
    printf 'gpu\ttask\tstrategy\texpected_conditions\ttest_queries\n0\tcora_node\tescape_quant\t30\t2068\n0\tcora_link\tescape_quant\t30\t1056\n0\tpubmed_node\tescape_quant\t30\t19157\n0\tpubmed_link\tescape_quant\t30\t8866\n0\twn18rr\tescape_quant\t30\t3134\n1\tarxiv\tescape_quant\t30\t48603\n' > "$LAB1_OUTPUT/plan.tsv"
fi

printf -v LAB1_COMMAND '%q %q %q %q %q %q %q %q %q' bash "$LAB1_CODE/queue.sh" 0 "$LAB1_OUTPUT" cora_node cora_link pubmed_node pubmed_link wn18rr
tmux new-session -d -s "${LAB1_PREFIX}-gpu0" -c "$LAB1_ROOT" "$LAB1_COMMAND"
printf -v LAB1_COMMAND '%q %q %q %q %q' bash "$LAB1_CODE/queue.sh" 1 "$LAB1_OUTPUT" arxiv
tmux new-session -d -s "${LAB1_PREFIX}-gpu1" -c "$LAB1_ROOT" "$LAB1_COMMAND"
printf 'Started %s-gpu0 and %s-gpu1\nResults: %s\n' "$LAB1_PREFIX" "$LAB1_PREFIX" "$LAB1_OUTPUT"
