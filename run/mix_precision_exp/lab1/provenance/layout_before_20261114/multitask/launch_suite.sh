#!/usr/bin/env bash
set -euo pipefail
LAB1_ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
LAB1_SUITE="${1:?absolute suite output directory}"
LAB1_PREFIX="${2:-mix-lab1-five-20261113}"
LAB1_SCRIPT="$LAB1_ROOT/run/mix_precision_exp/lab1/multitask/queue.sh"
case "$LAB1_SUITE" in /*) ;; *) printf 'Use an absolute output path\n' >&2; exit 2;; esac
for LAB1_GPU in 0 1; do
    if tmux has-session -t "${LAB1_PREFIX}-gpu${LAB1_GPU}" 2>/dev/null; then
        printf 'Session already exists: %s-gpu%s\n' "$LAB1_PREFIX" "$LAB1_GPU" >&2
        exit 1
    fi
done
mkdir -p "$LAB1_SUITE"
if [[ ! -e "$LAB1_SUITE/plan.tsv" ]]; then
    printf 'gpu\ttask\texpected_conditions\ttest_queries\n0\tcora_link\t30\t1056\n0\tpubmed_node\t30\t19157\n0\tpubmed_link\t30\t8866\n0\twn18rr\t30\t3134\n1\tarxiv\t30\t48603\n' > "$LAB1_SUITE/plan.tsv"
fi
# Large Arxiv starts immediately on GPU 1; GPU 0 processes the other four tasks.
printf -v LAB1_COMMAND '%q %q %q %q %q %q %q %q' bash "$LAB1_SCRIPT" 0 "$LAB1_SUITE" cora_link pubmed_node pubmed_link wn18rr
tmux new-session -d -s "${LAB1_PREFIX}-gpu0" -c "$LAB1_ROOT" "$LAB1_COMMAND"
printf -v LAB1_COMMAND '%q %q %q %q %q' bash "$LAB1_SCRIPT" 1 "$LAB1_SUITE" arxiv
tmux new-session -d -s "${LAB1_PREFIX}-gpu1" -c "$LAB1_ROOT" "$LAB1_COMMAND"
printf 'Started %s-gpu0 and %s-gpu1\nResults: %s\n' "$LAB1_PREFIX" "$LAB1_PREFIX" "$LAB1_SUITE"
