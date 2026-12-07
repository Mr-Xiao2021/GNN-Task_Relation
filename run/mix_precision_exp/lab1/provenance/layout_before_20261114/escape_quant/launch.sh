#!/usr/bin/env bash
set -euo pipefail
ESCAPE_ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
ESCAPE_OUTPUT="${1:-$ESCAPE_ROOT/run/mix_precision_exp/lab1/results/escape_quant}"
ESCAPE_PREFIX="${2:-lab1-escape-20261113}"
ESCAPE_CODE="$ESCAPE_ROOT/run/mix_precision_exp/lab1/escape_quant"
case "$ESCAPE_OUTPUT" in /*) ;; *) printf 'Use an absolute result root\n' >&2; exit 2;; esac
for ESCAPE_GPU in 0 1; do
    if tmux has-session -t "${ESCAPE_PREFIX}-gpu${ESCAPE_GPU}" 2>/dev/null; then
        printf 'Session already running: %s-gpu%s\n' "$ESCAPE_PREFIX" "$ESCAPE_GPU" >&2
        exit 1
    fi
done
python3 "$ESCAPE_CODE/export_select.py" --project-root "$ESCAPE_ROOT" \
    --output-root "$ESCAPE_ROOT/run/mix_precision_exp/lab1/results/select_quant"
mkdir -p "$ESCAPE_OUTPUT"
if [[ ! -e "$ESCAPE_OUTPUT/plan.tsv" ]]; then
    printf 'gpu\ttask\tstrategy\texpected_conditions\ttest_queries\n0\tcora_node\tescape_quant\t20\t2068\n0\tcora_link\tescape_quant\t20\t1056\n0\tpubmed_node\tescape_quant\t20\t19157\n0\tpubmed_link\tescape_quant\t20\t8866\n0\twn18rr\tescape_quant\t20\t3134\n1\tarxiv\tescape_quant\t20\t48603\n' > "$ESCAPE_OUTPUT/plan.tsv"
fi
printf -v ESCAPE_COMMAND '%q %q %q %q %q %q %q %q %q' bash "$ESCAPE_CODE/queue.sh" 0 "$ESCAPE_OUTPUT" cora_node cora_link pubmed_node pubmed_link wn18rr
tmux new-session -d -s "${ESCAPE_PREFIX}-gpu0" -c "$ESCAPE_ROOT" "$ESCAPE_COMMAND"
printf -v ESCAPE_COMMAND '%q %q %q %q %q' bash "$ESCAPE_CODE/queue.sh" 1 "$ESCAPE_OUTPUT" arxiv
tmux new-session -d -s "${ESCAPE_PREFIX}-gpu1" -c "$ESCAPE_ROOT" "$ESCAPE_COMMAND"
printf 'Started %s-gpu0 and %s-gpu1\nResults: %s\n' "$ESCAPE_PREFIX" "$ESCAPE_PREFIX" "$ESCAPE_OUTPUT"
