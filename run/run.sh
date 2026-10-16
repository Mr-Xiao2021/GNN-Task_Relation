#!/usr/bin/env bash
set -euo pipefail

NUM_EPOCHS=50
BATCH_SIZE=128
LLM_NAME=ST
LLM_B_SIZE=100
LLM_MAX_LENGTH=500
PYTHON_BIN="${PYTHON_BIN:-/data1/xxr_data/new_conda/ofa/bin/python}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --num_epochs) NUM_EPOCHS="$2"; shift 2 ;;
        --batch_size) BATCH_SIZE="$2"; shift 2 ;;
        --llm_name) LLM_NAME="$2"; shift 2 ;;
        --llm_b_size) LLM_B_SIZE="$2"; shift 2 ;;
        --llm_max_length) LLM_MAX_LENGTH="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--num_epochs N] [--batch_size N] [--llm_name NAME] [--llm_b_size N] [--llm_max_length N]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"
exec > >(tee "$PROJECT_ROOT/run.log") 2>&1

ARGS=(
    --num_epochs "$NUM_EPOCHS"
    --batch_size "$BATCH_SIZE"
    --llm_name "$LLM_NAME"
    --llm_b_size "$LLM_B_SIZE"
    --llm_max_length "$LLM_MAX_LENGTH"
    save_model false
)

"$PYTHON_BIN" -u run/cora_node_train.py "${ARGS[@]}"
"$PYTHON_BIN" -u run/cora_link_train.py "${ARGS[@]}"
"$PYTHON_BIN" -u run/pubmed_node_train.py "${ARGS[@]}"
"$PYTHON_BIN" -u run/pubmed_link_train.py "${ARGS[@]}"
"$PYTHON_BIN" -u run/arxiv_train.py "${ARGS[@]}"
"$PYTHON_BIN" -u run/wn18rr_train.py "${ARGS[@]}"
