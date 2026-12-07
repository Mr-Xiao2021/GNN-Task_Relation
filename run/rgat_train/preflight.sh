#!/usr/bin/env bash
set -euo pipefail
RGAT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RGAT_CHECK_DIR="${RGAT_CHECK_DIR:-$RGAT_DIR/checks/gpu_preflight_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
mkdir -p "$RGAT_CHECK_DIR"
export CUDA_VISIBLE_DEVICES="${RGAT_GPU:-0}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TRITON_CACHE_DIR="$RGAT_CHECK_DIR/triton"
for RGAT_TASK in cora_node cora_link pubmed_node pubmed_link arxiv wn18rr; do
    /data1/xxr_data/new_conda/ofa/bin/python -B -u "$RGAT_DIR/${RGAT_TASK}_rgat_train.py" \
        --output "$RGAT_CHECK_DIR/$RGAT_TASK" --device cuda:0 --preflight \
        > "$RGAT_CHECK_DIR/${RGAT_TASK}.log" 2>&1
    printf '%s preflight passed\n' "$RGAT_TASK"
done
printf 'Checks: %s\n' "$RGAT_CHECK_DIR"
