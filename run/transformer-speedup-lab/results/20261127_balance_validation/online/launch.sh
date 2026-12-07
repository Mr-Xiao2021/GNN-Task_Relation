#!/usr/bin/env bash
set -uo pipefail
ROOT=/data1/xxr_data/GNN/GNN-Task_Relation
OUT="$ROOT/run/transformer-speedup-lab/results/20261127_balance_validation/online"
exec 9>"$OUT/.runner.lock"
flock -n 9 || exit 0
if [[ -f "$OUT/runner.state" ]] && grep -qx 'complete failures=0' "$OUT/runner.state"; then exit 0; fi
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR="$OUT/triton_cache"
nvidia-smi topo -m > "$OUT/topology.txt"
printf 'task,status,exit_code\n' > "$OUT/run_status.csv"
failures=0
for task in cora_node cora_link pubmed_node pubmed_link arxiv WN18RR; do
    printf 'running %s\n' "$task" > "$OUT/runner.state"
    taskset -c 0-7 /data1/xxr_data/new_conda/ofa/bin/python -B -u "$OUT/benchmark_online.py" \
        --task "$task" --output "$OUT" > "$OUT/$task.log" 2>&1
    code=$?
    status=success
    if [[ "$code" -ne 0 ]]; then status=failed; failures=$((failures + 1)); fi
    printf '%s,%s,%s\n' "$task" "$status" "$code" >> "$OUT/run_status.csv"
done
printf 'complete failures=%s\n' "$failures" > "$OUT/runner.state"
exit "$failures"
