#!/usr/bin/env bash
set -eu -o pipefail
out=$(cd "$(dirname "$0")" && pwd)
exec 9>"$out/.guard.lock"
flock -n 9 || exit 0
printf 'single-instance suite started %s\n' "$(date --iso-8601=seconds)" > "$out/single_instance.log"
export CUDA_VISIBLE_DEVICES=0 RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=true
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR="$out/triton_cache"
trap 'rc=$?; if ((rc)); then echo "failed code=$rc" > "$out/state"; fi' EXIT
for task in cora_node cora_link pubmed_node pubmed_link arxiv WN18RR; do
    echo "running $task" > "$out/state"
    while [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; do sleep 4; done
    printf '%s start %s\n' "$(date --iso-8601=seconds)" "$task" >> "$out/single_instance.log"
    taskset -c 0-7 /data1/xxr_data/new_conda/ofa/bin/python -B -u "$out/benchmark_clean.py" "$task" > "$out/raw/$task.log" 2>&1
done
python3 -B "$out/summarize.py"
echo complete > "$out/state"
