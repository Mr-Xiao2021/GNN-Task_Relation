#!/usr/bin/env bash
set -eu -o pipefail
outer=$(cd "$(dirname "$0")/.." && pwd)
online="$outer/../online"
cd /data1/xxr_data/GNN/GNN-Task_Relation
export CUDA_VISIBLE_DEVICES=0 RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=true
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR="$outer/triton_cache"
trap 'rc=$?; if ((rc)); then echo "failed code=$rc" > "$outer/state"; fi' EXIT
echo waiting_for_online > "$outer/state"
until [[ -s "$online/cora_node_fixed_inputs.pt" && -s "$online/arxiv_fixed_inputs.pt" && -f "$online/runner.state" ]] && rg -q '^complete' "$online/runner.state"; do sleep 10; done
echo waiting_for_gpu0 > "$outer/state"
while [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; do sleep 10; done
for task in cora_node arxiv; do
    echo "running $task" > "$outer/state"
    taskset -c 0-7 /data1/xxr_data/new_conda/ofa/bin/python -B -u "$outer/tools/benchmark.py" "$task" > "$outer/raw/$task.log" 2>&1
done
python3 -B "$outer/tools/summarize.py"
echo complete > "$outer/state"
