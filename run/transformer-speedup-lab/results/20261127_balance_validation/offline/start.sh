#!/usr/bin/env bash
set -eu -o pipefail
out=$(cd "$(dirname "$0")" && pwd)
lab=$(cd "$out/../../.." && pwd)
cd "$lab/../.."
exec >>"$out/launcher.log" 2>&1
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="$out/triton_cache"
# Match the 64 intra-op threads recorded in the reference, on 64 logical CPUs.
export OMP_NUM_THREADS=64 MKL_NUM_THREADS=64
py=/data1/xxr_data/new_conda/ofa/bin/python
trap 'rc=$?; echo "exit=$rc" >> "$out/state"' EXIT
for task in cora_node cora_link pubmed_node pubmed_link WN18RR arxiv; do
  if test -s "$out/$task.json"; then continue; fi
  echo "running $task" > "$out/state"
  taskset -c 16-47,80-111 "$py" -B -u "$lab/profile_encode_cpu.py" --task "$task" --output-dir "$out" --repeats 5 --baseline-repeats 1 > "$out/$task.log" 2>&1
done
echo complete > "$out/state"
