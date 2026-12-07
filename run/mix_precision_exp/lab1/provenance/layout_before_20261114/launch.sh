#!/usr/bin/env bash
set -euo pipefail

LAB1_ROOT="/data1/xxr_data/GNN/GNN-Task_Relation"
LAB1_PYTHON="${LAB1_PYTHON:-/data1/xxr_data/new_conda/ofa/bin/python}"
LAB1_OUTPUT="${1:?Usage: bash launch.sh OUTPUT_DIRECTORY [physical_gpu_index]}"
LAB1_GPU="${2:-1}"

mkdir -p "$LAB1_OUTPUT"
cd "$LAB1_ROOT"
export CUDA_VISIBLE_DEVICES="$LAB1_GPU"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/tmp/mix-precision-lab1-triton

LAB1_STAGE=all
if [[ -f "$LAB1_ROOT/run/mix_precision_exp/fp32/cora/cora_node.pt" \
   && -f "$LAB1_ROOT/run/mix_precision_exp/a8w8/cora/cora_node.pt" \
   && -f "$LAB1_ROOT/run/mix_precision_exp/a4w4/cora/cora_node.pt" \
   && -f "$LAB1_ROOT/run/mix_precision_exp/a10w8/cora/cora_node.pt" ]]; then
    # Reuse frozen embeddings; the evaluator validates text identity and state hashes.
    LAB1_STAGE=evaluate
fi

exec "$LAB1_PYTHON" -B -u run/mix_precision_exp/lab1/run.py \
    --stage "$LAB1_STAGE" \
    --project-root "$LAB1_ROOT" \
    --cache-root "$LAB1_ROOT/run/mix_precision_exp" \
    --output "$LAB1_OUTPUT" \
    --device cuda:0 --encode-batch-size 8 --eval-batch-size 4 \
    --gpu-memory-gb 8 --binning rank --repeats 1 \
    > "$LAB1_OUTPUT/run.log" 2>&1
