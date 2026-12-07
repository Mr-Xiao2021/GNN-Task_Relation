#!/usr/bin/env bash
set -euo pipefail
cd /data1/xxr_data/GNN/GNN-Task_Relation
export GPU=0
export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS=8
export ENCODE_COMPARE_DIR=/data1/xxr_data/GNN/GNN-Task_Relation/exp/encode/tf_profile/results/encode_cpu_20261110_132600
exec bash exp/encode/tf_profile/run_encode_cpu_six.sh \
    /data1/xxr_data/GNN/GNN-Task_Relation/exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500 \
    > exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500/launcher.log 2>&1
