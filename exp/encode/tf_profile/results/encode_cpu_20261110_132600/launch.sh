#!/usr/bin/env bash
set -euo pipefail
cd /data1/xxr_data/GNN/GNN-Task_Relation
export GPU=0
exec bash exp/encode/tf_profile/run_encode_cpu_six.sh \
    /data1/xxr_data/GNN/GNN-Task_Relation/exp/encode/tf_profile/results/encode_cpu_20261110_132600 \
    > exp/encode/tf_profile/results/encode_cpu_20261110_132600/launcher.log 2>&1
