#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=/data1/xxr_data/GNN/GNN-Task_Relation
LAB_DIR="$PROJECT_DIR/run/transformer-speedup-lab"
RESULT_DIR="$LAB_DIR/results/20261119_parallel8"
export GPU=1
export PYTHON_BIN=/data1/xxr_data/new_conda/ofa/bin/python
mkdir -p "$RESULT_DIR"
exec bash "$LAB_DIR/run_encode_cpu_six.sh" "$RESULT_DIR" > "$RESULT_DIR/launcher.log" 2>&1
