#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=/data1/xxr_data/GNN/GNN-Task_Relation
LAB_DIR="$PROJECT_DIR/run/transformer-speedup-lab"
RESULT_DIR="$LAB_DIR/results/20261119_parallel8"
PYTHON_BIN=/data1/xxr_data/new_conda/ofa/bin/python
export CUDA_VISIBLE_DEVICES=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/tmp/transformer-speedup-mpl
cd "$PROJECT_DIR"
printf 'refining_roofline\n' > "$RESULT_DIR/runner.state"
cp "$RESULT_DIR/calibration.json" "$RESULT_DIR/calibration_square_only.json"
"$PYTHON_BIN" -B "$LAB_DIR/calibrate.py" --output "$RESULT_DIR/calibration.json" > "$RESULT_DIR/calibration.log" 2>&1
"$PYTHON_BIN" -B "$LAB_DIR/roofline_probe.py" --results "$RESULT_DIR" \
    --output "$RESULT_DIR/roofline/operator_timings.json" --torch-trace > "$RESULT_DIR/roofline/torch_trace.log" 2>&1
"$PYTHON_BIN" -B "$LAB_DIR/analyze.py" --results "$RESULT_DIR" > "$RESULT_DIR/analysis.log" 2>&1
printf 'complete failures=0 analysis_exit=0\n' > "$RESULT_DIR/runner.state"
