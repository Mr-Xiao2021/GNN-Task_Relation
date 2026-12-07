#!/usr/bin/env bash
set -uo pipefail
LAB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="${1:?Usage: collect_roofline.sh RESULT_DIRECTORY}"
PYTHON_BIN="${PYTHON_BIN:-/data1/xxr_data/new_conda/ofa/bin/python}"
mkdir -p "$RESULT_DIR/roofline"
metrics='gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed'
ncu --version > "$RESULT_DIR/roofline/ncu_version.txt" 2>&1
# Test counter availability on a small shape before requesting the full probe.
ncu --profile-from-start off --clock-control none --cache-control none --nvtx \
    --metrics "$metrics" --csv --log-file "$RESULT_DIR/roofline/smoke.csv" \
    "$PYTHON_BIN" -B "$LAB_DIR/roofline_probe.py" --results "$RESULT_DIR" \
    --output "$RESULT_DIR/roofline/smoke_timings.json" --smoke \
    > "$RESULT_DIR/roofline/smoke.log" 2>&1
code=$?
printf '%s\n' "$code" > "$RESULT_DIR/roofline/ncu_smoke.exit_code"
if [[ "$code" -eq 0 ]]; then
    ncu --profile-from-start off --clock-control none --cache-control none --nvtx \
        --metrics "$metrics" --export "$RESULT_DIR/roofline/operators" \
        --csv --log-file "$RESULT_DIR/roofline/kernels.csv" \
        "$PYTHON_BIN" -B "$LAB_DIR/roofline_probe.py" --results "$RESULT_DIR" \
        --output "$RESULT_DIR/roofline/operator_timings.json" \
        > "$RESULT_DIR/roofline/ncu.log" 2>&1
    code=$?
    if [[ "$code" -eq 0 ]]; then
        ncu --import "$RESULT_DIR/roofline/operators.ncu-rep" --csv --page raw \
            --print-nvtx-rename kernel > "$RESULT_DIR/roofline/operators.csv" 2> "$RESULT_DIR/roofline/export.log"
    fi
fi
printf '%s\n' "$code" > "$RESULT_DIR/roofline/ncu.exit_code"
if [[ "$code" -ne 0 ]]; then
    nsys profile --sample none --cpuctxsw none --trace cuda,nvtx \
        --output "$RESULT_DIR/roofline/operator_trace" \
        "$PYTHON_BIN" -B "$LAB_DIR/roofline_probe.py" --results "$RESULT_DIR" \
        --output "$RESULT_DIR/roofline/operator_timings.json" > "$RESULT_DIR/roofline/nsys.log" 2>&1
    trace_code=$?
    printf '%s\n' "$trace_code" > "$RESULT_DIR/roofline/nsys.exit_code"
    if [[ "$trace_code" -eq 0 && -f "$RESULT_DIR/roofline/operator_trace.nsys-rep" ]]; then
        nsys stats --report cuda_gpu_kern_sum --format csv "$RESULT_DIR/roofline/operator_trace.nsys-rep" \
            > "$RESULT_DIR/roofline/kernel_names.csv" 2> "$RESULT_DIR/roofline/nsys_export.log"
        nsys export --type sqlite --output "$RESULT_DIR/roofline/operator_trace.sqlite" \
            "$RESULT_DIR/roofline/operator_trace.nsys-rep" > "$RESULT_DIR/roofline/sqlite_export.log" 2>&1
    else
        "$PYTHON_BIN" -B "$LAB_DIR/roofline_probe.py" --results "$RESULT_DIR" \
            --output "$RESULT_DIR/roofline/operator_timings.json" --torch-trace > "$RESULT_DIR/roofline/probe.log" 2>&1
    fi
fi
