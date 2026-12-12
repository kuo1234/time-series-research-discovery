#!/bin/bash
set -euo pipefail

PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
ROOT="$HOME/core2612/S4_BLINDT"
cd "$ROOT/code"
exec nice -n 10 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
  "$PY" summarize_results.py \
  --metrics "$ROOT/out/metrics/per_series_metrics.csv.gz" \
  --selection "$ROOT/selection/selected_dev_a.csv" \
  --out-dir "$ROOT/out/metrics/grouped"
