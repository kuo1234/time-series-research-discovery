#!/bin/bash
set -euo pipefail

cd "$HOME/core2612/S4_CALIB/code"
export S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cpu
export CUDA_VISIBLE_DEVICES=""
export S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache"
export S4LAB_LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
export S4LAB_WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=3
export NUMBA_NUM_THREADS=3
export S4_METRIC_WORKERS=1

PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
nice -n 10 "$PY" repair_cache_misses.py \
  --manifest "$HOME/core2612/S4_CALIB/code/e20_list.csv" \
  --results "$HOME/core2612/S4_CALIB/results"
nice -n 10 "$PY" audit_test_coverage.py \
  --manifest "$HOME/core2612/S4_CALIB/code/e20_list.csv" \
  --audit "$HOME/core2612/S4_CALIB/results/first_pass/full_eligibility_audit.csv" \
  --outdir "$HOME/core2612/S4_CALIB/results/first_pass"
nice -n 10 "$PY" audit_test_coverage.py \
  --manifest "$HOME/core2612/S4_CALIB/code/e20_list.csv" \
  --audit "$HOME/core2612/S4_CALIB/results/full_eligibility_audit.csv" \
  --outdir "$HOME/core2612/S4_CALIB/results"
nice -n 10 "$PY" bootstrap_calibration.py \
  --input "$HOME/core2612/S4_CALIB/results/full_per_series.csv" \
  --audit "$HOME/core2612/S4_CALIB/results/full_eligibility_audit.csv" \
  --outdir "$HOME/core2612/S4_CALIB/results/summary" \
  --nboot 10000
