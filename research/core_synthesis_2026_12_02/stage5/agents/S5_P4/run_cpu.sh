#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(checks|fidelity|prepare|unit-checks|evaluate)$ ]]; then
  echo "usage: run_cpu.sh checks|fidelity|prepare|unit-checks|evaluate" >&2
  exit 2
fi

base="$HOME/core2612/S5_P4"
cd "$base"
env \
  CUDA_VISIBLE_DEVICES= \
  S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp" \
  S4LAB_DEVICE=cpu \
  S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache" \
  S4LAB_LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl" \
  S4LAB_WEIGHTS=/nonexistent/no_encode_allowed.pt \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  nice -n 10 timeout --signal=TERM --kill-after=30s 7200s \
  "$HOME/vlm4ts_phase_r/venv/bin/python3" code/s5_p4.py "$1"
