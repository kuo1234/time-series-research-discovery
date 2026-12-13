#!/usr/bin/env bash
set -euo pipefail

base="$HOME/core2612/S5_P3"
command="${1:-run}"
case "$command" in
  checks|preflight|run|prepare-devb|evaluate-devb) ;;
  *)
    echo "usage: run_cpu.sh [checks|preflight|run|prepare-devb|evaluate-devb]" >&2
    exit 2
    ;;
esac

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
  "$HOME/vlm4ts_phase_r/venv/bin/python3" code/s5_p3.py "$command"
