#!/usr/bin/env bash
set -euo pipefail
ROOT="$HOME/core2612/S4_LEARN"
LOCK="$HOME/core2612/S4_LEDGER/gpu_slot5.lock"
mkdir "$LOCK"
printf 'S4_LEARN\n%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK/owner"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK"' EXIT
cd "$ROOT"
mkdir -p "$ROOT/tmp/matplotlib"
export MPLCONFIGDIR="$ROOT/tmp/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
nice -n 10 env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMBA_NUM_THREADS=6 "$PY" s4_learn.py evaluate
