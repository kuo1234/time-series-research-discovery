#!/usr/bin/env bash
set -euo pipefail
umask 077
work=$(realpath -m "${1:?provide a persistent scratch directory}")
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -IB verify.py
python3 -IB pipeline.py "$work/work"
# Do not open an older seal if a time-limited replay has not finished.
test "$(find "$work/work" -maxdepth 1 -name '*.gz' | wc -l)" = 40
python3 -IB score.py "$work/work"
python3 -IB checks.py "$work/work"
python3 -IB diagnose.py "$work/work"
python3 -IB replicate.py "$work/replica"
python3 -IB replica_score.py "$work/replica"
python3 -IB verify.py
if [[ -n "${2:-}" ]]; then
    python3 -IB public.py "$2"
fi
