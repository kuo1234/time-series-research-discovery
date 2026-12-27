#!/usr/bin/env bash
set -euo pipefail
work=$(realpath -m "${1:?supply a scratch directory outside the checkout}")
cd "$(dirname "$0")"
mkdir -p "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -IB verify.py
python3 -IBu predict.py "$work" cal dev
python3 -IBu select_arm.py "$work"
python3 -IBu predict.py "$work" new shift old
python3 -IBu transfer.py "$work" null
python3 -IBu evaluate.py "$work" dev new shift old
python3 -IBu checks.py "$work"
python3 -IBu transfer.py "$work" score
python3 -IBu sensitivity.py "$work"
python3 -IBu guard.py "$work"
python3 -IBu robustness.py "$work"
python3 -IBu shift_trial.py "$work"
python3 -IBu shift_score.py "$work"
python3 -IBu bridge.py "$work"
python3 -IBu last.py "$work"
python3 -IBu last_score.py "$work"
python3 -IBu integrity.py "$work"
python3 -IBu chart.py
python3 -IB verify.py
