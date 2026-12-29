#!/usr/bin/env bash
set -euo pipefail
work=$(realpath -m "${1:?supply a scratch directory outside the checkout}")
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$work"
python3 -IB verify.py
python3 -IBu generate.py "$work" cal dev devgain prior
python3 -IBu decide.py "$work" dev devgain
python3 -IBu decide.py "$work" select
panels=(fresh gain wide echo reverse twins twinsgain)
python3 -IBu generate.py "$work" "${panels[@]}"
python3 -IBu commitments.py "$work" prior "${panels[@]}"
python3 -IBu score.py "$work" prior "${panels[@]}"
python3 -IBu audit.py "$work"
python3 -IBu additional.py "$work"
python3 -IBu reserve.py "$work"
python3 -IBu reserve_score.py "$work"
python3 -IBu bounds.py "$work"
python3 -IBu sensitivity.py "$work"
python3 -IBu fixed.py "$work"
python3 -IBu sparse.py "$work"
python3 -IBu sparse_score.py "$work"
python3 -IBu integrity.py "$work"
python3 -IBu chart.py
python3 -IB verify.py
