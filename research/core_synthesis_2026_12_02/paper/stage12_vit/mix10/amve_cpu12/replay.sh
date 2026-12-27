#!/usr/bin/env bash
set -euo pipefail
: "${1:?Give an independent writable work directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$1"
work=$(realpath "$1")
cd "$(dirname "$0")"
python3 -IB verify.py
python3 -IB panels.py "$work"
python3 -IB seal.py "$work"
python3 -IB retention.py "$work"
python3 -IB evaluate.py "$work"
python3 -IB reference_sensitivity.py "$work"
python3 -IB challenge.py "$work/post"
python3 -IB answer.py "$work"
python3 -IB second_replay.py "$work"
python3 -IB check_answer.py "$work"
python3 -IB return_floor.py "$work"
python3 -IB reserve12.py "$work"
python3 -IB reserve_eval.py "$work"
python3 -IB mix_check.py "$work"
python3 -IB smoke.py
python3 -IB figure.py
python3 -IB verify.py
