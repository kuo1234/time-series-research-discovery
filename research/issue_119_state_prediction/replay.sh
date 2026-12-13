#!/usr/bin/env bash
# Run from repository root with the two public inputs in raw/.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${1:-out119}"
python -m unittest discover -s "$HERE" -p 'test_state.py' -v
python "$HERE/predict.py" --out "$ROOT"
python "$HERE/score.py" --out "$ROOT" --dest "$ROOT/results"
python "$HERE/synthetic.py" --dest "$ROOT/results"
python "$HERE/day_swap.py" --dest "$ROOT/results"
if [ -n "${2:-}" ]; then
    cmp "$2/receipt.json" "$ROOT/receipt.json"
    diff -qr "$2/results" "$ROOT/results"
    echo "All prediction hashes and result tables match."
fi
