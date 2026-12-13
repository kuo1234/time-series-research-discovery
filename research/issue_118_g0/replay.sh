#!/usr/bin/env bash
# Run from repository root with public inputs in raw/. See README.
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${1:-out118}"
python -m unittest discover -s "$HERE" -p 'test_g0.py' -v
python "$HERE/predict.py" --out "$ROOT/predictions"
python "$HERE/score.py" --out "$ROOT/predictions" --dest "$ROOT/results"
python "$HERE/controls.py" --out "$ROOT/predictions" --dest "$ROOT/results"
diff -qr "$HERE/results" "$ROOT/results"
