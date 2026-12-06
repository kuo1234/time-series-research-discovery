#!/bin/bash
set -euo pipefail

PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
ROOT="$HOME/core2612/S4_BLINDT"
SELECTION="$ROOT/selection/selected_dev_a.csv"
"$PY" -c 'import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); assert d.split.eq("DEV-A").all(); assert d.group_id.is_unique' "$SELECTION"
IDS="$("$PY" -c 'import pandas as pd; print(" ".join(pd.read_csv("'"$ROOT"'/selection/selected_dev_a.csv")["id"].tolist()))')"

cd "$ROOT/code"
exec nice -n 10 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMBA_NUM_THREADS=6 \
  "$PY" blindt_baselines.py \
  --manifest "$HOME/core2612/S4_BENCH/data/dev_series_v1.csv" \
  --data-dir "$HOME/core2612/S4_BENCH/data/series" \
  --out-dir "$ROOT/out/baselines" \
  --ids $IDS \
  --methods MatrixProfile Sub_PCA POLY IForest
