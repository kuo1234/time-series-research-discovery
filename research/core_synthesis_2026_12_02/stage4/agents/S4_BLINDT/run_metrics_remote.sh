#!/bin/bash
set -euo pipefail

PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
ROOT="$HOME/core2612/S4_BLINDT"
SELECTION="$ROOT/selection/selected_dev_a.csv"
"$PY" -c 'import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); assert d.split.eq("DEV-A").all(); assert d.group_id.is_unique' "$SELECTION"
IDS="$("$PY" -c 'import pandas as pd,sys; print(" ".join(pd.read_csv(sys.argv[1])["id"].astype(str)))' "$SELECTION")"

cd "$ROOT/code"
exec nice -n 10 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMBA_NUM_THREADS=6 \
  "$PY" blindt_metrics.py \
  --manifest "$HOME/core2612/S4_BENCH/data/dev_series_v1.csv" \
  --data-dir "$HOME/core2612/S4_BENCH/data/series" \
  --vit-dir "$ROOT/out/vit4ts" \
  --baseline-dir "$ROOT/out/baselines" \
  --candidate-dir "$ROOT/out/candidates" \
  --out-dir "$ROOT/out/metrics" \
  --ids $IDS
