#!/bin/bash
set -euo pipefail

PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
ROOT="$HOME/core2612/S4_BLINDT"
SELECTION="$ROOT/selection/selected_dev_a.csv"
"$PY" -c 'import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); assert d.split.eq("DEV-A").all(); assert d.group_id.is_unique' "$SELECTION"
EXTRA_ARGS=()
if [[ "${NO_FUSION:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--without-fusion)
fi

cd "$ROOT/code"
exec nice -n 10 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
  "$PY" dev_a_candidates.py \
  --selection "$SELECTION" \
  --data-dir "$HOME/core2612/S4_BENCH/data/series" \
  --baseline-dir "$ROOT/out/baselines" \
  --vit-dir "$ROOT/out/vit4ts" \
  --out-dir "$ROOT/out/candidates" \
  "${EXTRA_ARGS[@]}"
