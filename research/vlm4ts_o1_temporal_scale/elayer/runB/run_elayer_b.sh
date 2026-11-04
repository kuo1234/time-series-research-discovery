#!/usr/bin/env bash
# E-LAYER Stage B on ssh:kuo (owner-authorised; amendment A2). MODE: b0v3 | render | run
set -euo pipefail
MODE=$1; RUN=$HOME/vlm4ts_phase_r; P=$RUN/elayer_B; E=$P/E; WD=$(pwd); export MPLBACKEND=Agg
source "$RUN/venv/bin/activate"
if [ "$MODE" = b0v3 ]; then
  sha256sum -c SHA256SUMS_B0v3
  if [ -e "$P/b0v3/audit.json" ]; then echo B0V3_EXISTS; exit 3; fi
  python elayer_b0_audit_v3.py "$RUN" "$P/b0v3" > b0v3.log 2>&1 || { tail -20 b0v3.log; exit 6; }
  tail -1 b0v3.log; cp "$P/b0v3/audit.json" audit_v3.json
elif [ "$MODE" = render ]; then
  if [ -e "$E/VLM4TS/results" ]; then echo RENDER_EXISTS; exit 3; fi
  mkdir -p "$E/VLM4TS/data"; cp -r "$RUN/VLM4TS/src" "$E/VLM4TS/src"; cp -r "$P/b0v3/render/data/raw" "$E/VLM4TS/data/raw"
  test ! -e "$E/VLM4TS/data/raw/anomalies.csv"
  DS=$(python -c "import pandas as pd;print(' '.join(pd.read_csv('$E/VLM4TS/data/raw/datasets_multivariate.csv',header=None)[0].str.strip()))")
  pids=(); for D in $DS; do (cd "$E/VLM4TS/src/preprocessing" && python preprocess.py --dataset_name "$D") > "render_$D.log" 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p; done
  find "$E/VLM4TS/results" -name "*_line_img.npy" | wc -l
else
  sha256sum -c SHA256SUMS_B
  python elayer_b_score.py "$RUN" "$E" "$P/b0v3/audit.json" "$P/score" 25000 elayer_B > score.log 2>&1 || { tail -20 score.log; exit 7; }
  tail -1 score.log
  python elayer_b_metrics.py "$RUN" "$P/b0v3" "$P/score" "$P/metrics" > metrics.log 2>&1 || { tail -20 metrics.log; exit 8; }
  cp "$P/score/gate.json" "$P/score/score_info.json" "$P/score/scores_manifest.json" "$P/metrics/elayer_B_result.json" "$P/metrics/elayer_B_per_series.csv" .; tail -2 metrics.log
fi
