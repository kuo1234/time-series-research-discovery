#!/usr/bin/env bash
# E-LAYER Stage A on ssh:kuo (owner-authorised 2026-11-03; seal then run, joint review afterwards).
set -euo pipefail
MODE=$1; RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); P=$RUN/elayer_A; mkdir -p "$P"
source "$RUN/venv/bin/activate"
tar xzf elayer_bundle.tgz; sha256sum -c SHA256SUMS
if [ "$MODE" = smoke ]; then
  python elayer_score.py "$RUN" "$P/smoke" 3500 elayer_A smoke 2>&1 | grep -v -i warn | tail -2
else
  python elayer_score.py "$RUN" "$P/score" 3500 elayer_A run > score.log 2>&1 || { tail -20 score.log; exit 7; }
  tail -1 score.log
  python elayer_metrics.py "$RUN" "$P/score" "$WD/ec_per_series.csv" "$P/metrics" > metrics.log 2>&1 || { tail -20 metrics.log; exit 8; }
  cp "$P/score/gate.json" "$P/score/score_info.json" "$P/score/scores_manifest.json" "$P/metrics/elayer_A_result.json" "$P/metrics/elayer_A_per_series.csv" "$WD/"; tail -3 metrics.log
fi
