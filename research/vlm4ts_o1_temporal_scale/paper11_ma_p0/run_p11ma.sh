#!/usr/bin/env bash
# PAPER11-MA-P0 one-shot run on ssh:kuo (Gate 2; requires explicit owner authorization). 0 CLIP encode.
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); OUT=$RUN/p11ma_20261109; P11=$RUN/p11_20261109/score
MM2=/home/p76141495/.claude-science-scratch/.claude-science/jobs/bc986ee3-c2ae-4e6c-89c0-062be727272e/out
source "$RUN/venv/bin/activate"; mkdir -p "$OUT"
sha256sum -c SHA256SUMS_SEAL --quiet || { echo SEAL_MISMATCH; exit 9; }
python p11ma_score.py "$RUN" "$OUT/score" "$P11" "$MM2" "$WD/man/p11_series_manifest.csv" > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
python p11ma_metrics.py "$RUN" "$OUT/score" "$OUT/metrics" "$WD/man/p11_series_manifest.csv" "$WD/ref" > "$OUT/metrics.log" 2>&1 || { tail -30 "$OUT/metrics.log"; exit 8; }
tail -3 "$OUT/metrics.log"
