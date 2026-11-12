#!/usr/bin/env bash
# PAPER11-SCALE-P0 one-shot run on ssh:kuo (requires explicit owner authorization). 0 CLIP encode.
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); OUT=$RUN/p11sc_20261109; P11=$RUN/p11_20261109/score
source "$RUN/venv/bin/activate"; mkdir -p "$OUT"
sha256sum -c SHA256SUMS_SEAL --quiet || { echo SEAL_MISMATCH; exit 9; }
python p11sc_score.py "$RUN" "$OUT/score" "$P11" "$WD/man/p11_series_manifest.csv" > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
python p11sc_metrics.py "$RUN" "$OUT/score" "$OUT/metrics" "$WD/man/p11_series_manifest.csv" "$WD/ref" > "$OUT/metrics.log" 2>&1 || { tail -30 "$OUT/metrics.log"; exit 8; }
tail -3 "$OUT/metrics.log"
