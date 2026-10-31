#!/usr/bin/env bash
# MM-2 ad-hoc real-data pilot on ssh:kuo (owner request 2026-10-31). Read data only: A3, NABDEV, A4, NABU (all used before).
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); OUT=$WD/out; mkdir -p "$OUT"; source "$RUN/venv/bin/activate"
tar xzf mm2_bundle.tgz; sha256sum mm_common.py mm_score.py mm2_real.py mm2_metrics.py mm2_predictions.md > "$OUT/SHA256SUMS"
python mm2_real.py "$RUN" "$WD" "$OUT" > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
python mm2_metrics.py "$RUN" "$OUT" > "$OUT/metrics.log" 2>&1 || { tail -30 "$OUT/metrics.log"; exit 8; }
tar czf mm2_out.tgz -C "$WD" --exclude='out/scores' out; ls -lh mm2_out.tgz
