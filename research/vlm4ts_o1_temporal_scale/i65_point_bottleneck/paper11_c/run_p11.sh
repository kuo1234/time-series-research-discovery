#!/usr/bin/env bash
# PAPER11-C one-shot run on ssh:kuo (requires explicit owner authorization; see PAPER11_C_BENCH_PROTOCOL_v1.md).
# Stage 1 score (GPU, label-free) -> Stage 2 metrics (CPU, opens labels only after gate DONE + score sha re-check).
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); OUT=$RUN/p11_20261109; TOK=$RUN/p11_tokens_w240
MM2=/home/p76141495/.claude-science-scratch/.claude-science/jobs/bc986ee3-c2ae-4e6c-89c0-062be727272e/out
source "$RUN/venv/bin/activate"; mkdir -p "$OUT"
sha256sum -c SHA256SUMS_SEAL_A1 --quiet || { echo SEAL_MISMATCH; exit 9; }
python p11_score.py "$RUN" "$OUT/score" "$TOK" "$MM2" "$WD/man/p11_series_manifest.csv" "$WD/mg0_vectors_manifest.json" > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
python p11_metrics.py "$RUN" "$OUT/score" "$OUT/metrics" "$WD/man/p11_series_manifest.csv" "$WD/ref" > "$OUT/metrics.log" 2>&1 || { tail -30 "$OUT/metrics.log"; exit 8; }
tail -3 "$OUT/metrics.log"
