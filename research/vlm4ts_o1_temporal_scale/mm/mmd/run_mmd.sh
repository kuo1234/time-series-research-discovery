#!/usr/bin/env bash
# MM-D one-shot GPU diagnostic on ssh:kuo (owner grant 2026-10-31). Encode cap 6,917 (A3+NABDEV+NABU). No VLM, no new data.
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); OUT=$WD/out; TOK=$RUN/mmd_tokens_w240
MM2=/home/p76141495/.claude-science-scratch/.claude-science/jobs/bc986ee3-c2ae-4e6c-89c0-062be727272e/out/scores
mkdir -p "$OUT"; source "$RUN/venv/bin/activate"; tar xzf mmd_bundle.tgz
sha256sum mm_common.py mm_score.py mmd_score.py mmd_metrics.py mmd_predictions.md > "$OUT/SHA256SUMS"
python mmd_score.py "$RUN" "$MM2" "$OUT" "$TOK" > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
python mmd_metrics.py "$RUN" "$OUT" > "$OUT/metrics.log" 2>&1 || { tail -30 "$OUT/metrics.log"; exit 8; }
cp "$OUT/token_manifest.json" "$TOK/token_manifest.json"
tar czf mmd_out.tgz -C "$WD" --exclude='out/scores' out; ls -lh mmd_out.tgz; du -sh "$TOK"
