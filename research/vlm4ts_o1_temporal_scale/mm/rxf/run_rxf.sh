#!/usr/bin/env bash
# RX_far one-shot GPU patch matching on ssh:kuo (owner grant 2026-11-01). 0 encodes, no VLM, no new data, no tuning.
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); OUT=$WD/out; TOK=$RUN/mmd_tokens_w240
MMD=/home/p76141495/.claude-science-scratch/.claude-science/jobs/abde0a0c-17ba-46f0-8398-232e36b4fd85/out
mkdir -p "$OUT"; source "$RUN/venv/bin/activate"; tar xzf rxf_bundle.tgz
sha256sum mm_common.py mm_score.py mmd_metrics.py rxf_sets.py rxf_score.py rxf_metrics.py rxf_predictions.md run_rxf.sh > "$OUT/SHA256SUMS"
python test_rxf_sets.py mmd_score.py > "$OUT/contract.log" 2>&1 || { cat "$OUT/contract.log"; exit 5; }
python rxf_score.py "$RUN" "$MMD" "$OUT" "$TOK" > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
python rxf_metrics.py "$RUN" "$OUT" "$MMD" > "$OUT/metrics.log" 2>&1 || { tail -30 "$OUT/metrics.log"; exit 8; }
tar czf rxf_out.tgz -C "$WD" --exclude='out/scores' out; ls -lh rxf_out.tgz
