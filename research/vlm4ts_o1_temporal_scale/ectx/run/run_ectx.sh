#!/usr/bin/env bash
# E-CTX-0 v1 run on ssh:kuo. MODE=pre: CPU generation + structural gates + 4-image GPU smoke (shapes only).
# MODE=gpu: one-shot scoring (claim file) + pre-registered analysis. Owner authorisation 2026-11-03 (see E_CTX_RUN_RECORD.md).
set -euo pipefail
MODE=$1; RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); P=$RUN/ectx0_v1; mkdir -p "$P"; export MPLBACKEND=Agg
source "$RUN/venv/bin/activate"
tar xzf ectx_bundle.tgz; sha256sum -c SHA256SUMS
if [ "$MODE" = pre ]; then
  if [ -e "$P/gen/gen_manifest.json" ]; then echo GEN_EXISTS; exit 3; fi
  python ectx_gen.py "$RUN" "$P/gen" > gen.log 2>&1 || { tail -5 gen.log; exit 6; }
  tail -1 gen.log; cp "$P/gen/gen_manifest.json" "$WD/"
  python ectx_score.py "$RUN" "$P/gen" "$P/smoke" 3000 smoke > smoke.log 2>&1 || { tail -20 smoke.log; exit 7; }
  tail -1 smoke.log
else
  python ectx_score.py "$RUN" "$P/gen" "$P/score" 3000 run > score.log 2>&1 || { tail -20 score.log; exit 7; }
  tail -2 score.log
  python ectx_analyze.py "$P/gen" "$P/score" "$P/ana" > ana.log 2>&1 || { tail -20 ana.log; exit 8; }
  cp "$P/score/gate_a0.json" "$P/score/score_info.json" "$P/ana/ectx_result.json" "$WD/"; tail -3 ana.log
fi
