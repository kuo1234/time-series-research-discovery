#!/usr/bin/env bash
# MM-R CPU-only reconciliation on ssh:kuo (owner-approved 2026-10-31, PR #50 review 5723183999). No model/GPU/API calls.
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; MO=/home/p76141495/.claude-science-scratch/.claude-science/jobs/bc986ee3-c2ae-4e6c-89c0-062be727272e/out
source "$RUN/venv/bin/activate"; export CUDA_VISIBLE_DEVICES=""
sha256sum mmr_vus.py > SHA256SUMS
python mmr_vus.py "$RUN" "$MO" out > vus.log 2>&1 || { tail -20 vus.log; exit 7; }
ls -l out; tail -2 vus.log
