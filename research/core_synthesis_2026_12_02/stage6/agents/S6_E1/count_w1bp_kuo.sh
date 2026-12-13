#!/usr/bin/env bash
# CPU-only W1b' pre-run count on kuo (renderer + geometry; no model, no GPU, no slot needed).
set -euo pipefail
ROOT="$HOME/core2612"
AGENTS="$ROOT/S6/agents"
export S4LAB_SP="$ROOT/S4_MAIN/lab_remote/sp" S4LAB_DEVICE=cpu
export S4LAB_CACHE="$ROOT/S4_MAIN/lab_remote/cache" S4LAB_LEDGER=/tmp/e1_count_unused_ledger.jsonl
export S4LAB_WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export PYTHONPATH="$AGENTS/S6_W0:$AGENTS/S6_E1:$ROOT/S4_MAIN/lab_remote/code"
cd "$AGENTS/S6_E1"
"$HOME/vlm4ts_phase_r/venv/bin/python3" count_w1bp.py \
  --materials "$AGENTS/S6_W0/materials/S6_material_manifest_v1.csv" \
  --data-dir "$S4LAB_SP/data/tsbadu/TSB-AD-U" \
  --output "$AGENTS/S6_E1/results/S6_E1_W1bp_precount.json"
