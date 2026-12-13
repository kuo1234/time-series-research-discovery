#!/usr/bin/env bash
# Launch the E1 scoring run on kuo.  NOT TO BE USED until the main model authorizes the run.
#   E1_AUTHORIZED_BY="<who/when>"  bash launch_e1_kuo.sh
# Holds one gpu_slot lock via run_e1.py (kuo_gpu_slot_guard: owner file, >=20 GiB RAM check).
# CUDA memory fraction: lab.enc() fixes 0.08 (the default); check that the total of all
# processes stays <= 0.9 before launching.
set -euo pipefail
: "${E1_AUTHORIZED_BY:?set E1_AUTHORIZED_BY to name who authorized this scoring run}"
ROOT="${S6_REPO_ROOT:-$HOME/core2612}"
AGENTS="$ROOT/S6/agents"
PYTHON="${S6_PYTHON:-$HOME/vlm4ts_phase_r/venv/bin/python3}"
SP="${S4LAB_SP:-$ROOT/S4_MAIN/lab_remote/sp}"
WEIGHTS="${S4LAB_WEIGHTS:-$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt}"
available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing E1 GPU work: free -g available must be >=20 GiB (found ${available_gib:-unknown})." >&2
  exit 3
fi
[[ -f "$WEIGHTS" ]] || { echo "weights missing: $WEIGHTS" >&2; exit 3; }
export PYTHONPATH="$AGENTS/S6_W0:$AGENTS/S6_E1:$ROOT/S4_MAIN/lab_remote/code${PYTHONPATH:+:$PYTHONPATH}"
export S4LAB_SP="$SP" S4LAB_DEVICE=cuda S4LAB_WEIGHTS="$WEIGHTS"
export S4LAB_CACHE="${S4LAB_CACHE:-$ROOT/S4_MAIN/lab_remote/cache}"
export S4LAB_LEDGER="${S4LAB_LEDGER:-$ROOT/S4_LEDGER/stage4_ledger.jsonl}"
log_dir="$AGENTS/S6_E1/logs"; mkdir -p "$log_dir" "$AGENTS/S6_E1/results"
ts="$(date -u +%Y%m%dT%H%M%SZ)"
cd "$AGENTS/S6_E1"
setsid nohup "$PYTHON" run_e1.py \
  --materials "$AGENTS/S6_W0/materials/S6_material_manifest_v1.csv" \
  --data-dir "${S6_DATA_DIR:-$SP/data/tsbadu/TSB-AD-U}" \
  --output "$AGENTS/S6_E1/results/S6_E1_scores_analysis.json" \
  --authorized-by "$E1_AUTHORIZED_BY" \
  > "$log_dir/e1_${ts}.log" 2>&1 < /dev/null &
echo "Started E1 with PID $!; log: $log_dir/e1_${ts}.log"
