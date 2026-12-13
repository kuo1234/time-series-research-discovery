#!/usr/bin/env bash
# Corrected-KB_TARGET key-block re-run on kuo (cross-review finding 1).  Needs authorization.
#   E1_AUTHORIZED_BY="<who/when>" [E1_MAIN_JSON=<main result json>] [E1_BACKBONES=clip,random_vit,dino] bash launch_e1_kb_rerun_kuo.sh
set -euo pipefail
: "${E1_AUTHORIZED_BY:?set E1_AUTHORIZED_BY}"
ROOT="${S6_REPO_ROOT:-$HOME/core2612}"; AGENTS="$ROOT/S6/agents"
PYTHON="${S6_PYTHON:-$HOME/vlm4ts_phase_r/venv/bin/python3}"
SP="${S4LAB_SP:-$ROOT/S4_MAIN/lab_remote/sp}"
WEIGHTS="${S4LAB_WEIGHTS:-$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt}"
available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
[[ -n "$available_gib" && "$available_gib" -ge 20 ]] || { echo "available RAM ${available_gib:-?} GiB < 20" >&2; exit 3; }
[[ -f "$WEIGHTS" ]] || { echo "weights missing" >&2; exit 3; }
export PYTHONPATH="$AGENTS/S6_W0:$AGENTS/S6_E1:$ROOT/S4_MAIN/lab_remote/code${PYTHONPATH:+:$PYTHONPATH}"
export S4LAB_SP="$SP" S4LAB_DEVICE=cuda S4LAB_WEIGHTS="$WEIGHTS"
export S4LAB_CACHE="${S4LAB_CACHE:-$ROOT/S4_MAIN/lab_remote/cache}"
export S4LAB_LEDGER="${S4LAB_LEDGER:-$ROOT/S4_LEDGER/stage4_ledger.jsonl}"
log_dir="$AGENTS/S6_E1/logs"; mkdir -p "$log_dir" "$AGENTS/S6_E1/results"
ts="$(date -u +%Y%m%dT%H%M%SZ)"; cd "$AGENTS/S6_E1"
extra=(); [[ -n "${E1_MAIN_JSON:-}" ]] && extra=(--main-json "$E1_MAIN_JSON")
bb="${E1_BACKBONES:-clip,random_vit,dino}"; tag="${bb//,/_}"
setsid nohup "$PYTHON" run_e1_kb_rerun.py \
  --materials "$AGENTS/S6_W0/materials/S6_material_manifest_v1.csv" \
  --data-dir "${S6_DATA_DIR:-$SP/data/tsbadu/TSB-AD-U}" \
  --output "$AGENTS/S6_E1/results/S6_E1_keyblock_target_fixed.${tag}.json" --backbones "$bb" \
  --authorized-by "$E1_AUTHORIZED_BY" "${extra[@]}" \
  > "$log_dir/e1_kb_rerun_${tag}_${ts}.log" 2>&1 < /dev/null &
echo "Started E1 KB_TARGET re-run PID $!; log: $log_dir/e1_kb_rerun_${ts}.log"
