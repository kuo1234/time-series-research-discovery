#!/usr/bin/env bash
# S6-A12 runs on kuo.  usage: E1_AUTHORIZED_BY="..." bash launch_e1_a12_kuo.sh decomp|keyblock
# Owner rules (2026-12-10): no 20 GiB gate (>= 6 GiB to start); slot lock as usual (waits for a free
# slot, up to E1_WAIT_HOURS, default 12); CUDA fraction 0.08 (<= 0.25); batch size 8.
set -euo pipefail
kind="${1:?decomp|keyblock}"
: "${E1_AUTHORIZED_BY:?set E1_AUTHORIZED_BY}"
ROOT="${S6_REPO_ROOT:-$HOME/core2612}"; AGENTS="$ROOT/S6/agents"
PYTHON="${S6_PYTHON:-$HOME/vlm4ts_phase_r/venv/bin/python3}"
SP="${S4LAB_SP:-$ROOT/S4_MAIN/lab_remote/sp}"
WEIGHTS="${S4LAB_WEIGHTS:-$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt}"
avail="$(free -g | awk '/^Mem:/ {print $7}')"
[[ -n "$avail" && "$avail" -ge 6 ]] || { echo "available RAM ${avail:-?} GiB < 6 (OOM floor)" >&2; exit 3; }
[[ -f "$WEIGHTS" ]] || { echo "weights missing" >&2; exit 3; }
export PYTHONPATH="$AGENTS/S6_W0:$AGENTS/S6_E1:$ROOT/S4_MAIN/lab_remote/code${PYTHONPATH:+:$PYTHONPATH}"
export S4LAB_SP="$SP" S4LAB_DEVICE=cuda S4LAB_WEIGHTS="$WEIGHTS"
export S4LAB_CACHE="${S4LAB_CACHE:-$ROOT/S4_MAIN/lab_remote/cache}"
export S4LAB_LEDGER="${S4LAB_LEDGER:-$ROOT/S4_LEDGER/stage4_ledger.jsonl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
log_dir="$AGENTS/S6_E1/logs"; mkdir -p "$log_dir" "$AGENTS/S6_E1/results"
ts="$(date -u +%Y%m%dT%H%M%SZ)"; cd "$AGENTS/S6_E1"
common=(--materials "$AGENTS/S6_W0/materials/S6_material_manifest_v1.csv" --data-dir "${S6_DATA_DIR:-$SP/data/tsbadu/TSB-AD-U}" --authorized-by "$E1_AUTHORIZED_BY" --wait-hours "${E1_WAIT_HOURS:-12}")
case "$kind" in
  decomp)
    cmd=("$PYTHON" run_e1_a12.py "${common[@]}" --output "$AGENTS/S6_E1/results/S6_E1_a12_decomp_tracking_seamx.json" \
         --tracking "$AGENTS/S6_E1/results/S6_E1_a12_tracking.npz" --main-json "$AGENTS/S6_E1/results/S6_E1_scores_analysis.main_run.json") ;;
  keyblock)
    cmd=("$PYTHON" run_e1_a12_keyblock.py "${common[@]}" --backbones "${E1_BACKBONES:-clip,dino,random_vit13,random_vit14}" \
         --output "$AGENTS/S6_E1/results/S6_E1_a12_keyblock_${E1_TAG:-all}.json") ;;
  *) echo "unknown kind $kind" >&2; exit 2 ;;
esac
setsid nohup "${cmd[@]}" > "$log_dir/e1_a12_${kind}_${E1_TAG:-all}_${ts}.log" 2>&1 < /dev/null &
echo "Started A12 $kind PID $!; log: $log_dir/e1_a12_${kind}_${E1_TAG:-all}_${ts}.log"
