#!/usr/bin/env bash
# Full-list/shard launcher. The Python runner independently verifies slot, process
# count, and available RAM; this wrapper owns/releases the shared lock on timeout.
set -euo pipefail
slot="${1:?usage: run_robust_gpu.sh 4|5 [tag]}"
tag="${2:-full}"
list="${3:-e20_list.csv}"
if [[ "$slot" != "4" && "$slot" != "5" ]]; then
  echo "slot must be 4 or 5" >&2
  exit 2
fi
root="$HOME/core2612/S4_ROBUST"
lock="$HOME/core2612/S4_LEDGER/gpu_slot${slot}.lock"
mkdir "$lock" || { echo "slot $slot busy" >&2; exit 1; }
cleanup() {
  rm -f "$lock/owner"
  rmdir "$lock"
}
trap cleanup EXIT
printf 'agent=S4_ROBUST slot=%s utc=%s\n' "$slot" "$(date -u +%FT%TZ)" > "$lock/owner"
cd "$root"
export S4_GPU_LOCK="$lock"
export S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cuda
export S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache"
export S4LAB_LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
export S4LAB_WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
export S4_METRIC_WORKERS=4
timeout --signal=TERM --kill-after=30s 7200s nice -n 10 \
  "$HOME/vlm4ts_phase_r/venv/bin/python3" robust_runner.py --device cuda --tag "$tag" --list "$root/$list"
