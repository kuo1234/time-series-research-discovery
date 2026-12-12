#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: run_a1_gpu.sh {descriptive-dev|resume-descriptive-dev|resume-postprocess-dev|full-egr|fixed-scores|external-score}" >&2
  exit 2
fi
phase="$1"
case "$phase" in
  descriptive-dev|resume-descriptive-dev|resume-postprocess-dev|full-egr|fixed-scores|external-score) ;;
  *) echo "unknown A1 phase: $phase" >&2; exit 2 ;;
esac

base="$HOME/core2612/S5_P4"
ledger="$HOME/core2612/S4_LEDGER"
weights="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"

available_gb="$(free -g | awk '/^Mem:/ {print $7}')"
gpu_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {n++} END {print n+0}')"
if (( available_gb < 20 )); then
  echo "A1 GPU not started: available=${available_gb}GB (must be >=20GB)" >&2
  exit 3
fi
if (( gpu_processes >= 6 )); then
  echo "A1 GPU not started: $gpu_processes compute processes (must be <6)" >&2
  exit 3
fi

lock=""
for slot in 0 1 2 3; do
  candidate="$ledger/gpu_slot${slot}.lock"
  if mkdir "$candidate" 2>/dev/null; then
    lock="$candidate"
    break
  fi
done
if [[ -z "$lock" ]]; then
  echo "A1 GPU not started: all permitted slots 0..3 are occupied" >&2
  exit 3
fi
cleanup() {
  rm -f "$lock/owner"
  rmdir "$lock"
}
trap cleanup EXIT INT TERM
printf 'S5_P4 A1 phase=%s start=%s pid=%s\n' \
  "$phase" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$$" > "$lock/owner"

available_gb="$(free -g | awk '/^Mem:/ {print $7}')"
gpu_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {n++} END {print n+0}')"
if (( available_gb < 20 )) || (( gpu_processes >= 6 )); then
  echo "A1 GPU not started after lock: available=${available_gb}GB processes=${gpu_processes}" >&2
  exit 3
fi
if [[ "$phase" == fixed-scores && ! -f "$weights" ]]; then
  echo "A1 Stage-4 FIXED weights unavailable" >&2
  exit 3
fi

cd "$base"
weights_env=/nonexistent/no_encode_allowed.pt
if [[ "$phase" == fixed-scores ]]; then
  weights_env="$weights"
fi
timeout_seconds=21600
script=code/s5_p4_a1_dev.py
script_args=("$phase")
if [[ "$phase" == fixed-scores ]]; then
  script=code/s5_p4_a1_fixed.py
  script_args=()
elif [[ "$phase" == external-score ]]; then
  script=code/s5_p4_a1_external.py
  script_args=()
fi
env \
  S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp" \
  S4LAB_DEVICE=cuda \
  S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache" \
  S4LAB_LEDGER="$ledger/stage4_ledger.jsonl" \
  S4LAB_WEIGHTS="$weights_env" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  nice -n 10 timeout --signal=TERM --kill-after=60s "$timeout_seconds" \
  "$HOME/vlm4ts_phase_r/venv/bin/python3" "$script" "${script_args[@]}"
