#!/usr/bin/env bash
set -euo pipefail

task="${1:-}"
case "$task" in
  s5_p4_incart_remaining.py|s5_p4_mcm_prepare.py|s5_p4_mcm_resume.py) ;;
  *)
    echo "Usage: $0 {s5_p4_incart_remaining.py|s5_p4_mcm_prepare.py|s5_p4_mcm_resume.py}" >&2
    exit 2
    ;;
esac

base="$HOME/core2612/S5_P4"
ledger="$HOME/core2612/S4_LEDGER"
weights="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
if [[ ! -f "$weights" ]]; then
  echo "GPU not started: registered encoder weights are missing" >&2
  exit 3
fi

available_gb="$(free -g | awk '/^Mem:/ {print $7}')"
gpu_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {n++} END {print n+0}')"
if (( gpu_processes >= 6 )); then
  echo "GPU not started: $gpu_processes compute processes (must be < 6)" >&2
  exit 3
fi
if (( available_gb < 20 )); then
  echo "GPU not started: available=${available_gb}GB (must be >= 20GB)" >&2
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
  echo "GPU not started: all permitted P4 slots 0..3 are occupied" >&2
  exit 3
fi
cleanup() {
  rm -f "$lock/owner"
  rmdir "$lock"
}
trap cleanup EXIT INT TERM
printf 'S5_P4 task=%s start=%s pid=%s\n' \
  "$task" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$$" > "$lock/owner"

available_gb="$(free -g | awk '/^Mem:/ {print $7}')"
gpu_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {n++} END {print n+0}')"
if (( gpu_processes >= 6 )) || (( available_gb < 20 )); then
  echo "GPU not started after lock: processes=${gpu_processes}, available=${available_gb}GB" >&2
  exit 3
fi

cd "$base"
env \
  S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp" \
  S4LAB_DEVICE=cuda \
  S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache" \
  S4LAB_LEDGER="$ledger/stage4_ledger.jsonl" \
  S4LAB_WEIGHTS="$weights" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  nice -n 10 timeout --signal=TERM --kill-after=30s 3500s \
  "$HOME/vlm4ts_phase_r/venv/bin/python3" "code/$task"
