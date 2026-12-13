#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(train-devb-m5|score-devb)$ ]]; then
  echo "usage: run_devb_gpu.sh train-devb-m5|score-devb" >&2
  exit 2
fi
task="$1"
base="$HOME/core2612/S5_P3"
ledger="$HOME/core2612/S4_LEDGER"

available_gb="$(free -g | awk '/^Mem:/ {print $7}')"
gpu_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {n++} END {print n+0}')"
if (( gpu_processes >= 6 )); then
  echo "GPU not started: $gpu_processes compute processes (must be < 6)" >&2
  exit 3
fi
if (( available_gb < 20 )); then
  echo "GPU not started: free -g available=${available_gb}GB (must be >= 20GB)" >&2
  exit 3
fi

lock=""
for slot in gpu_slot4.lock gpu_slot5.lock; do
  candidate="$ledger/$slot"
  if mkdir "$candidate" 2>/dev/null; then
    lock="$candidate"
    break
  fi
done
if [[ -z "$lock" ]]; then
  echo "GPU not started: both shared slots are occupied" >&2
  exit 3
fi
cleanup() {
  rm -f "$lock/owner"
  rmdir "$lock"
}
trap cleanup EXIT INT TERM
printf 'S5_P3 task=%s start=%s pid=%s\n' \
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
  S4LAB_WEIGHTS=/nonexistent/no_encode_allowed.pt \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  nice -n 10 timeout --signal=TERM --kill-after=30s 3500s \
  "$HOME/vlm4ts_phase_r/venv/bin/python3" "$base/code/s5_p3.py" "$task"
