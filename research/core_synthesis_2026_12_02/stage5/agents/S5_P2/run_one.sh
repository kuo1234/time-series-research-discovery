#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 1 && "$1" == "smoke" ]]; then
  task="smoke"
  args=("smoke")
elif [[ $# -eq 1 && "$1" == "train_devb" ]]; then
  task="train_devb_M5b"
  args=("train_devb")
elif [[ $# -eq 1 && "$1" == "score_devb" ]]; then
  task="score_devb_frozen_M5b"
  args=("score_devb")
elif [[ $# -eq 2 && "$1" =~ ^[1-5]$ && "$2" =~ ^(M5|M5b|M6)$ ]]; then
  fold="$1"
  model="$2"
  task="fold=${fold} model=${model}"
  args=("train" --fold "$fold" --model "$model")
else
  echo "usage: run_one.sh smoke | FOLD M5|M5b|M6 | train_devb | score_devb" >&2
  exit 2
fi

base="$HOME/core2612/S5_P2"
ledger="$HOME/core2612/S4_LEDGER"
available_gb="$(free -g | awk '/^Mem:/ {print $7}')"
gpu_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {n++} END {print n+0}')"
if (( gpu_processes >= 6 )); then
  echo "GPU not started: $gpu_processes compute processes (must be < 6)"
  exit 3
fi
if (( available_gb < 20 )); then
  echo "GPU not started: free -g available=${available_gb}GB (must be >= 20GB)"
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
  echo "GPU not started: both shared slots are occupied"
  exit 3
fi
cleanup() {
  rm -f "$lock/owner"
  rmdir "$lock"
}
trap cleanup EXIT INT TERM
printf 'S5_P2 task=%s start=%s pid=%s\n' \
  "$task" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$$" > "$lock/owner"

# Recheck after acquiring the shared slot.
available_gb="$(free -g | awk '/^Mem:/ {print $7}')"
gpu_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {n++} END {print n+0}')"
if (( gpu_processes >= 6 )); then
  echo "GPU not started after lock: $gpu_processes compute processes (must be < 6)"
  exit 3
fi
if (( available_gb < 20 )); then
  echo "GPU not started after lock: free -g available=${available_gb}GB (must be >= 20GB)"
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
  "$HOME/vlm4ts_phase_r/venv/bin/python3" "$base/code/s5_p2.py" "${args[@]}"
