#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "usage: run_musc_gpu.sh <slot:4|5> <start> <end> <tag> [list-file]" >&2
  exit 2
fi
slot="$1"
start="$2"
end="$3"
tag="$4"
list_file="${5:-musc_eval_list.csv}"
if [[ "$slot" != "4" && "$slot" != "5" ]]; then
  echo "only shared gpu_slot4/5 are allowed" >&2
  exit 2
fi

cd "$HOME/core2612/S4_MUSC/code"
lock="$HOME/core2612/S4_LEDGER/gpu_slot${slot}.lock"
mkdir "$lock"
trap 'rm -f -- "$lock/owner"; rmdir -- "$lock"' EXIT
printf 'agent=S4_MUSC\nstarted_utc=%s\npid=%s\n' "$(date -u +%FT%TZ)" "$$" > "$lock/owner"

available_gb="$(free -g | awk '$1 == "Mem:" {print $7}')"
if [[ -z "$available_gb" || "$available_gb" -lt 20 ]]; then
  echo "refusing CUDA: free -g available=${available_gb:-unknown} GiB (<20)" >&2
  exit 3
fi
gpu_proc_count="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d' | wc -l | tr -d ' ')"
if [[ "$gpu_proc_count" -ge 6 ]]; then
  echo "refusing CUDA: nvidia-smi compute process count=$gpu_proc_count (>=6)" >&2
  exit 3
fi

export S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cuda
export S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache"
export S4LAB_LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
export S4LAB_WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export S4_MUSC_GPU_LOCK="$lock"
export S4_MUSC_TORCH_THREADS=1
export S4_MUSC_DISTANCE_BATCH=4
export S4_METRIC_WORKERS=2
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

echo "utc=$(date -u +%FT%TZ) slot=$slot available_gb=$available_gb compute_processes=$gpu_proc_count range=$start:$end"
timeout --signal=TERM --kill-after=30s 6900s \
  nice -n 10 "$HOME/vlm4ts_phase_r/venv/bin/python3" musc_ts.py \
  --start "$start" --end "$end" --tag "$tag" --list-file "$list_file" --save-scores
