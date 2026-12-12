#!/usr/bin/env bash
set -euo pipefail
tag="${1:-full}"
list="${2:-e20_list.csv}"
mode="${3:-full}"
cd "$HOME/core2612/S4_ROBUST"
export S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cpu
export S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache"
export S4LAB_LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
export S4LAB_WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
export S4_METRIC_WORKERS=4
args=(--device cpu --tag "$tag" --list "$HOME/core2612/S4_ROBUST/$list")
if [[ "$mode" == "pilot" ]]; then
  args+=(--pilot)
elif [[ "$mode" != "full" ]]; then
  echo "mode must be full or pilot" >&2
  exit 2
fi
exec nice -n 10 "$HOME/vlm4ts_phase_r/venv/bin/python3" robust_runner.py "${args[@]}"
