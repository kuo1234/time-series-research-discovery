#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: run_musc_cpu.sh <start> <end> <tag> <list-file>" >&2
  exit 2
fi
start="$1"
end="$2"
tag="$3"
list_file="$4"

cd "$HOME/core2612/S4_MUSC/code"
export S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cpu
export S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache"
export S4LAB_LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
export S4LAB_WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export S4_MUSC_TORCH_THREADS=3
export S4_MUSC_DISTANCE_BATCH=4
export S4_METRIC_WORKERS=1
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

echo "utc=$(date -u +%FT%TZ) device=cpu threads=torch:${S4_MUSC_TORCH_THREADS},metrics:${S4_METRIC_WORKERS} range=$start:$end list=$list_file"
timeout --signal=TERM --kill-after=30s 6900s \
  nice -n 10 "$HOME/vlm4ts_phase_r/venv/bin/python3" musc_ts.py \
  --start "$start" --end "$end" --tag "$tag" --list-file "$list_file" --save-scores
