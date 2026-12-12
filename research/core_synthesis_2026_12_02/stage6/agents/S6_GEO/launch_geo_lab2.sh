#!/usr/bin/env bash
# Environment for every S6_GEO python entry point on lab2 (source this, or use:  launch_geo_lab2.sh <script.py> [args]).
# Shared host: CPU threads are pinned low, CUDA memory capped inside geo_run.py (0.30 x 46 GB ~ 13.8 GB < 18 GB).
set -euo pipefail
GEO_HOME="${GEO_HOME:-$HOME/geo_pilot}"
export GEO_ROOT="$GEO_HOME/core2612"
export S4LAB_SP="$GEO_ROOT/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cuda
export S4LAB_WEIGHTS="$GEO_HOME/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export S4LAB_CACHE="$GEO_HOME/lab_cache"        # fresh, empty: never read; geo_run does not call lab.tokens()
export S4LAB_LEDGER="$GEO_HOME/ledger/geo_ledger.jsonl"
export PYTHONPATH="$GEO_HOME/pylib${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
CODE="$GEO_HOME/research/core_synthesis_2026_12_02/stage6/agents/S6_GEO"
mkdir -p "$S4LAB_CACHE" "$(dirname "$S4LAB_LEDGER")"
if [[ $# -gt 0 ]]; then
  script="$1"; shift
  cd "$CODE"
  exec nice -n 10 "$HOME/envs/geo/bin/python" "$script" "$@"
fi
