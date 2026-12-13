#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/geo_pilot"
code="$PWD/research/core_synthesis_2026_12_02/stage6/agents"
export GEO_ROOT="$PWD/core2612" S4LAB_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
export S4LAB_SP="$GEO_ROOT/S4_MAIN/lab_remote/sp"
export S4LAB_WEIGHTS="$PWD/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export S4LAB_CACHE="$PWD/lab_cache" S4LAB_LEDGER="$PWD/resolution_1212/ledger.jsonl"
export PYTHONPATH="$PWD/pylib${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMBA_NUM_THREADS=16
export PYTHONUNBUFFERED=1
python="$HOME/envs/geo/bin/python"
date
nice -n 10 "$python" "$code/S6_RESOLUTION/run.py" cpu
nice -n 10 "$python" "$code/S6_RESOLUTION/report.py"
date
