#!/bin/bash
set -eu
cd ~/explore_2612/S12_R01
trap 'echo $? > "$1.status"' EXIT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl" PYTHONDONTWRITEBYTECODE=1
c="$PWD/../S7_SRC_RERUN/code"
p="$PWD/../S12_PERIOD"
export PYTHONPATH="$PWD/src:$p/pinned:$p/deps:$c/stage4/harness:$c/stage7/agents/S7_P1:$c/stage7/agents/S7_P2:$c/stage7/agents/S7_P3"
../S7_SRC_RERUN/venv/bin/python -u "$1.py"
