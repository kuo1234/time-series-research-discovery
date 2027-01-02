#!/bin/bash
set -eu
cd "$(dirname "$0")"
root=$HOME/explore_2612
p=$root/S12_PERIOD
code=$root/S7_SRC_RERUN/code
export PYTHONPATH="$PWD:$p:$p/pinned:$p/deps:$code/stage4/harness:$code/stage7/agents/S7_P1"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl" TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/cache"
exec "$root/S7_SRC_RERUN/venv/bin/python" -Bu "$@"
