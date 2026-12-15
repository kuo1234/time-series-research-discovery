#!/bin/bash
set -eu
cd "$HOME/explore_2612/S7_SRC_RERUN"
ulimit -n 16384
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/cache
mkdir -p "$TMPDIR"
exec venv/bin/python -Bu code/stage7/agents/S7_SRC_RERUN/run.py "$@"
