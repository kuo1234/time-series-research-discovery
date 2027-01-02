#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR=$PWD MPLCONFIGDIR=$PWD/mpl XDG_CACHE_HOME=$PWD/cache MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
s=$PWD/S7_SRC_RERUN
p=$PWD/S12_PERIOD
export PYTHONPATH=$p/pinned:$p/deps:$s/code/stage4/harness:$s/code/stage7/agents/S7_P1
exec "$s/venv/bin/python" -Bu probe.py
