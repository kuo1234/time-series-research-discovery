#!/bin/bash
set -eu
cd "$HOME/explore_2612/S12_R2"
root=$PWD
if [[ -d ../S12_PREFIX ]]; then
    source ../S12_PREFIX/env.sh
else
    export R2_ENV=$PWD/../P1A_P2B
    s=$R2_ENV/S7_SRC_RERUN
    p=$R2_ENV/S12_PERIOD
    export PYTHONPATH=$p/pinned:$p/deps:$s/code/stage4/harness:$s/code/stage7/agents/S7_P1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
    export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    py=$s/venv/bin/python
fi
cd "$root"
export PYTHONPATH="$root/S12_X/SHORT:$root/S12_X/A:$root/S12_FUSE/V:$PYTHONPATH"
export TMPDIR=$root MPLCONFIGDIR=$root/mpl XDG_CACHE_HOME=$root/cache NUMBA_NUM_THREADS=1
"$py" "$@"
