#!/bin/bash
set -eu
cd "$HOME/explore_2612/S12_R2"
root=$PWD
source ../S12_PREFIX/env.sh
cd "$root"
export PYTHONPATH="$root/S12_X/SHORT:$root/S12_X/A:$root/S12_FUSE/V:$PYTHONPATH"
export TMPDIR=$root MPLCONFIGDIR=$root/mpl XDG_CACHE_HOME=$root/cache NUMBA_NUM_THREADS=1
"$py" "$@"
