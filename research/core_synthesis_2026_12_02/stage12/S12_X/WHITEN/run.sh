#!/bin/bash
set -eu
source ~/explore_2612/S12_PREFIX/env.sh
export PYTHONPATH="$PWD/online:$PYTHONPATH"
cd ../S12_WHITEN
export TMPDIR=$PWD MPLCONFIGDIR=$PWD/mpl XDG_CACHE_HOME=$PWD/cache
"$py" "$1.py"
