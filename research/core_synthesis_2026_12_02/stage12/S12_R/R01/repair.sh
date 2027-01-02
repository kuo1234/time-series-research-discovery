#!/bin/bash
set -eu
d="$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12"
out="$d/S12_R/R01"
trap 'echo $? > "$out/repair.status"' EXIT
cd "$d/S12_X"
source env.sh
export PYTHONPATH="$d/S12_FUSE/V:$PYTHONPATH"
export MPLCONFIGDIR="$out/mpl" TMPDIR="$out" XDG_CACHE_HOME="$out/cache"
"$py" "$out/repair.py" "$@"
