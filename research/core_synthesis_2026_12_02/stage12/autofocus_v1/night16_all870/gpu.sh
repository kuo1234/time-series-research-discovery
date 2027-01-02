#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$PWD
cd ../vit_parallel4
source code/env.sh
export NUMPY_MADVISE_HUGEPAGE=0
exec python3 -I post/budget.py 1 12 ionice -c3 nice -n18 bash -c \
    'cd "$1" && shift && exec flock -n gpu.lock "$@"' _ "$here" "$PY" -PBu deep870.py "$@"
