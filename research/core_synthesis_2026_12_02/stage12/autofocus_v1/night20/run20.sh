#!/usr/bin/env bash
# Invoke from the original night14 working directory.
set -eo pipefail
umask 077
here=$PWD
cd ../vit_parallel4
source code/env.sh
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES='' PYTHONPATH="$here:$PYTHONPATH"
slots=$1
shift
exec python3 -I post/budget.py "$slots" 12 ionice -c3 nice -n18 bash -c \
    'cd "$1" && shift && exec "$@"' _ "$here" "$PY" -PBu "$@"
