#!/usr/bin/env bash
set -eo pipefail
umask 077
here=$PWD
cd ../vit_parallel4
source code/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$here:$PYTHONPATH"
exec python3 -I post/budget.py 1 12 ionice -c3 nice -n18 bash -c \
    'cd "$1" && shift && exec "$@"' _ "$here" "$PY" -P -B -u "$@"
