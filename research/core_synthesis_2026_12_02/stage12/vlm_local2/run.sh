#!/bin/bash
set -eu
set -a
. "$VWORK/env.sh"
set +a
umask 077
export PYTHONPATH="$PWD/code:$VWORK/p1:$VWORK/code:$TSB_SRC" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec nice -n 19 "$PY" -B "code/$1.py" "${@:2}"
