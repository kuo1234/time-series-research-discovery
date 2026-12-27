#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
here=$PWD
cd "$HOME/vit_parallel4"
source code/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$here:$HOME/night13_plan"
export CUDA_VISIBLE_DEVICES='' NX_DEV=cpu CUDA_CACHE_DISABLE=1 HF_HUB_OFFLINE=1
export TMPDIR="$here" HF_HOME="$here" TORCH_HOME="$here" MPLCONFIGDIR="$here"
case "$1" in
    test) set -- -m unittest -v test_gate ;;
    cpu) set -- d13_gate.py "$2" ;;
    cuda) export CUDA_VISIBLE_DEVICES=0 NX_DEV=cuda; set -- d13_gate.py "$2" ;;
    *) exit 2 ;;
esac
exec python3 -IB post/budget.py 1 12 ionice -c3 nice -n18 flock -n "$here/worker.lock" \
    bash -c 'cd "$1" && shift && exec "$@"' _ "$here" "$PY" -P -B -u "$@"
