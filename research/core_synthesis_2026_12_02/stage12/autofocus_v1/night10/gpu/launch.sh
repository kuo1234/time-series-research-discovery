#!/usr/bin/env bash
# Usage: bash launch.sh PATH_TO_NIGHT08_WIN_SH {plan|smoke|run|verify} ...
set -euo pipefail
cd "$(dirname "$0")"
umask 077
runner=$1
shift
test "$(sha256sum < "$runner" | cut -d' ' -f1)" = a9795471b205b97d5d2a6bebb5b50368e376636f3d97cd6056da34ffbc4e2374
export WSLENV="OMP_NUM_THREADS:OPENBLAS_NUM_THREADS:MKL_NUM_THREADS:${WSLENV:-}"
if [[ $1 == run ]]; then
    exec >>run.log 2>&1 </dev/null
    date -u
fi
exec flock -n worker.lock bash "$runner" cache.py "$@"
