#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>.process.lock
flock -n 9 || { echo 'This run already has a writer' >&2; exit 1; }
sha256sum --quiet -c SOURCES.sha256
lab="$HOME/explore_2612"
py="$lab/S7_SRC_RERUN/venv/bin/python"
p="$lab/S12_PERIOD"
export PYTHONPATH="$PWD:$p/pinned:$p/deps" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/mpl" HF_HUB_OFFLINE=1
unset PYTHONOPTIMIZE
case "$1" in
    prepare) "$py" -Bu check_v2.py; "$py" -Bu lab.py prepare ;;
    g0|g1|g2) "$py" -Bu lab.py "$@" ;;
    verify|pack) "$py" -Bu bundle.py "$@" ;;
    *) echo 'prepare | {g0,g1,g2,verify,pack} LOCK_SHA256' >&2; exit 2 ;;
esac
