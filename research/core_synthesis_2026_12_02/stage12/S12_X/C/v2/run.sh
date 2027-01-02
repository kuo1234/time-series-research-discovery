#!/bin/bash
# kuo only. v2 scripts import v1 (C/) helpers and fixture.py.
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/..:$PWD/../../../S12_TAXONOMY/pinned:$HOME/core2612/S7/code"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/mpl" TMPDIR="$PWD" MPLBACKEND=Agg HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$HOME/vlm4ts_repo/.venv_a0/bin/python" "$@"
