#!/usr/bin/env bash
# Future real execution only. This file is syntax-tested, never launched here.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'usage: run_guarded.sh SEALED_PYTHON EXACT_OWNER_GRANT_JSON' >&2
  exit 2
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec timeout --signal=TERM --kill-after=10s 900s "$1" -m research.vlm4ts_o1_temporal_scale.gx_geometry.runtime_adapter.runner execute --grant "$2"
