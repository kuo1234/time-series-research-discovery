#!/bin/bash
set -euo pipefail

PY="/private/tmp/claude-501/-Users-kuo-Desktop-code-time-series-research-discovery/5fb41114-37c0-41ee-8ecd-4fa51445ddbd/scratchpad/venv/bin/python"
ROOT="$(cd "$(dirname "$0")" && pwd)"
exec env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
  "$PY" "$ROOT/blindt_anchor_mps.py" --selection "$ROOT/selected_dev_a.csv" "$@"
