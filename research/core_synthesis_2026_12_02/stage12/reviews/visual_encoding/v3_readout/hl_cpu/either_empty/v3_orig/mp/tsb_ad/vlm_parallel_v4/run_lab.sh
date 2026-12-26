#!/usr/bin/env bash
# Expects a local vLLM service already running. No model startup or upload.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash run_lab.sh V3_CODE WORK_DIR [--screen-only]" >&2
  exit 2
fi
if [[ $# -eq 3 && "$3" != --screen-only ]]; then
  echo "The optional third argument is --screen-only" >&2
  exit 2
fi
v3=$(realpath -- "$1")
work=$(realpath -m -- "$2")
shift 2
cd "$(dirname "$0")"
python_bin=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
"$python_bin" -B -m unittest -q test_suite
"$python_bin" -B image_check.py "$v3"
"$python_bin" -B batch.py --run --v3 "$v3" --work "$work" --port "${PORT:-8013}" --renderers "${RENDERERS:-4}" "$@"
"$python_bin" -B replay.py "$work/vlm_parallel_v4_results.zip"
