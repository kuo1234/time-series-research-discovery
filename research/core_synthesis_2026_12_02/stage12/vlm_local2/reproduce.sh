#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 19 "${PYTHON:-python3}" -B code/report.py .
