#!/bin/bash
set -euo pipefail
umask 077
W=$(cat ~/.vlm5_work); set -a; . "$W/env.sh"; set +a
export PORT=8013 UTIL=0.75 MAX_SEQS=16 MAX_BATCHED=4096 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd "$W/code"; cpu() { CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -B "$@"; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 7; }
trap 'c=$?; bash "$W/serve5.sh" stop; echo "R2_EXIT $c $(date -u +%FT%TZ)"' EXIT
cpu round2.py build
bash "$W/serve5.sh" start
CUDA_VISIBLE_DEVICES= "$PY" -B -c 'import round2, cells6 as K; [K.ask(x) for x in ("mix/r2_center","mix/r2_where","fixed_tol","mix/r2_tol","mix/r2_retry")]'
cpu round2.py score
