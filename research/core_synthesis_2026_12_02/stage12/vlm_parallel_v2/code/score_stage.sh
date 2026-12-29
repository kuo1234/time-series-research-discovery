#!/bin/bash
# Seal predictions, then open truth and score. Usage: score_stage.sh dev|confirm "R P" [procs]
set -euo pipefail
umask 077
set -a; . "$(dirname "$0")/../env.sh"; set +a
cd "$VWORK/code"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
stage=$1; lines=$2; procs=${3:-6}
for b in $lines; do nice -n 19 "$PY" -B apply2.py "$b" "$stage"; done
case " $lines " in *" P "*) [ "$stage" = U ] || [ -f "$VWORK~V1~sprivate/eval/$stage/zgate.json" ] || "$PY" -B zgate.py "$stage" ;; esac
nice -n 19 "$PY" -B eval2.py files "$stage" --lines "${lines// /,}" --procs "$procs"
nice -n 19 "$PY" -B eval2.py aggregate "$stage" --lines "${lines// /,}"
echo "SCORED $stage $(date -u +%FT%TZ)"
