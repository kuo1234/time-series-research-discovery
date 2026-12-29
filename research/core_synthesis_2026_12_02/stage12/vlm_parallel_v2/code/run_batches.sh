#!/bin/bash
# Local model for one stage: main questions, L, repeats. Usage: run_batches.sh dev|confirm|U "R P"
set -euo pipefail
umask 077
set -a; . "$(dirname "$0")/../env.sh"; set +a
cd "$VWORK/code"
stage=$1; lines=$2
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export UTIL=${UTIL:-0.75} MAX_SEQS=16 MAX_BATCHED=4096
[ -f "$VWORK/GPU_OK" ]
if [ "$stage" = confirm ] || [ "$stage" = U ]; then "$PY" -B freeze2.py verify; fi
q() { [ -f "$VWORK~V1~sprivate/queue/$stage/$1.SEAL.json" ] || nice -n 10 "$PY" -B questions.py "$1" "$stage"; }
for b in $lines; do q "$b"; done
[ "$stage" != dev ] || q smoke
[ -z "$(ss -ltnH 'sport = :8000')" ]
t=$(date +%s)
bash serve.sh start
echo "$stage,startup_s,$(( $(date +%s) - t )),$(date -u +%FT%TZ)" >> "$VWORK/logs/serve_cost.csv"
trap 'docker logs vlm2-qwen4 > "$VWORK/logs/serve_$stage.log" 2>&1 || true; bash serve.sh stop' EXIT
ask() { "$PY" -B ask2.py "$1" "$stage" --workers 8; }
[ "$stage" != dev ] || ask smoke
for b in $lines; do ask "$b"; done
case " $lines " in *" P "*) q L; ask L ;; esac
[ "$stage" = U ] || { q audit; ask audit; }
echo "BATCHES_DONE $stage $(date -u +%FT%TZ)"
