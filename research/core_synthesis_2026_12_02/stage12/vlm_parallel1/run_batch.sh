#!/bin/bash
# One synthetic batch end to end: run_batch.sh dev 4   (batch, fixed bases per family). Rerun to resume. No truth is opened here.
set -euo pipefail
umask 077
B=$1; NB=$2; W=$(cat ~/.vlm5_work); set -a; . "$W/env.sh"; set +a
export PORT=8013 UTIL=${UTIL:-0.60} MAX_SEQS=${MAX_SEQS:-16} MAX_BATCHED=${MAX_BATCHED:-4096} WORKERS=${WORKERS:-16} PYTHONPATH=$W/p1:$W/code PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd "$W/p1"; cpu() { CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -B "$@"; }
trap 'c=$?; bash "$W/serve5.sh" stop; echo "P1_EXIT $B $c $(date -u +%FT%TZ)"' EXIT
until [ -f "$W/private/n0/p1$B/SEAL.json" ]; do sleep 5; done
docker ps --format '{{.Names}}' | grep -q vlm && { echo "another VLM server is running"; exit 7; }
[ -f "$W/private/p1/p1$B/q1/queue.jsonl" ] || cpu flow.py plan p1$B
[ "$NB" = 0 ] || [ -f "$W/private/p1/fix$B/q1/queue.jsonl" ] || cpu flow.py fixed fix$B "$NB"
bash "$W/serve5.sh" start
S="p1$B"; [ "$NB" = 0 ] || S="fix$B p1$B"
ST="retry center first micro"; [ "$B" != dev ] || ST="retry center over first micro"
for s in $S; do cpu flow.py ask $s q1
  for t in $ST; do [ -f "$W/private/p1/$s/$t/queue.jsonl" ] || cpu flow.py next $s $t; cpu flow.py ask $s $t; done
done
