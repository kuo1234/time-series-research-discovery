#!/bin/bash
# Frozen run: fresh split, 64 fixed bases, gate, and U350 only after a PASS. Rerun to resume the requests.
set -euo pipefail
umask 077
W=$(cat ~/.vlm5_work); set -a; . "$W/env.sh"; set +a
export PORT=8013 UTIL=0.75 MAX_SEQS=16 MAX_BATCHED=4096 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd "$W/code"; v=$("$PY" -B -c 'import final5; print(final5.verify()[0])'); cpu() { CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -B "$@"; }
trap 'c=$?; bash "$W/serve5.sh" stop; echo "FINAL_EXIT $c $(date -u +%FT%TZ)"' EXIT
free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 7; }; }
if [ ! -f "$W/public/gate.json" ]; then
  free
  [ -d "$W/inputs/synth/confirm" ] || cpu new_split.py
  [ -f "$W/private/n0/confirm/SEAL.json" ] || "$PY" -B n0.py confirm | tail -2
  cpu fixed5.py build; cpu ro5.py build new "$v"
  bash "$W/serve5.sh" start; cpu fixed5.py ask; cpu ro5.py ask new "$v"; bash "$W/serve5.sh" stop
  cpu fixed5.py score; cpu final5.py new
fi
grep -q '"state": "PASS"' "$W/public/gate.json" || { echo "NO_U: gate not passed"; exit 0; }
free
cpu ro5.py build u "$v"; bash "$W/serve5.sh" start; cpu ro5.py ask u "$v"; bash "$W/serve5.sh" stop
sha256sum "$W"/private/q/u/"$v"/*.jsonl | sed "s#$W/##"
PROCS=6 cpu final5.py u
