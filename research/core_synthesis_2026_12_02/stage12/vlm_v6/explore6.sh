#!/bin/bash
# First exploration round on synthetic data. Rerun to resume.
set -euo pipefail
umask 077
W=$(cat ~/.vlm5_work); set -a; . "$W/env.sh"; set +a
export PORT=8013 UTIL=0.75 MAX_SEQS=16 MAX_BATCHED=4096 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd "$W/code"; cpu() { CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -B "$@"; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 7; }
[ -d "$W/inputs/synth/mix" ] || cpu mix_split.py
[ -f "$W/private/n0/mix/SEAL.json" ] || "$PY" -B -c "import argparse,n0; n0.run(argparse.Namespace(stage='mix'))" | tail -1 | cut -c1-120
cpu cells6.py fixed; for r in far outbox; do cpu cells6.py q1 mix $r; done; cpu cells6.py q1 long far
trap 'c=$?; bash "$W/serve5.sh" stop; echo "EXPLORE_EXIT $c $(date -u +%FT%TZ)"' EXIT
bash "$W/serve5.sh" start
cpu cells6.py ask fixed mix/q1_far mix/q1_outbox long/q1_far
for d in grid overlay; do cpu cells6.py q2 mix far $d; cpu cells6.py ask mix/q2_far_$d; done
