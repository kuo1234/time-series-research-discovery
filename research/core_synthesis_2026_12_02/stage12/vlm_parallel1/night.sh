#!/bin/bash
# Confirmation after the freeze: CHECK, then SHIFT. Data are generated here, never before freeze.json. U is not touched.
set -euo pipefail
umask 077
W=$(cat ~/.vlm5_work); set -a; . "$W/env.sh"; set +a; export PYTHONPATH=$W/p1:$W/code PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$W/p1"; trap 'echo "NIGHT_EXIT $? $(date -u +%FT%TZ)"' EXIT
"$PY" -B freeze1.py verify; . ./serve.env; export MAX_SEQS MAX_BATCHED WORKERS UTIL
for b in "check 16" "shift 0"; do set -- $b
  [ -f "$W/private/synth/p1$1/map.csv" ] || CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -B synth1.py $1
  [ -f "$W/private/n0/p1$1/SEAL.json" ] || nice -n 19 "$PY" -B -c "import argparse,n0; n0.run(argparse.Namespace(stage='p1$1'))" | tail -1 | cut -c1-120
  grep -q "P1_EXIT $1 0" "$W/logs/p1$1.log" 2>/dev/null || bash run_batch.sh $1 $2 > "$W/logs/p1$1.log" 2>&1
  "$PY" -B freeze1.py verify; export CUDA_VISIBLE_DEVICES=
  [ $2 = 0 ] || nice -n 19 "$PY" -B judge.py fixed fix$1 > "$W/logs/fixed_$1.txt" 2>&1; nice -n 19 "$PY" -B judge.py gate p1$1 > "$W/logs/gate_$1.txt" 2>&1; nice -n 19 "$PY" -B judge.py series p1$1 > "$W/logs/judge_$1.txt" 2>&1
  unset CUDA_VISIBLE_DEVICES; grep GATE "$W/logs/"fixed_$1.txt "$W/logs/gate_$1.txt" 2>/dev/null | sed 's/.*://'
done
