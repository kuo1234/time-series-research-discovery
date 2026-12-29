#!/bin/bash
# Exploration on exposed synthetic data: four picture variants. Usage: dev5.sh SET VARIANT...
set -euo pipefail
umask 077
W=$(cat ~/.vlm5_work); set -a; . "$W/env.sh"; set +a
export PORT=8013 UTIL=0.75 MAX_SEQS=16 MAX_BATCHED=4096 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd "$W/code"; s=$1; shift
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 7; }
for v in "$@"; do CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -B ro5.py build "$s" "$v"; done
trap 'c=$?; docker logs vlm5-qwen4 > "$W/logs/serve_$(date +%s).log" 2>&1 || true; bash "$W/serve5.sh" stop; echo "ASK_EXIT $c $(date -u +%FT%TZ)"' EXIT
bash "$W/serve5.sh" start
for v in "$@"; do CUDA_VISIBLE_DEVICES= "$PY" -B ro5.py ask "$s" "$v"; done
