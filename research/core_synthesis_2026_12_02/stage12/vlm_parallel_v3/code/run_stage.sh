#!/bin/bash
# Own container and port. Usage: run_stage.sh STAGE "L3 G3 R3"; the server stays only for this call.
set -euo pipefail
umask 077
set -a; . "$(dirname "$0")/../env.sh"; set +a
cd "$VWORK/code"
stage=$1; tasks=$2
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PORT=8013 MAX_SEQS=16 MAX_BATCHED=4096 UTIL=${UTIL:-0.75}
[ -f "$VWORK/GPU_OK" ]
[ -z "$(ss -ltnH "sport = :$PORT")" ]
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 7; }
[ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 100 ] || { echo "not enough free memory"; exit 7; }
t=$(date +%s)
trap 'docker logs vlm3-qwen4 > "$VWORK/logs/serve_$stage.log" 2>&1 || true; bash serve3.sh stop' EXIT
bash serve3.sh start
echo "$stage,startup_s,$(( $(date +%s) - t )),$(date -u +%FT%TZ)" >> "$VWORK/logs/serve_cost.csv"
[ ! -d "$VWORK~V3~sprivate/queue/SMOKE" ] || for b in L3 G3 R3; do "$PY" -B ask3.py SMOKE "$b"; done
nvidia-smi --query-compute-apps=used_memory --format=csv,noheader >> "$VWORK/logs/gpu_mem.txt"
for b in $tasks; do "$PY" -B ask3.py "$stage" "$b"; done
echo "STAGE_DONE $stage $(date -u +%FT%TZ)"
