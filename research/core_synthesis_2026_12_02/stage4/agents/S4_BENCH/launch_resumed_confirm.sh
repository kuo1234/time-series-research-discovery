#!/usr/bin/env bash
set -uo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "usage: $0 RESUME_ROOT PRESERVED_ROOT DRY_RUN_MANIFEST CODE_DIR [RUN_TAG]" >&2
  exit 64
fi

ROOT=$(realpath "$1")
PRESERVED=$(realpath "$2")
DRY_RUN=$(realpath "$3")
CODE=$(realpath "$4")
TAG="${5:-run1}"
if [[ ! "${TAG}" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "RUN_TAG must contain only letters, numbers, underscores, or hyphens" >&2
  exit 64
fi
PYTHON="${HOME}/vlm4ts_phase_r/venv/bin/python3"
LOG="${ROOT}/launcher_${TAG}.log"
GPU_PIDS="${ROOT}/gpu_pids_${TAG}"
CPU_PIDS="${ROOT}/cpu_pids_${TAG}"
GPU_STATUS=0
CPU_STATUS=0

exec >>"$LOG" 2>&1
echo "resume_start_utc=$(date -u +%FT%TZ)"
echo "resume_root=${ROOT}"
echo "preserved_root=${PRESERVED}"
echo "dry_run_manifest=${DRY_RUN}"
echo "labels_read=false sealed_paths_read=false metrics_computed=false"
sha256sum \
  "${CODE}/s4_vit4ts.py" \
  "${CODE}/s4_confirm_run.py" \
  "${CODE}/s4_baselines.py" \
  "${CODE}/s4_confirm_cpu_worker.py" \
  "${CODE}/merge_resumed_confirm.py"

if [[ ! -x "${PYTHON}" ]]; then
  echo "missing Python environment: ${PYTHON}" >&2
  exit 69
fi
if [[ ! -s "${ROOT}/resume_plan.json" ]]; then
  echo "missing resume plan" >&2
  exit 65
fi
if [[ -e "${GPU_PIDS}" || -e "${CPU_PIDS}" ]]; then
  echo "refusing to start twice; PID files already exist" >&2
  exit 65
fi
: >"${GPU_PIDS}"
: >"${CPU_PIDS}"

for shard in 00 01 02 03; do
  shard_root="${ROOT}/gpu_shard_${shard}_${TAG}"
  mkdir -p "${shard_root}" "${ROOT}/scratch/gpu_${shard}"
  mapfile -t ids <"${ROOT}/gpu_ids/shard_${shard}.txt"
  if [[ ${#ids[@]} -eq 0 ]]; then
    echo "empty GPU shard ${shard}" >&2
    exit 65
  fi
  env \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    "${PYTHON}" "${CODE}/s4_confirm_run.py" \
      --execute --owner-authorized-execute \
      --sources incart mcm --arms prereg --defer-cpu-baselines \
      --series-ids "${ids[@]}" \
      --out-dir "${shard_root}" \
      --manifest-out "${shard_root}/confirm_run_manifest.json" \
      --scratch-dir "${ROOT}/scratch/gpu_${shard}" \
      >"${shard_root}/runner.log" 2>&1 &
  pid=$!
  echo "${pid} ${shard}" >>"${GPU_PIDS}"
  echo "started_gpu_shard=${shard} pid=${pid} series=${#ids[@]} utc=$(date -u +%FT%TZ)"
done

for worker in 00 01 02 03 04 05; do
  worker_root="${ROOT}/cpu_workers"
  mkdir -p "${worker_root}" "${ROOT}/scratch/cpu_${worker}"
  env \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
    "${PYTHON}" "${CODE}/s4_confirm_cpu_worker.py" \
      --ids-file "${ROOT}/cpu_ids/worker_${worker}.txt" \
      --out-dir "${worker_root}/baselines" \
      --manifest-out "${worker_root}/worker_${TAG}_${worker}.json" \
      --threads 2 \
      >"${worker_root}/worker_${TAG}_${worker}.log" 2>&1 &
  pid=$!
  echo "${pid} ${worker}" >>"${CPU_PIDS}"
  echo "started_cpu_worker=${worker} pid=${pid} utc=$(date -u +%FT%TZ)"
done

echo "active_gpu_compute_apps:"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true

while read -r pid shard; do
  [[ -n "${pid}" ]] || continue
  if wait "${pid}"; then
    rc=0
  else
    rc=$?
    GPU_STATUS=1
  fi
  echo "gpu_shard_exit=${shard} pid=${pid} status=${rc} utc=$(date -u +%FT%TZ)"
done <"${GPU_PIDS}"

while read -r pid worker; do
  [[ -n "${pid}" ]] || continue
  if wait "${pid}"; then
    rc=0
  else
    rc=$?
    CPU_STATUS=1
  fi
  echo "cpu_worker_exit=${worker} pid=${pid} status=${rc} utc=$(date -u +%FT%TZ)"
done <"${CPU_PIDS}"

"${PYTHON}" "${CODE}/merge_resumed_confirm.py" \
  --dry-run "${DRY_RUN}" \
  --preserved-root "${PRESERVED}" \
  --resumed-root "${ROOT}" \
  --out "${ROOT}/confirm_run_manifest_merged.json" \
  >"${ROOT}/merge_summary.json" 2>"${ROOT}/merge.log" || GPU_STATUS=1

echo "resume_finish_utc=$(date -u +%FT%TZ)"
echo "gpu_status=${GPU_STATUS} cpu_status=${CPU_STATUS}"
if [[ ${GPU_STATUS} -ne 0 || ${CPU_STATUS} -ne 0 ]]; then
  exit 2
fi
