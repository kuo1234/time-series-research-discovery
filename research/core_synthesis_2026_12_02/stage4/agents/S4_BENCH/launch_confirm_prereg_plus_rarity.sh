#!/usr/bin/env bash
set -uo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 OUTPUT_ROOT CODE_DIR DRY_RUN_MANIFEST" >&2
  exit 64
fi

ROOT=$(realpath "$1")
CODE=$(realpath "$2")
DRY_RUN=$(realpath "$3")
PYTHON="${HOME}/vlm4ts_phase_r/venv/bin/python3"
LOG="${ROOT}/launcher.log"
GPU_PIDS="${ROOT}/gpu_pids"
CPU_PIDS="${ROOT}/cpu_pids"
GPU_STATUS=0
CPU_STATUS=0

exec >>"$LOG" 2>&1
echo "confirm_plus_rarity_start_utc=$(date -u +%FT%TZ)"
echo "output_root=${ROOT}"
echo "code_dir=${CODE}"
echo "dry_run_manifest=${DRY_RUN}"
echo "labels_read=false sealed_paths_read=false metrics_computed=false"
sha256sum \
  "${CODE}/s4_vit4ts.py" \
  "${CODE}/s4_confirm_run.py" \
  "${CODE}/s4_baselines.py" \
  "${CODE}/s4_nuisance.py" \
  "${CODE}/s4_confirm_cpu_worker.py" \
  "${CODE}/merge_confirm_prereg_plus_rarity.py" \
  "${CODE}/compare_confirm_prereg_plus_rarity.py"

if [[ ! -x "${PYTHON}" ]]; then
  echo "missing Python environment: ${PYTHON}" >&2
  exit 69
fi
if [[ ! -s "${ROOT}/confirm_execution_plan.json" ]]; then
  echo "missing four-GPU execution plan" >&2
  exit 65
fi
if [[ -e "${GPU_PIDS}" || -e "${CPU_PIDS}" ]]; then
  echo "refusing to start twice; PID files already exist" >&2
  exit 65
fi
: >"${GPU_PIDS}"
: >"${CPU_PIDS}"

for shard in 00 01 02 03; do
  shard_root="${ROOT}/gpu_shard_${shard}"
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
      --sources incart mcm --arms prereg_plus_rarity --defer-cpu-baselines \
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
  mapfile -t ids <"${ROOT}/cpu_ids/worker_${worker}.txt"
  if [[ ${#ids[@]} -eq 0 ]]; then
    echo "empty CPU worker ${worker}" >&2
    exit 65
  fi
  env \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
    "${PYTHON}" "${CODE}/s4_confirm_cpu_worker.py" \
      --ids-file "${ROOT}/cpu_ids/worker_${worker}.txt" \
      --out-dir "${ROOT}/baselines" \
      --manifest-out "${worker_root}/worker_${worker}.json" \
      --threads 2 \
      >"${worker_root}/worker_${worker}.log" 2>&1 &
  pid=$!
  echo "${pid} ${worker}" >>"${CPU_PIDS}"
  echo "started_cpu_worker=${worker} pid=${pid} series=${#ids[@]} utc=$(date -u +%FT%TZ)"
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

if [[ ${GPU_STATUS} -eq 0 && ${CPU_STATUS} -eq 0 ]]; then
  "${PYTHON}" "${CODE}/merge_confirm_prereg_plus_rarity.py" \
    --dry-run "${DRY_RUN}" --plan "${ROOT}/confirm_execution_plan.json" \
    --out-dir "${ROOT}" --out "${ROOT}/confirm_run_manifest_merged.json" \
    >"${ROOT}/merge_summary.json" 2>"${ROOT}/merge.log" || GPU_STATUS=1
fi

if [[ ${GPU_STATUS} -eq 0 && ${CPU_STATUS} -eq 0 ]]; then
  "${PYTHON}" "${CODE}/compare_confirm_prereg_plus_rarity.py" \
    --manifest "${ROOT}/confirm_run_manifest_merged.json" \
    --old-root "${HOME}/core2612/S4_BENCH/out/confirm_prereg_v1" \
    --old-root "${HOME}/core2612/S4_BENCH/out/confirm_prereg_resume_v2" \
    --out "${ROOT}/prereg_consistency_check.json" \
    >"${ROOT}/consistency_summary.txt" 2>&1 || GPU_STATUS=1
fi

echo "confirm_plus_rarity_finish_utc=$(date -u +%FT%TZ)"
echo "gpu_status=${GPU_STATUS} cpu_status=${CPU_STATUS}"
if [[ ${GPU_STATUS} -ne 0 || ${CPU_STATUS} -ne 0 ]]; then
  exit 2
fi
