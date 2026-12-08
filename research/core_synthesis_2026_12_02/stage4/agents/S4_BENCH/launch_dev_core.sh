#!/usr/bin/env bash
set -uo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "usage: $0 CAMPAIGN_DIR CODE_DIR DEV_MANIFEST FROZEN_PLAN GPU_OUTPUT_DIR [--ucr-only]" >&2
  exit 64
fi

CAMPAIGN=$(realpath "$1")
CODE=$(realpath "$2")
MANIFEST=$(realpath "$3")
FROZEN_PLAN=$(realpath "$4")
GPU_OUT=$(realpath "$5")
SCOPE="${6:-all}"
if [[ "${SCOPE}" != "all" && "${SCOPE}" != "--ucr-only" \
      && "${SCOPE}" != "--gpu-only" ]]; then
  echo "scope must be 'all', '--ucr-only', or '--gpu-only'" >&2
  exit 64
fi
PYTHON="${HOME}/vlm4ts_phase_r/venv/bin/python3"
GPU_LOG="${CAMPAIGN}/launcher.log"
CPU_WORKERS=6
GPU_STATUS=0
CPU_STATUS=0

exec >>"${GPU_LOG}" 2>&1
echo "dev_core_start_utc=$(date -u +%FT%TZ)"
echo "scope=${SCOPE}"
echo "campaign=${CAMPAIGN}"
echo "gpu_output=${GPU_OUT}"
echo "labels_read=false sealed_paths_read=false metrics_computed=false"
sha256sum \
  "${CODE}/s4_vit4ts.py" \
  "${CODE}/s4_nuisance.py" \
  "${CODE}/s4_baselines.py" \
  "${CODE}/s4_alias_duplicates.py" \
  "${CODE}/merge_dev_core.py" \
  "${CODE}/launch_dev_core.sh" \
  "${MANIFEST}" "${FROZEN_PLAN}"

if [[ ! -x "${PYTHON}" || ! -s "${CAMPAIGN}/dev_core_execution_plan.json" ]]; then
  echo "missing Python environment or prepared dev_core plan" >&2
  exit 69
fi
lock_name="launcher.lock"
if [[ "${SCOPE}" == "--gpu-only" ]]; then
  lock_name="launcher_gpu.lock"
fi
if ! mkdir "${CAMPAIGN}/${lock_name}" 2>/dev/null; then
  echo "refusing duplicate dev_core launcher" >&2
  exit 65
fi
trap 'rmdir "${CAMPAIGN}/${lock_name}" 2>/dev/null || true' EXIT

available_gib=$(free -g | awk '/^Mem:/ {print $7}')
if [[ -z "${available_gib}" || "${available_gib}" -lt 10 ]]; then
  echo "insufficient host available memory: ${available_gib:-unknown} GiB" >&2
  exit 69
fi
gpu_context_count=$(
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
    | sed '/^[[:space:]]*$/d' | sort -u | wc -l
)
if ((gpu_context_count + 4 > 6)); then
  echo "GPU process gate failed: existing=${gpu_context_count}, requested=4, cap=6" >&2
  exit 69
fi
existing_bench=$(
  ps -eo args | awk '/s4_vit4ts.py/ && !/awk/ {count++} END {print count+0}'
)
if ((existing_bench > 0)); then
  echo "refusing to start alongside ${existing_bench} existing S4_VIT4TS processes" >&2
  exit 65
fi
echo "runtime_gate=passed host_available_gib=${available_gib} existing_gpu_contexts=${gpu_context_count} new_gpu_workers=4 gpu_context_cap=6"

cpu_dir="${CAMPAIGN}/cpu/all"
gpu_cohorts=(ucr eva)
if [[ "${SCOPE}" == "--ucr-only" ]]; then
  cpu_dir="${CAMPAIGN}/cpu/ucr"
  gpu_cohorts=(ucr)
fi
cpu_pids=()
if [[ "${SCOPE}" != "--gpu-only" ]]; then
  for worker in 00 01 02 03 04 05; do
    ids_file="${cpu_dir}/worker_${worker}.txt"
    mapfile -t ids <"${ids_file}"
    if ((${#ids[@]} == 0)); then
      continue
    fi
    worker_out="${CAMPAIGN}/cpu_workers/worker_${worker}"
    mkdir -p "${worker_out}"
    log="${CAMPAIGN}/cpu_workers/worker_${worker}.log"
    env \
      CUDA_VISIBLE_DEVICES="" \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
      "${PYTHON}" "${CODE}/s4_baselines.py" \
        --manifest "${MANIFEST}" \
        --data-dir "${HOME}/core2612/S4_BENCH/data/series" \
        --out-dir "${worker_out}" \
        --ids "${ids[@]}" \
        --methods MatrixProfile Sub_PCA \
        --auxiliary-methods discord_multiscale NUM_knn1_m4 \
        >"${log}" 2>&1 &
    pid=$!
    cpu_pids+=("${pid}")
    echo "started_cpu_worker=${worker} pid=${pid} ids=${#ids[@]} log=${log} utc=$(date -u +%FT%TZ)"
  done
fi

wait_gpu_shards() {
  local cohort="$1"
  shift
  local -a pending=("$@")
  local ended rc
  while ((${#pending[@]})); do
    ended=""
    if wait -n -p ended "${pending[@]}"; then
      rc=0
    else
      rc=$?
    fi
    if [[ -z "${ended}" ]]; then
      echo "wait -n could not identify an exited GPU child for ${cohort}" >&2
      GPU_STATUS=1
      return 1
    fi
    echo "gpu_shard_exit=${cohort} pid=${ended} status=${rc} utc=$(date -u +%FT%TZ)"
    ((rc == 0)) || GPU_STATUS=1
    local -a remain=()
    local pid
    for pid in "${pending[@]}"; do
      [[ "${pid}" == "${ended}" ]] || remain+=("${pid}")
    done
    pending=("${remain[@]}")
  done
}

for cohort in "${gpu_cohorts[@]}"; do
  echo "gpu_cohort_start=${cohort} utc=$(date -u +%FT%TZ)"
  gpu_pids=()
  for worker in 00 01 02 03; do
    ids_file="${CAMPAIGN}/gpu/${cohort}/worker_${worker}.txt"
    mapfile -t ids <"${ids_file}"
    if ((${#ids[@]} == 0)); then
      continue
    fi
    log="${CAMPAIGN}/gpu_${cohort}_${worker}.log"
    env \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
      "${PYTHON}" "${CODE}/s4_vit4ts.py" \
        --manifest "${MANIFEST}" \
        --ids "${ids[@]}" \
        --arms dev_core \
        --batch-size 32 --query-batch 48 --ref-batch 512 \
        --token-batch-views 8 --marker-size 0.1 \
        --out-dir "${GPU_OUT}" \
        --scratch-dir "${CAMPAIGN}/scratch/${cohort}_${worker}" \
        >"${log}" 2>&1 &
    pid=$!
    gpu_pids+=("${pid}")
    echo "started_gpu_shard=${cohort}/${worker} pid=${pid} ids=${#ids[@]} log=${log} utc=$(date -u +%FT%TZ)"
  done
  if ! wait_gpu_shards "${cohort}" "${gpu_pids[@]}"; then
    GPU_STATUS=1
  fi
  if ((GPU_STATUS != 0)); then
    echo "stopping after failed GPU cohort=${cohort}; completed artifacts are preserved"
    break
  fi
  echo "gpu_cohort_finish=${cohort} utc=$(date -u +%FT%TZ)"
done

for pid in "${cpu_pids[@]}"; do
  if wait "${pid}"; then
    echo "cpu_worker_exit pid=${pid} status=0 utc=$(date -u +%FT%TZ)"
  else
    rc=$?
    echo "cpu_worker_exit pid=${pid} status=${rc} utc=$(date -u +%FT%TZ)"
    CPU_STATUS=1
  fi
done

if ((CPU_STATUS == 0)) && [[ "${SCOPE}" != "--gpu-only" ]]; then
  mkdir -p "${CAMPAIGN}/baselines"
  for worker in "${CAMPAIGN}"/cpu_workers/worker_*; do
    [[ -d "${worker}" ]] || continue
    for artifact in "${worker}"/*.npz; do
      [[ -f "${artifact}" ]] || continue
      target="${CAMPAIGN}/baselines/$(basename "${artifact}")"
      if [[ ! -e "${target}" ]]; then
        ln -s "$(realpath "${artifact}")" "${target}"
      fi
    done
  done
fi

if ((GPU_STATUS == 0)) && [[ "${SCOPE}" != "--ucr-only" ]]; then
  "${PYTHON}" "${CODE}/s4_alias_duplicates.py" \
    --manifest "${MANIFEST}" --vit-dir "${GPU_OUT}" --eva-only \
    >"${CAMPAIGN}/alias.log" 2>&1 || GPU_STATUS=1
  if ((GPU_STATUS == 0)); then
    cp "${GPU_OUT}/alias_manifest.json" "${CAMPAIGN}/alias_manifest.json"
  fi
fi

if ((GPU_STATUS == 0)) && ((CPU_STATUS == 0)) \
    && [[ "${SCOPE}" != "--gpu-only" ]]; then
  merge_scope="all"
  [[ "${SCOPE}" == "--ucr-only" ]] && merge_scope="ucr"
  "${PYTHON}" "${CODE}/merge_dev_core.py" \
    --plan "${CAMPAIGN}/dev_core_execution_plan.json" \
    --manifest "${MANIFEST}" \
    --gpu-output-dir "${GPU_OUT}" \
    --campaign-dir "${CAMPAIGN}" \
    --scope "${merge_scope}" \
    --out "${CAMPAIGN}/dev_core_manifest.json" \
    >"${CAMPAIGN}/merge_summary.json" \
    2>"${CAMPAIGN}/merge.log" || GPU_STATUS=1
fi

echo "dev_core_finish_utc=$(date -u +%FT%TZ)"
echo "gpu_status=${GPU_STATUS} cpu_status=${CPU_STATUS} scope=${SCOPE}"
if ((GPU_STATUS != 0 || CPU_STATUS != 0)); then
  exit 2
fi
