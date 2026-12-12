#!/usr/bin/env bash
set -uo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "usage: $0 OUTPUT_ROOT CODE_DIR DEV_MANIFEST PLAN [--priority-only]" >&2
  exit 64
fi

ROOT=$(realpath "$1")
CODE=$(realpath "$2")
MANIFEST=$(realpath "$3")
PLAN=$(realpath "$4")
MODE="${5:-full}"
if [[ "${MODE}" != "full" && "${MODE}" != "--priority-only" ]]; then
  echo "unknown launcher mode: ${MODE}" >&2
  exit 64
fi
PYTHON="${HOME}/vlm4ts_phase_r/venv/bin/python3"
LOG="${ROOT}/launcher.log"
GPU_STATUS=0

exec >>"$LOG" 2>&1
echo "dev_full_plus_rarity_start_utc=$(date -u +%FT%TZ)"
echo "output_root=${ROOT}"
echo "code_dir=${CODE}"
echo "manifest=${MANIFEST}"
echo "plan=${PLAN}"
echo "labels_read=false sealed_paths_read=false metrics_computed=false"
sha256sum \
  "${CODE}/prepare_dev_full_plus_rarity.py" \
  "${CODE}/s4_vit4ts.py" \
  "${CODE}/s4_nuisance.py" \
  "${CODE}/s4_alias_duplicates.py" \
  "${CODE}/launch_dev_full_plus_rarity.sh" \
  "${CODE}/merge_dev_full_plus_rarity.py" \
  "${MANIFEST}" "${PLAN}"

if [[ ! -x "${PYTHON}" || ! -s "${ROOT}/dev_full_execution_plan.json" ]]; then
  echo "missing Python environment or prepared DEV plan" >&2
  exit 69
fi
mkdir -p "${ROOT}/vit4ts" "${ROOT}/scratch"

declare -A shard_for_pid=()
wait_for_shards() {
  local phase="$1"
  shift
  local -a pending=("$@")
  local finished_pid rc shard
  while ((${#pending[@]})); do
    finished_pid=""
    if wait -n -p finished_pid "${pending[@]}"; then
      rc=0
    else
      rc=$?
    fi
    if [[ -z "${finished_pid}" ]]; then
      echo "wait -n did not identify an exited child in phase=${phase}" >&2
      GPU_STATUS=1
      return 1
    fi
    shard="${shard_for_pid[${finished_pid}]:-unknown}"
    echo "gpu_shard_exit=${phase}/${shard} pid=${finished_pid} status=${rc} utc=$(date -u +%FT%TZ)"
    unset 'shard_for_pid[$finished_pid]'
    if [[ ${rc} -ne 0 ]]; then
      GPU_STATUS=1
    fi
    local -a remaining=()
    local pid
    for pid in "${pending[@]}"; do
      [[ "${pid}" == "${finished_pid}" ]] || remaining+=("${pid}")
    done
    pending=("${remaining[@]}")
  done
  return 0
}

if [[ "${MODE}" == "--priority-only" ]]; then
  RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_$$"
  PID_LOG="${ROOT}/gpu_pids_priority_${RUN_ID}"
  : >"${PID_LOG}"
  echo "priority_resume_start_utc=$(date -u +%FT%TZ)"
  echo "priority_order=UCR-Archive-2021,TSB-AD-U-Eva; remaining_tsb_non_eva=deferred"
  for cohort in ucr eva; do
    echo "priority_cohort_start=${cohort} utc=$(date -u +%FT%TZ)"
    phase_pids=()
    for shard in 00 01 02 03; do
      mapfile -t planned_ids <"${ROOT}/ids/ucr_and_tsb_eva/shard_${shard}.txt"
      ids=()
      for sid in "${planned_ids[@]}"; do
        if [[ "${cohort}" == "ucr" && "${sid}" == UCR2021::* ]]; then
          ids+=("${sid}")
        elif [[ "${cohort}" == "eva" && "${sid}" == TSBADU::* ]]; then
          ids+=("${sid}")
        fi
      done
      if [[ ${#ids[@]} -eq 0 ]]; then
        continue
      fi
      extra=()
      if [[ "${cohort}" == "eva" && "${shard}" == "00" ]]; then
        mapfile -t quantify_ids < \
          "${ROOT}/ids/ucr_and_tsb_eva/exact_reference_quantification_ids.txt"
        extra+=(--quantify-approx --quantify-approx-ids "${quantify_ids[@]}")
      fi
      runner_log="${ROOT}/vit4ts/runner_priority_${cohort}_${shard}_${RUN_ID}.log"
      env \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
        "${PYTHON}" "${CODE}/s4_vit4ts.py" \
          --manifest "${MANIFEST}" \
          --ids "${ids[@]}" \
          --arms all_plus_rarity \
          --batch-size 32 --query-batch 48 --ref-batch 512 \
          --token-batch-views 8 --nuisance-batch-pairs 8192 \
          --marker-size 0.1 \
          --out-dir "${ROOT}/vit4ts" \
          --scratch-dir "${ROOT}/scratch/priority_${cohort}_${shard}_${RUN_ID}" \
          "${extra[@]}" \
          >"${runner_log}" 2>&1 &
      pid=$!
      phase_pids+=("${pid}")
      shard_for_pid["${pid}"]="${shard}"
      echo "${pid} priority_${cohort} ${shard}" >>"${PID_LOG}"
      echo "started_gpu_shard=priority_${cohort}/${shard} pid=${pid} series=${#ids[@]} log=${runner_log} utc=$(date -u +%FT%TZ)"
    done
    wait_for_shards "priority_${cohort}" "${phase_pids[@]}" || true
    if [[ ${GPU_STATUS} -ne 0 ]]; then
      echo "stopping after failed priority cohort=${cohort}; preserving completed score artifacts"
      exit 2
    fi
    echo "priority_cohort_finish=${cohort} utc=$(date -u +%FT%TZ)"
  done

  "${PYTHON}" "${CODE}/s4_alias_duplicates.py" \
    --manifest "${MANIFEST}" --vit-dir "${ROOT}/vit4ts" --eva-only \
    >"${ROOT}/alias_eva_priority_${RUN_ID}.log" 2>&1 || exit 2
  cp "${ROOT}/vit4ts/alias_manifest.json" \
    "${ROOT}/alias_manifest_eva_priority_${RUN_ID}.json"
  "${PYTHON}" "${CODE}/merge_dev_full_plus_rarity.py" \
    --plan "${ROOT}/dev_full_execution_plan.json" \
    --manifest "${MANIFEST}" --code-dir "${CODE}" \
    --phase ucr_and_tsb_eva \
    --out-dir "${ROOT}" --out "${ROOT}/dev_priority_manifest.json" \
    >"${ROOT}/merge_priority_summary.json" \
    2>"${ROOT}/merge_priority.log" || exit 2
  echo "priority_resume_finish_utc=$(date -u +%FT%TZ)"
  echo "priority_status=${GPU_STATUS} remaining_tsb_non_eva=deferred"
  exit "${GPU_STATUS}"
fi

if [[ -e "${ROOT}/gpu_pids" ]]; then
  echo "refusing to start twice; GPU PID file already exists" >&2
  exit 65
fi
: >"${ROOT}/gpu_pids"

for phase in ucr_and_tsb_eva remaining_tsb_non_eva; do
  echo "phase_start=${phase} utc=$(date -u +%FT%TZ)"
  phase_pids=()
  shard_for_pid=()
  for shard in 00 01 02 03; do
    ids_file="${ROOT}/ids/${phase}/shard_${shard}.txt"
    mapfile -t ids <"${ids_file}"
    if [[ ${#ids[@]} -eq 0 ]]; then
      echo "empty DEV shard ${phase}/${shard}" >&2
      exit 65
    fi
    extra=()
    if [[ "${phase}" == "ucr_and_tsb_eva" && "${shard}" == "00" ]]; then
      mapfile -t quantify_ids < \
        "${ROOT}/ids/${phase}/exact_reference_quantification_ids.txt"
      extra+=(--quantify-approx --quantify-approx-ids "${quantify_ids[@]}")
    fi
    env \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
      "${PYTHON}" "${CODE}/s4_vit4ts.py" \
        --manifest "${MANIFEST}" \
          --ids "${ids[@]}" \
          --arms all_plus_rarity \
          --batch-size 32 --query-batch 48 --ref-batch 512 \
          --token-batch-views 8 --nuisance-batch-pairs 8192 \
          --marker-size 0.1 \
        --out-dir "${ROOT}/vit4ts" \
        --scratch-dir "${ROOT}/scratch/${phase}_${shard}" \
        "${extra[@]+"${extra[@]}"}" \
        >"${ROOT}/vit4ts/runner_${phase}_${shard}.log" 2>&1 &
    pid=$!
    echo "${pid} ${phase} ${shard}" >>"${ROOT}/gpu_pids"
    phase_pids+=("${pid}")
    shard_for_pid["${pid}"]="${shard}"
    echo "started_gpu_shard=${phase}/${shard} pid=${pid} series=${#ids[@]} utc=$(date -u +%FT%TZ)"
  done

  wait_for_shards "${phase}" "${phase_pids[@]}" || true
  if [[ ${GPU_STATUS} -ne 0 ]]; then
    echo "stopping after failed phase=${phase}; preserving completed score artifacts"
    exit 2
  fi

  if [[ "${phase}" == "ucr_and_tsb_eva" ]]; then
    "${PYTHON}" "${CODE}/s4_alias_duplicates.py" \
      --manifest "${MANIFEST}" --vit-dir "${ROOT}/vit4ts" --eva-only \
      >"${ROOT}/alias_eva.log" 2>&1 || exit 2
    cp "${ROOT}/vit4ts/alias_manifest.json" "${ROOT}/alias_manifest_eva.json"
  else
    "${PYTHON}" "${CODE}/s4_alias_duplicates.py" \
      --manifest "${MANIFEST}" --vit-dir "${ROOT}/vit4ts" --non-eva-only \
      >"${ROOT}/alias_non_eva.log" 2>&1 || exit 2
    cp "${ROOT}/vit4ts/alias_manifest.json" "${ROOT}/alias_manifest_non_eva.json"
  fi
  echo "phase_finish=${phase} utc=$(date -u +%FT%TZ)"
done

"${PYTHON}" "${CODE}/merge_dev_full_plus_rarity.py" \
  --plan "${ROOT}/dev_full_execution_plan.json" \
  --manifest "${MANIFEST}" --code-dir "${CODE}" \
  --out-dir "${ROOT}" --out "${ROOT}/dev_full_manifest.json" \
  >"${ROOT}/merge_summary.json" 2>"${ROOT}/merge.log" || GPU_STATUS=1

echo "dev_full_plus_rarity_finish_utc=$(date -u +%FT%TZ)"
echo "gpu_status=${GPU_STATUS}"
if [[ ${GPU_STATUS} -ne 0 ]]; then
  exit 2
fi
