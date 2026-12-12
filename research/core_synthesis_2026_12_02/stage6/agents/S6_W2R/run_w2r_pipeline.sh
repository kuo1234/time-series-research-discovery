#!/usr/bin/env bash
set -Eeuo pipefail

RUN="$HOME/HDD/S6_W2R_RUN_20261210"
CODE="$HOME/HDD/tmp_s6_w2r_contract_20261210/research/core_synthesis_2026_12_02/stage6/agents/S6_W2R"
PY=/home/p76141495/vlm4ts_phase_r/venv/bin/python
POOL="$HOME/core2612/S5_P5/inputs/p5_d_a_pool_manifest.csv"
P5="$HOME/core2612/S5_P5"
FROZEN_FOLD_MAP="$HOME/HDD/tmp_s6_w2r_contract_20261210/research/core_synthesis_2026_12_02/stage5/agents/S5_P5/results_final/artifacts/sequence_group_fold.csv"
STORE="$RUN/feature_store"
TRAIN="$RUN/training"
CENTRAL_LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
STATE="$RUN/pipeline_state.json"
STATUS="$RUN/post_train_status.txt"
CURRENT_STAGE=starting

export PYTHONUNBUFFERED=1
export S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp"
export S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache"
export S4LAB_WEIGHTS="$HOME/core2612/S4_MAIN/lab_remote/sp/assets/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export S4LAB_LEDGER="$CENTRAL_LEDGER"

record_event() {
  "$PY" - "$STATE" "$CURRENT_STAGE" "$1" "${2:-}" <<'PY'
import json
import os
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
stage, status, detail = sys.argv[2:5]
try:
    state = json.loads(path.read_text())
except (FileNotFoundError, json.JSONDecodeError):
    state = {"events": []}
state.setdefault("events", []).append(
    {
        "stage": stage,
        "status": status,
        "detail": detail,
        "unix_time": time.time(),
    }
)
state.update(
    {
        "current_stage": stage,
        "stage_status": status,
        "last_update_unix": time.time(),
        "coordinator_pid": os.getppid(),
    }
)
temporary = path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
PY
}

on_error() {
  rc=$?
  trap - ERR
  message="stage=$CURRENT_STAGE exit_code=$rc"
  record_event FAIL "$message" || true
  printf 'FAIL %s\n' "$message" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
  printf '%s\n' "$message" >&2
  exit "$rc"
}
trap on_error ERR

free_available() {
  free -g | awk '$1 == "Mem:" {print $7; found=1} END {if (!found) exit 2}'
}

wait_for_launch_ram() {
  while true; do
    available=$(free_available)
    if (( available >= 6 )); then
      return 0
    fi
    record_event PAUSED "free -g available=${available} GiB; waiting for >=6 GiB"
    sleep 30
  done
}

run_with_retry() {
  local stage="$1" log="$2" attempt=1 rc=1
  shift 2
  while (( attempt <= 3 )); do
    if "$@" >> "$log" 2>&1; then
      return 0
    else
      rc=$?
    fi
    if (( attempt == 3 )); then
      record_event FAIL "stage=$stage exhausted 3 attempts; last exit_code=$rc"
      return "$rc"
    fi
    record_event RETRY "stage=$stage attempt=$attempt exit_code=$rc; preserving outputs"
    wait_for_launch_ram
    sleep 15
    attempt=$((attempt + 1))
  done
}

start_or_resume_store() {
  local attempt=0 pid polls pcw_count latest_mtime store_bytes available
  while true; do
    pid=$(cat "$RUN/store_build_resume.pid")
    record_event WAITING "store builder PID=$pid"
    polls=0
    while [[ -r "/proc/$pid/cmdline" ]] \
      && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "run_w2r_build_store.py"; do
      sleep 30
      polls=$((polls + 1))
      if (( polls % 10 == 0 )); then
        pcw_count=$(find "$STORE/pcw_state" -maxdepth 1 -type f -name '*.npz' 2>/dev/null | wc -l | tr -d ' ')
        latest_mtime=$(find "$STORE/pcw_state" -maxdepth 1 -type f -name '*.npz' -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
        store_bytes=$(du -sb "$STORE" 2>/dev/null | awk '{print $1}')
        available=$(free_available)
        record_event MONITORING \
          "store_pid=$pid pcw_state_files=$pcw_count latest_mtime=$latest_mtime feature_store_bytes=$store_bytes free_gib=$available"
      fi
    done
    if [[ -s "$RUN/feature_store_receipt.json" && -s "$STORE/index.json" ]]; then
      return 0
    fi

    if (( attempt >= 2 )); then
      tail -80 "$RUN/store_build_resume.log" >&2 || true
      return 1
    fi
    attempt=$((attempt + 1))
    CURRENT_STAGE=store_recovery
    record_event RECOVERING \
      "store process exited without a complete receipt; resume-safe restart attempt=$attempt"
    wait_for_launch_ram
    nohup "$PY" -u "$CODE/run_w2r_build_store.py" \
      --pool-manifest "$POOL" \
      --frozen-fold-map "$FROZEN_FOLD_MAP" \
      --p5-code "$P5" \
      --lab "$HOME/core2612/S4_MAIN/lab_remote/code/lab.py" \
      --data-dir "$HOME/core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U" \
      --cache-dir "$HOME/core2612/S4_MAIN/lab_remote/cache" \
      --rr-root "$HOME/core2612/S5_P5/features/rr" \
      --grid-root "$HOME/core2612/S4_MAIN/lab_remote/code/e21a_out/grids" \
      --store-root "$STORE" \
      --receipt "$RUN/feature_store_receipt.json" \
      --device cuda \
      --memory-fraction 0.08 \
      --resume-existing \
      >> "$RUN/store_build_resume.log" 2>&1 < /dev/null &
    pid=$!
    printf '%s\n' "$pid" > "$RUN/store_build_resume.pid"
    record_event RESTARTED "store builder restarted as PID=$pid"
  done
}

CURRENT_STAGE=store
record_event RUNNING "waiting for resumed float32 store builder"
start_or_resume_store
record_event PASS "store receipt and index are present"

CURRENT_STAGE=store_validation
record_event RUNNING "validating sequence/group/fold, hashes, dtype, resources"
"$PY" - "$CODE" "$STORE" "$POOL" "$CENTRAL_LEDGER" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from launch_w2r_train_slots import _validate_store_receipt
result = _validate_store_receipt(Path(sys.argv[2]), Path(sys.argv[3]))
print(
    {
        "status": "PASS_STORE_RECEIPT_VALIDATION",
        "sequences": result["sequence_count"],
        "groups": result["group_count"],
        "windows": result["total_windows"],
        "central_ledger": sys.argv[4],
    }
)
PY
record_event PASS "validated all 511 sequences / 381 groups"

CURRENT_STAGE=training
record_event RUNNING "launching adaptive two-fold supervisor"
wait_for_launch_ram
run_with_retry training "$RUN/train_supervisor.log" \
  "$PY" "$CODE/launch_w2r_train_slots.py" \
  --python "$PY" \
  --runner "$CODE/run_w2r_train.py" \
  --pool-manifest "$POOL" \
  --feature-store "$STORE" \
  --output-root "$TRAIN" \
  --log-root "$RUN/train_logs" \
  --state "$RUN/train_supervisor.json" \
  --central-ledger "$CENTRAL_LEDGER" \
  --memory-fraction 0.05 \
  --max-concurrent-folds 2 \
  --resume
record_event PASS "all five fold receipts passed"

CURRENT_STAGE=precision_diagnostic
record_event RUNNING "comparing float16-storage and float32 token scores and reselection"
wait_for_launch_ram
run_with_retry precision_diagnostic "$RUN/fp16_float32_diagnostic.log" \
  "$PY" "$CODE/diagnose_w2r_fp16_score_delta.py" \
  --feature-store "$STORE" \
  --training-root "$TRAIN" \
  --fold 1 \
  --arm C \
  --seed 20261208 \
  --sequence-count 4 \
  --queries-per-sequence 8 \
  --output "$TRAIN/fp16_float32_precision_diagnostic.json"
record_event PASS "float16/float32 score and pair-selection diagnostic saved"

CURRENT_STAGE=p_ref
record_event RUNNING "scoring P-REF with the frozen checkpoints"
wait_for_launch_ram
run_with_retry p_ref "$RUN/pref_scores.log" \
  "$PY" "$CODE/run_w2r_pref_scores.py" \
  --p5-code "$P5/code_s1fix" \
  --training-root "$TRAIN" \
  --output "$TRAIN/pref_scores.json" \
  --lab-data "$HOME/core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U" \
  --cache-dir "$HOME/core2612/S4_MAIN/lab_remote/cache" \
  --central-ledger "$CENTRAL_LEDGER"
record_event PASS "P-REF score receipt written"

CURRENT_STAGE=n1
record_event RUNNING "running N1 replay"
wait_for_launch_ram
run_with_retry n1 "$RUN/n1_scores.log" \
  "$PY" "$CODE/run_w2r_n1.py" \
  --pool-manifest "$POOL" \
  --feature-store "$STORE" \
  --training-root "$TRAIN" \
  --preflight-counts "$CODE/w2r_preflight_counts.json" \
  --output "$TRAIN/n1_scores.json" \
  --central-ledger "$CENTRAL_LEDGER"
record_event PASS "N1 replay receipt written"

CURRENT_STAGE=analysis
record_event RUNNING "computing preregistered primary and natural secondary analyses"
wait_for_launch_ram
run_with_retry analysis "$RUN/analysis.log" \
  "$PY" "$CODE/run_w2r_analysis.py" \
  --pool-manifest "$POOL" \
  --feature-store "$STORE" \
  --training-root "$TRAIN" \
  --pref-scores "$TRAIN/pref_scores.json" \
  --n1-scores "$TRAIN/n1_scores.json" \
  --grid-root "$HOME/core2612/S4_MAIN/lab_remote/code/e21a_out/grids" \
  --lab "$HOME/core2612/S4_MAIN/lab_remote/code/lab.py" \
  --metric-vendor "$HOME/core2612/S4_MAIN/lab_remote/sp/assets/remote/i96_code_v5/vendor_i94" \
  --lineage-audit "$CODE/w1a_lineage_preflight.json" \
  --pref-selection-counts "$CODE/w2r_pref_selection_counts.json" \
  --precision-diagnostic "$TRAIN/fp16_float32_precision_diagnostic.json" \
  --output "$TRAIN/analysis.json"
record_event PASS "primary and implemented secondary analyses passed"

CURRENT_STAGE=complete
record_event PASS "pipeline complete"
printf 'PASS_PRIMARY_AND_N1_ANALYSES\n' > "$STATUS.tmp"
mv "$STATUS.tmp" "$STATUS"
trap - ERR
