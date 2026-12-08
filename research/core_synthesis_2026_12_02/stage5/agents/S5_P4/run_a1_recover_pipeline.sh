#!/usr/bin/env bash
set -euo pipefail

base="$HOME/core2612/S5_P4"
stage="$base/A1/tmp/finish_stage"
logs="$base/A1/logs"
venv="$HOME/vlm4ts_phase_r/venv/bin/python3"
lock="$base/A1/tmp/recover_pipeline.lock"

if ! mkdir "$lock" 2>/dev/null; then
  echo "A1 recovery pipeline is already running or was interrupted; inspect first" >&2
  exit 2
fi
if [[ -e "$base/A1/freeze_receipt.json" \
   || -e "$base/A1/results/a1_pipeline_complete.json" \
   || -e "$base/A1/results/external_score_freeze_summary.json" \
   || -e "$base/A1/results/EGRv2_all523_training.json" ]]; then
  echo "A1 final outputs already exist; refusing recovery replay" >&2
  exit 3
fi
if [[ -e "$base/A1/results/a1_dev_summary.json" ]]; then
  echo "A1 DEV summary already exists; inspect before choosing a recovery path" >&2
  exit 3
fi
for pid in 1555987 1566931 1575453; do
  if ps -p "$pid" -o args= 2>/dev/null | grep -E \
    's5_p4_a1_(dev|fixed)\.py|run_a1_finish_pipeline\.sh' >/dev/null; then
    echo "Original A1 pipeline process $pid is still active" >&2
    exit 3
  fi
done
if ! grep -q "Required completed A1 result is missing: .*a1_dev_summary.json" \
  "$logs/finish_pipeline.log"; then
  echo "Prior finish-pipeline failure does not match the audited DEV-summary stop" >&2
  exit 3
fi
for file in \
  s5_p4_a1_dev.py \
  s5_p4_a1_fixed.py \
  s5_p4_a1_external.py \
  s5_p4_a1_finalize.py \
  s5_p4_a1_report.py \
  run_a1_gpu.sh; do
  if [[ ! -s "$stage/$file" ]]; then
    echo "Staged recovery source is missing or empty: $stage/$file" >&2
    exit 3
  fi
done
if [[ ! -s "$base/A1/results/nested/nested_oof_per_series.csv" \
   || ! -s "$base/A1/results/fixed_scores_summary.json" ]]; then
  echo "Completed nested OOF or FIXED scores are missing" >&2
  exit 3
fi
if [[ "$(find "$base/A1/results/nested" -maxdepth 1 -name 'outer*_router.json' | wc -l)" -ne 5 ]]; then
  echo "All five nested outer routers are required for postprocess recovery" >&2
  exit 3
fi

# Replace sources only after the original DEV/FIXED workers have exited.
for file in \
  s5_p4_a1_dev.py \
  s5_p4_a1_fixed.py \
  s5_p4_a1_external.py \
  s5_p4_a1_finalize.py \
  s5_p4_a1_report.py \
  run_a1_gpu.sh; do
  install -m 0644 "$stage/$file" "$base/code/$file"
done
"$venv" -m py_compile \
  "$base/code/s5_p4_a1_dev.py" \
  "$base/code/s5_p4_a1_fixed.py" \
  "$base/code/s5_p4_a1_external.py" \
  "$base/code/s5_p4_a1_finalize.py" \
  "$base/code/s5_p4_a1_report.py"
bash -n "$base/code/run_a1_gpu.sh"

echo "rebuilding nested descriptive summaries from the verified completed OOF; no nested retraining"
bash "$base/code/run_a1_gpu.sh" resume-postprocess-dev \
  > "$logs/descriptive_dev_postprocess_recovery.log" 2>&1

"$venv" - <<'PY'
import json
from pathlib import Path
root = Path.home() / "core2612/S5_P4/A1/results"
dev = json.loads((root / "a1_dev_summary.json").read_text())
fixed = json.loads((root / "fixed_scores_summary.json").read_text())
if (
    dev.get("status") != "PASS_A1_1_DESCRIPTIVE_DEV"
    or dev.get("original_decision_status") != "PASS_DEV_SCREEN"
    or dev.get("external_labels_read") is not False
    or dev.get("existing_settings_changed") is not False
    or fixed.get("status") != "PASS_LABEL_FREE_FIXED"
    or fixed.get("external_labels_read") is not False
):
    raise SystemExit("Recovered DEV/FIXED completion gates failed")
PY

echo "correcting and validating the interrupted I01 FIXED forward count"
env \
  S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp" \
  S4LAB_DEVICE=cpu \
  S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache" \
  S4LAB_WEIGHTS=/nonexistent/no_encode_allowed.pt \
  "$venv" "$base/code/s5_p4_a1_fixed.py" correct-failed-attempt-forward-count \
  > "$logs/fixed_forward_count_correction.log" 2>&1

echo "running the one-time final all-523 EGR-v2 fit"
bash "$base/code/run_a1_gpu.sh" full-egr \
  > "$logs/final_egr_all523.log" 2>&1

echo "freezing label-free external scores"
bash "$base/code/run_a1_gpu.sh" external-score \
  > "$logs/external_score_freeze.log" 2>&1

echo "building and validating the fixed-schema receipt; no unseal or evaluator call"
env \
  S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp" \
  S4LAB_DEVICE=cpu \
  S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache" \
  S4LAB_WEIGHTS=/nonexistent/no_encode_allowed.pt \
  "$venv" "$base/code/s5_p4_a1_finalize.py" \
  > "$logs/receipt_finalize.log" 2>&1

"$venv" - <<'PY'
import hashlib
import json
from pathlib import Path
root = Path.home() / "core2612/S5_P4"
receipt = root / "A1/freeze_receipt.json"
validation_path = root / "A1/results/receipt_validation.json"
external = json.loads(
    (root / "A1/results/external_score_freeze_summary.json").read_text()
)
validation = json.loads(validation_path.read_text())
if not receipt.is_file() or validation.get("status") != "PASS_RECEIPT":
    raise SystemExit("S5_DATA receipt validation did not pass")
if (
    external.get("labels_read") is not False
    or external.get("external_metrics_computed") is not False
    or validation.get("external_labels_read") is not False
    or validation.get("unseal_invoked") is not False
):
    raise SystemExit("Label-free/no-unseal completion checks failed")
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
complete = {
    "status": "PASS_A1_LABEL_FREE_PIPELINE",
    "receipt_path": str(receipt),
    "receipt_sha256": sha(receipt),
    "receipt_validation_sha256": sha(validation_path),
    "external_labels_read": False,
    "external_metrics_computed": False,
    "unseal_invoked": False,
    "commit_or_push_performed": False,
}
(root / "A1/results/a1_pipeline_complete.json").write_text(
    json.dumps(complete, indent=2, sort_keys=True) + "\n"
)
PY

echo "A1 recovery pipeline finished; no commit, push, unseal, or true-label evaluation was performed."
