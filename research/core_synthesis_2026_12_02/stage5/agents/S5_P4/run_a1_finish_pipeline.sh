#!/usr/bin/env bash
set -euo pipefail

base="$HOME/core2612/S5_P4"
stage="$base/A1/tmp/finish_stage"
logs="$base/A1/logs"
venv="$HOME/vlm4ts_phase_r/venv/bin/python3"
complete="$base/A1/results/a1_pipeline_complete.json"
lock="$base/A1/tmp/finish_pipeline.lock"

if [[ -e "$complete" ]]; then
  echo "A1 finish pipeline already completed; refusing a second run" >&2
  exit 2
fi
if ! mkdir "$lock" 2>/dev/null; then
  echo "A1 finish pipeline is already running or was interrupted; inspect before retrying" >&2
  exit 2
fi
if [[ ! -d "$stage" ]]; then
  echo "Staged A1 scripts are missing: $stage" >&2
  exit 2
fi
for file in s5_p4_a1_fixed.py s5_p4_a1_external.py s5_p4_a1_finalize.py; do
  if [[ ! -s "$stage/$file" ]]; then
    echo "Staged A1 script is missing or empty: $stage/$file" >&2
    exit 2
  fi
done

wait_for_original_worker() {
  local pid="$1"
  local expected="$2"
  while true; do
    local args
    args="$(ps -p "$pid" -o args= 2>/dev/null || true)"
    if [[ "$args" != *"$expected"* ]]; then
      return 0
    fi
    sleep 60
  done
}

echo "waiting for the two already-running A1 workers"
wait_for_original_worker 1555987 "s5_p4_a1_dev.py resume-descriptive-dev"
wait_for_original_worker 1566931 "s5_p4_a1_fixed.py"

"$venv" - <<'PY'
import json
from pathlib import Path
root = Path.home() / "core2612/S5_P4/A1/results"
checks = {
    "a1_dev_summary.json": "PASS_A1_1_DESCRIPTIVE_DEV",
    "fixed_scores_summary.json": "PASS_LABEL_FREE_FIXED",
}
for name, status in checks.items():
    path = root / name
    if not path.is_file():
        raise SystemExit(f"Required completed A1 result is missing: {path}")
    value = json.loads(path.read_text())
    if value.get("status") != status:
        raise SystemExit(f"{path} has unexpected status: {value.get('status')}")
    if value.get("external_labels_read") is not False:
        raise SystemExit(f"{path} does not certify that external labels were unread")
print("active A1 analyses completed; label-free gates verified")
PY

if [[ -e "$base/A1/freeze_receipt.json" || -e "$base/A1/.freeze_receipt.validation.tmp.json" ]]; then
  echo "A1 receipt already exists; inspect before continuing" >&2
  exit 3
fi

# Do not replace source files while their original worker processes are alive.
install -m 0644 "$stage/s5_p4_a1_fixed.py" "$base/code/s5_p4_a1_fixed.py"
install -m 0644 "$stage/s5_p4_a1_external.py" "$base/code/s5_p4_a1_external.py"
install -m 0644 "$stage/s5_p4_a1_finalize.py" "$base/code/s5_p4_a1_finalize.py"
"$venv" -m py_compile \
  "$base/code/s5_p4_a1_fixed.py" \
  "$base/code/s5_p4_a1_external.py" \
  "$base/code/s5_p4_a1_finalize.py"

echo "auditing and correcting the interrupted I01 forward count"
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
import json
import hashlib
from pathlib import Path
root = Path.home() / "core2612/S5_P4"
receipt = root / "A1/freeze_receipt.json"
validation_path = root / "A1/results/receipt_validation.json"
external = json.loads(
    (root / "A1/results/external_score_freeze_summary.json").read_text()
)
validation = json.loads(validation_path.read_text())
if not receipt.is_file():
    raise SystemExit("Validated score receipt was not promoted")
if validation.get("status") != "PASS_RECEIPT":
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
print("A1 label-free pipeline and receipt validation complete; awaiting human review/push")
PY

echo "A1 pipeline finished; no commit, push, unseal, or true-label evaluation was performed."
