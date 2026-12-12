#!/usr/bin/env bash
set -Eeuo pipefail

RUN="${1:?usage: run_w2r_deferred_phase.sh RUN_ROOT CODE_DIR [MAX_CONCURRENT_FOLDS]}"
CODE="${2:?usage: run_w2r_deferred_phase.sh RUN_ROOT CODE_DIR [MAX_CONCURRENT_FOLDS]}"
MAX_CONCURRENT_FOLDS="${3:-2}"
PY=/home/p76141495/vlm4ts_phase_r/venv/bin/python
POOL="$HOME/core2612/S5_P5/inputs/p5_d_a_pool_manifest.csv"
P5="$HOME/core2612/S5_P5"
STORE="$RUN/feature_store"
TRAIN="$RUN/training"
DEFERRED="$RUN/training_deferred"
CENTRAL_LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
STATUS="$RUN/deferred_phase_status.txt"

if [[ "$MAX_CONCURRENT_FOLDS" != 2 && "$MAX_CONCURRENT_FOLDS" != 3 ]]; then
  printf 'MAX_CONCURRENT_FOLDS must be 2 or 3\n' >&2
  exit 2
fi

export PYTHONUNBUFFERED=1
export S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp"
export S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache"
export S4LAB_WEIGHTS="$HOME/core2612/S4_MAIN/lab_remote/sp/assets/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export S4LAB_LEDGER="$CENTRAL_LEDGER"

"$PY" - "$RUN" "$CODE" "$MAX_CONCURRENT_FOLDS" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
code = Path(sys.argv[2])
concurrency = int(sys.argv[3])
status = (run / "post_train_status.txt").read_text().strip()
analysis = json.loads((run / "training/analysis.json").read_text())
diagnostic = json.loads(
    (run / "training/fp16_float32_precision_diagnostic.json").read_text()
)
report = (code / "S6_W2R_REPORT.md").read_text()
if status != "PASS_PRIMARY_AND_N1_ANALYSES":
    raise SystemExit(f"primary pipeline is not complete: {status}")
if analysis.get("status") != "PASS_W2R_PREREGISTERED_R1_R4_ANALYSIS":
    raise SystemExit("primary R1-R4 analysis has not passed")
if diagnostic.get("status") != "PASS_FP16_VS_FLOAT32_SCORE_DIAGNOSTIC":
    raise SystemExit("float16/float32 diagnostic has not passed")
if "PRIMARY_ANALYSIS_REPORTED" not in report:
    raise SystemExit(
        "primary results must be written to S6_W2R_REPORT.md before deferred fits"
    )
if concurrency == 3:
    decision_path = run / "training/concurrency_scale_decision.json"
    decision = json.loads(decision_path.read_text())
    if (
        decision.get("status") != "PASS_SCALE_UP_TO_3"
        or decision.get("load_average_1m", 99) >= 16
        or decision.get("stage7_rate_comparison", {}).get("status")
        != "NO_MATERIAL_SLOWDOWN"
    ):
        raise SystemExit("three-worker scale-up lacks a passing resource decision")

sys.path.insert(0, str(code))
from launch_w2r_train_slots import (  # noqa: E402
    MAX_W2R_CONCURRENT_FOLDS,
    _fold_receipt_passes,
    _validate_store_receipt,
)
import pandas as pd  # noqa: E402

if concurrency > MAX_W2R_CONCURRENT_FOLDS:
    raise SystemExit(
        f"requested concurrency {concurrency} exceeds deployed supervisor cap "
        f"{MAX_W2R_CONCURRENT_FOLDS}"
    )

pool_path = Path.home() / "core2612/S5_P5/inputs/p5_d_a_pool_manifest.csv"
store = Path(run / "feature_store")
validated = _validate_store_receipt(store, pool_path)
for fold in range(1, 6):
    receipt_path = run / "training" / f"fold_{fold}" / "fold_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if not _fold_receipt_passes(
        receipt,
        fold,
        str(validated["index"]["token_dtype"]),
    ):
        raise SystemExit(f"primary fold {fold} receipt is incomplete")
PY

mkdir -p "$RUN/train_logs_deferred"
printf 'RUNNING_DEFERRED_FITS\n' > "$STATUS.tmp"
mv "$STATUS.tmp" "$STATUS"

"$PY" "$CODE/launch_w2r_train_slots.py" \
  --python "$PY" \
  --runner "$CODE/run_w2r_train.py" \
  --pool-manifest "$POOL" \
  --feature-store "$STORE" \
  --output-root "$DEFERRED" \
  --log-root "$RUN/train_logs_deferred" \
  --state "$RUN/train_supervisor_deferred.json" \
  --central-ledger "$CENTRAL_LEDGER" \
  --memory-fraction 0.05 \
  --max-concurrent-folds "$MAX_CONCURRENT_FOLDS" \
  --phase deferred \
  --arms C-xshuffle C-scalar \
  --resume \
  >> "$RUN/train_supervisor_deferred.log" 2>&1

"$PY" "$CODE/run_w2r_deferred_descriptives.py" \
  --pool-manifest "$POOL" \
  --feature-store "$STORE" \
  --primary-training-root "$TRAIN" \
  --deferred-training-root "$DEFERRED" \
  --primary-analysis "$TRAIN/analysis.json" \
  --lab "$HOME/core2612/S4_MAIN/lab_remote/code/lab.py" \
  --metric-vendor "$HOME/core2612/S4_MAIN/lab_remote/sp/assets/remote/i96_code_v5/vendor_i94" \
  --output "$TRAIN/deferred_descriptives.json" \
  >> "$RUN/deferred_descriptives.log" 2>&1

printf 'PASS_W2_A1_DEFERRED_FITS_AND_DESCRIPTIVES\n' > "$STATUS.tmp"
mv "$STATUS.tmp" "$STATUS"
