#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 7 || $# -gt 8 ]]; then
    echo "Usage: $0 POOL_MANIFEST FEATURE_STORE DATA_DIR OUTPUT_ROOT CENTRAL_LEDGER COPY_SHA_RECEIPT W2R_TRAINING_ROOT [PARALLEL_FOLDS]" >&2
    exit 2
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
POOL_MANIFEST="$1"
FEATURE_STORE="$2"
DATA_DIR="$3"
OUTPUT_ROOT="$4"
CENTRAL_LEDGER="$5"
COPY_RECEIPT="$6"
W2R_TRAINING_ROOT="$7"
PARALLEL_FOLDS="${8:-2}"
METRIC_LAB="${S6_ALIGN_METRIC_LAB:-$HOME/core2612/S4_MAIN/lab_remote/code/lab.py}"
METRIC_VENDOR="${S6_ALIGN_METRIC_VENDOR:-$HOME/core2612/S4_MAIN/lab_remote/sp/assets/remote/i96_code_v5/vendor_i94}"

if ! [[ "$PARALLEL_FOLDS" =~ ^[1-2]$ ]]; then
    echo "PARALLEL_FOLDS must be 1 or 2" >&2
    exit 2
fi
if [[ ! -f "$POOL_MANIFEST" || ! -d "$FEATURE_STORE" || ! -d "$DATA_DIR" || ! -f "$COPY_RECEIPT" || ! -d "$W2R_TRAINING_ROOT" || ! -f "$METRIC_LAB" || ! -d "$METRIC_VENDOR" ]]; then
    echo "Pool manifest, fp16 feature store, data directory, source receipt, W2-R training root, and registered metric evaluator/vendor must exist" >&2
    exit 2
fi
if [[ ! -f "$CENTRAL_LEDGER" ]]; then
    echo "Shared GPU ledger is required: $CENTRAL_LEDGER" >&2
    exit 2
fi

"$PYTHON" - "$OUTPUT_ROOT" "$FEATURE_STORE" "$W2R_TRAINING_ROOT" <<'PY'
import sys
from pathlib import Path

output, store, w2r_training = (
    Path(value).resolve() for value in sys.argv[1:]
)
w2r_source = w2r_training.parent
if (
    "S6_W2R" in output.parts
    or output == store
    or output.is_relative_to(store)
    or store.is_relative_to(output)
    or output == w2r_training
    or output.is_relative_to(w2r_training)
    or w2r_training.is_relative_to(output)
    or output.is_relative_to(w2r_source)
    or w2r_source.is_relative_to(output)
):
    raise SystemExit(
        "OUTPUT_ROOT must be a separate S6_ALIGN directory and must not "
        "overlap the shared W2-R feature store"
    )
PY

mkdir -p "$OUTPUT_ROOT/logs"
RUN_LOG_DIR="$OUTPUT_ROOT/logs/pilot_$(date +%Y%m%dT%H%M%S)_$$"
mkdir "$RUN_LOG_DIR"
PREFLIGHT="$OUTPUT_ROOT/preflight_receipt.json"

if [[ ! -f "$PREFLIGHT" ]]; then
    "$PYTHON" "$HERE/run_align_preflight.py" \
        --pool-manifest "$POOL_MANIFEST" \
        --feature-store "$FEATURE_STORE" \
        --w2r-training-root "$W2R_TRAINING_ROOT" \
        --data-dir "$DATA_DIR" \
        --copy-receipt "$COPY_RECEIPT" \
        --metric-lab "$METRIC_LAB" \
        --metric-vendor "$METRIC_VENDOR" \
        --output "$PREFLIGHT" \
        >"$RUN_LOG_DIR/preflight.log" 2>&1
fi

"$PYTHON" - "$PREFLIGHT" "$POOL_MANIFEST" "$FEATURE_STORE" "$DATA_DIR" "$COPY_RECEIPT" "$W2R_TRAINING_ROOT" "$METRIC_LAB" "$METRIC_VENDOR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

receipt_path, pool_path, store_path, data_path, copy_path, w2r_root, metric_lab, metric_vendor = map(Path, sys.argv[1:])
receipt = json.loads(receipt_path.read_text())
inputs = receipt.get("inputs", {})
digest = hashlib.sha256(pool_path.read_bytes()).hexdigest()
if (
    receipt.get("status") != "PASS_S6_ALIGN_PILOT_PREFLIGHT"
    or inputs.get("pool_manifest") != str(pool_path.resolve())
    or inputs.get("pool_manifest_sha256") != digest
    or inputs.get("feature_store") != str(store_path.resolve())
    or inputs.get("w2r_training_root") != str(w2r_root.resolve())
    or inputs.get("data_dir") != str(data_path.resolve())
    or inputs.get("copy_receipt") != str(copy_path.resolve())
    or inputs.get("metric_lab") != str(metric_lab.resolve())
    or inputs.get("metric_vendor") != str(metric_vendor.resolve())
    or inputs.get("copy_receipt_sha256")
    != hashlib.sha256(copy_path.read_bytes()).hexdigest()
    or receipt.get("training_started") is not False
):
    raise SystemExit("S6_ALIGN preflight receipt is stale or does not match inputs")
PY

echo "Preflight passed. Starting the two new alignment arms across five folds; max concurrent folds=$PARALLEL_FOLDS."
next_fold=1
while [[ "$next_fold" -le 5 ]]; do
    batch_pids=()
    batch_folds=()
    for ((slot = 0; slot < PARALLEL_FOLDS && next_fold <= 5; slot++)); do
        fold="$next_fold"
        log_path="$RUN_LOG_DIR/fold_${fold}.log"
        "$PYTHON" "$HERE/run_align_fold.py" \
            --fold "$fold" \
            --pool-manifest "$POOL_MANIFEST" \
            --feature-store "$FEATURE_STORE" \
            --data-dir "$DATA_DIR" \
            --output-root "$OUTPUT_ROOT" \
            --w2r-training-root "$W2R_TRAINING_ROOT" \
            --central-ledger "$CENTRAL_LEDGER" \
            --preflight-receipt "$PREFLIGHT" \
            --device cuda \
            --memory-fraction 0.05 \
            >"$log_path" 2>&1 &
        batch_pids+=("$!")
        batch_folds+=("$fold")
        next_fold=$((next_fold + 1))
    done

    batch_failed=0
    for index in "${!batch_pids[@]}"; do
        if wait "${batch_pids[$index]}"; then
            echo "Fold ${batch_folds[$index]} completed; log=${RUN_LOG_DIR}/fold_${batch_folds[$index]}.log"
        else
            status=$?
            echo "Fold ${batch_folds[$index]} failed (exit=$status); log=${RUN_LOG_DIR}/fold_${batch_folds[$index]}.log" >&2
            batch_failed=1
        fi
    done
    if [[ "$batch_failed" -ne 0 ]]; then
        echo "Stopping before launching the next fold batch." >&2
        exit 1
    fi
done

echo "All folds completed. Training and OOF receipts are under: $OUTPUT_ROOT"
