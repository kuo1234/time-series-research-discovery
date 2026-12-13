#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/core2612"
P5="$ROOT/S5_P5"
CODE="$P5/code"
LOGS="$P5/logs"
PYTHON="$HOME/vlm4ts_phase_r/venv/bin/python3"
LINEAGE="50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
SEEDS=(20261208 20261209 20261210)

validate_receipt() {
  local receipt="$1"
  local fold="$2"
  local seed="$3"
  "$PYTHON" - "$receipt" "$fold" "$seed" "$LINEAGE" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
fold, seed, lineage = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
value = json.loads(path.read_text())
if (
    value.get("status") != "PASS_TRAIN_TASK"
    or value.get("fold") != fold
    or value.get("seed") != seed
    or value.get("lineage_manifest_sha256") != lineage
):
    raise SystemExit(f"Invalid OOF training receipt: {path}")
PY
}

rr_summary="$P5/results/rr_features_summary.json"
"$PYTHON" - "$rr_summary" "$LINEAGE" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())
if (
    value.get("status") != "PASS_DA_RR_FEATURES"
    or value.get("lineage_sha256") != sys.argv[2]
    or value.get("series") != 511
    or value.get("groups") != 381
):
    raise SystemExit("RR feature receipt does not match the frozen DEV pool")
PY

mkdir -p "$LOGS"
for fold in 1 2 3 4 5; do
  for seed in "${SEEDS[@]}"; do
    receipt="$P5/results/training_tasks/oof_fold${fold}_seed${seed}.json"
    if [[ -f "$receipt" ]]; then
      validate_receipt "$receipt" "$fold" "$seed"
      continue
    fi
    bash "$CODE/run_gpu_development.sh" train --fold "$fold" --seed "$seed" \
      > "$LOGS/train_oof_fold${fold}_seed${seed}.log" 2>&1
    validate_receipt "$receipt" "$fold" "$seed"
  done
done

for fold in 1 2 3 4 5; do
  for seed in "${SEEDS[@]}"; do
    validate_receipt \
      "$P5/results/training_tasks/oof_fold${fold}_seed${seed}.json" \
      "$fold" "$seed"
  done
done
