#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/core2612"
P5="$ROOT/S5_P5"
LEDGER="$ROOT/S4_LEDGER"
CODE="$P5/code_s1fix"
LOGS="$P5/logs"
PYTHON="$HOME/vlm4ts_phase_r/venv/bin/python3"
LINEAGE="50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
SEEDS=(20261208 20261209 20261210)
mkdir -p "$LOGS"
export S4LAB_SP="$ROOT/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cpu
export S4LAB_CACHE="$ROOT/S4_MAIN/lab_remote/cache"
export S4LAB_WEIGHTS="/nonexistent/p5_training_encoder_forbidden.pt"
export S4LAB_LEDGER="$LEDGER/stage4_ledger.jsonl"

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
    or value.get("s1_expert_input_fix") is not True
):
    raise SystemExit(f"Invalid OOF training receipt: {path}")
expected = {"EGR-old", "RR-gate-only", "RR-shuffle", "EGR-RR", "APP"}
arms = {item.get("arm"): item for item in value.get("arms", [])}
if set(arms) != expected:
    raise SystemExit(f"OOF arm inventory mismatch: {path}")
for arm in ("RR-gate-only", "RR-shuffle", "EGR-RR"):
    if arms[arm].get("artifact_phase") != "oof_s1fix":
        raise SystemExit(f"{arm} was not routed to corrected S1 artifacts: {path}")
PY
}

# Preserve and explicitly invalidate the old RR-arm OOF receipts/scores before
# any corrected model is trained.  Corrected runs use the separate *_s1fix
# namespace and therefore cannot overwrite the audit trail.
"$PYTHON" "$CODE/p5_development.py" invalidate-s1-legacy \
  > "$LOGS/s1_legacy_oof_invalidation.json"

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

for fold in 1 2 3 4 5; do
  for seed in "${SEEDS[@]}"; do
    receipt="$P5/results/training_tasks/oof_s1fix_fold${fold}_seed${seed}.json"
    if [[ -f "$receipt" ]]; then
      validate_receipt "$receipt" "$fold" "$seed"
      continue
    fi
    bash "$CODE/run_gpu_development.sh" train --fold "$fold" --seed "$seed" \
      --s1fix \
      > "$LOGS/train_oof_fold${fold}_seed${seed}.log" 2>&1
    validate_receipt "$receipt" "$fold" "$seed"
  done
done

for fold in 1 2 3 4 5; do
  for seed in "${SEEDS[@]}"; do
    validate_receipt \
      "$P5/results/training_tasks/oof_s1fix_fold${fold}_seed${seed}.json" \
      "$fold" "$seed"
  done
done
