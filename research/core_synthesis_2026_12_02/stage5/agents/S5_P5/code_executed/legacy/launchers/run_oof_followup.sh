#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "usage: run_oof_followup.sh OOF_QUEUE_PID" >&2
  exit 2
fi

ROOT="$HOME/core2612"
P5="$ROOT/S5_P5"
CODE="$P5/code"
LOGS="$P5/logs"
PYTHON="$HOME/vlm4ts_phase_r/venv/bin/python3"
LINEAGE="50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
OOF_QUEUE_PID="$1"
SEEDS=(20261208 20261209 20261210)

mkdir -p "$LOGS"

# Do not start any evaluation or full-DEV fitting until the OOF queue exits.
while [[ -r "/proc/$OOF_QUEUE_PID/cmdline" ]]; do
  command_line="$(
    tr '\0' ' ' < "/proc/$OOF_QUEUE_PID/cmdline" | sed 's/[[:space:]]*$//'
  )"
  if [[ "$command_line" != "bash $CODE/run_oof_training_queue.sh" ]]; then
    break
  fi
  sleep 30
done

"$PYTHON" - "$P5" "$LINEAGE" "${SEEDS[*]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
lineage = sys.argv[2]
seeds = tuple(map(int, sys.argv[3].split()))
tasks = root / "results/training_tasks"
fold_counts = {}
for fold in range(1, 6):
    for seed in seeds:
        path = tasks / f"oof_fold{fold}_seed{seed}.json"
        if not path.is_file():
            raise SystemExit(f"Missing OOF task receipt: {path}")
        task = json.loads(path.read_text())
        if (
            task.get("status") != "PASS_TRAIN_TASK"
            or task.get("fold") != fold
            or task.get("seed") != seed
            or task.get("lineage_manifest_sha256") != lineage
            or len(task.get("arms", [])) != 5
            or task.get("train_series", 0) + task.get("validation_series", 0) != 511
            or task.get("train_groups", 0) + task.get("validation_groups", 0) != 381
        ):
            raise SystemExit(f"Invalid OOF task receipt: {path}")
        expected_arms = {
            "EGR-old",
            "RR-gate-only",
            "RR-shuffle",
            "EGR-RR",
            "APP",
        }
        if {arm.get("arm") for arm in task["arms"]} != expected_arms:
            raise SystemExit(f"OOF arm inventory mismatch: {path}")
        counts = (task["validation_series"], task["validation_groups"])
        if fold in fold_counts and fold_counts[fold] != counts:
            raise SystemExit(f"OOF fold scope changed across seeds: {path}")
        fold_counts[fold] = counts
if (
    sum(counts[0] for counts in fold_counts.values()) != 511
    or sum(counts[1] for counts in fold_counts.values()) != 381
):
    raise SystemExit(
        "OOF held-out partitions do not cover the frozen 511-series/381-group pool"
    )

for name in (
    "d_a_evaluation.json",
    "d_b_evaluation.json",
    "p5_dev_decision.json",
    "p_ref_a_evaluation.json",
    "p_real_evaluation.json",
):
    path = root / "results" / name
    if path.exists():
        raise SystemExit(f"Refusing to overwrite prior development output: {path}")
PY

run_logged() {
  local log_name="$1"
  shift
  "$@" > "$LOGS/$log_name.log" 2>&1
}

run_gpu_logged() {
  local log_name="$1"
  shift
  while true; do
    if "$@" > "$LOGS/$log_name.log" 2>&1; then
      return 0
    else
      local status=$?
      if [[ "$status" -ne 4 ]]; then
        return "$status"
      fi
      sleep 30
    fi
  done
}

validate_json() {
  local path="$1"
  local code="$2"
  "$PYTHON" - "$path" "$code" "$LINEAGE" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
value = json.loads(path.read_text())
if value.get("status") != sys.argv[2]:
    raise SystemExit(f"Unexpected status in {path}: {value.get('status')!r}")
if value.get("lineage_manifest_sha256") != sys.argv[3]:
    raise SystemExit(f"Lineage mismatch in {path}")
PY
}

# D-A: all five OOF folds and all three fixed seeds.
run_logged d_a_evaluation \
  "$PYTHON" "$CODE/p5_evaluation.py" evaluate-da
validate_json "$P5/results/d_a_evaluation.json" \
  PASS_DA_DEVELOPMENT_EVALUATION
"$PYTHON" - "$P5/results/d_a_evaluation.json" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())
if (
    value.get("labels_read") is not True
    or value.get("external_data_or_labels_accessed") is not False
    or value.get("n_oof_common_valid_series", 0) < 1
):
    raise SystemExit("D-A receipt failed scope or common-valid checks")
PY

# DEV-only full-pool fitting is only for external D-B evaluation.
for seed in "${SEEDS[@]}"; do
  task="$P5/results/training_tasks/full_all511_seed${seed}.json"
  if [[ -f "$task" ]]; then
    "$PYTHON" - "$task" "$seed" "$LINEAGE" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())
if (
    value.get("status") != "PASS_TRAIN_TASK"
    or value.get("fold") is not None
    or value.get("seed") != int(sys.argv[2])
    or value.get("lineage_manifest_sha256") != sys.argv[3]
    or value.get("train_series") != 511
    or value.get("train_groups") != 381
    or len(value.get("arms", [])) != 5
):
    raise SystemExit(f"Invalid existing full-DEV receipt: {sys.argv[1]}")
PY
  else
    run_gpu_logged "train_full_seed${seed}" \
      bash "$CODE/run_gpu_development.sh" train --full --seed "$seed"
  fi
  "$PYTHON" - "$task" "$seed" "$LINEAGE" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())
if (
    value.get("status") != "PASS_TRAIN_TASK"
    or value.get("fold") is not None
    or value.get("seed") != int(sys.argv[2])
    or value.get("lineage_manifest_sha256") != sys.argv[3]
    or value.get("train_series") != 511
    or value.get("train_groups") != 381
    or len(value.get("arms", [])) != 5
):
    raise SystemExit(f"Invalid full-DEV receipt: {sys.argv[1]}")
PY
done

# D-B external inference is restricted to INCART and MCM; EDB is not invoked.
for dataset in INCART MCM; do
  summary="$P5/results/db_${dataset,,}_scores_summary.json"
  if [[ ! -f "$summary" ]]; then
    run_gpu_logged "db_external_${dataset,,}" \
      bash "$CODE/run_gpu_external.sh" "$dataset"
  fi
  "$PYTHON" - "$summary" "$dataset" "$LINEAGE" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())
expected = 75 if sys.argv[2] == "INCART" else 55
if (
    value.get("status") != "PASS_DB_EXTERNAL_SCORES"
    or value.get("dataset") != sys.argv[2]
    or value.get("lineage_manifest_sha256") != sys.argv[3]
    or value.get("n_records") != expected
    or value.get("new_encoder_forwards") != 0
    or value.get("external_labels_read") is not False
    or value.get("metrics_computed") is not False
):
    raise SystemExit(f"Invalid frozen external-score receipt: {sys.argv[1]}")
PY
done

run_logged d_b_evaluation "$PYTHON" "$CODE/p5_db_evaluation.py"
validate_json "$P5/results/d_b_evaluation.json" \
  PASS_DB_DEVELOPMENT_EVALUATION
"$PYTHON" - "$P5/results/d_b_evaluation.json" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())
expected = {"INCART": (56, 27), "INCART-S": (34, 15), "MCM": (49, 8)}
scope = value.get("eligible_scope", {})
if value.get("EDB_accessed") is not False:
    raise SystemExit("D-B accessed EDB")
for name, (records, units) in expected.items():
    actual = scope.get(name, {})
    if actual.get("records") != records or actual.get("units") != units:
        raise SystemExit(f"D-B {name} eligible scope mismatch: {actual}")
PY

# E1-H: the frozen development decision depends on D-A/D-B only.
run_logged development_decision \
  "$PYTHON" "$CODE/p5_decision.py" decide
validate_json "$P5/results/p5_dev_decision.json" \
  PASS_P5_DEVELOPMENT_DECISION
"$PYTHON" - "$P5/results/p5_dev_decision.json" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())
if (
    value.get("amendment") != "E1-H"
    or set(value.get("artifact_receipts", {})) != {"d_a_evaluation", "d_b_evaluation"}
    or value.get("probe_policy", {}).get("MP4b") != "not run per E1-H"
    or value.get("scope_boundary", {}).get("EDB_accessed") is not False
):
    raise SystemExit("Decision receipt does not follow E1-H")
PY

# Probes are reported separately and cannot alter the frozen D-A/D-B decision.
run_gpu_logged p_ref_real bash "$CODE/run_gpu_probe.sh" pref-real
validate_json "$P5/results/p_ref_a_evaluation.json" PASS_P_REF_A_REAL
run_gpu_logged p_real bash "$CODE/run_gpu_real.sh"
validate_json "$P5/results/p_real_evaluation.json" PASS_P_REAL_ANALYSIS

"$PYTHON" - "$P5" "$LINEAGE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
lineage = sys.argv[2]
results = root / "results"
names = (
    "d_a_evaluation.json",
    "d_b_evaluation.json",
    "p5_dev_decision.json",
    "p_ref_a_evaluation.json",
    "p_real_evaluation.json",
)
artifacts = {}
for name in names:
    path = results / name
    value = json.loads(path.read_text())
    if value.get("lineage_manifest_sha256") != lineage:
        raise SystemExit(f"Final lineage mismatch: {path}")
    edb_accessed = (
        value.get("scope_boundary", {}).get("EDB_accessed")
        if name == "p5_dev_decision.json"
        else value.get("EDB_accessed")
    )
    if edb_accessed is not False:
        raise SystemExit(f"EDB access is not explicitly false: {path}")
    artifacts[name] = {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "status": value.get("status"),
    }
decision = json.loads((results / "p5_dev_decision.json").read_text())
if decision.get("decision") not in ("SELECT_EGR_RR", "SELECT_EGR_OLD", "STOP"):
    raise SystemExit("Unknown final development decision")
receipt = {
    "status": "PASS_P5_DEVELOPMENT_COMPLETE",
    "amendment": "E1-H",
    "decision": decision["decision"],
    "selected_candidate": decision.get("selected_candidate"),
    "lineage_manifest_sha256": lineage,
    "MP4b": "依 E1-H 未執行",
    "final_model_training_performed": False,
    "EDB_preparation_performed": False,
    "EDB_accessed": False,
    "artifacts": artifacts,
}
(results / "p5_development_final_receipt.json").write_text(
    json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
)

def pretty(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)

da = json.loads((results / names[0]).read_text())
db = json.loads((results / names[1]).read_text())
pref = json.loads((results / names[3]).read_text())
preal = json.loads((results / names[4]).read_text())
lines = [
    "# S5-P5 開發完成報告",
    "",
    "## 決策",
    f"- 修正案：E1-H",
    f"- 判定：`{decision['decision']}`",
    f"- 候選：`{decision.get('selected_candidate')}`",
    f"- 理由：{decision['reason']}",
    "- 決策依據僅為 D-A G1、D-B G2 與凍結 RR 選擇條件。",
    "- 端到端 1×／5×：依 E1-H 未執行。",
    "",
    "## D-A",
    f"- 共同有效序列／組：{da.get('n_oof_common_valid_series')}／{da.get('n_common_valid_groups')}",
    "- G1、RR 選擇對比與 bootstrap 詳情：`development_evaluation/d_a_group_bootstrap.csv` 及 `d_a_evaluation.json`。",
    "- AP、事件覆蓋、halo 指數、事件邊界誤差：`development_evaluation/d_a_mechanism_summary.json`。",
    "",
    "```json",
    pretty({"G1": da.get("G1"), "RR_selection_DA": da.get("RR_selection_DA")}),
    "```",
    "",
    "## D-B（DEV-only 外部評估）",
    f"- D-B 閘門：{pretty({'eligible_scope': db.get('eligible_scope'), 'G2_pass': db.get('G2_pass'), 'RR_selection_INCART': db.get('RR_selection_INCART')})}",
    "- INCART、INCART-S、MCM 機制端點：`development_evaluation/d_b_mechanism_summary.json`。",
    "- 外部推論只用凍結 INCART／MCM 名冊；EDB 未存取。",
    "",
    "## P-REF（E1-E／E1-F）",
    f"- 主要尺度：{pref.get('primary_scale')}",
    f"- 主要組數：{pref.get('primary_group_count')}",
    f"- 四分類結論：{pretty(pref.get('four_conclusion'))}",
    f"- E1-E／E1-F 時序揭露：{pretty(pref.get('timing_record'))}",
    "- 校準、固定-A z、原始分數／距離與閘門反事實詳情見 `probes/p_ref/` 及 `p_ref_a_evaluation.json`。",
    "",
    "## P-REAL",
    f"- 序列／組：{preal.get('common_valid_series')}／{preal.get('groups')}",
    f"- patch 觀測：{preal.get('patch_observations')}",
    f"- 整體 proxy 分析：{pretty(preal.get('overall'))}",
    "- 逐序列 K=10 不足與跳過情形見 `probes/p_real/p_real_sequence_audit.csv`。",
    "",
    "## 範圍與收據",
    "- 未執行最終模型訓練；未準備或存取 EDB。",
    f"- 凍結 lineage SHA-256：`{lineage}`",
    "- 完整 artifact SHA-256 清單：`p5_development_final_receipt.json`。",
    "",
]
(results / "p5_development_report.md").write_text("\n".join(lines))
PY

echo "PASS_P5_DEVELOPMENT_COMPLETE"
