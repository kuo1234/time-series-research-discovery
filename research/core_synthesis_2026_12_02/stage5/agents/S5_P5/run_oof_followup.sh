#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "usage: run_oof_followup.sh OOF_QUEUE_PID" >&2
  exit 2
fi

ROOT="$HOME/core2612"
P5="$ROOT/S5_P5"
CODE="$P5/code_s1fix"
LOGS="$P5/logs"
PYTHON="$HOME/vlm4ts_phase_r/venv/bin/python3"
LINEAGE="50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
OOF_QUEUE_PID="$1"
SEEDS=(20261208 20261209 20261210)

mkdir -p "$LOGS"
export S4LAB_SP="$ROOT/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cpu
export S4LAB_CACHE="$ROOT/S4_MAIN/lab_remote/cache"
export S4LAB_WEIGHTS="/nonexistent/p5_followup_encoder_forbidden.pt"
export S4LAB_LEDGER="$ROOT/S4_LEDGER/stage4_ledger.jsonl"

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
import hashlib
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
        path = tasks / f"oof_s1fix_fold{fold}_seed{seed}.json"
        if not path.is_file():
            raise SystemExit(f"Missing OOF task receipt: {path}")
        task = json.loads(path.read_text())
        if (
            task.get("status") != "PASS_TRAIN_TASK"
            or task.get("fold") != fold
            or task.get("seed") != seed
            or task.get("lineage_manifest_sha256") != lineage
            or task.get("s1_expert_input_fix") is not True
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
        arm_receipts = {arm["arm"]: arm for arm in task["arms"]}
        for arm in ("RR-gate-only", "RR-shuffle", "EGR-RR"):
            if arm_receipts[arm].get("artifact_phase") != "oof_s1fix":
                raise SystemExit(f"{arm} did not use corrected S1 artifacts: {path}")
        for arm in ("EGR-old", "APP"):
            if arm_receipts[arm].get("artifact_phase") != "oof":
                raise SystemExit(f"{arm} should retain its existing OOF artifact: {path}")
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

invalidation_path = root / "results/invalidations/s1_legacy_oof_invalidation.json"
if not invalidation_path.is_file():
    raise SystemExit(f"Missing preserved S1 invalidation receipt: {invalidation_path}")
invalidation = json.loads(invalidation_path.read_text())
if (
    invalidation.get("status") != "INVALID_S1_EXPERT_INPUT"
    or invalidation.get("lineage_manifest_sha256") != lineage
):
    raise SystemExit("S1 legacy invalidation receipt failed validation")
for collection in (
    "score_artifacts",
    "model_artifacts",
    "task_artifacts",
    "legacy_checkpoint_artifacts",
    "preserved_unaffected_artifacts",
):
    for item in invalidation.get(collection, []):
        path = Path(item["path"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise SystemExit(f"Preserved S1 audit artifact changed: {path}")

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

# Label-free descriptive controls are frozen before metric evaluation.  These
# are reported in D-A/D-B but are never candidate arms in the decision.
nonlearning_summary="$P5/results/nonlearning_features_summary.json"
if [[ ! -f "$nonlearning_summary" ]]; then
  batch_count="$("$PYTHON" - "$CODE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from p5_development import load_pool, rr_batches
pool, _ = load_pool()
print(len(rr_batches(pool)))
PY
)"
  for ((batch=0; batch<batch_count; batch++)); do
    run_gpu_logged "nonlearning_batch${batch}" \
      bash "$CODE/run_gpu_development.sh" nonlearning --batch "$batch"
  done
  run_logged nonlearning_finalize \
    "$PYTHON" "$CODE/p5_development.py" nonlearning-finalize
fi
validate_json "$nonlearning_summary" PASS_NONLEARNING_FEATURES
"$PYTHON" - "$nonlearning_summary" <<'PY'
import json
import sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text())
if (
    value.get("series") != 511
    or value.get("groups") != 381
    or value.get("labels_read") is not False
    or value.get("metrics_computed") is not False
    or set(value.get("arms", [])) != {"TD-k3", "LBO-k3"}
):
    raise SystemExit("Non-learning grid receipt failed validation")
PY

fixed_summary="$P5/results/nonlearning_fixed_summary.json"
if [[ ! -f "$fixed_summary" ]]; then
  run_gpu_logged da_fixed bash "$CODE/run_gpu_fixed.sh"
fi
validate_json "$fixed_summary" PASS_DA_FIXED_SCORES
"$PYTHON" - "$fixed_summary" <<'PY'
import json
import sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text())
if (
    value.get("n_series") != 511
    or value.get("n_groups") != 381
    or value.get("labels_read") is not False
    or value.get("metrics_computed") is not False
    or value.get("external_data_accessed") is not False
    or value.get("window_contract")
    != (
        "Stage-4 FIXED renderer regular stride starts; P4 RR metadata "
        "may additionally include a terminal coverage window"
    )
):
    raise SystemExit("D-A FIXED score receipt failed validation")
PY

# D-A: all five OOF folds and all three fixed seeds.
if [[ ! -f "$P5/results/d_a_evaluation.json" ]]; then
  run_logged d_a_evaluation \
    "$PYTHON" "$CODE/p5_evaluation.py" evaluate-da
fi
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
    or value.get("s1_expert_input_fix") is not True
    or value.get("n_oof_common_valid_series", 0) < 1
):
    raise SystemExit("D-A receipt failed scope or common-valid checks")
PY

# DEV-only full-pool fitting is only for external D-B evaluation.
for seed in "${SEEDS[@]}"; do
  task="$P5/results/training_tasks/full_s1fix_all511_seed${seed}.json"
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
    or value.get("s1_expert_input_fix") is not True
    or value.get("train_series") != 511
    or value.get("train_groups") != 381
    or len(value.get("arms", [])) != 5
):
    raise SystemExit(f"Invalid existing full-DEV receipt: {sys.argv[1]}")
arms = {item.get("arm"): item for item in value.get("arms", [])}
for arm in ("RR-gate-only", "RR-shuffle", "EGR-RR"):
    if arms[arm].get("artifact_phase") != "full_s1fix":
        raise SystemExit(f"{arm} is not routed to corrected full models")
PY
  else
    run_gpu_logged "train_full_seed${seed}" \
      bash "$CODE/run_gpu_development.sh" train --full --seed "$seed" --s1fix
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
    or value.get("s1_expert_input_fix") is not True
    or value.get("train_series") != 511
    or value.get("train_groups") != 381
    or len(value.get("arms", [])) != 5
):
    raise SystemExit(f"Invalid full-DEV receipt: {sys.argv[1]}")
arms = {item.get("arm"): item for item in value.get("arms", [])}
for arm in ("RR-gate-only", "RR-shuffle", "EGR-RR"):
    if arms[arm].get("artifact_phase") != "full_s1fix":
        raise SystemExit(f"{arm} is not routed to corrected full models")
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
    or value.get("s1_expert_input_fix") is not True
    or value.get("n_records") != expected
    or value.get("new_encoder_forwards") != 0
    or value.get("external_labels_read") is not False
    or value.get("metrics_computed") is not False
):
    raise SystemExit(f"Invalid frozen external-score receipt: {sys.argv[1]}")
PY
done

if [[ ! -f "$P5/results/d_b_evaluation.json" ]]; then
  run_logged d_b_evaluation "$PYTHON" "$CODE/p5_db_evaluation.py"
fi
validate_json "$P5/results/d_b_evaluation.json" \
  PASS_DB_DEVELOPMENT_EVALUATION
"$PYTHON" - "$P5/results/d_b_evaluation.json" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())
expected = {"INCART": (56, 27), "INCART-S": (34, 15), "MCM": (49, 8)}
scope = value.get("eligible_scope", {})
if (
    value.get("EDB_accessed") is not False
    or value.get("s1_expert_input_fix") is not True
):
    raise SystemExit("D-B receipt failed EDB or S1 lineage validation")
for name, (records, units) in expected.items():
    actual = scope.get(name, {})
    if actual.get("records") != records or actual.get("units") != units:
        raise SystemExit(f"D-B {name} eligible scope mismatch: {actual}")
PY

# E1-H: the frozen development decision depends on D-A/D-B only.
if [[ ! -f "$P5/results/p5_dev_decision.json" ]]; then
  run_logged development_decision \
    "$PYTHON" "$CODE/p5_decision.py" decide
fi
validate_json "$P5/results/p5_dev_decision.json" \
  PASS_P5_DEVELOPMENT_DECISION
"$PYTHON" - "$P5/results/p5_dev_decision.json" <<'PY'
import hashlib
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
for key, name in (
    ("d_a_evaluation", "d_a_evaluation.json"),
    ("d_b_evaluation", "d_b_evaluation.json"),
):
    item = value["artifact_receipts"][key]
    path = Path(sys.argv[1]).parent / name
    if (
        item.get("path") != str(path)
        or item.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise SystemExit(f"Decision has stale {key} provenance")
PY

# Probes are reported separately and cannot alter the frozen D-A/D-B decision.
if [[ -f "$P5/results/p_ref_a_evaluation.json" ]]; then
  run_logged p_ref_manifest_recovery \
    "$PYTHON" "$CODE/p5_probe.py" pref-real \
    --run-id "${S5P5_PREF_RUN_ID:-p_ref_e1h_s1fix}"
else
  run_gpu_logged p_ref_real \
    bash "$CODE/run_gpu_probe.sh" pref-real "${S5P5_PREF_RUN_ID:-p_ref_e1h_s1fix}"
fi
validate_json "$P5/results/p_ref_a_evaluation.json" PASS_P_REF_A_REAL
"$PYTHON" - "$P5/results/p_ref_a_evaluation.json" <<'PY'
import json
import sys
from pathlib import Path
if json.loads(Path(sys.argv[1]).read_text()).get("s1_expert_input_fix") is not True:
    raise SystemExit("P-REF did not use S1-corrected models")
PY
if [[ -f "$P5/results/p_real_evaluation.json" ]]; then
  run_logged p_real_manifest_recovery \
    env S4LAB_WEIGHTS=/nonexistent/p5_development_encoder_forbidden.pt \
    "$PYTHON" "$CODE/p5_real.py"
else
  run_gpu_logged p_real bash "$CODE/run_gpu_real.sh"
fi
validate_json "$P5/results/p_real_evaluation.json" PASS_P_REAL_ANALYSIS
"$PYTHON" - "$P5/results/p_real_evaluation.json" <<'PY'
import json
import sys
from pathlib import Path
if json.loads(Path(sys.argv[1]).read_text()).get("s1_expert_input_fix") is not True:
    raise SystemExit("P-REAL did not use S1-corrected D-A outputs")
PY

"$PYTHON" - "$P5" "$LINEAGE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
lineage = sys.argv[2]
results = root / "results"
names = (
    "rr_features_summary.json",
    "nonlearning_features_summary.json",
    "nonlearning_fixed_summary.json",
    "invalidations/s1_legacy_oof_invalidation.json",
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
    artifact_lineage = value.get("lineage_manifest_sha256")
    if name == "rr_features_summary.json":
        artifact_lineage = artifact_lineage or value.get("lineage_sha256")
    if artifact_lineage != lineage:
        raise SystemExit(f"Final lineage mismatch: {path}")
    if name in {
        "d_a_evaluation.json",
        "d_b_evaluation.json",
        "p_ref_a_evaluation.json",
        "p_real_evaluation.json",
    } and value.get("s1_expert_input_fix") is not True:
        raise SystemExit(f"Final S1 provenance mismatch: {path}")
    edb_accessed = (
        value.get("scope_boundary", {}).get("EDB_accessed")
        if name == "p5_dev_decision.json"
        else value.get("EDB_accessed")
    )
    if (
        edb_accessed is not False
        and not (
            name == "rr_features_summary.json"
            and value.get("labels_read") is False
            and value.get("metrics_computed") is False
            and value.get("external_data_accessed") is False
        )
    ):
        raise SystemExit(f"EDB access is not explicitly false: {path}")
    artifacts[name] = {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "status": value.get("status"),
    }
decision = json.loads((results / "p5_dev_decision.json").read_text())
if decision.get("decision") not in ("SELECT_EGR_RR", "SELECT_EGR_OLD", "STOP"):
    raise SystemExit("Unknown final development decision")
da = json.loads((results / names[4]).read_text())
db = json.loads((results / names[5]).read_text())
fixed = json.loads((results / names[2]).read_text())
db_recovery = db.get("partial_attempt_recovery") or {}
pref = json.loads((results / names[7]).read_text())
preal = json.loads((results / names[8]).read_text())
preal_recovery = preal.get("aggregation_recovery") or {}
invalidation = json.loads(
    (results / "invalidations/s1_legacy_oof_invalidation.json").read_text()
)
pref_run_path = (
    Path(pref.get("raw_output_paths", {}).get("percentile", "")).parent
    / "run_manifest.json"
)
preal_run_path = Path(preal.get("run_manifest_path", ""))
for path, status, summary_name in (
    (pref_run_path, "PASS_PREF_RUN_COMPLETED", "p_ref_a_evaluation.json"),
    (preal_run_path, "PASS_P_REAL_RUN_COMPLETED", "p_real_evaluation.json"),
):
    if not path.is_file():
        raise SystemExit(f"Missing completed probe run manifest: {path}")
    run = json.loads(path.read_text())
    summary_path = results / summary_name
    if (
        run.get("status") != status
        or run.get("lineage_manifest_sha256") != lineage
        or run.get("summary_sha256") != hashlib.sha256(summary_path.read_bytes()).hexdigest()
    ):
        raise SystemExit(f"Probe run manifest does not match its summary: {path}")
    artifacts[f"run_manifest:{summary_name}"] = {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "status": status,
    }
receipt = {
    "status": "PASS_P5_DEVELOPMENT_COMPLETE",
    "amendment": "E1-H",
    "decision": decision["decision"],
    "selected_candidate": decision.get("selected_candidate"),
    "lineage_manifest_sha256": lineage,
    "MP4b": "依 E1-H 未執行",
    "dev_only_full_pool_training_performed": True,
    "final_selected_candidate_training_performed": False,
    "EDB_preparation_performed": False,
    "EDB_accessed": False,
    "artifacts": artifacts,
}
(results / "p5_development_final_receipt.json").write_text(
    json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
)

def pretty(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)

from collections import Counter
oof_fit_actions = Counter()
for task_path in sorted(
    (results / "training_tasks").glob("oof_s1fix_fold*_seed*.json")
):
    task = json.loads(task_path.read_text())
    for item in task.get("arms", []):
        oof_fit_actions[f"{item['arm']}:{item.get('fit_action', 'UNKNOWN')}"] += 1
lines = [
    "# S5-P5 開發完成報告",
    "",
    "## 決策",
    f"- 修正案：E1-H",
    f"- 判定：`{decision['decision']}`",
    f"- 候選：`{decision.get('selected_candidate')}`",
    f"- 理由：{decision['reason']}",
    "- 決策依據僅為 D-A G1、D-B G2 與凍結 RR 選擇條件。",
    "- D-A／D-B 的描述性表納入 FIXED、FUSE2、TD-k3、LBO-k3；這些方法不進候選或決策。",
    "- 端到端 1×／5×：依 E1-H 未執行。",
    "",
    "## S1 發現與修正時序",
    "- 凍結依據：E1 `bcad240`、E1-E `fffcaed`、E1-F `d843383`、E1-H `739b7fe`。",
    "- 舊 OOF queue 開始後，獨立程式審查 `e667108` 在任何 D-A／D-B 評估前發現 S1：RR-gate-only、RR-shuffle、EGR-RR 的專家輸入必須與 EGR-old 一樣使用 P2 舊欄 rank logits，並沿點軸重複 16 次。",
    "- 舊 RR 臂 OOF 收據標記 `INVALID_S1_EXPERT_INPUT`，其舊 checkpoints／分數保留作審計；修正後 RR 臂使用 `*_s1fix` namespace。EGR-old 與 APP 不受 S1 影響；既有 artifacts 重用，若舊 queue 原本缺少某個 fold/seed，才以 `TRAINED_NEW` 補首次訓練，不覆寫已有模型。",
    f"- OOF 實際 fit action（arm:action 次數）：{pretty(dict(sorted(oof_fit_actions.items())))}",
    f"- 舊 RR 收據／分數保留清單：{len(invalidation.get('score_artifacts', []))} 個舊分數檔，SHA-256 於最終流程再次核對；受影響模型與 task 收據亦保留。",
    f"- 舊 RR checkpoints 保留清單：{len(invalidation.get('legacy_checkpoint_artifacts', []))} 個，SHA-256 於最終流程再次核對。",
    "- D-A／D-B 閘門、決策均在修正版 OOF 完成後計算；決策只讀 D-A／D-B，不依賴 P-REF／P-REAL。",
    "",
    "## 執行重啟紀錄",
    "- 兩次前置啟動分別因直接 Python import 未繼承 S4 cache 環境、以及 queue wrapper 未初始化 `LEDGER` 而退出；兩次都在 S1 失效標記與訓練前停止，未改任何 OOF artifact。",
    "- 首次失效標記後的 queue 在訓練前重用 EGR-old 分數時，舊收據驗證錯把逐點 score 長度與逐視窗 valid mask 相索引；修正為各自驗證 shape／有限值後才重跑。該次未寫入新 task/checkpoint/score。",
    "- FIXED 的兩次 fail-closed 啟動均未寫 FIXED score／receipt：首次錯把 P4 RR starts（含末端 coverage start）當作 Stage-4 FIXED regular-stride renderer 視窗；修正後首次 inference 又傳入 Stage-4 `score_m0` 不支援的 `fixed_only` keyword。改依原 Stage-4 FIXED renderer／`score_m0` API，並在 FIXED 收據／報告揭露 RR 與 FIXED 視窗差異後重跑。",
    "- 上述 OOF／FIXED fail-closed 重啟均發生於 D-A／D-B 指標計算前；正式 D-A 使用完整修正版 OOF queue。",
    f"- D-A 完成後，INCART D-B 首次推論因 APP 專用 forward 路徑仍建立未使用的 sequence-hidden batch 而停止；沒有外部 labels、D-B metrics 或 summary。保留的首筆記錄 {db_recovery.get('n_artifacts_reused', 0)} 個非 APP scores，以嚴格收據、checkpoint hash、score hash、視窗／query 幾何與 gate tensor 驗證後續跑。",
    "- INCART/MCM score freeze 均完成後，D-B evaluator 首次啟動把 `_validate_score_freeze` 的 list return 誤作 tuple 解包；在讀 custodian labels、計算任何 D-B 指標前即停止。修正 return contract 後重跑 evaluator，保留兩份 label-blind score summaries。",
    "- P-REF 前兩次啟動均在首個 group receipt 前停止：先漏匯入 `e21_k3_x30_grids`，修正後又在 APP 上呼叫其不存在的 `encode_features`。兩次 run manifest 均保留，改以明確的 APP 128 維零佔位（該輸入在 APP forward 中不使用）並使用新 run-id 重跑，不改寫舊 provenance。",
    f"- P-REAL 首次完成 {preal.get('series_chunk_count', 0)} 個逐序列 chunks 後，group summary 因來源組可跨 UCR/MULTI/NONUCR 分層而錯誤停止；修正為分層內 group×stratum、整體每 source group 一列。原始 run manifest/chunks 保留，以完整 hash inventory 進行 aggregation-only recovery，重用 {preal_recovery.get('n_series_chunks_reused', 0)} 個 chunks。",
    "",
    "## 審查中度問題修正",
    "- M1：P-REF RR 特徵以真實 `[15,40]` 形狀測試，摘要端兼容展平與矩陣形式。",
    "- M2：D-B 不再填補未覆蓋點；推論端 fail-closed，評估端另驗 `uncovered_points == 0`。",
    "- M3：P-REAL 使用共同 `sequence_tokens` cache 路徑與 P4 凍結 `label_path`，涵蓋 DEV-A／DEV-B。",
    "- M4：E1-E／E1-F 時序聲明來自有雜湊的歷史產物盤點證據，不在程式內寫死結論。",
    "- M5：FIXED、FUSE2、TD-k3、LBO-k3 已納入 D-A／D-B 描述性方法；不進入候選或決策。",
    "- M6：P-REF 純度排除後依實際主要組數校準與 bootstrap，另報排除組。",
    "- M7：P-REF 以組為單位落盤、驗證 provenance，並可用相同 run-id 續跑；每次 GPU lease 保留 3500 秒硬上限，超時後重新啟動即可續跑。",
    "",
    "## D-A",
    f"- 共同有效序列／組：{da.get('n_oof_common_valid_series')}／{da.get('n_common_valid_groups')}",
    f"- 描述性方法：{', '.join(da.get('baseline_arms_in_descriptive_metrics', []))}",
    f"- FIXED 視窗契約：{fixed.get('window_contract')}",
    "- G1、RR 選擇對比與 bootstrap 詳情：`development_evaluation/d_a_group_bootstrap.csv` 及 `d_a_evaluation.json`。",
    "- AP、事件覆蓋、halo 指數、事件邊界誤差：`development_evaluation/d_a_mechanism_summary.json`。",
    "",
    "```json",
    pretty({"G1": da.get("G1"), "RR_selection_DA": da.get("RR_selection_DA")}),
    "```",
    "",
    "## D-B（DEV-only 外部評估）",
    f"- D-B 閘門：{pretty({'eligible_scope': db.get('eligible_scope'), 'G2_pass': db.get('G2_pass'), 'RR_selection_INCART': db.get('RR_selection_INCART')})}",
    f"- INCART 首次部分產物續用數：{db_recovery.get('n_artifacts_reused', 0)}；回收計畫收據 SHA-256：{db_recovery.get('manifest_sha256')}",
    "- INCART、INCART-S、MCM 機制端點：`development_evaluation/d_b_mechanism_summary.json`。",
    "- 外部推論只用凍結 INCART／MCM 名冊；EDB 未存取。",
    "- FIXED、FUSE2、TD-k3、LBO-k3 僅為描述性比較，未進 G2 或決策。",
    "",
    "## P-REF（E1-E／E1-F）",
    f"- 主要尺度：{pref.get('primary_scale')}",
    f"- 主要組數：{pref.get('primary_group_count')}",
    f"- 四分類結論：{pretty(pref.get('four_conclusion'))}",
    f"- E1-E／E1-F 時序揭露：{pretty(pref.get('timing_record'))}",
    f"- 非學習臂覆蓋：{pretty(pref.get('nonlearning_descriptive_method_coverage'))}",
    "- 校準、固定-A z、原始分數／距離與閘門反事實詳情見 `probes/p_ref_runs/<run-id>/` 及 `p_ref_a_evaluation.json`。",
    "",
    "## §4 實作解讀與輕度／模糊項",
    "- 非 APP 學習臂（含 EGR-old 與三個 RR 臂）使用 P2 舊欄 rank 專家 logits，沿 16 個點重複；APP 僅使用外觀輸入。RR-gate-only 只讓 RR 進入 gate、不新增 RR 專家；EGR-RR 使用 40 維 RR 剖面專家。gate-only 比 EGR-old 多 40+4 維輸入，非等參數比較。",
    "- L1：sham 從該 query 的全部 c 個合法參考中抽取，不額外排除已刪除區塊；沿用凍結 RR 特徵實作。",
    "- L2：td_lt3／rm_lt3 旗標是單一視窗內跨 patch、跨幾何的 OR。",
    "- L3：RR-shuffle 的序列索引依階段固定排序（D-A 凍結 pool、D-B 記錄順序、P-REF 原始 17 組順序）；每個階段內訓練與推論相同。",
    "- L4：序列脈絡的 TDR／ΔR3 中位數以有效視窗×15 欄全部值為母體；c<10 比例以有效視窗計算。",
    "- L5：四分類第 3 類以「未支持污染型態特異的註冊遮蔽／修復模式」作剩餘描述類別；不是「所有污染都獲得相同提升」的統計證明。",
    "- L6：已檢查 DEV-A 283 條／217 組、DEV-B 228 條／164 組，合計 511 條／381 組。",
    "- L7：D-A 將 score coverage 不完整與標籤無正例／全正例分開列計數；共同有效集合仍要求所有納入方法皆有限。",
    "- L8：C5 對比已列為描述性結果；舊版未使用探針 helper 保留但不走正式路徑；若 A-anchor 第 10 百分位 IQR floor 為 0，E1-F 仍 fail-closed，不另行改尺度。",
    "- P-REF 只把 FUSE2、TD-k3、LBO-k3 作適用的固定 query 描述性方法；FIXED 的介入記憶／錨點重估規則未在凍結 P-REF 設計中定義，因此標記不適用，不納入 P-REF 結果或判準。",
    "",
    "## P-REAL",
    f"- 序列／組：{preal.get('common_valid_series')}／{preal.get('groups')}",
    f"- patch 觀測：{preal.get('patch_observations')}",
    f"- 整體 proxy 分析：{pretty(preal.get('overall'))}",
    f"- 跨分層來源組：{preal.get('groups_spanning_multiple_strata')}；aggregation recovery receipt SHA-256：{preal_recovery.get('receipt_sha256')}",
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
