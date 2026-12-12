#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:?usage: run_w2q_lab_pipeline.sh RUN_ROOT TOKEN_BUILD_PARENT_PID}
TOKEN_BUILD_PARENT_PID=${2:?usage: run_w2q_lab_pipeline.sh RUN_ROOT TOKEN_BUILD_PARENT_PID}
RUN_SUFFIX=${W2Q_PIPELINE_SUFFIX:-retry2}
W2Q="$ROOT/research/core_synthesis_2026_12_02/stage6/agents/S6_W2Q"
POOL="$ROOT/inputs/p5_d_a_pool_manifest_runtime.csv"
FOLDS="$ROOT/inputs/p5_d_a_frozen_fold_map.csv"
TOKEN_RECEIPT="$ROOT/token_store/store_receipt.json"
ASSETS_ROOT=${W2Q_ASSETS_ROOT:-"$ROOT/intervention_assets"}
ASSETS_RECEIPT=${W2Q_ASSETS_RECEIPT:-"$ROOT/logs/intervention_assets_receipt.json"}
LAB="$ROOT/research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN/lab.py"
P5="$ROOT/research/core_synthesis_2026_12_02/stage5/agents/S5_P5"
DATA="$ROOT/data/TSB-AD-U"
PYTHON="$HOME/HDD/envs/s6-e1/bin/python"

source "$HOME/HDD/envs/s6-e1/bin/activate"
# A full fold memory-maps labels, starts, and token arrays for each train
# sequence. Keep the process below the normal lab limit while allowing enough
# descriptors for the frozen 511-sequence pool.
ulimit -Sn 4096
echo "W2Q_NOFILE_SOFT=$(ulimit -Sn)"
export PATH="/usr/lib/wsl/lib:$PATH"
export S4LAB_SP="/mnt/wsl/HDD/p76141495/s6_e1_test/sp"
export S4LAB_WEIGHTS="/mnt/wsl/HDD/p76141495/s6_e1_test/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export S4LAB_DEVICE=cuda
export S4LAB_CACHE="$ROOT/cache"
export S4LAB_LEDGER="$ROOT/ledger/stage4_ledger.jsonl"
export PYTHONUNBUFFERED=1

validate_json() {
    local path=$1
    local expression=$2
    "$PYTHON" - "$path" "$expression" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text())
checks = {
    "source_copy": lambda p: p.get("status") == "PASS_W2Q_SOURCE_COPY_HASHES"
    and p.get("sequences") == 511,
    "token_store": lambda p: p.get("status") == "PASS_W2Q_COLUMN_TOKEN_STORE"
    and len(p.get("sequences", [])) == 511
    and p.get("pool", {}).get("windows") == 101_998,
    "assets": lambda p: p.get("status") == "PASS_W2Q_INTERVENTION_ASSETS"
    and p.get("encoded_groups") == 40
    and p.get("w1bp_primary_encoded") == 13
    and set(p.get("w1a_point_seam_exception_groups", []))
    .issubset({"Ga0a2572901d0"})
    and p.get("label_preservation_verified") is True,
    "smoke_grid": lambda p: p.get("status") == "SMOKE_ONLY_NOT_RESULT"
    and p.get("task_count") == 4,
    "full_grid": lambda p: p.get("status") == "PASS_W2Q_TRAINING_GRID"
    and p.get("task_count") == 60,
    "smoke_inference": lambda p: p.get("status") == "SMOKE_ONLY_NOT_RESULT",
    "full_inference": lambda p: p.get("status") == "PASS_W2Q_OOF_AND_PROBE_SCORES"
    and p.get("oof_prediction_count") == 6_132,
    "smoke_analysis": lambda p: p.get("status") == "SMOKE_ONLY_NOT_RESULT",
    "full_analysis": lambda p: p.get("status") == "PASS_W2Q_ANALYSIS"
    and p.get("sensitivity_analysis", {})
    .get("exclude_benign_pair_group", {})
    .get("status")
    == "DESCRIPTIVE_SENSITIVITY_ONLY"
    and p.get("sensitivity_analysis", {})
    .get("exclude_benign_pair_group", {})
    .get("excluded_group")
    == "Ga0a2572901d0"
    and isinstance(
        p.get("sensitivity_analysis", {})
        .get("exclude_benign_pair_group", {})
        .get("primary_conclusion_changed"),
        bool,
    ),
}
name = sys.argv[2]
if name not in checks or not checks[name](payload):
    raise SystemExit(f"{name} receipt contract failed: {sys.argv[1]}")
print(f"PASS {name}: {sys.argv[1]}")
PY
}

run_guarded() {
    local name=$1
    shift
    local log="$ROOT/logs/${name}.${RUN_SUFFIX}.log"
    local rss="$ROOT/logs/${name}.${RUN_SUFFIX}.rss.jsonl"
    if [[ -e "$log" || -e "$rss" ]]; then
        echo "refusing to overwrite prior W2-Q log for $name" >&2
        return 1
    fi
    "$PYTHON" "$W2Q/run_w2q_rss_guard.py" \
        --rss-log "$rss" \
        --limit-mib 11000 \
        --poll-seconds 0.2 \
        -- "$@" >"$log" 2>&1
}

run_guarded_or_reuse() {
    local name=$1
    local receipt=$2
    local contract=$3
    shift 3
    if [[ -f "$receipt" ]]; then
        echo "reusing existing $name receipt: $receipt"
    else
        run_guarded "$name" "$@"
    fi
    validate_json "$receipt" "$contract"
}

if [[ ! -f "$TOKEN_RECEIPT" ]]; then
    while kill -0 "$TOKEN_BUILD_PARENT_PID" 2>/dev/null; do
        sleep 20
    done
fi
if [[ ! -f "$TOKEN_RECEIPT" || ! -f "$ROOT/logs/token_store_build_receipt.json" ]]; then
    echo "full W2-Q token-store build did not complete successfully" >&2
    exit 1
fi
validate_json "$TOKEN_RECEIPT" token_store
validate_json "$ROOT/inputs/input_copy_hash_verification.json" source_copy

if [[ -f "$ASSETS_RECEIPT" ]]; then
    echo "using existing W2-Q assets receipt: $ASSETS_RECEIPT"
else
    run_guarded build_materials \
        "$PYTHON" "$W2Q/run_w2q_build_materials.py" \
        --pool-manifest "$POOL" \
        --materials "$ROOT/inputs/S6_material_manifest_v1.csv" \
        --w1bp-precount "$ROOT/inputs/S6_E1_W1bp_precount.json" \
        --lab "$LAB" \
        --data-dir "$DATA" \
        --cache-dir "$ROOT/cache" \
        --output-root "$ASSETS_ROOT" \
        --receipt "$ASSETS_RECEIPT" \
        --wait-for-gpu-slot
fi
validate_json "$ASSETS_RECEIPT" assets

run_guarded_or_reuse train_smoke \
    "$ROOT/training/smoke/training_grid_receipt.json" smoke_grid \
    "$PYTHON" "$W2Q/run_w2q_train_grid.py" \
    --mode smoke \
    --pool-manifest "$POOL" \
    --frozen-fold-map "$FOLDS" \
    --token-store-receipt "$TOKEN_RECEIPT" \
    --assets-receipt "$ASSETS_RECEIPT" \
    --output-root "$ROOT/training" \
    --wait-for-gpu-slot
run_guarded_or_reuse inference_smoke \
    "$ROOT/inference_smoke/inference_receipt.json" smoke_inference \
    "$PYTHON" "$W2Q/run_w2q_inference.py" \
    --mode smoke \
    --pool-manifest "$POOL" \
    --frozen-fold-map "$FOLDS" \
    --token-store-receipt "$TOKEN_RECEIPT" \
    --assets-receipt "$ASSETS_RECEIPT" \
    --training-root "$ROOT/training" \
    --output-root "$ROOT/inference_smoke" \
    --wait-for-gpu-slot
run_guarded_or_reuse analysis_smoke \
    "$ROOT/results/w2q_analysis_smoke.json" smoke_analysis \
    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 \
        MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        VECLIB_MAXIMUM_THREADS=1 \
    "$PYTHON" "$W2Q/run_w2q_analysis.py" \
    --mode smoke \
    --pool-manifest "$POOL" \
    --frozen-fold-map "$FOLDS" \
    --inference-root "$ROOT/inference_smoke" \
    --assets-receipt "$ASSETS_RECEIPT" \
    --lab "$LAB" \
    --workers 1 \
    --output "$ROOT/results/w2q_analysis_smoke.json"
run_guarded_or_reuse train_full \
    "$ROOT/training/full/training_grid_receipt.json" full_grid \
    "$PYTHON" "$W2Q/run_w2q_train_grid.py" \
    --mode full \
    --pool-manifest "$POOL" \
    --frozen-fold-map "$FOLDS" \
    --token-store-receipt "$TOKEN_RECEIPT" \
    --assets-receipt "$ASSETS_RECEIPT" \
    --output-root "$ROOT/training" \
    --wait-for-gpu-slot
run_guarded_or_reuse inference_full \
    "$ROOT/inference_full/inference_receipt.json" full_inference \
    "$PYTHON" "$W2Q/run_w2q_inference.py" \
    --mode full \
    --pool-manifest "$POOL" \
    --frozen-fold-map "$FOLDS" \
    --token-store-receipt "$TOKEN_RECEIPT" \
    --assets-receipt "$ASSETS_RECEIPT" \
    --training-root "$ROOT/training" \
    --output-root "$ROOT/inference_full" \
    --wait-for-gpu-slot
run_guarded_or_reuse analysis_full \
    "$ROOT/results/w2q_analysis_full.json" full_analysis \
    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 \
        MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        VECLIB_MAXIMUM_THREADS=1 \
        PYTHONPATH="$ROOT/runtime_deps/sklearn_1_7_2/site-packages${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" "$W2Q/run_w2q_analysis.py" \
    --mode full \
    --pool-manifest "$POOL" \
    --frozen-fold-map "$FOLDS" \
    --inference-root "$ROOT/inference_full" \
    --assets-receipt "$ASSETS_RECEIPT" \
    --lab "$LAB" \
    --workers "${W2Q_ANALYSIS_WORKERS:-32}" \
    --output "$ROOT/results/w2q_analysis_full.json"
echo "PASS_W2Q_PIPELINE_STAGES_COMPLETE"
