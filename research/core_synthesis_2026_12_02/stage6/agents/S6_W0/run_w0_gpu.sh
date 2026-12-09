#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/core2612"
W0="$ROOT/S6/agents/S6_W0"
LEDGER="$ROOT/S4_LEDGER"
PYTHON="$HOME/vlm4ts_phase_r/venv/bin/python3"
WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
DATA="$ROOT/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U"
RESULTS="$W0/results"

available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing W0 GPU work: free -g available must be >=20 GiB (found ${available_gib:-unknown})." >&2
  exit 3
fi
if [[ ! -f "$WEIGHTS" ]]; then
  echo "Pinned Stage-4 weights are unavailable: $WEIGHTS" >&2
  exit 3
fi
if [[ ! -f "$W0/materials/S6_material_manifest_v1.csv" ]]; then
  echo "Run run_w0_cpu.sh before GPU work; frozen material manifest is missing." >&2
  exit 3
fi

lock_dir=""
for slot in 0 1 2 3 4 5; do
  candidate="$LEDGER/gpu_slot${slot}.lock"
  if mkdir "$candidate" 2>/dev/null; then
    lock_dir="$candidate"
    break
  fi
done
if [[ -z "$lock_dir" ]]; then
  echo "No approved shared GPU slot is available (gpu_slot0..5 are all locked)." >&2
  exit 4
fi

cleanup() {
  rm -f "$lock_dir/owner"
  rmdir "$lock_dir" 2>/dev/null || true
}
trap cleanup EXIT HUP INT TERM
cat > "$lock_dir/owner" <<EOF
agent=S6_W0
pid=$$
host=$(hostname)
started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
purpose=W0 token-contract checks and backbone profiler only
EOF

available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing W0 after locking: host available=${available_gib:-unknown} GiB." >&2
  exit 3
fi

mkdir -p "$RESULTS"
export PYTHONPATH="$W0:$ROOT/S4_MAIN/lab_remote/code${PYTHONPATH:+:$PYTHONPATH}"
export S4LAB_SP="$ROOT/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cuda
export S4LAB_CACHE="$ROOT/S4_MAIN/lab_remote/cache"
export S4LAB_LEDGER="$LEDGER/stage4_ledger.jsonl"
export S4LAB_WEIGHTS="$WEIGHTS"
export STAGE6_GPU_LOCK_DIR="$lock_dir"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

cd "$W0"
if "$PYTHON" - "$RESULTS/S6_W0_real_checks.json" \
  "$W0/materials/S6_material_manifest_v1.csv" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

checks_path, manifest_path = map(Path, sys.argv[1:])
try:
    report = json.loads(checks_path.read_text())
    checks = report["checks"]
    valid = (
        report["status"] == "PASS_W0_TECHNICAL_CHECKS"
        and report["material_manifest_sha256"]
        == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        and report["effect_metrics_computed"] is False
        and checks["q_r_token_independence"]["status"] == "PASS"
        and checks["q_r_token_independence"]["groups_checked"] == 40
        and all(
            item["pass"]
            and set(item["targets"]) == {"normal", "weak"}
            and all(
                target.get("pcw_clean_a_fit", {}).get("state_sha256")
                and target["pcw_clean_a_fit"].get("fit_source")
                == "actual encoded clean A-arm reference tokens"
                for target in item["targets"].values()
            )
            for item in checks["q_r_token_independence"]["details"].values()
        )
        and checks["w1a_q_target_pixels"]["status"] == "PASS"
        and checks["w1a_q_target_pixels"]["group_count"] == 40
        and checks["renderer_ylim_clipping"]["status"]
        == "DIAGNOSTIC_ONLY_NO_MATERIAL_FILTERING"
        and checks["w1b_central_column_7_pixels"]["status"] == "PASS"
        and checks["outside_window_sham"]["status"] == "PASS"
        and checks["p_only_lmp_readout_parity_fixture"]["status"] == "PASS"
    )
except (OSError, KeyError, TypeError, ValueError):
    valid = False
sys.exit(0 if valid else 1)
PY
then
  echo "Reusing validated real-token W0 checks for the current material manifest."
else
  nice -n 10 timeout --signal=TERM --kill-after=45s 6500s \
    "$PYTHON" run_w0_real.py \
    --materials "$W0/materials/S6_material_manifest_v1.csv" \
    --data-dir "$DATA" \
    --output "$RESULTS/S6_W0_real_checks.json" \
    --encode-token-contract
fi

if [[ "${S6_W0_CHECKS_ONLY:-0}" == "1" ]]; then
  echo "Completed updated W0 technical checks only; backbone profiling was not requested."
  exit 0
fi

nice -n 10 timeout --signal=TERM --kill-after=45s 6500s \
  "$PYTHON" profile_backbones.py \
  --materials "$W0/materials/S6_material_manifest_v1.csv" \
  --data-dir "$DATA" \
  --output "$RESULTS/S6_backbone_profile.json" \
  --ledger "$LEDGER/stage4_ledger.jsonl" \
  --host-available-gb "$available_gib"
