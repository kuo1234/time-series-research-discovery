#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/core2612"
W0="$ROOT/S6/agents/S6_W0"
PYTHON="$HOME/vlm4ts_phase_r/venv/bin/python3"
CODE="$ROOT/S4_MAIN/lab_remote/code"
DATA="$ROOT/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U"
RESULTS="$W0/results"

for required in \
  "$W0/inputs/groups_v1.csv" \
  "$W0/inputs/e21_list.csv" \
  "$W0/inputs/p1_sequence_index.csv" \
  "$W0/inputs/p5_training_lineage_exclusion_v1.csv" \
  "$DATA"
do
  if [[ ! -e "$required" ]]; then
    echo "Required W0 input is missing: $required" >&2
    exit 3
  fi
done

mkdir -p "$RESULTS"
export PYTHONPATH="$W0:$CODE${PYTHONPATH:+:$PYTHONPATH}"
export S4LAB_SP="$ROOT/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cpu
export S4LAB_CACHE="$ROOT/S4_MAIN/lab_remote/cache"
cd "$W0"

"$PYTHON" -m py_compile \
  w1_probes.py clearclip.py hydra_adapter.py w0_checks.py \
  prepare_materials.py cache_inventory.py run_w0_real.py profile_backbones.py
"$PYTHON" -m unittest -v test_w1_probes.py
"$PYTHON" prepare_materials.py \
  --groups "$W0/inputs/groups_v1.csv" \
  --e21 "$W0/inputs/e21_list.csv" \
  --p1-index "$W0/inputs/p1_sequence_index.csv" \
  --exclusions "$W0/inputs/p5_training_lineage_exclusion_v1.csv" \
  --data-dir "$DATA" \
  --output-dir "$W0/materials"
"$PYTHON" cache_inventory.py \
  --materials "$W0/materials/S6_material_manifest_v1.csv" \
  --data-dir "$DATA" \
  --cache-dir "$ROOT/S4_MAIN/lab_remote/cache" \
  --cache-dir "$ROOT/S5_P4/external/token_cache" \
  --output "$RESULTS/S6_cache_inventory.json"
