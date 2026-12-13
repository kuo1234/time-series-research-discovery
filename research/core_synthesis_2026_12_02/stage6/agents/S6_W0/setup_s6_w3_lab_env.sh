#!/usr/bin/env bash
set -euo pipefail

# Create an isolated Stage-6 W3 environment; do not touch bts_a6000/openvla.
ENV_ROOT="${S6_W3_ENV_ROOT:-$HOME/HDD/envs/s6-w3}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$(dirname "$ENV_ROOT")"
"$PYTHON_BIN" -m venv "$ENV_ROOT"
"$ENV_ROOT/bin/python" -m pip install --upgrade pip wheel
"$ENV_ROOT/bin/python" -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch torchvision
"$ENV_ROOT/bin/python" -m pip install \
  "numpy<2" \
  pandas \
  scipy \
  matplotlib \
  open_clip_torch \
  timm \
  stumpy \
  psutil

cat <<EOF
Created isolated S6 W3 environment: $ENV_ROOT

Before a reviewed real run, transfer the matching repository, Stage-4 assets,
pinned CLIP weights, frozen Stage-6 manifest, and DEV data to ~/HDD. Then set:
  export S4LAB_DEVICE=cuda
  export S4LAB_SP="\$HOME/HDD/core2612/S4_MAIN/lab_remote/sp"
  export S4LAB_WEIGHTS="\$S4LAB_SP/assets/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
  export S4LAB_CACHE="\$HOME/HDD/cache/s6_w3"
  export S4LAB_LEDGER="\$HOME/HDD/ledgers/stage6_w3_ledger.jsonl"
  export HYDRA_REPO="\$HOME/HDD/HYDRA"
  export S6_W3_MEMORY_PROFILE="\$HOME/HDD/reports/s6_w3_memory_profile_650k.json"

Before any W3 scoring, run the synthetic, chunked resource preflight:
  \$ENV_ROOT/bin/python measure_s6_w3_memory.py \\
    --length 650000 \\
    --output "\\$S6_W3_MEMORY_PROFILE"
Pass --lab-memory-profile "\\$S6_W3_MEMORY_PROFILE" to run_s6_w3.py only if
the report confirms enough live RAM headroom. Otherwise run the complete W3
comparison on kuo. No fixed CPU-thread, process-RSS, or GPU-memory fraction
cap is applied on lab; avoid disturbing other users or exhausting shared RAM.

The W3 runner holds one exclusive S6 W3 lock on lab and records live host/GPU
resource snapshots. The entire backbone comparison must be run on one host; do
not combine feature banks from kuo and lab.
EOF
