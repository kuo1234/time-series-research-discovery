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
  psutil \
  threadpoolctl

cat <<EOF
Created isolated S6 W3 environment: $ENV_ROOT

Before a reviewed real run, transfer the matching repository, Stage-4 assets,
pinned CLIP weights, frozen Stage-6 manifest, and DEV data to ~/HDD. Then set:
  export S4LAB_DEVICE=cuda
  export S4LAB_SP="\$HOME/HDD/core2612/S4_MAIN/lab_remote/sp"
  export S4LAB_WEIGHTS="\$S4LAB_SP/assets/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
  export S4LAB_CACHE="\$HOME/HDD/cache/s6_w3"
  export S4LAB_LEDGER="\$HOME/HDD/ledgers/stage6_w3_ledger.jsonl"
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16

The W3 runner's --host lab mode enforces a 0.25 GPU-memory fraction, requires
at least 16 GiB free GPU memory and less than 95% utilization at launch, limits
this process to 12 GiB RSS, and holds one exclusive S6 W3 GPU lock. The entire
backbone comparison must be run on lab; do not combine feature banks from kuo.
EOF
