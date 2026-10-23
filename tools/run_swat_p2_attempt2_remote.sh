#!/bin/bash
set -eu
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
PYTHON=/home/p76141495/codex-research/vlm4ts-g0-20261022/venv/bin/python
CHECKPOINT=/home/p76141495/.cache/clip/ViT-B-16.pt
cd "$ROOT_DIR"
# External watchdog bounds the whole process, including numeric fit, more
# conservatively than the authorized 1200-second GPU stage alone.
/usr/bin/time -v timeout --signal=TERM --kill-after=5s 1200s "$PYTHON" -m tools.swat_p2_attempt2_run --root "$ROOT_DIR" --checkpoint "$CHECKPOINT"
