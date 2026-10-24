#!/usr/bin/env bash
# Phase R (Amendment 1) environment setup on ssh:kuo. Private run dir only; nothing here is committed.
# Usage: RUN=$HOME/vlm4ts_phase_r bash setup_kuo.sh
set -euo pipefail
RUN=${RUN:?set RUN}
UPSTREAM_SHA=0be0fc57112debc488b646202884547465d4a0fa
ORION_SHA=10b76ac4830af1750c67c85e002a0f36f4395807
mkdir -p "$RUN"/{inputs/orion,inputs/yahoo_a3,orion_eval/orion/evaluation,patches,logs}
# 1) upstream code at the paper-era commit (local research execution only)
if [ ! -d "$RUN/VLM4TS/.git" ]; then git clone -q https://github.com/ZLHe0/VLM4TS.git "$RUN/VLM4TS"; fi
git -C "$RUN/VLM4TS" checkout -q "$UPSTREAM_SHA"
test "$(git -C "$RUN/VLM4TS" rev-parse HEAD)" = "$UPSTREAM_SHA"
# 2) venv over the system torch build (GB10 / CUDA 13); computational deps pinned to the last release <= 2025-11-08
if [ ! -x "$RUN/venv/bin/python" ]; then /usr/bin/python3 -m venv --system-site-packages "$RUN/venv"; fi
"$RUN/venv/bin/python" -m pip install -q --disable-pip-version-check \
  pandas==2.3.3 matplotlib==3.10.7 scipy==1.16.3 scikit-learn==1.7.2 Pillow==12.0.0 psutil safetensors
"$RUN/venv/bin/python" -m pip install -q --disable-pip-version-check --no-deps open_clip_torch==3.2.0 timm==1.0.22
"$RUN/venv/bin/python" -m pip freeze > "$RUN/logs/pip_freeze.txt"
# 3) Orion public evaluator (descriptive only) at the pinned commit
for f in common.py contextual.py; do
  curl -fsSL "https://raw.githubusercontent.com/sintel-dev/Orion/$ORION_SHA/orion/evaluation/$f" -o "$RUN/orion_eval/orion/evaluation/$f"
done
: > "$RUN/orion_eval/orion/__init__.py"; : > "$RUN/orion_eval/orion/evaluation/__init__.py"
# 4) NAB metadata + 11 NAB signal CSVs from the Orion public bucket (Yahoo rows are NOT used from this source)
B=https://sintel-orion.s3.us-east-2.amazonaws.com
curl -fsSL "$B/datasets.csv" -o "$RUN/inputs/orion/datasets.csv"
curl -fsSL "$B/anomalies.csv" -o "$RUN/inputs/orion/anomalies.csv"
for s in art_daily_flatmiddle art_daily_jumpsdown art_daily_jumpsup art_daily_nojump art_increase_spike_density art_load_balancer_spikes \
         exchange-2_cpc_results exchange-2_cpm_results exchange-3_cpc_results exchange-3_cpm_results exchange-4_cpm_results; do
  curl -fsSL "$B/$s.csv" -o "$RUN/inputs/orion/$s.csv"
done
echo SETUP_OK
