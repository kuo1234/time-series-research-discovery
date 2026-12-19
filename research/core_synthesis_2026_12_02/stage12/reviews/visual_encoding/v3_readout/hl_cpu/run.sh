#!/usr/bin/env bash
set -euo pipefail
umask 077
code=$(cd "$(dirname "$0")" && pwd -P)
paper=${PAPER:-$HOME/explore_2612/S12_PAPER11}
work=${WORK:-$HOME/explore_2612/S12_V3_READOUT_1219}
out=${OUT:-$HOME/explore_2612/S12_HL_CPU_1219}
py=${PYTHON_BIN:-$HOME/vlm4ts_phase_r/venv/bin/python}
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg
[[ -x "$py" ]] || { echo "Check PYTHON_BIN" >&2; exit 2; }
[[ ! -e "$out" ]] || { echo "OUT already exists. Choose a fresh path." >&2; exit 2; }
"$py" -Bu "$code/test_cpu.py"
"$py" -Bu "$code/run.py" "$paper" "$work" "$out"
(cd "$out" && sha256sum -c hl_cpu.zip.sha256)
printf '%s\n' "$out/hl_cpu.zip" "$out/hl_cpu.zip.sha256"
