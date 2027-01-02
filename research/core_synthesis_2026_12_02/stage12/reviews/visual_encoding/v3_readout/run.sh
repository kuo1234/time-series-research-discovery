#!/usr/bin/env bash
set -euo pipefail
umask 077
code=$(cd "$(dirname "$0")" && pwd -P)
paper=$(realpath "${PAPER:-$HOME/explore_2612/S12_PAPER11}")
work=$(realpath -m "${WORK:-$HOME/explore_2612/S12_V3_READOUT_1219}")
refine=${REFINE:-$paper/paper_refine.csv}
python=${PYTHON_BIN:-$HOME/vlm4ts_phase_r/venv/bin/python}
case "${1:-}" in
    check|finish) export CUDA_VISIBLE_DEVICES="" ;;
    pilot|encode) ;;
    *) echo "Usage: bash run.sh {check|pilot|encode|finish}" >&2; exit 2 ;;
esac
[[ "$work" != "$paper" && "$work" != "$paper/"* ]] || exit 2
mkdir -p "$work/tmp"
exec 9>"$work/run.lock"
flock -n 9 || { echo "Another phase is running" >&2; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl" TMPDIR="$work/tmp"
export HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$work/cache" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export PYTHONPATH="$paper/pin:$paper" PYTHONDONTWRITEBYTECODE=1 V4_SCRATCH="$work"
"$python" -Bu "$code/lab_run.py" "$1" "$paper" "$work" "$refine" 2>&1 | tee -a "$work/$1.log"
if [[ "$1" == finish ]]; then
  (cd "$work" && sha256sum v3_readout.zip | tee v3_readout.zip.sha256)
fi
