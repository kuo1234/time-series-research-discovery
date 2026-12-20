#!/usr/bin/env bash
set -euo pipefail
umask 077
code=$(cd "$(dirname "$0")" && pwd -P)
paper=$(realpath "${PAPER:-$HOME/explore_2612/S12_PAPER11}")
work=$(realpath -m "${WORK:-$HOME/explore_2612/S12_EITHER_EMPTY_1220}")
python=${PYTHON_BIN:-$HOME/vlm4ts_phase_r/venv/bin/python}
case "${1:-}" in
    prepare|seal) export CUDA_VISIBLE_DEVICES="" ;;
    finish) [[ "${2:-}" =~ ^[a-f0-9]{64}$ ]] || { echo "Supply the previously recorded blind SHA256" >&2; exit 2; }
            export CUDA_VISIBLE_DEVICES="" ;;
    pilot|encode) ;;
    *) echo "Usage: bash run.sh {prepare|pilot|encode|seal|finish SHA256}" >&2; exit 2 ;;
esac
[[ "$work" != "$paper" && "$work" != "$paper/"* && "$paper" != "$work/"* ]] || exit 2
mkdir -p "$work/tmp"
exec 9>"$work/run.lock"
flock -n 9 || { echo "Another phase is running" >&2; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl" TMPDIR="$work/tmp"
export HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$work/cache" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export PYTHONDONTWRITEBYTECODE=1 V4_SCRATCH="$work"
unset PYTHONOPTIMIZE PYTHONPATH
"$python" -Bu "$code/protocol.py" "$1" "$paper" "$work" "${@:2}" 2>&1 | tee -a "$work/$1.log"
case "$1" in
    seal) (cd "$work" && sha256sum blind.json | tee blind.json.sha256) ;;
    finish) (cd "$work" && sha256sum either_empty.zip | tee either_empty.zip.sha256) ;;
esac
