#!/bin/bash
# Original machine only. Run synchronously after veval_u.py bundles; restart to resume missing parts.
set -euo pipefail
umask 077
: "${VWORK:?source env.sh first}"
[[ -z ${REMOTES:-} && -z ${ORIG_SSH:-} ]] || { echo 'Local scoring only' >&2; exit 2; }
cd "$VWORK/code"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg TMPDIR="$VWORK/private"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec 9>"$VWORK~V1~sprivate/eval/U/scoring.lock"
flock -n 9 || exit 1
"$PY" -B tsb_worker_vlm.py --procs "${PROCS_ORIG:-8}" "$@"
"$PY" -B merge_vlm.py "$VWORK"
