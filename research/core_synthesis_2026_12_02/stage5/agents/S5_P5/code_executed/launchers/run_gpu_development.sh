#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: run_gpu_development.sh {rr|nonlearning|train} ARGS..." >&2
  exit 2
fi
task="$1"
shift
case "$task" in
  rr|train|nonlearning) ;;
  *) echo "unknown task: $task" >&2; exit 2 ;;
esac

ROOT="$HOME/core2612"
P5="$ROOT/S5_P5"
LEDGER="$ROOT/S4_LEDGER"
PYTHON="$HOME/vlm4ts_phase_r/venv/bin/python3"
SENTINEL="/nonexistent/p5_development_encoder_forbidden.pt"
available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing P5 GPU work: free -g available must be >=20 GiB (found ${available_gib:-unknown})." >&2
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
  echo "No shared GPU slot is available (gpu_slot0..5 are all locked)." >&2
  exit 4
fi

cleanup() {
  rm -f "$lock_dir/owner"
  rmdir "$lock_dir" 2>/dev/null || true
}
trap cleanup EXIT HUP INT TERM

cat > "$lock_dir/owner" <<EOF
agent=S5_P5
pid=$$
host=$(hostname)
started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
purpose=P5 development ${task}
EOF

available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing P5 GPU work after locking: host available=${available_gib:-unknown} GiB." >&2
  exit 3
fi

  cd "$P5/code_s1fix"
env \
  S4LAB_SP="$ROOT/S4_MAIN/lab_remote/sp" \
  S4LAB_DEVICE=cuda \
  S4LAB_CACHE="$ROOT/S4_MAIN/lab_remote/cache" \
  S4LAB_LEDGER="$LEDGER/stage4_ledger.jsonl" \
  S4LAB_WEIGHTS="$SENTINEL" \
  S5P5_GPU_LOCK_DIR="$lock_dir" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  nice -n 10 timeout --signal=TERM --kill-after=45s 3500s \
  "$PYTHON" p5_development.py "$task" "$@"
